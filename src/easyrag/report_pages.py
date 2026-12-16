"""Second pass over physical pages in already-authorized search results."""
from collections import Counter, defaultdict
from math import log1p
import json
import re
import unicodedata

from .index import evidence_result, terms

NUMERIC = re.compile(r"多少|几种|占比|数值|分别|面积|合计|用量|表格|原表|均值|经费|浓度|"
                     r"支架|含量|数量|比例|表\s*\d|各有|how many|how much|table\s+\d", re.I)
NUMBER = re.compile(r"\d+(?:\.\d+)?")
CODE = re.compile(r"(?<![a-z0-9])[a-z]+\d+(?:-\d+)?(?![a-z0-9])", re.I)
CJK_SPACE = re.compile(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])")
CAPTION = re.compile(r"(?:^|\n)\s*(?:续?表|table)\s*[\d一二三四五六七八九十]", re.I)


def _tokens(text):
    text = CJK_SPACE.sub("", unicodedata.normalize("NFKC", text).casefold())
    return [*terms(text), *CODE.findall(text)]


def rank_pages(rows, wanted, hints):
    """Within-paper BM25 with numeric density and exact identifier support."""
    pages = defaultdict(list)
    counts, lengths, freq = {}, {}, Counter()
    for row in rows:
        pages[row["page"]].append(row)
    for p, parts in pages.items():
        words = _tokens("\n".join(r["quote"] for r in parts))
        lengths[p] = len(words)
        counts[p] = Counter(t for t in words if t in wanted)
        freq.update(counts[p].keys())
    avg = sum(lengths.values()) / max(len(pages), 1) or 1
    weights = {t: log1p((len(pages) - n + .5) / (n + .5))
               * (3 if CODE.fullmatch(t) else 1.8 if t in hints else 1) for t, n in freq.items()}
    scores = {}
    for p, parts in pages.items():
        denom = 1.5 * (.25 + .75 * lengths[p] / avg)
        score = sum(weights[t] * (n * 2.5 / (n + denom)) for t, n in counts[p].items())
        text = "\n".join(r["quote"] for r in parts)
        nums = len(NUMBER.findall(text))
        if score and nums >= 2:
            scores[p] = score * (1 + min(.60, nums / 50) + .16 * bool(CAPTION.search(text)))
    order = sorted(scores, key=lambda p: (-(scores[p] + .32 * max(
        scores.get(p - 1, 0), scores.get(p + 1, 0))), p))

    def weight(row):
        return sum(weights.get(t, 0) for t in set(_tokens(row["quote"])))

    return [(p, max(pages[p], key=weight)["id"]) for p in order[:6]]


_QUOTED = re.compile(r'["“「『《]([^"”」』》\n]{5,400})["”」』》]')
_GAP = re.compile(r'(?:[\[【（(]\s*)?(?:…+|\.{3,}|_{2,}|\?+|？+)(?:\s*[\]】）)])?')
_MEASURE = re.compile(r"多少|多深|多高|几次|多长|几米|几厘米|how (?:many|much|deep|long|often)|"
                      r"what (?:depth|height|distance|temperature|percentage|proportion|size)", re.I)


def _compact(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def _anchor(query):
    """Only match a literal passage or a single missing number. Never reconstruct the answer."""
    excerpts = _QUOTED.findall(query)
    if len(excerpts) > 1:
        return None
    part = excerpts[0] if excerpts else query.strip(" ?？。")
    sides = _GAP.split(part)
    if not excerpts and len(sides) != 2:
        return None
    if len(sides) > 2:
        return None
    left, right = _compact(sides[0])[-100:], _compact(sides[1])[:100] if len(sides) == 2 else ""
    if len(left + right) < (8 if re.search(r"[\u3400-\u9fff]", left + right) else 16):
        return None
    if len(sides) == 1:
        return re.compile(re.escape(_compact(part)))
    return re.compile(re.escape(left) + r"(\d{1,18})" + re.escape(right))


def _locate(index, result, query, variants, table_query):
    from .retrieval import REFERENCE_QUERY, STOP, _is_bibliography, is_secondary

    role = result.get("requested_evidence_role")
    if (table_query or REFERENCE_QUERY.search(query)
            or result.get("profile") not in {"hybrid", "balanced", "deep"}):
        return
    doc = result["documents"][0]
    old = doc["evidence"]
    if (not old or not (old[0].get("locator") or {}).get("physical_page")
            or any(x.get("table_cells") or x.get("matched_parameters") for x in old)):
        return
    anchor = _anchor(query)
    wanted = set()
    if not anchor:
        if role or not _MEASURE.search(query) or _QUOTED.search(query) or re.search(r"表格|原表|\btable\b", query, re.I):
            return
        wanted = set(_tokens(" ".join([query, *variants]))) - STOP
        wanted = {w for w in wanted if len(w) >= 2 and not w.isdigit()}
        if len(wanted) < 3 or (NUMBER.search(old[0]["quote"])
                              and len(wanted.intersection(_tokens(old[0]["quote"]))) >= 3):
            return
    elif anchor.search(_compact(old[0]["quote"])) and not is_secondary(
            old[0]["kind"], old[0].get("section_path", [])):
        return

    def support(text):
        if anchor:
            return int(bool(anchor.search(_compact(text))))
        # A number near several question terms is stronger than numbers elsewhere on a long page.
        return max((len(wanted.intersection(_tokens(text[max(0, m.start()-85):m.end()+85])))
                    for m in NUMBER.finditer(text) if not re.fullmatch(r"(?:19|20)\d\d", m[0])), default=0)

    did = doc["document_id"]
    candidates = {}
    previous = []
    with index.connect() as db:
        rows = db.execute("""SELECT id,page,quote,location FROM evidence WHERE document_id=? AND page>0
                             ORDER BY page,ordinal LIMIT 2001""", (did,))
        for i, row in enumerate(rows):
            if i == 2000:  # A partial scan cannot establish uniqueness.
                return
            loc = json.loads(row["location"])
            path = [s for s in loc.get("section_path") or [loc.get("section")] if s]
            if is_secondary(loc["kind"], path) or _is_bibliography(loc["kind"], path):
                previous.clear()
                continue
            page = row["page"]
            if not anchor:
                score = support(row["quote"])
                if score > candidates.get(page, (0,))[0]:
                    candidates[page] = (score, (row["id"],))
                continue
            # Keep original IDs for adjacent paragraphs on the same page. Never create a synthetic quote.
            if previous and (previous[-1]["page"] != page or loc["kind"] != "text"):
                previous.clear()
            previous = [*previous[-2:], dict(row, compact=_compact(row["quote"]))]
            for n in range(1, len(previous) + 1):
                group = previous[-n:]
                match = anchor.search("".join(x["compact"] for x in group))
                if not match:
                    continue
                offset = match.start(1) if match.lastindex else match.start()
                if n > 1 and match.start() >= len(group[0]["compact"]):
                    continue
                ids = [x["id"] for x in group]
                target = ids[0]
                for x in group:
                    if offset < len(x["compact"]):
                        target = x["id"]
                        break
                    offset -= len(x["compact"])
                if page not in candidates or len(candidates[page][1]) > n:
                    candidates[page] = (1, (target, *(key for key in ids if key != target)))
                break
            if loc["kind"] != "text":
                previous.clear()
    if not candidates:
        return
    page = max(candidates, key=lambda p: candidates[p][0])
    best, ids = candidates[page]
    runner = max((s for p, (s, _) in candidates.items() if p != page), default=0)
    if best == runner or ids == (old[0]["evidence_id"],) or (not anchor and (best < 3 or best < runner + 2)):
        return
    try:
        checked = index.read_page(did, page, follow_tables=False)
    except (OSError, ValueError):
        return
    if checked["source_state"] != "same_version" or checked["file_sha256"] != old[0]["locator"]["file_sha256"]:
        return
    parts = [x for x in checked["evidence"] if x["evidence_id"] in ids]
    if len(parts) != len(ids) or support(" ".join(x["quote"] for x in parts)) != best:
        return
    parts.sort(key=lambda x: ids.index(x["evidence_id"]))
    if role and parts[0].get("evidence_role") != role:
        return
    doc["evidence"] = [*parts, *(x for x in old if x["evidence_id"] not in ids)][:len(old)]
    return True


def supplement(index, result, query, variants, table_query, cap):
    """Preserve protected search matches. Never promote an inferred continuation to a fact."""
    if _locate(index, result, query, variants, table_query):
        return
    if (result.get("profile") != "hybrid" or result.get("requested_evidence_role")
            or not (table_query or NUMERIC.search(query))):
        return
    from .retrieval import REFERENCE_QUERY, STOP

    if REFERENCE_QUERY.search(query):
        return
    hints = set(_tokens(table_query or ""))
    wanted = (set(_tokens(" ".join([query, *variants]))) | hints) - STOP
    if not wanted:
        return
    with index.connect() as db:
        checked = 0
        for doc in result["documents"]:
            old = doc["evidence"]
            if not old or not old[0]["locator"].get("physical_page"):
                continue
            did = doc["document_id"]
            meta = db.execute("SELECT pages FROM documents WHERE id=?", (did,)).fetchone()
            if not meta or meta["pages"] < 4:
                continue
            checked += 1
            if checked > 4:
                break
            rows = db.execute("""SELECT id, page, quote FROM evidence WHERE document_id=?
                                 AND page>0 ORDER BY ordinal""", (did,))
            ranked = rank_pages(rows, wanted, hints)
            if not ranked:
                continue
            doc["candidate_physical_pages"] = [p for p, _ in ranked]
            if cap < 2 or any(x.get("table_cells") or x.get("matched_parameters") for x in old):
                continue
            prior = {x["locator"]["physical_page"]: x for x in reversed(old)}
            pairs = dict(ranked)
            choices = [p for p in pairs if p not in prior]
            if not choices:
                continue
            # Keep the best semantic hit. For long reports allow a second
            # adjacent candidate, particularly when the header is on another page.
            slots = min(cap - 1, 2 if meta["pages"] >= 80 else 1)
            added = []
            for p in choices[:slots]:
                row = db.execute("""SELECT e.*,d.title,d.path,d.file_sha256,d.uri,d.source,d.metadata
                                    FROM evidence e JOIN documents d ON d.id=e.document_id
                                    WHERE e.id=? AND e.document_id=?""", (pairs[p], did)).fetchone()
                if row:
                    added.append(evidence_result(row))
            doc["evidence"] = [old[0], *added, *old[1:]][:cap]

