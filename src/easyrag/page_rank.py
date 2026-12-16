"""Choose a physical evidence page within a single source-verified PDF."""
from __future__ import annotations

from collections import Counter
from math import log
import re
import unicodedata

from .index import terms
from .pdf_tables import table_caption, table_key, table_references
from .retrieval import _query_terms

_HAN_GAP = re.compile(r"(?<=[\u3400-\u9fff])[ \t　]+(?=[\u3400-\u9fff])")
_LABEL = re.compile(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9-]{1,35}(?![A-Za-z0-9])")
_PHRASE = re.compile(r"[a-zA-Z]{3,}(?:[ \t]+(?:[a-zA-Z]{2,}|\d+)){1,5}")
_NUMBER = re.compile(r"(?<!\d)\d+(?:[.]\d+)?(?!\d)")
_RESULT = re.compile(r"结果|比较|增幅|报告|正文|变化多少|results?\b|findings\b", re.I)
_SECTION = re.compile(
    r"(?im)^[ \t]*(?:\d+(?:\.\d+)*[\s.、|]*)?(results?\b|findings\b|结果|研究结果|"
    r"methods?\b|materials and methods|材料与方法|研究方法|discussion\b|讨论|参考文献|references\b)")
_REFERENCE = re.compile(r"(?im)^\s*(?:参考文献|references|bibliography)\s*$")
_CITATION_LINE = re.compile(r"(?m)^[ \t]*(?:\[\s*\d+\s*\]|\d{1,3}\.)[ \t]*[A-Z\u3400-\u9fff]")
_PUBLICATION = re.compile(r"\[(?:J|M|D|R|C)\]|(?:19|20)\d{2}\s*[,;:)]|\b10\.\d{4,9}/")
_METHOD_BOUNDARY = re.compile(
    r"(?im)^[ \t]*(?:\d+(?:[.]\d+)*[ \t.、|]*)?"
    r"(?:(?P<start>(?:materials?[ \t]+(?:and|&)[ \t]+)?methods?|methodology|"
    r"材料[与和及]?方法|研究方法|研究区概况与研究方法|方法与材料|试验设计|实验设计|experimental design)"
    r"|results?(?:[ \t]+and[ \t]+discussion)?|findings|discussion|conclusions?|references|bibliography|"
    r"(?:研究|试验|实验)?结果(?:与分析|与讨论|分析)?|讨论(?:与结论)?|结论|参考文献)"
    r"[ \t]*[.:：]?[ \t]*\r?$")
_METHOD_MEASURES = (
    (r"几天|多少天|天数|间隔|days?\b", r"\d\s*(?:天|d(?![a-z])|days?\b)"),
    (r"立方米|m3\b", r"\d\s*(?:立方米|m\s*3)"),
    (r"样线|transects?", r"\d\s*(?:条样线|transects?)"),
    (r"样方|quadrats?", r"\d\s*(?:个?样方|quadrats?)"),
)
_MEASURES = (
    ("百分|%", r"\d\s*%"),
    ("摄氏|°C|℃", r"\d\s*[°◦]\s*C"),
    ("平方|面积", r"\d\s*(?:ha\b|[kcm]?m\s*2\b|公顷|平方米)"),
    ("(?<!平方)(?:公里|千米)|km\b", r"\d\s*(?:km\b|千米|公里)"),
    ("毫米|mm", r"\d\s*(?:mm\b|毫米)"),
    ("分钟|小时", r"\d\s*(?:h\b|min\b|minutes?|hours?|分钟|小时)"),
    ("样点|站点|样地|国家", r"\d\s*(?:sites?|plots?|stations?|countries|个(?:样点|样地|站点|国家))"),
)


def normalized(text):
    return _HAN_GAP.sub("", unicodedata.normalize("NFKC", text))


def reference_list(text):
    """Recognize a continuation without a heading. Inline citations alone do not qualify."""
    return len(_CITATION_LINE.findall(text)) >= 4 and len(_PUBLICATION.findall(text)) >= 4


def method_region(body, carried):
    """Return the methods portion, an opening flag and the state at the page break."""
    start = 0 if carried else None
    opened = False
    for marker in _METHOD_BOUNDARY.finditer(body):
        if marker["start"]:
            if start is None:
                start = marker.start()
                opened = True
        elif start is not None:
            return body[start:marker.start()], opened, False
    return (body[start:] if start is not None else None), opened, start is not None


def _continued_pages(pages, prior=()):
    """Carry across adjacent pages only. A PDF verification window may start mid-section."""
    carry = False
    previous = None
    continued = set()
    for number in sorted(pages):
        if previous != number - 1:
            carry = number in prior
        if carry:
            continued.add(number)
        _, _, carry = method_region(normalized(pages[number]), carry)
        previous = number
    return continued


def _literal(text):
    return re.sub(r"\s+", "", normalized(text)).casefold()


def _captions(text):
    """Keep distinct numbered tables apart, including bilingual captions."""
    markers = []
    for m in re.finditer(r"(?im)^[ \t]*(?:(?:continued +)?tab(?:le|\.)|[续附]?\s*表)[^\n]{0,250}", text):
        match = table_caption(normalized(m[0]))
        if match:
            markers.append((table_key(match), m.start(), m[0].strip()))
    for i, (key, start, title) in enumerate(markers):
        end = markers[i+1][1] if i+1 < len(markers) else len(text)
        yield key, title, text[start:min(end, start + 4000)]


def _label_tokens(query):
    return {s.casefold() for s in _LABEL.findall(query) if s.isupper() or any(ch.isdigit() for ch in s)}


def prefer_language(result, query):
    """Resolve explicit language constraints inside the existing shortlist only."""
    docs = result["documents"]
    if (len(docs) < 2 or not re.search("(?<!中)英文(?:文献|研究|文章|论文|报道|期刊)", query)
            or re.search(r"10\.\d{4,9}/", query) or docs[0].get("match_kind") == "metadata"):
        return
    # Never promote on a language guess alone. A second clue must be present.
    def latin(doc):
        return not re.search(r"[\u3400-\u9fff]{2}", doc["title"])
    clues = set(result.get("expansion_terms") or ()) | _label_tokens(query)
    def first_rank(doc):
        return min(doc.get("_page_ranks", {}).values(), default=100)

    for i in sorted(range(1, min(3, len(docs))), key=lambda i: first_rank(docs[i])):
        doc = docs[i]
        if not latin(doc) or doc.get("match_kind") == "metadata":
            continue
        if latin(docs[0]) and (first_rank(doc) > 3 or first_rank(docs[0]) <= 10):
            continue
        words = set(terms(doc["title"] + " " + " ".join(e["quote"] for e in doc["evidence"][:2])))
        if len(words & clues) >= 2:
            docs.insert(0, docs.pop(i))
            return


class PageRank:
    """Score page-local clues separately from the paper description in a question."""

    def __init__(self, query, variants, focus, pages, seed, ranks=None):
        self.focus = focus
        self.seed = seed
        self.ranks = ranks or {}
        q = normalized(query)
        self.keys = set(table_references(q))
        self.result = focus == "best" and bool(_RESULT.search(q))
        self.discussion = bool(re.search(r"讨论|discussion", q, re.I))
        self.opening = bool(re.search("开头|首段|第一段|起始|first paragraph|beginning of", q, re.I))
        self.labels = _label_tokens(q)
        self.phrases = {s.casefold() for s in _PHRASE.findall(q)}
        self.phrases.update(re.findall(r'["“「]([^"”」]{2,60})["”」]', q.casefold()))
        self.headings = self.phrases | {s.casefold() for s in _LABEL.findall(q) if len(s) >= 5}
        self.decimals = set(re.findall(r"\d+\.\d+", q))
        self.units = [pattern for hint, pattern in _MEASURES if re.search(hint, q, re.I)]
        self.continued = set()
        if focus == "methods":
            self.continued = _continued_pages(pages)
            self.units.extend(pattern for hint, pattern in _METHOD_MEASURES if re.search(hint, q, re.I))
        # Later clauses tend to name the measurement, treatment or requested group.
        tail = re.split(r"[。？?，,；;]", q, maxsplit=1)[-1]
        self.tail = set(_query_terms(tail))
        self.words = set(_query_terms(q)) | self.labels
        for variant in variants:
            self.words.update(_query_terms(variant))
        # Local reading cues help distinguish real measurement passages from
        # general descriptions of the paper on its abstract or title page.
        for hint, translations in (
            ("适宜|可用", "suitable useable usable suitability"), ("样点|站点", "sites stations"),
            ("国家", "countries"), ("分布", "distribution distributions"), ("均值|平均", "average mean"),
            ("海拔", "elevation altitude"), ("误差", "error"), ("密度", "density"),
            ("比例|占比", "proportion percentage fraction"), ("降幅|下降", "decrease reduction"),
            ("测量|实测", "measured measurements"), ("样本|抽样", "samples sampling"),
        ):
            if re.search(hint, tail):
                self.words.update(translations.split())
        self.words -= {"table", "methods", "results", "abstract", "英文", "论文", "原表"}
        self.words = {w for w in self.words if not w.isdigit()}
        counts = Counter()
        for text in pages.values():
            counts.update(self.words.intersection(terms(normalized(text))))
        self.weights = {w: (1 + log((len(pages)+1)/(counts[w]+1))) *
                        (2 if w in self.labels else 1.35 if w in self.tail else 1)
                        for w in self.words}

    def overlap(self, text):
        counts = Counter(terms(text))
        return sum(self.weights[w] * (1 + .16 * min(2, counts[w]-1))
                   for w in self.words.intersection(counts))

    def score(self, number, text, continued=None):
        body = normalized(text)
        if self.focus == "methods":
            carried = number in (self.continued if continued is None else continued)
            region, opening, _ = method_region(body, carried)
            if region is not None:
                if not region.strip():
                    return 0
                body = region
            elif reference_list(body):
                return 0
        folded = " ".join(body.casefold().split())
        score = self.overlap(body)
        score += 10 * sum(p in folded for p in self.phrases)
        score += 9 * len(self.decimals.intersection(_NUMBER.findall(body)))
        measurement_text = body
        if self.result and self.units:
            # A page can end with a dense grid from a different section.
            # Its repeated units cannot support a question about the prose.
            caption = re.search(r"(?im)^(?:table|表)\s*\d+\b", body)
            if caption and caption.start() > 350:
                measurement_text = body[:caption.start()]
        for pattern in self.units:
            positions = [m.start() for m in re.finditer(pattern, measurement_text, re.I)]
            score += min(6, len(positions)) * 1.8
            # A local comparison with repeated measurements is stronger than
            # isolated numbers scattered through an introduction or a legend.
            if any(b - a <= 260 for a, b in zip(positions, positions[1:])):
                score += 6
        if self.focus == "table":
            best = 0
            for key, title, block in _captions(body):
                data = len(_NUMBER.findall(block))
                match = 80 if key in self.keys else 0
                if data < 3:
                    match *= .2
                local = self.overlap(title) * 1.7 + self.overlap(block)
                best = max(best, match + local + min(data, 10))
            score = .22 * score + best
        elif self.result or self.focus == "methods":
            headings = [s[1].lower() for s in _SECTION.finditer(body)]
            is_result = any(re.match(r"results?|findings|(?:研究)?结果", h) for h in headings)
            if self.result:
                if is_result:
                    score += 25 if self.opening else 2
                if number <= 4 and re.search(r"摘\s*要|\babstract\b|关键词|\bkeywords?\b", body[:2200], re.I):
                    score *= .28
                elif number == 1 and not is_result:
                    score *= .45
                if not self.discussion and not is_result and any(h in ("讨论", "discussion", "参考文献", "references") for h in headings):
                    score *= .72
            elif region is not None:
                # A procedure inside a known methods span outranks incidental
                # repetition of the same terms and units in a later section.
                score = score * 1.25 + (25 if self.opening and opening else 3)
            elif any("方法" in h or "method" in h for h in headings):
                score += 25 if self.opening else 3
            elif number == 1 or is_result:
                score *= .55
        if self.focus == "methods" and self.headings:
            lines = {re.sub(r"^[\d. ]+", "", line.strip().casefold()) for line in body.splitlines()}
            if lines.intersection(self.headings):
                score += 14
        if _REFERENCE.search(body) or re.search(r"(?im)^(?:author contributions|funding|致谢)\s*$", body):
            score *= .35
        if number == self.seed:
            rival = self.ranks.get(number, 100) > 15 and min(self.ranks.values(), default=100) <= 3
            score = score * (1.28 if self.focus == "methods" and not rival else 1.10) + 1
        # Section-specific and numbered table clues outrank generic semantic
        # similarity. For narrative evidence, retain the relative page order
        # from the original dense search, not just its document-level vote.
        rank = self.ranks.get(number)
        if rank and self.focus in ("best", "methods") and score >= 4:
            weight = .38 if self.focus == "methods" else 1.15
            score += weight * (min(score, 35) + 12) * 4 / (rank + 3)
        return score

    def choose(self, pages):
        return max(pages, key=lambda n: (self.score(n, pages[n]), n == self.seed, -n))

    def verify(self, texts, anchor):
        """Select exactly one primary page. A close runner-up stays separately attributed."""
        continued = _continued_pages(texts, self.continued) if self.focus == "methods" else None
        ranked = sorted(((self.score(n, text, continued), n) for n, text in texts.items()
                         if any(ch.isalnum() for ch in text)),
                        key=lambda row: (row[0], row[1] == anchor, -row[1]), reverse=True)
        if not ranked:
            return anchor, None
        best, page = ranked[0]
        other = None
        for score, n in ranked[1:]:
            ratio = .48 if self.focus == "best" and self.ranks.get(n, 100) <= 10 else .76
            if abs(n-page) <= 2 and score >= max(5, ratio * best):
                other = n
                break
        return page, other


def table_matches(text, query, variants, grids):
    """Navigation only. Never reconstruct a numeric answer from inferred row positions."""
    raw = text
    keys = set(table_references(normalized(query)))
    words = set(_query_terms(normalized(query)))
    for variant in variants:
        words.update(_query_terms(variant))
    words |= _label_tokens(query)
    words.update(s.casefold() for s in re.findall(r"(?<![A-Za-z0-9])[A-Za-z](?![A-Za-z0-9])", query))
    words -= {"table", "原表"}
    words = {w for w in words if not w.isdigit()}
    visible = _literal(text)

    def match(label):
        return bool(words.intersection(terms(normalized(label)))) and _literal(label) in visible

    results = []
    for grid in grids or ():
        key = grid.get("table_key")
        if (keys and key not in keys) or not grid.get("rows"):
            continue
        axes = {}
        for axis in ("row", "column"):
            hits = []
            for i, path in enumerate(grid.get(axis + "_paths", []), 1):
                labels = [str(p["text"]) for p in path if p.get("text")]
                if any(match(label) for label in labels) and all(_literal(label) in visible for label in labels):
                    hits.append({"index": i, "labels": labels[:4]})
            if hits:
                axes[axis] = hits[:6]
        if axes:
            hint = {"table": grid.get("table_label"), "matched_axes": axes}
            # Expose intersections only for unambiguous literal headers and an
            # intact numeric row. Split/merged cells still need the original grid.
            columns = [tuple(p.get("text") for p in path) for path in grid.get("column_paths", [])]
            labels = [tuple(p.get("text") for p in path) for path in grid.get("row_paths", [])]
            cells = []
            for row in axes.get("row", []):
                r = row["index"] - 1
                if r >= len(grid["rows"]) or labels.count(labels[r]) != 1:
                    continue
                values = grid["rows"][r]
                if len(values) != len(columns) or not all(values):
                    continue
                witness = _literal(" ".join(str(x) for x in values))
                if not any(_literal(line) == witness for line in raw.splitlines()):
                    continue
                for column in axes.get("column", []):
                    c = column["index"] - 1
                    if columns.count(columns[c]) == 1 and _NUMBER.search(str(values[c])):
                        cells.append({"row": r + 1, "column": c + 1, "text": values[c]})
            if cells:
                hint["candidate_cells"] = cells[:12]
            results.append(hint)
    # Some PDFs have no usable grid. Preserve literal header/row lines and their order.
    for key, title, block in _captions(raw):
        if keys and key not in keys:
            continue
        lines = [line.strip() for line in block.splitlines()[1:] if line.strip()]
        headers, rows = [], []
        for i, line in enumerate(lines[:70]):
            if len(line) > 220 or not match(line):
                continue
            if len(_NUMBER.findall(line)) >= 2:
                rows.append(line)
            elif i < 6:
                headers.append(line)
        if headers or rows:
            results.append({"caption": title, "header_candidates": headers[:3], "row_candidates": rows[:4]})
    return results[:4]
