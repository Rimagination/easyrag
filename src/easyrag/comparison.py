"""Allocate a single, bounded PDF reading budget across named studies."""
from collections import Counter
from itertools import zip_longest
import re

from . import evidence_batch as batch, investigation, numeric_evidence as numeric, research, retrieval, semantic


def _parts(question, studies):
    if not question.strip() or len(question) > 1200:
        raise ValueError("Provide one question of up to 1200 characters.")
    if not studies:
        # Avoid splitting prose, decimals and ordinary lists of measurements.
        items = re.split(r"[①②③④⑤⑥⑦⑧⑨⑩]|(?:^|\s)\(\d{1,2}\)\s+", question)
        if len(items) < 3:
            return "", [question]
        common, *studies = items
    else:
        common = question
    studies = [s.strip(" \t\r\n。；;") for s in studies]
    if not 1 <= len(studies) <= 6 or any(not s or len(s) > 600 for s in studies):
        raise ValueError("Provide 1–6 non-empty study descriptions of up to 600 characters.")
    return common.strip(), studies


def _title_terms(paper):
    # Use titles as identity hints, never expose a filename or byline in a quote.
    return batch._query_words(paper["title"].replace("_", " "))


def _prefer_named(papers, study):
    """A shared outcome can outrank a short study label in a lexical-only library."""
    if len(papers) < 2:
        return papers
    needle = batch._clean(study).casefold()
    if len(needle) < 6 and len(re.findall(r"[\u4e00-\u9fff]", needle)) < 3:
        return papers
    # Match a whole label. "Study 2" must not match "Study 20".
    phrase = re.compile(r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])")
    # A follow-up may have room for several more pages. Do not fill those
    # slots with unrelated studies when a complete label has matched.
    for field in ("title", "quote"):
        named = []
        for paper in papers:
            text = paper["title"] if field == "title" else paper["evidence"][0]["quote"]
            if phrase.search(batch._clean(text).casefold()):
                named.append(paper)
        if named:
            return named
    return papers


def _ranked(index, sources, query, split, *, focus=None):
    options = dict(sources=sources, limit=8, evidence_per_document=3, _use_translation=False)
    rankings = []
    if focus or numeric.requested(query):
        options["_numeric_hits"] = rankings
    if focus and focus.document_id:
        options["document_ids"] = [focus.document_id]
    try:
        result = retrieval.search(index, query, profile="hybrid", **options)
    except (semantic.BackendUnavailable, ValueError) as error:
        if isinstance(error, ValueError):
            with index.connect() as db:
                if semantic.vector_state(db) is not None:
                    raise
        rankings.clear()
        result = retrieval.search(index, query, profile="balanced", **options)
        result["warning"] = "Hybrid lookup unavailable. Used lexical retrieval in the same scope."
    papers = list(batch._candidates(result))
    units = numeric.leads(index, rankings, sources, query, focus.fields if focus else (), _terms,
                          focus.document_id if focus else None)
    if not papers:
        return units, result.get("warning")
    # Compare distinct documents before scoring pages. A long PDF with many
    # top passages must not consume all the cross-encoder slots.
    unique = {}
    for paper in papers:
        unique.setdefault(investigation._identity(paper)[2], paper)
    terms = batch._query_words(query)
    ranked = list(unique.values())
    def overlap(p):
        return len(terms & _title_terms(p))
    by_title = sorted(ranked, key=overlap, reverse=True)
    first = overlap(by_title[0])
    runner_up = overlap(by_title[1]) if len(by_title) > 1 else 0
    warning = result.get("warning")
    # Only bypass the neural reranker on decisive title matches. Still perform
    # hybrid retrieval and open the actual file before supplying any excerpts.
    if first >= 5 and first >= runner_up + 3:
        sha = investigation._identity(by_title[0])[2]
        return by_title[:1] + [p for p in units if investigation._identity(p)[2] == sha], warning
    previews = [p["title"][:110] + " " + p["evidence"][0]["quote"][:360] for p in ranked]
    try:
        scores = research.rerank_scores(query, previews)
        order = sorted(range(len(ranked)), key=scores.__getitem__, reverse=True)
        ranked = [ranked[i] for i in order]
    except (research.BackendUnavailable, OSError):
        warning = (str(warning or "") + " Local reranking unavailable. Using retrieval order.").strip()
    if split or first >= 3:
        order = {id(p): i for i, p in enumerate(ranked)}
        ranked.sort(key=lambda p: order[id(p)] - 2 * overlap(p))
    return ranked + units, warning


_UNIT = re.compile(r"(?<![a-z])(?:mm|cm|km|gw|mw|ha|kg|mg|kwh|°c|m/s)\b", re.I)
_NUMBER = re.compile(r"(?<!\d)\d+(?:\.\d+)?\s*(?:%|‰|°|[a-zA-Z]|万|亿|[\u4e00-\u9fff])")
_INTERVAL = re.compile(
    r"(?<![a-zA-Z0-9.])\d+(?:\.\d+)?(?:\s*%)?\s*(?:[-–—~～至]|\bto\b)\s*\d+(?:\.\d+)?"
    r"\s*(?:[%‰°℃]|(?:[μµmck]?m|[μµmk]?g|[μµm]?l|ha|s|ms|min|h|days?|years?|kg|[kmg]?w)\b"
    r"|米|克|秒|天|年|人|例|厘米|千米|小时|分钟)", re.I)
_MEASURES = tuple(re.compile(pattern, re.I) for pattern in (
    r"摄氏度|°\s*C|℃|气温|温度|temperature",
    r"年均|年平均|annual (?:average|mean)|mean annual",
    r"百分|%|percent|比例|占比", r"降[水雨]量|precipitation|rainfall",
    r"日照|sunshine", r"蒸发|evaporation", r"辐射|radiation|irradiance",
    r"覆盖率|盖度|coverage", r"高度|height|elevat(?:ion|ed)", r"深度|depth",
    r"密度|density", r"频率|frequency", r"直径|diameter", r"效率|efficiency",
))
_FILLER = set("研究 论文 文中 各自 分别 多少 百分 分之 填写 数据 取值 比较 核对 核实 数值 题中 以下 不同 三篇 来源 "
              "what each upper lower paper value range reported how many study studies".split())


def _terms(text):
    t = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    codes = {s.lower() for s in re.findall(r"(?<![a-zA-Z])[A-Z]{2,8}(?![a-zA-Z])|(?<!\d)(?:19|20)\d{2}(?!\d)", t)}
    measures = {"metric:" + rx.pattern for rx in _MEASURES if rx.search(t)}
    if re.search(r"\branges?\b|范围|区间", t, re.I) or _INTERVAL.search(t):
        measures.add("metric:range")
    return (batch._query_words(t) | codes | measures | set(_UNIT.findall(t.lower()))) - _FILLER


def _focus(common, study, paper):
    # A paper title is very useful between papers and often actively misleading
    # within one. Give shared metrics and non-title terms most of the weight.
    title = _title_terms(paper)
    weights = {term: (1 if term in title else 5) for term in _terms(study)}
    shared = _terms(common)
    for term in shared:
        weights[term] = 2 if term in title else 7
    for term in weights:
        if term.isdigit() or term.startswith("metric:"):
            weights[term] = 15 if term in shared else 10
    return weights


def _relevance(text, weights):
    words = _terms(text)
    matches = sum(weights[w] for w in words & weights.keys())
    if re.search(r"(?:摘\s*要|\babstract\b)", text, re.I) and _NUMBER.search(text):
        matches += 6
    return matches + min(4, len(_NUMBER.findall(text)))


def _choices(index, papers, common, study):
    if not papers:
        return
    first = papers[0]
    span = first["evidence"][0]
    seed = span["locator"]["physical_page"]
    weights = _focus(common, study, first)
    # Keep the best matching portion of *each* page. A globally selected
    # result or the abstract may name the study without reporting the metric.
    best, tail = {}, {}
    for page, quote in investigation._navigate(index, first):
        score = _relevance(quote, weights) + (page == seed)
        # A number, its unit and its label can straddle two index chunks.
        # Use their joint score for navigation only, never splice the citation.
        if page in tail:
            seam = tail[page] + " " + quote[:200]
            score = max(score, _relevance(seam, weights))
        tail[page] = quote[-200:]
        if page not in best or score > best[page][0]:
            best[page] = score, quote
    pages = sorted(best, key=lambda p: best[p][0], reverse=True)
    if pages:
        yield first, pages[0], best[pages[0]][1]
    if len(pages) > 1:
        yield first, pages[1], best[pages[1]][1]
    yield first, seed, span["quote"]
    for other in papers[1:]:
        hit = other["evidence"][0]
        yield other, hit["locator"]["physical_page"], hit["quote"]
    for page in pages[2:4]:
        yield first, page, best[page][1]


def _retry_choices(index, papers, common, study):
    """A second look favors distinctive field labels over common topic words."""
    candidates = []
    for rank, paper in enumerate(papers[:3]):
        rows = investigation._navigate(index, paper)
        if not rows:
            continue
        words = _focus(common, study, paper)
        counts = Counter(term for _, text in rows for term in _terms(text) & words.keys())
        weights = {t: w * min(6, len(rows) / (counts[t] + 1)) for t, w in words.items()}
        # Use full strings for units, years and acronyms adjacent to figures.
        for code in re.findall(r"(?<![A-Za-z])[A-Z]{2,8}(?![A-Za-z])|(?<!\d)(?:19|20)\d{2}(?!\d)",
                               study + " " + common):
            weights[code.lower()] = max(45, weights.get(code.lower(), 0))
        seen = {}
        for page, quote in rows:
            score = _relevance(quote, weights)
            if page not in seen or seen[page][0] < score:
                seen[page] = score, quote
        best = sorted(seen, key=lambda p: seen[p][0], reverse=True)
        for j, page in enumerate(best[:6]):
            score, quote = seen[page]
            candidates.append((score / (1 + 0.2 * rank + 0.12 * j), paper, page, quote, weights))
    for _, paper, page, quote, weights in sorted(candidates, key=lambda x: -x[0]):
        yield paper, page, quote, weights


def _passage(text, anchor, common, study, paper, *, retry_weights=None):
    """Center the final excerpt on the field in fresh text, not the page heading."""
    weights = retry_weights or _focus(common, study, paper)
    if not weights:
        return _window(text, anchor, study + " " + common)
    text = batch._clean(text)
    size = 460 if retry_weights else 680 if common else 820
    if len(text) <= size:
        return text
    # Score smaller overlapping windows so an occurrence buried near the end
    # of an indexed block can win independently of its opening sentence.
    width = size // 2
    points = list(range(0, len(text) - width, width // 3)) + [len(text) - width]
    centre = max(points, key=lambda p: _relevance(text[p:p+width], weights))
    left = max(0, min(centre - width // 2, len(text)-size))
    right = left + size
    # Extend a split token when possible, including signs, decimals and units.
    while left and text[left-1] not in " 。；，;!?！？" and right-left < size+50:
        left -= 1
    while right < len(text) and text[right] not in " 。；，;!?！？" and right-left < size+100:
        right += 1
    return ("…" if left else "") + text[left:right] + ("…" if right < len(text) else "")


def _window(text, anchor, query):
    # _excerpt sometimes extends the selected window to finish a word or
    # number. Keep its selected start and avoid exposing half a decimal.
    excerpt = batch._excerpt(text, anchor, query, [], budget=978)
    if len(excerpt) <= 980:
        return excerpt
    end = 979
    if excerpt[end] in "0123456789.,%‰±":
        while end and excerpt[end - 1] in "0123456789.,%‰±+-−":
            end -= 1
    return excerpt[:end].rstrip() + "…"


def _with_units(original, units, retry):
    """Keep the leading paper. Interleave, never discard a whole comparison list."""
    def unit_pages():
        for paper in units:
            yield paper, paper["evidence"][0]["locator"]["physical_page"], paper["_unit"]
    primary, secondary = original, unit_pages()
    if retry:
        primary, secondary = secondary, primary
    for a, b in zip_longest(primary, secondary):
        if a is not None:
            yield a
        if b is not None:
            yield b


def compare_evidence(index, question, studies=(), sources=(), *, retry_studies=(), focus=()):
    common, parts = _parts(question, studies)
    requested = list(dict.fromkeys(retry_studies)) or list(range(1, len(parts)+1))
    if any(i < 1 or i > len(parts) for i in requested):
        raise ValueError("Retry positions must match the original study numbers.")
    targets = {}
    for item in focus:
        target = numeric.StudyFocus.model_validate(item)
        if target.study not in requested or target.study in targets:
            raise ValueError("Give one focus per requested study, using the original study numbers.")
        targets[target.study] = target
    queues, warnings, prompts = {}, [], {}
    for i in requested:
        study = parts[i-1]
        target = targets.get(i)
        labels = " ".join(target.fields) if target else ""
        prompts[i] = (labels + " " + common).strip()
        query = (study + " " + common).strip()[:600]
        if target:
            # Keep the study identity and put the missing fields ahead of general subject terms.
            query = " ".join((study[:300], labels, common)).strip()[:1200]
        ranked, warning = _ranked(index, sources, query, len(parts) > 1,
                                  **({"focus": target} if target else {}))
        papers = [p for p in ranked if "_unit" not in p]
        units = [p for p in ranked if "_unit" in p]
        if len(parts) > 1:
            named = _prefer_named(papers, study)
            if len(named) < len(papers):
                allowed = {investigation._identity(p)[2] for p in named}
                units = [p for p in units if investigation._identity(p)[2] in allowed]
            papers = named
        if warning:
            warnings.append(warning)
        choose = _retry_choices if retry_studies else _choices
        original = choose(index, papers, prompts[i], study)
        queues[i] = _with_units(original, units, bool(retry_studies))
    cache, positions, passages, unavailable = {}, {}, [], []
    # At most six returned windows, twelve original-page opens, two new
    # attempts per turn. A broken source cannot exhaust the other studies' turns.
    while len(passages) < 6 and len(cache) < 12:
        before = len(cache), len(positions)
        for i, queue in queues.items():
            attempts = 0
            for paper, page, anchor, *weights in queue:
                source, did, sha = investigation._identity(paper)
                key = (source, did, sha, page)
                # A single page can contain two different tables or models.
                # A second window must add a new anchor on the same checked PDF.
                supplement = (sha, page) in positions
                if supplement:
                    if (positions[sha, page] != i or key not in cache or "_unit" not in paper
                            or any(anchor in p["text"] for p in passages
                                   if p["file_sha256"] == sha and p["physical_page"] == page)):
                        continue
                elif key in cache:
                    continue
                opened = investigation._page(index, paper, page, cache)
                if not investigation._valid_page(key, opened):
                    unavailable.append(dict(study=i, document_id=did, physical_page=page,
                                            reason=opened.get("status", "unavailable")))
                    attempts += 1
                    if attempts == 2 or len(cache) == 12:
                        break
                    continue
                fields = targets[i].fields if i in targets else ()
                text = numeric.excerpt(opened["text"], anchor, fields) if "_unit" in paper else None
                if supplement and not text:
                    continue
                if not text:
                    text = _passage(opened["text"], anchor, prompts[i], parts[i-1], paper,
                                    retry_weights=weights[0] if weights else None)
                positions[sha, page] = i
                passage = dict(study=i, source=source, document_id=did, file_sha256=sha,
                               physical_page=page, text=text, evidence_state="candidate")
                if opened.get("truncated"):
                    passage["page_truncated"] = True
                if fields or numeric.requested(parts[i-1] + " " + common):
                    numeric.annotate(index, passage, fields)
                passages.append(passage)
                break
            if len(passages) == 6 or len(cache) == 12:
                break
        if before == (len(cache), len(positions)):
            break
    summaries = []
    for i in requested:
        hits = [n for n, hit in enumerate(passages, 1) if hit["study"] == i]
        summary = dict(study=i, passage_numbers=hits)
        if i in targets:
            seen = {f for n in hits for f in passages[n-1].get("field_mentions", [])}
            summary["unmatched_fields"] = [j for j in range(1, len(targets[i].fields)+1) if j not in seen]
        summaries.append(summary)
    result = dict(passages=passages, unavailable=unavailable, warnings=warnings, studies=summaries,
                  missing_studies=[n for n in requested if n not in positions.values()])
    if retry_studies:
        result["retry_studies"] = requested
    return result
