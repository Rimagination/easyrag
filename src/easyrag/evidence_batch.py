"""Batched numerical evidence for agents. Only quote hash-checked PDF pages."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from threading import Condition
from time import monotonic
from uuid import uuid4
import os
import re
import unicodedata

from . import conditions, fallback, research, retrieval, semantic, table_consistency
from .index import evidence_result, source_state


def _clean(text):
    return " ".join(unicodedata.normalize("NFKC", text).replace("\x02", "").split())


def _contains(text, marker):
    """A literal witness, never an inference about which arm a value belongs to."""
    marker = _clean(marker).casefold()
    text = text.casefold()
    if not marker:
        return False
    left = r"(?<![a-z])" if marker[0].isascii() else ""
    right = r"(?!\d|[.,]\d)" if marker[-1].isdigit() else r"(?![a-z])" if marker[-1].isascii() else ""
    if marker[0].isdigit():
        left = r"(?<!\d)(?<!\d[.,])(?<![+−-])"
    return bool(re.search(left + re.escape(marker) + right, text))


def _query_words(query):
    chinese = set(re.findall(r"(?=([\u4e00-\u9fff]{2}))", query))
    return chinese | (set(re.findall(r"[a-z]{3,}|\b[a-z]\d+\b", query.casefold())) - {
        "the", "and", "with", "from", "between", "that", "for", "are", "was", "were"})


def _excerpt(text, quote, query, markers, budget=640, *, focus=(), keywords=""):
    text = _clean(text)
    if len(text) <= budget:
        return text
    # Prefer the actual indexed passage when recoverable. Otherwise rank short
    # windows on the fresh page. Never return the indexed text as a substitute.
    anchor = _clean(quote)
    words = _query_words(query) | _query_words(keywords)
    groups = conditions.group_codes(query)
    requested = set(focus) or conditions.cues(query)
    numbers = set(re.findall(r"\d+(?:\.\d+)?", anchor)) - set(re.findall(r"\d+", query))
    start = text.find(anchor[:72]) if len(anchor) > 16 else -1
    positions = set(range(0, len(text) - budget, budget // 3))
    positions.add(len(text) - budget)
    if start >= 0:
        positions.add(max(0, min(len(text) - budget, start - 100)))

    def score(pos):
        piece = text[pos:pos + budget].casefold()
        cues = conditions.cues(piece)
        return (sum(_contains(piece, term) for term in markers),
                sum(term in piece for term in words)
                + 6 * conditions.has_groups(text[pos:pos + budget], groups)
                + 5 * len(requested & cues) + int(bool(cues))
                + min(3, len(_MEASURE.findall(piece)))
                + min(6, sum(x in piece for x in numbers))
                + 4 * (start >= 0 and pos <= start < pos + budget - 100),
                -abs(pos - start + 100))
    pos = max(sorted(positions), key=score)
    end = pos + budget
    # Do not cut off a leading sign or a decimal at a window boundary.
    while pos and not text[pos - 1].isspace() and text[pos - 1] not in "。；，":
        pos -= 1
        if end - pos > budget + 60:
            pos = end - budget
            break
    while end < len(text) and text[end] in "0123456789.%±‰":
        end += 1
        if end - pos >= budget + 100:
            break
    return ("…" if pos else "") + text[pos:end] + ("…" if end < len(text) else "")


def _candidates(result):
    seen = set()
    for doc in result["documents"]:
        for span in doc["evidence"]:
            page = span["locator"].get("physical_page")
            key = (doc["document_id"], page)
            paper = {**doc, "evidence": [span]}
            if key not in seen and research._has_pdf(paper):
                seen.add(key)
                yield paper


_MEASURE = re.compile(r"\d(?:\.\d+|\s*(?:%|±|°|‰|kg|cm|mm|km|ha|ms|kwh))", re.I)


def _supplement(page, excerpt, query, missing):
    """One disjoint, verbatim sentence from this page, never from a different hit."""
    text = _clean(page)
    if len(text) <= len(excerpt):
        return None
    words = _query_words(query)
    best, score = None, 0
    for line in re.split(r"(?<=[。！？])|(?<=[.!?])\s+(?=[A-Z])", text):
        line = line.strip()
        if not 18 <= len(line) <= 360 or line in excerpt or not _MEASURE.search(line):
            continue
        lower = line.casefold()
        hits = sum(word in lower for word in words)
        matched = sum(_contains(line, marker) for marker in missing)
        if not (hits >= 2 or matched):
            continue
        value = hits + 3 * matched + min(3, len(_MEASURE.findall(line)))
        if value > score:
            best, score = line, value
    return best


def _retry_pages(tokens, seeds):
    """Use same-page co-occurrence for navigation only, never construct a quote."""
    pages = {}
    for hit in seeds:
        if not hit["page"] or not hit["file_sha256"] or not (hit["path"] or "").lower().endswith(".pdf"):
            continue
        if fallback.reference_excerpt(hit["quote"]):
            continue
        key = hit["document_id"], hit["file_sha256"], hit["page"]
        matched, rows = pages.setdefault(key, (set(), []))
        shared = tokens.intersection(hit["token_text"].split())
        matched.update(shared)
        count = len(_MEASURE.findall(hit["quote"]))
        if count:
            rows.append(((len(shared), min(count, 4)), hit))
    ranked = {}
    for (_, sha, page), (matched, rows) in pages.items():
        if len(matched) < 3 or not rows:
            continue
        # A neighbouring fragment may name the variable. Anchor the excerpt
        # at an actual measured result on this page of this exact version.
        (_, count), hit = max(rows, key=lambda row: row[0])
        ranked.setdefault((sha, page), ((len(matched), count), hit))
    return ranked


def _primary_pages(tokens, seeds):
    ranked = {}
    for hit in seeds[:12]:
        if not hit["page"] or not hit["file_sha256"] or not (hit["path"] or "").lower().endswith(".pdf"):
            continue
        matches = len(tokens.intersection(hit["token_text"].split()))
        count = len(_MEASURE.findall(hit["quote"]))
        if matches < 3 or not count:
            continue
        key = (hit["file_sha256"], hit["page"])
        merit = (matches, min(count, 4))
        if key not in ranked or merit > ranked[key][0]:
            ranked[key] = merit, hit
    return ranked


def _numerical_hits(index, question, seeds, sources, *, retry=False):
    """Reserve a small part of the existing rerank budget for direct BM25 hits."""
    tokens = set(retrieval._query_terms(question))
    ranked = _retry_pages(tokens, seeds) if retry else _primary_pages(tokens, seeds)
    if not ranked:
        return []
    extra = []
    with index.connect() as db:
        maximum = 6 if retry else 3
        for merit, hit in sorted(ranked.values(), key=lambda x: x[0], reverse=True)[:maximum]:
            row = db.execute(
                "SELECT e.*, d.title,d.path,d.file_sha256,d.uri,d.source,d.metadata "
                "FROM evidence e JOIN documents d ON d.id=e.document_id "
                "WHERE e.id=? AND d.id=? AND d.file_sha256=? AND e.page=?",
                (hit["id"], hit["document_id"], hit["file_sha256"], hit["page"])).fetchone()
            if row and (not sources or row["source"] in sources):
                extra.append({"document_id": row["document_id"], "title": row["title"],
                              "evidence": [evidence_result(row)],
                              "_coverage": merit[0] / len(tokens)})
    return extra


def _related(index, paper, question, wanted, amounts):
    """Find one likely counterpart inside this hit. Index text is navigation only."""
    span = paper["evidence"][0]
    loc = span["locator"]
    here = loc["physical_page"]
    words = _query_words(question)
    codes = conditions.group_codes(question)
    if not (wanted or amounts or codes) or not words:
        return None
    radius = 24 if amounts or codes else 6
    with index.connect() as db:
        rows = db.execute(
            "SELECT e.page, e.quote FROM evidence e JOIN documents d ON d.id=e.document_id "
            "WHERE d.id=? AND d.source=? AND d.file_sha256=? AND e.page BETWEEN ? AND ? "
            "AND e.page!=? ORDER BY e.ordinal LIMIT 120",
            (paper["document_id"], span["source"], loc["file_sha256"], max(1, here - radius), here + radius, here))
        by_page = {}
        for number, quote in rows:
            by_page.setdefault(number, []).append(quote)
    stems = {word[:6] for word in words if len(word) >= 6}
    best = None
    for number, snippets in by_page.items():
        text = _clean(" ".join(snippets))[:10000]
        labels = conditions.cues(text) & wanted
        changed = bool(amounts and conditions.differs(amounts, conditions.quantities(text)))
        # A table legend may list every treatment. Require a measured sentence
        # about the requested outcome, and keep a phase counterpart ahead of it.
        anchor = ""
        direct = False
        if codes:
            for line in re.split(r"(?<=[。！？])|(?<=[.!?])\s+", text):
                if (len(line) <= 360 and conditions.has_groups(line, codes) and _MEASURE.search(line)
                        and any(stem in line.casefold() for stem in stems)):
                    # A requested outcome inside the comparison is stronger
                    # than a condition mentioned later as an explanation.
                    comparison = conditions.comparison_span(line, codes)
                    direct = any(stem in comparison.casefold() for stem in stems)
                    if direct or not anchor:
                        anchor = line
                    if direct:
                        break
        if not changed and not anchor and (not labels or not _MEASURE.search(text)):
            continue
        lower = text.casefold()
        hits = sum(word in lower for word in words)
        if not anchor and hits < min(2, len(words)):
            continue
        rank = (changed, bool(labels), direct, bool(anchor), hits - .6 * abs(number - here),
                min(6, len(_MEASURE.findall(text))))
        if best is None or rank > best[0]:
            best = rank, number, labels, changed, anchor
    if best is None:
        return None
    _, number, labels, changed, anchor = best
    target = {**span, "quote": anchor, "locator": {**loc, "physical_page": number}}
    return {**paper, "evidence": [target]}, labels, amounts if changed else {}


def _adjacent_context(index, paper, question, pages):
    """Read boundary text from the same verified PDF, retaining physical page numbers."""
    span = paper["evidence"][0]
    loc = span["locator"]
    here = loc["physical_page"]
    result = []
    for number in (here - 1, here + 1):
        if number < 1:
            continue
        key = (span["source"], paper["document_id"], loc["file_sha256"], number)
        if key not in pages:
            neighbor = {**paper, "evidence": [{**span, "locator": {**loc, "physical_page": number}}]}
            pages[key] = research.open_lookup_page(index, neighbor)
        page = pages[key]
        if (page.get("status") != "opened" or page.get("file_sha256") != loc["file_sha256"]
                or page.get("physical_page") != number):
            continue
        text = _clean(page.get("text", ""))
        boundary = text[-500:] if number < here else text[:500]
        if boundary:
            result.append({"page": number, "text": boundary})
    return result


_ARM = re.compile(r"实验组|处理组|试验组|对照组|对照区|实验区|处理区|"
                  r"\b(?:control|treatment|treated|experimental)\s*(?:group|plot|site|plots)?\b", re.I)
_COMPARISON = re.compile(r"相比|比较|较|高于|低于|差异|显著|versus|compared|"
                         r"higher|lower|differ(?:ence|ent)|significant", re.I)
_END_SENTENCE = re.compile(r"[。！？；;!?]|\.(?!\d)")


def _relevant_page_end(question, text):
    """Request the next page only when an unfinished ending shares query terms."""
    text = _clean(text)
    if not text or _END_SENTENCE.search(text[-1:]):
        return False
    tail = text[-350:].casefold()
    fragment = _END_SENTENCE.split(tail)[-1].strip()
    return len(fragment) >= 4 and sum(word in tail for word in _query_words(question)) >= 2


def _review_context(question, markers, passages, original_pages):
    """Expose literal evidence coverage and review candidates, never assert scientific conclusions."""
    result = {}
    if markers:
        coverage = []
        for marker in markers:
            locations = []
            for part in passages:
                for page, text in [(part["page"], part["text"]),
                                   (part["page"], part.get("same_page_context", ""))]:
                    location = {"document_id": part["document_id"], "page": page}
                    if _contains(text, marker) and location not in locations:
                        locations.append(location)
                for adjacent in part.get("adjacent_context", []):
                    location = {"document_id": part["document_id"], "page": adjacent["page"]}
                    if _contains(adjacent["text"], marker) and location not in locations:
                        locations.append(location)
            coverage.append({"marker": marker, "locations": locations,
                             "status": "literal_match_only" if locations else "not_found"})
        result["field_coverage"] = coverage

    comparisons = []
    for part in passages:
        for text in (part["text"], part.get("same_page_context", "")):
            for sentence in re.split(r"(?<=[。！？；;!?])|(?<=[.!?])\s+", text):
                arms = {m.group().lower() for m in _ARM.finditer(sentence)}
                if len(arms) >= 2 and _COMPARISON.search(sentence) and len(sentence) <= 450:
                    candidate = {"document_id": part["document_id"], "page": part["page"],
                                 "quote": sentence.strip(), "status": "requires_pairing_review"}
                    if candidate not in comparisons:
                        comparisons.append(candidate)
    if comparisons:
        result["comparison_candidates"] = comparisons[:4]

    continuations = []
    for part in passages:
        key = (part["document_id"], part["file_sha256"])
        current = original_pages.get(key, (None, {}))[1].get(part["page"], "")
        for adjacent in part.get("adjacent_context", []):
            if adjacent["page"] == part["page"] + 1:
                left, right, first = _clean(current), adjacent["text"], part["page"]
            elif adjacent["page"] == part["page"] - 1:
                left, right, first = adjacent["text"], _clean(current), adjacent["page"]
            else:
                continue
            if not left or not right or not _relevant_page_end(question, left):
                continue
            tail = _END_SENTENCE.split(left)[-1].strip()[-250:]
            head = _END_SENTENCE.split(right)[0].strip()[:250]
            if (len(tail) < 8 or len(head) < 8 or re.search(r"(?:\b10\.\d{4,9}/\S+|\d+[-–]\d+页)$", tail, re.I)):
                continue
            continuations.append({"document_id": part["document_id"], "pages": [first, first + 1],
                                  "before": tail, "after": head,
                                  "status": "possible_continuation_review_layout"})
    if continuations:
        result["possible_continuations"] = continuations[:2]
    return result


def _select(index, question, markers, result, limit, pages, *, search_terms=None):
    asked = conditions.cues(question)
    codes = conditions.group_codes(question)
    dates = conditions.months(question)
    papers = list(_candidates(result))
    retry = search_terms and search_terms != question
    if dates:
        papers.sort(key=lambda p: not (conditions.months(p["title"]) & dates))
    if retry:
        # Broad alternatives frequently bring back citations and duplicate versions.
        # Prefer substantive passages before applying the same ranker budget.
        papers.sort(key=lambda p: fallback.reference_excerpt(p["evidence"][0]["quote"]))
    papers = papers[:14]
    if not papers:
        return {"next": "refine", "passages": [], "reason": "no_pdf_hits",
                **_review_context(question, markers, [], {})}
    previews = []
    for paper in papers:
        quote = paper["evidence"][0]["quote"]
        text = _excerpt(quote, "", search_terms or question, markers, 480) if paper.get("_coverage") else quote[:480]
        previews.append(paper["title"][:100] + " " + text)
    scores = research.rerank_scores(search_terms or question, previews)
    # Prefer results over front matter when the relevant terms also occur in a
    # quantitative passage. Only a fresh page can supply the returned numbers.
    def priority(i):
        snippet = _clean(papers[i]["evidence"][0]["quote"])
        hits = sum(_contains(snippet, m) for m in markers)
        period = conditions.months(papers[i]["title"])
        time_score = 0
        if dates and period:
            time_score = .55 if period & dates else -1.0
        return (scores[i] + .08 * hits + .10 * bool(_MEASURE.search(snippet))
                + time_score + .16 * bool(asked & conditions.cues(snippet))
                + .55 * papers[i].get("_coverage", 0))

    ordered = sorted(range(len(papers)), key=priority, reverse=True)
    passages = []
    originals = {}
    unavailable = 0
    used = set()
    queue = [(papers[i], set(), {}) for i in ordered]
    while queue:
        paper, focus, check = queue.pop(0)
        if len(passages) >= limit and not focus:
            break
        span = paper["evidence"][0]
        loc = span["locator"]
        version = (loc["file_sha256"], loc["physical_page"])
        if version in used:
            continue
        # Cache within this batch only, never across a source change or scope.
        key = (span["source"], paper["document_id"], *version)
        if key not in pages:
            pages[key] = research.open_lookup_page(index, paper)
        page = pages[key]
        if page["status"] != "opened" or page["file_sha256"] != version[0]:
            unavailable += 1
            if unavailable >= 4:
                break
            continue
        excerpt = _excerpt(page["text"], span["quote"], question, markers, focus=focus,
                           keywords=search_terms if retry else "")
        if retry and not focus:
            if fallback.reference_excerpt(excerpt):
                continue
            if any(excerpt == other["text"] for other in passages):
                continue
        labels = conditions.cues(excerpt)
        if check and not conditions.differs(check, conditions.quantities(excerpt)):
            continue
        if focus and not check and (not focus.intersection(labels) or not _MEASURE.search(excerpt)):
            continue
        used.add(version)
        missing = [m for m in markers if not _contains(excerpt, m)]
        item = {"document_id": paper["document_id"], "file_sha256": page["file_sha256"], "title": paper["title"][:110],
                "page": page["physical_page"], "text": excerpt}
        if retry:
            # Version labels or publication years can appear only in the header.
            # Keep any literal match separate from the quantitative excerpt.
            terms = fallback.absent_anchors(question, [item])
            if found := fallback.matching_anchors(terms, _clean(page["text"][:160])):
                item["header_matches"] = found
        extra = _supplement(page["text"], excerpt, question, missing)
        if extra:
            item["same_page_context"] = extra
        if missing:
            # Never join markers across passages to claim a single comparison.
            item["missing"] = missing
        group_query = len({m.group().lower() for m in _ARM.finditer(question)}) >= 2
        boundary_relevant = _relevant_page_end(question, page["text"])
        if index is not None and ((not passages and (missing or codes or group_query)) or boundary_relevant):
            adjacent = _adjacent_context(index, paper, question, pages)
            if adjacent:
                item["adjacent_context"] = adjacent
        if page.get("referenced_tables"):
            item["check_tables"] = True
        # If the query asks for a specific phase, prefer its page even at limit=1.
        if codes and conditions.has_groups(excerpt, codes):
            item["group_codes"] = sorted(codes)
        if not passages and index is not None and (asked or labels or dates or codes):
            wanted = (asked - labels) if asked else conditions.alternatives(labels)
            amounts = conditions.quantities(excerpt) if dates & conditions.months(item["title"]) and limit > 1 else {}
            if amounts or (wanted and (limit > 1 or asked)) or (limit > 1 and codes and not item.get("group_codes")):
                related = _related(index, paper, question, wanted, amounts)
                if related:
                    queue.insert(0, related)
        original = originals.setdefault((paper["document_id"], version[0]), (span["source"], {}))
        original[1][page["physical_page"]] = page["text"]
        passages.append(item)
        if queue and (queue[0][1] or queue[0][2]):
            continue
        if focus and asked & labels:
            passages.sort(key=lambda p: not (asked & conditions.cues(p["text"])))
        if (len(markers) >= 2 and not missing and not item.get("check_tables")
                and any(re.search(r"\d", m) for m in markers) and _MEASURE.search(excerpt)):
            break
    # A match means the agent can review these excerpts. It never certifies a
    # claim, binds a comparator to a number, or resolves a referenced table.
    passages = passages[:limit]
    words = _query_words(question) | _query_words(search_terms or "")
    out = {"next": "review", "passages": passages}
    out.update(_review_context(question, markers, passages, originals))
    conditions.annotate(out, question)
    table_consistency.annotate(index, out, question, originals)
    if not any(not (p.get("missing") or p.get("period_mismatch") or p.get("other_condition"))
               and _MEASURE.search(p["text"])
               and (markers or any(word in p["text"].casefold() for word in words)) for p in passages):
        out["next"] = "refine"
    if unavailable:
        out["unavailable_pages"] = unavailable
    return out


def _needs_retry(item):
    if item.get("unavailable_pages"):
        return False
    if item.get("separate_conditions") and item["handoff"]["action"] != "retry_independent_search":
        return False
    return item["handoff"]["action"] in {"retry_independent_search", "retry_alternate_terms",
                                         "trace_missing_conditions", "check_context_then_refine"}


def _automatic_retry(question, item):
    """Construct a bounded search hint; the original question remains authoritative."""
    anchors = item["handoff"].get("missing_anchors", [])
    if not anchors:
        return ""
    # Keep identifiers and original words. Removing common question phrasing
    # changes navigation only and must never change the evidence assessment.
    shortened = re.sub(r"请问|请查找|请查询|是多少|分别为|分别是|分别|具体|什么|如何|哪些|多少", " ", question)
    shortened = _clean(shortened)
    hint = _clean(" ".join(anchors) + " " + shortened)
    return hint[:600] if hint.casefold() != question.casefold() else ""


def _after_retry(first, candidate):
    # A new wording can find a page. Only the original question defines a match.
    if candidate is None:
        return {**first, "retry": "unavailable"}
    if candidate["handoff"]["status"] == "CONFLICT":
        return {**candidate, "retry": "conflict"}
    if (candidate["next"] == "review" and not candidate.get("unavailable_pages")
            and candidate["handoff"]["action"] in {"check_pairing_in_excerpt", "check_headers_and_notes",
                                                   "separate_groups_and_periods"}):
        return {**candidate, "retry": "review"}
    return {**first, "retry": "no_improvement"}


def search_round(index, sources, pool, queries, state, *, retry=False):
    """One batch of independent hybrid searches. Only supplemental lookups are optional."""
    if not queries:
        return
    warm = None if retry else pool.submit(index.warm_search, sources)
    embeddings = pool.submit(retrieval._embed_questions, index, state, queries)
    ranker = None
    if not retry and not os.getenv("EASYRAG_RERANK_MODEL"):
        ranker = pool.submit(research.start_reranker)
    if warm:
        warm.result()
    try:
        available = embeddings.result()
    except semantic.BackendUnavailable:
        if not retry:
            raise
        return
    if not available:
        if retry:
            return
        raise ValueError("The embedding model changed. Retry against the current index.")
    if ranker:
        ranker.result()

    def lookup(pos, query):
        seeds = []
        result = retrieval.search(index, query, profile="hybrid", sources=sources,
                                  limit=14 if retry else 8, evidence_per_document=3,
                                  _use_translation=False,
                                  _batch_embedding=(embeddings, state, pos), _passage_seeds=seeds)
        direct = _numerical_hits(index, query, seeds, sources, retry=retry)
        return {**result, "documents": direct + result["documents"]}

    pending = {pool.submit(lookup, i, q): q for i, q in enumerate(queries)}
    for future in as_completed(pending):
        try:
            result = future.result()
        except semantic.BackendUnavailable:
            if not retry:
                raise
            continue
        yield pending[future], result


def extract_evidence(index, queries, required=None, sources=(), limit=2, *, publish=None, retry_queries=None):
    """Retrieve once per distinct query and preserve order, including repeats."""
    if not 1 <= len(queries) <= 12 or not 1 <= limit <= 4:
        raise ValueError("Use 1–12 queries and 1–4 excerpts per query.")
    questions = [_clean(q) for q in queries]
    if any(not q or len(q) > 600 for q in questions):
        raise ValueError("Expected a nonempty query of at most 600 characters.")
    required = required if required is not None else [[] for _ in queries]
    if len(required) != len(queries) or any(len(row) > 12 or any(
            not m.strip() or len(m) > 80 for m in row) for row in required):
        raise ValueError("Supply one list per query, at most 12 short literal markers each.")
    alternatives = [""] * len(questions) if retry_queries is None else [_clean(q) for q in retry_queries]
    if len(alternatives) != len(questions) or any(len(q) > 600 for q in alternatives):
        raise ValueError("Supply one optional retry query per question, up to 600 characters each.")
    if any(q and not re.search(r"\w", q) for q in alternatives):
        raise ValueError("A retry query needs searchable terms.")
    distinct = list(dict.fromkeys(questions))
    with index.connect() as db:
        state = semantic.vector_state(db)
    if not state:
        raise ValueError("This tool needs an existing vector index. Use easyrag_search for lexical lookup.")
    with ThreadPoolExecutor(max_workers=3) as pool:
        pages, answers, hits = {}, {}, {}
        items = [None] * len(questions)
        retries = {}

        def select(pos, lookup_query):
            query, terms = questions[pos], required[pos]
            key = (query, tuple(terms), lookup_query)
            if key not in answers:
                result = hits[lookup_query]
                item = _select(index, query, terms, result, limit, pages, search_terms=lookup_query)
                item["handoff"] = fallback.route(item, question=query, has_hits=bool(result.get("documents")))
                answers[key] = item
            return answers[key]

        def deliver(pos, item):
            items[pos] = item
            if publish:
                publish(pos, item)

        for query, result in search_round(index, sources, pool, distinct, state):
            hits[query] = result
            for pos, requested in enumerate(questions):
                if query != requested:
                    continue
                item = select(pos, query)
                alt = alternatives[pos] or _automatic_retry(query, item)
                if alt and alt.casefold() != query.casefold() and _needs_retry(item):
                    alternatives[pos] = alt
                    retries[pos] = item
                else:
                    deliver(pos, item)

        # Embed only the outstanding questions. Reuse candidates but never share
        # the interpretation of a page across different questions or conditions.
        extra = list(dict.fromkeys(alternatives[i] for i in retries if alternatives[i] not in hits))
        hits.update(search_round(index, sources, pool, extra, state, retry=True))
        for pos, first in retries.items():
            alt = alternatives[pos]
            try:
                candidate = select(pos, alt) if alt in hits else None
            except semantic.BackendUnavailable:
                candidate = None
            deliver(pos, _after_retry(first, candidate))
    return {"profile": "hybrid", "reranked": True, "queries": len(distinct) + len(extra), "items": items}


@dataclass
class _Delivery:
    remaining: int
    pending: list[dict] = field(default_factory=list)

    def ready(self):
        # Keep the last group until the worker commits its final status.
        return max(2, (self.remaining + 1) // 2) <= len(self.pending) < self.remaining

    def take(self):
        items, self.pending = self.pending, []
        self.remaining -= len(items)
        return items


class BatchJobs:
    """Keep slow cold starts alive within one MCP session. Consume results once."""

    def __init__(self, index):
        self.index = index
        self.lock = Condition()
        self.streams = {}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="easyrag-evidence")
        self.jobs = {}

    def close(self):
        with self.lock:
            self.jobs.clear()
            self.streams.clear()
            self.lock.notify_all()
        self.executor.shutdown(wait=False, cancel_futures=True)

    def _publish(self, token, pos, item):
        with self.lock:
            if token in self.streams:
                self.streams[token].pending.append({"position": pos + 1, **item})
                self.lock.notify_all()

    def _finished(self, _future):
        with self.lock:
            self.lock.notify_all()

    def run(self, queries, required, sources, limit, job_id=None, timeout=20, *, stream=False, retry_queries=None):
        scope = tuple(sources)
        key = (tuple(queries), required, scope, limit, stream, retry_queries)
        with self.lock:
            resumed = bool(job_id)
            if job_id:
                entry = self.jobs.get(job_id)
                if not entry or entry[0][2] != scope:
                    raise ValueError("Expired job or different source scope.")
                future = entry[1]
            else:
                for token, (previous, future) in self.jobs.items():
                    if not stream and previous == key:
                        job_id = token
                        resumed = True
                        break
                else:
                    if not queries:
                        raise ValueError("Supply queries for a new evidence batch.")
                    if len(self.jobs) >= 4:
                        done = next((k for k, (_, f) in self.jobs.items() if f.done()), None)
                        if done is None:
                            raise ValueError("Finish a pending batch before starting another.")
                        self.jobs.pop(done)
                        self.streams.pop(done, None)
                    job_id = uuid4().hex
                    options = {} if retry_queries is None else {"retry_queries": retry_queries}
                    if stream:
                        self.streams[job_id] = _Delivery(len(queries))
                        options["publish"] = lambda pos, item: self._publish(job_id, pos, item)
                    future = self.executor.submit(extract_evidence, self.index, list(queries),
                                                  required, scope, limit, **options)
                    self.jobs[job_id] = (key, future)
                    future.add_done_callback(self._finished)

            # Send a useful group, not a separate tool response per sentence.
            # Final short groups are released by the completion callback.
            parts = self.streams.get(job_id)
            deadline = monotonic() + timeout
            self.lock.wait_for(lambda: future.done() or job_id not in self.jobs or
                               (parts is not None and parts.ready()), timeout=timeout)
            # Coalesce the tail of a fast stream within the original timeout.
            if parts and parts.ready() and not future.done():
                self.lock.wait_for(lambda: future.done() or job_id not in self.jobs,
                                   timeout=max(0, min(.4, deadline - monotonic())))
            if job_id not in self.jobs:
                raise ValueError("Expired or already consumed job.")
            if future.done():
                self.jobs.pop(job_id)
                self.streams.pop(job_id, None)
                result = future.result()
                if parts is not None:
                    result = {**result, "status": "complete", "items": parts.take()}
            else:
                response = {"job_id": job_id, "next": "Poll using job_id and the same sources."}
                if not parts or not parts.pending or len(parts.pending) == parts.remaining:
                    return {**response, "status": "pending"}
                result = {**response, "status": "partial", "profile": "hybrid", "reranked": True,
                          "items": parts.take()}
        if resumed or parts is not None:
            # A source may have been disconnected or replaced while the caller was away.
            with self.index.connect() as db:
                checked = set()
                for item in result["items"]:
                    for part in item["passages"]:
                        doc = part["document_id"]
                        version = (doc, part["file_sha256"])
                        if version in checked:
                            continue
                        row = db.execute("SELECT source, path, file_sha256 FROM documents WHERE id=?", (doc,)).fetchone()
                        if (not row or (scope and row["source"] not in scope)
                                or row["file_sha256"] != part["file_sha256"]
                                or source_state(row) != "same_version"):
                            raise ValueError("Original changed or disconnected. Repeat the affected search.")
                        checked.add(version)
        return {**result, "items": [
            {**item, "passages": [{k: v for k, v in part.items() if k != "file_sha256"}
                                  for part in item["passages"]]}
            for item in result["items"]]}
