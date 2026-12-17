"""Find papers, verify nearby pages and retain a single primary evidence page."""

from functools import lru_cache
from math import isfinite
import os
from pathlib import Path
import re

from . import coach, local_encoder
from .retrieval import DOI, search
from .semantic import BackendUnavailable
from .source_links import metadata_doi, normalize_doi, question_dois

RERANKER_MODEL = "qwen3-reranker-0.6b-q8_0.gguf"
RERANKER_SIZE = 639153184
RERANKER_SHA = "22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48"
MULTIPLE_PAPERS = re.compile(r"(?:哪些|多篇).{0,12}(?:研究|论文|文献)|\bwhich\s+(?:papers|studies)\b", re.I)
BIBLIOGRAPHY = re.compile(r"^\s*(?:references|bibliography|literature cited|参考文献)\b", re.I)


@lru_cache(maxsize=1)
def _local_ranker(directory, signature, device):
    """Reuse one explicitly configured local, single-logit sequence classifier."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False, use_safetensors=True)
    if model.config.num_labels != 1:
        raise ValueError("The reranker must return one score per pair.")
    if device == "cuda":
        model.half()
    return tokenizer, model.to(device).eval()


def _local_scores(directory, query, previews):
    from .semantic import _fingerprint

    device = os.environ.get("EASYRAG_RERANK_DEVICE", "cpu")
    if device not in {"cpu", "cuda"} or not directory.is_absolute():
        raise BackendUnavailable("Configure an absolute local reranker path and cpu or cuda.")
    try:
        import torch

        tokenizer, model = _local_ranker(str(directory), _fingerprint(directory), device)
        scores = []
        with torch.inference_mode():
            for start in range(0, len(previews), 8):
                batch = previews[start:start + 8]
                pairs = tokenizer([query] * len(batch), batch, padding=True, truncation=True,
                                  max_length=512, return_tensors="pt").to(device)
                scores.extend(model(**pairs).logits.float().flatten().tolist())
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as error:
        raise BackendUnavailable("Could not run the configured local reranker.") from error
    if len(scores) != len(previews) or not all(isfinite(score) for score in scores):
        raise BackendUnavailable("The local reranker returned invalid scores.")
    return scores


def _has_pdf(paper):
    span = paper["evidence"][0]
    loc = span["locator"]
    return bool(loc.get("physical_page") and loc.get("file_sha256")
                and (loc.get("path") or "").lower().endswith(".pdf")
                and not span.get("metadata", {}).get("synthetic"))


def prefer_publications(papers):
    """Keep a paper's own evidence together. Never transfer a locator from another record."""
    if len(papers) < 2:
        return

    def doi(p):
        return normalize_doi(metadata_doi(p["evidence"][0].get("metadata") or {}))

    def title(p):
        # Common folder copies append an author to a complete Chinese title.
        return re.sub(r"_[\u3400-\u9fff]{2,5}$", "", " ".join(p["title"].casefold().split()))

    promoted = set()
    for i, paper in enumerate(papers):
        key = doi(paper)
        if _has_pdf(paper):
            promoted.add(key)
            continue
        if key and key in promoted:
            continue
        candidates = [j for j in range(i + 1, len(papers)) if _has_pdf(papers[j])]
        exact = [j for j in candidates if key and key == doi(papers[j])]
        if not exact and paper["evidence"][0].get("kind") in {"metadata", "abstract"}:
            # A unique full title is a navigation hint only. Keep both records.
            name = title(paper)
            similar = [j for j in candidates if len(name) >= 12 and title(papers[j]) == name
                       and not (key and doi(papers[j]))]
            if len(similar) == 1:
                exact = similar
        if exact:
            papers.insert(i, papers.pop(exact[0]))
            promoted.add(doi(papers[i]))

    # Suppress repeated catalogue entries, never distinct attachments or PDFs.
    kept, by_doi = [], {}
    for paper in papers:
        key = doi(paper)
        span = paper["evidence"][0]
        if (key and key in by_doi and not span["locator"].get("path")
                and span.get("kind") in {"metadata", "abstract"}):
            main = by_doi[key]
            if main["evidence"][0].get("kind") == "metadata" and span["kind"] == "abstract":
                kept[kept.index(main)] = paper
                paper["additional_records"] = main.get("additional_records", 0)
                main = by_doi[key] = paper
            main["additional_records"] = main.get("additional_records", 0) + 1
            continue
        if key:
            by_doi.setdefault(key, paper)
        kept.append(paper)
    papers[:] = kept


def prefer_translation(result, variants):
    """A specific translated description can identify a paper missed by the question's language."""
    from .retrieval import _language, _query_terms

    papers = result["documents"]
    if len(papers) < 2 or not variants or _language(result.get("query", "")) != "zh":
        return
    for variant in variants:
        if _language(variant) != "en":
            continue
        clues = {t for t in _query_terms(variant) if len(t) >= 4}
        if len(clues) < 4:
            continue
        scores = []
        for paper in papers:
            text = " ".join([paper["title"], *(s["quote"] for s in paper["evidence"][:3]
                             if not BIBLIOGRAPHY.search(s.get("section") or ""))])
            scores.append(len(clues.intersection(_query_terms(text, 1200))))
        best = max(range(len(scores)), key=lambda i: (scores[i], _has_pdf(papers[i])))
        if (best and scores[best] >= max(4, .6 * len(clues)) and scores[best] >= scores[0] + 3
                and _has_pdf(papers[best])):
            papers.insert(0, papers.pop(best))
            return


def rerank_lookup(result, query, variants):
    """Promote a paper and passage together, without losing other candidates."""
    papers = result["documents"]
    if not (os.getenv("EASYRAG_RERANK_MODEL") or os.getenv("EASYRAG_RERANK_GGUF")):
        return
    if DOI.search(query) or result.get("requested_evidence_role") or any(
            p.get("match_kind") == "metadata" for p in papers):
        return
    rows = [(paper, span) for paper in papers[:5] for span in paper["evidence"][:3]
            if not (span["metadata"].get("synthetic") or BIBLIOGRAPHY.search(span.get("section") or ""))
            and span["locator"].get("physical_page")]
    if len(rows) < 2:
        return
    try:
        question = "\n".join([query, *variants])[:700]
        snippets = [f"{paper['title']}\n{span.get('section') or ''}\n{span['quote']}" for paper, span in rows]
        scores = rerank_scores(question, snippets)
        if len(scores) != len(rows) or not all(isfinite(s) for s in scores):
            raise BackendUnavailable("Incomplete local ranking")
    except (BackendUnavailable, OSError, ValueError, KeyError, TypeError):
        result["rerank"] = {"status": "unavailable"}
        return
    top = max(range(len(scores)), key=scores.__getitem__)
    paper, span = rows[top]
    papers.insert(0, papers.pop(papers.index(paper)))
    evidence = paper["evidence"]
    evidence.insert(0, evidence.pop(evidence.index(span)))
    result["rerank"] = {"status": "applied", "passages": len(rows)}


def _page_plan(index, paper, focus, query, variants):
    """Bound the lookup to evidence from the same version of one PDF."""
    from collections import defaultdict
    from .page_rank import PageRank

    first = paper["evidence"][0]
    default = first["locator"].get("physical_page")
    if not default or paper.get("match_kind") == "metadata" or (focus == "best" and not query.strip()):
        return default, None
    # Bound the scan for large reports. Prefer text in the requested section,
    # even if author names and subject terms match the title page more strongly.
    pages = defaultdict(list)
    with index.connect() as db:
        rows = db.execute("""
            SELECT e.page, e.quote FROM evidence e JOIN documents d ON d.id=e.document_id
            WHERE e.document_id=? AND d.source=? AND d.file_sha256=? AND e.page IS NOT NULL
            ORDER BY e.page, e.ordinal LIMIT 400
        """, (paper["document_id"], first["source"], first["locator"].get("file_sha256")))
        for row in rows:
            pages[row["page"]].append(row["quote"])
    if not pages or (default not in pages and focus == "best"):
        return default, None
    seed = _section_hint(pages, default, focus, query, variants)
    if focus == "abstract" or not query.strip():
        return seed, None
    texts = {n: "\n".join(parts) for n, parts in pages.items()}
    rank = PageRank(query, variants, focus, texts, seed, paper.get("_page_ranks"))
    return rank.choose(texts), rank


def lookup_page_number(index, paper, focus, query, variants):
    return _page_plan(index, paper, focus, query, variants)[0]


_ABSTRACT = re.compile(
    r"(?im)^[ \t]*(?:[ivxlcdm]+[ \t]+)?(?:摘[ \t]*要|a[ \t]*b[ \t]*s[ \t]*t[ \t]*r[ \t]*a[ \t]*c[ \t]*t\b)"
    r"(?![ \t]*(?:\.{2,}|…|[·•]{2,}|[0-9ivx]+[ \t]*$))[ \t]*[:：.—–-]?[ \t]*")


def abstract_heading(body):
    """Match a heading after front matter, ignoring contents entries and inline mentions."""
    if re.search(r"(?im)^[ \t]*(?:table of contents|目[ \t]*录)[ \t]*$", body):
        return None
    return _ABSTRACT.search(body)


def _section_hint(pages, default, focus, query, variants):
    from collections import Counter
    from .index import terms
    from .page_rank import method_region, normalized as normalize_page, reference_list
    from .retrieval import METHOD_SECTION, _query_terms

    if focus == "best":
        return default
    queries = [set(_query_terms(q)) for q in (query, *variants)]
    options = []
    carry = False
    past_methods = False
    previous = None
    for page, parts in sorted(pages.items()):
        body = "\n".join(parts)
        if focus == "abstract":
            if page <= 24 and abstract_heading(body):
                return page
            continue
        if focus == "table":
            # Match numbered captions and their local text, not prose references.
            captions = list(re.finditer(r"(?im)^[ \t]*(?:table|tab\.|表)\s*[A-Z]?\s*\d+", body))
            if not captions:
                continue
            body = "\n".join(body[c.start():c.end()+1800] for c in captions[:6])
        elif focus == "methods":
            if BIBLIOGRAPHY.search(body[:200]):
                continue
            # Method sections can continue over several pages and end in
            # the middle of a page. Do not count result/discussion text.
            if previous != page - 1:
                carry = past_methods = False
            body = normalize_page(body)
            region, start, carry = method_region(body, carry)
            previous = page
            in_methods = region is not None
            if in_methods:
                body = region
                past_methods = not carry
            elif reference_list(body):
                continue
            if page == 1 and not start and len(pages) > 2:
                continue
        normalized = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", body)
        tokens = Counter(terms(normalized))
        score = max(sum(min(tokens[word], 3) for word in words) for words in queries)
        if not score:
            continue
        if focus == "methods":
            # A table-only page can inherit the previous page's Methods
            # heading. Repeated field names in a grid are weak evidence
            # for a request for the written procedure.
            if re.match(r"(?i)^\s*(?:table|tab\.|表)\s*[A-Z]?\s*\d+", normalized) and not start:
                score *= 0.5
            if in_methods or METHOD_SECTION.search(normalized):
                score *= 1.4
            elif past_methods or re.search(r"(?im)^\s*(?:[\d.]+\s*)?(?:results?\b|discussion\b|讨论|结果)", body):
                score *= .5
            if page == default:
                score *= 1.25
        options.append((score, page == default, -page))
    if focus == "abstract":
        return min(pages, default=default)
    return -max(options)[2] if options else default


def open_lookup_page(index, paper, focus="best", query="", variants=()):
    """Read fresh PDF bytes on a scoped local source. Never promote an indexed excerpt to a page."""
    from contextlib import closing
    import pypdfium2 as pdfium

    from .documents import _PDFIUM_LOCK
    from .source_links import open_exact_pdf

    span = paper["evidence"][0]
    loc = span["locator"]
    if span.get("kind") in {"metadata", "abstract"} and not loc.get("path"):
        return {"status": "not_applicable", "reason": "bibliographic_record",
                "document_id": paper["document_id"],
                "message": "已找到书目，当前范围内没有这条记录的 PDF。只能核对书目信息和已收录的摘要，不能据此确认正文或表中数值。"}
    if (not _has_pdf(paper) or paper.get("match_kind") == "metadata"):
        return {"status": "not_applicable"}
    page, rank = _page_plan(index, paper, focus, query, variants)
    did = paper["document_id"]
    proof = {"source": span["source"], "document_id": did, "file_sha256": loc.get("file_sha256")}
    extra = {}
    try:
        with open_exact_pdf(index, proof, current_source=True) as (_, stream, before):
            # open_exact_pdf rehashes the actual bytes, including on cache hits.
            cache = index.resident.page_text if index.resident else None
            key = (span["source"], did, proof["file_sha256"])
            radius = 2 if rank else 0
            numbers = range(max(1, page - radius), page + radius + 1)
            texts = {n: cache.get((*key, n)) if cache else None for n in numbers}
            if any(t is None for t in texts.values()):
                with _PDFIUM_LOCK, closing(pdfium.PdfDocument(stream)) as pdf:
                    if not 1 <= page <= len(pdf):
                        return {"status": "page_unavailable"}
                    for n in numbers:
                        if n > len(pdf) or texts[n] is not None:
                            continue
                        try:
                            with closing(pdf[n-1]) as physical, closing(physical.get_textpage()) as layer:
                                texts[n] = layer.get_text_bounded().replace("\r\n", "\n").strip()
                        except (ValueError, IndexError, pdfium.PdfiumError):
                            if n == page:
                                raise
            after = os.fstat(stream.fileno())
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                return {"status": "source_changed"}
            texts = {n: t for n, t in texts.items() if t is not None}
            if cache:
                for n, t in texts.items():
                    if len(t) <= 50_000:
                        cache.put((*key, n), t)
        if rank:
            extra.update(checked_pages=sorted(texts), index_page=page)
            page, nearby = rank.verify(texts, page)
            if nearby:
                extra["nearby_page"] = {
                    "physical_page": nearby, "document_id": did, "file_sha256": proof["file_sha256"],
                    "text": texts[nearby][:4500], "truncated": len(texts[nearby]) > 4500,
                }
        text = texts[page]
        if not any(ch.isalnum() for ch in text):
            return {"status": "requires_ocr", "document_id": did, "physical_page": page}
        from .table_retrieval import referenced_tables

        with index.connect() as db:
            doc = db.execute("SELECT id, path, digest, file_sha256 FROM documents WHERE id=? AND source=?",
                             (did, span["source"])).fetchone()
            if not doc or not doc["path"] or doc["file_sha256"] != proof["file_sha256"]:
                return {"status": "source_changed"}
            refs = referenced_tables(db, doc, page, [{"quote": text}], None, captions_only=True)
        if focus == "table":
            from .page_rank import table_matches
            from .table_index import indexed_page_tables
            grids = indexed_page_tables(index, doc, page, exact=True)
            extra["table_hints"] = table_matches(text[:8500], query, variants, grids)
    except (OSError, ValueError, IndexError, pdfium.PdfiumError):
        return {"status": "unavailable", "document_id": did, "physical_page": page}
    return {"status": "opened", "document_id": did, "physical_page": page, "focus": focus,
            "file_sha256": proof["file_sha256"], "source_state": "same_version",
            "text": text[:8500], "truncated": len(text) > 8500, "referenced_tables": refs, **extra}


def start_reranker():
    weights = Path(os.getenv("EASYRAG_RERANK_GGUF") or local_encoder.encoder_cache() / RERANKER_MODEL).expanduser().resolve()
    if not weights.is_file() or weights.stat().st_size != RERANKER_SIZE or local_encoder.model_digest(weights) != RERANKER_SHA:
        raise BackendUnavailable("The local research reranker weights are unavailable or have a different checksum.")
    return local_encoder.research_server(weights, RERANKER_SHA, ranking=True)


def rerank_scores(query, previews):
    if (directory := os.getenv("EASYRAG_RERANK_MODEL")) and not local_encoder.standard_models():
        return _local_scores(Path(directory), query, previews)
    port, key = start_reranker()
    response = local_encoder._request(port, key, "/v1/rerank", {"query": query, "documents": previews})
    scores = {row["index"]: float(row["relevance_score"]) for row in response["results"]}
    if set(scores) != set(range(len(previews))) or any(not isfinite(score) for score in scores.values()):
        raise BackendUnavailable("The local reranker returned an incomplete score list.")
    return [scores[i] for i in range(len(previews))]


def document_matches_doi(doi, title, locator, metadata):
    wanted = normalize_doi(doi)
    recorded = normalize_doi(metadata_doi(metadata))
    if recorded:
        return recorded == wanted
    values = (title.lower(), Path(locator.get("path") or "").stem.lower())
    names = (wanted, wanted.replace("/", "_"))
    return bool(wanted) and any(re.search(r"(?<!\d)" + re.escape(name) + r"(?=$|[\s_，。；：])", value)
                                for name in names for value in values)


def _doi_matches(doi, paper):
    span = paper["evidence"][0]
    return document_matches_doi(doi, paper["title"], span["locator"], span.get("metadata") or {})


def prepare_research(index, request, profile="auto"):
    """Select relevant papers before constructing candidate pages inside each paper."""
    query = request["query"]
    result = search(index, profile=profile, **{**request, "evidence_per_document": 2})
    papers = [paper for paper in result["documents"] if paper["evidence"] and any(
        (span["locator"].get("path") or "").lower().endswith(".pdf") for span in paper["evidence"])]
    limit = min(5 if MULTIPLE_PAPERS.search(query) else 1, request["limit"])
    confirmation = "retrieval_order"
    if doi := question_dois(query):
        papers = [paper for paper in papers if _doi_matches(doi[0], paper)]
        confirmation = "exact_doi"
    elif papers:
        preview_rows = [(paper["document_id"], span) for paper in papers for span in paper["evidence"]
                        if not BIBLIOGRAPHY.search(span.get("section") or "")]
        if preview_rows:
            try:
                scores = rerank_scores(query, [f"{span['title']}\n{span.get('section') or ''}\n{span['quote']}"
                                               for _, span in preview_rows])
                by_paper = {}
                for (paper_id, span), score in zip(preview_rows, scores, strict=True):
                    if paper_id not in by_paper or score > by_paper[paper_id][0]:
                        by_paper[paper_id] = score, span
                scored = [paper for paper in papers if paper["document_id"] in by_paper]
                papers = sorted(scored, key=lambda p: -by_paper[p["document_id"]][0])
                for paper in papers:
                    paper["evidence"] = [by_paper[paper["document_id"]][1]]
                confirmation = "local_reranker"
            except (BackendUnavailable, OSError, ValueError, KeyError, TypeError):
                confirmation = "reranker_unavailable"
    selected = []
    for paper in papers[:limit]:
        anchor = paper["evidence"][0]
        citation = index.cite([anchor["evidence_id"]])["citations"]
        if not citation or citation[0]["source_state"] != "same_version":
            continue
        scoped = {**request, "limit": 1, "document_ids": [paper["document_id"]]}
        pages = coach.collect_pages(index, scoped, result["profile"], set())
        if pages:
            selected.append((paper, pages))
    return {"query": query, "profile": result["profile"], "confirmation": confirmation, "selected": selected,
            "candidate_papers": [paper["title"] for paper in result["documents"]],
            "read_tables": bool(request["table_query"])}


def read_research(index, plan, *, use_coach, evidence_gap=""):
    """Choose a page inside each selected paper and verify the source PDF version."""
    output = []
    for paper, pages in plan["selected"]:
        page, selection = pages[0], "ranked_page"
        if use_coach and len(pages) > 1:
            try:
                chosen = coach.decide(plan["query"], evidence_gap, pages)
                if chosen is None:
                    selection = "coach_abstained"
                else:
                    page, selection = chosen, "coach"
            except (BackendUnavailable, OSError, ValueError, KeyError, TypeError, IndexError):
                selection = "coach_unavailable"
        read = index.read_page(page.document_id, page.physical_page, plan["read_tables"])
        if read["source_state"] != "same_version":
            continue
        output.append({"document_id": page.document_id, "title": paper["title"], "selection": selection,
                       "anchor": paper["evidence"][0], "page": read})
    return {"query": plan["query"], "profile": plan["profile"], "confirmation": plan["confirmation"],
            "documents": output}
