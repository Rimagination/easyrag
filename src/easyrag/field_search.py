"""One targeted follow-up for an unresolved field in an original PDF."""

import re

from .documents import CAPTION, is_native_text_location
from .evidence_roles import is_secondary, query_role
from .index import terms
from .page_evidence import numeric_values
from .research import BIBLIOGRAPHY, _doi_matches
from .retrieval import _query_terms, search
from .source_links import question_dois

BOUNDARY_QUERY = re.compile(r"\b(?:threshold|cutoff|cut-off|boundary|limit)\b|临界值|阈值|分界", re.I)
BOUNDARY_VALUE = re.compile(r"(?:\b(?:less|greater|lower|higher)\s+than\s*|\b(?:below|above)\s*|低于|高于|[<>≤≥])"
                            r"[-+−]?\s*\d", re.I)


def _caption(span):
    return span["kind"] == "caption" or bool(CAPTION.match(span["quote"].lstrip()))


def find_field(index, request, field_query, read_pages=(), *, tables=False, page_limit=2, prefer_numeric=True,
               compact=False, pin_query_doi=True, required_role=None, include_passages=False):
    """Return a bounded set of original locations within the question's source scope."""
    document_ids = request["document_ids"]
    sources = request["sources"]
    if dois := question_dois(request["query"]) if pin_query_doi else []:
        lookup = search(index, " ".join(dois), profile="balanced", limit=max(12, request["limit"]),
                        sources=sources, document_ids=document_ids, evidence_per_document=1)
        document_ids = [d["document_id"] for d in lookup["documents"]
                        if d["evidence"] and any(_doi_matches(doi, d) for doi in dois)]
        if not document_ids:
            return {"status": "requested_paper_not_found", "pages": []}
    tokens = set(_query_terms(field_query))
    if not tokens:
        return {"status": "no_candidate", "pages": []}
    boundary = bool(BOUNDARY_QUERY.search(field_query))
    role = required_role or query_role(field_query)
    variants = [f"{field_query} threshold cutoff lower higher below above 阈值 低于 高于"] if boundary else ()
    result = search(index, field_query, profile="balanced", limit=request["limit"], sources=sources,
                    document_ids=document_ids, evidence_per_document=6, variants=variants,
                    table_query=request["table_query"] if tables else None, required_role=role)
    visited = set(read_pages)
    candidates = []
    for paper in result["documents"]:
        for span in paper["evidence"]:
            locator = span["locator"]
            doc, page = paper["document_id"], locator.get("physical_page")
            is_pdf = bool(page and (locator.get("path") or "").lower().endswith(".pdf"))
            is_passage = include_passages and not page and is_native_text_location(locator.get("location"))
            key = doc, page if is_pdf else span["evidence_id"]
            if (not (is_pdf or is_passage) or key in visited or span["kind"] in {"heading", "table_header"}
                    or BIBLIOGRAPHY.search(span.get("section") or "")
                    or (role and is_secondary(span["kind"], span.get("section_path", [])))):
                continue
            overlap = len(tokens.intersection(terms(" ".join([span["quote"], *locator.get("column_labels", [])]))))
            if overlap:
                actual = span.get("evidence_role")
                priority = (int(actual == role) - int(actual is not None and actual != role) if role else 0,
                            boundary and bool(BOUNDARY_VALUE.search(span["quote"])),
                            prefer_numeric and bool(numeric_values(span["quote"])), overlap,
                            span["kind"] not in {"caption", "heading"})
                candidates.append((priority, doc, page, span))
    ordered = sorted(candidates, key=lambda candidate: candidate[0], reverse=True)
    pages, passages = [], []
    while ordered and len(pages) + len(passages) < page_limit:
        _, doc, page, span = ordered.pop(0)
        key = doc, page or span["evidence_id"]
        if key in visited:
            continue
        visited.add(key)
        if page is None:
            try:
                original = index.read(span["evidence_id"], context=0)
            except (OSError, ValueError):
                continue
            if original["source_state"] == "same_version":
                passages.append({"document_id": doc, "evidence_id": original["evidence_id"],
                                 "title": original["title"], "location": original["locator"]["location"]})
            continue
        try:
            original = (index.read_page(doc, page, follow_tables=False) if compact
                        else index.read_page(doc, page, tables=tables))
        except (OSError, ValueError):
            continue
        if original["source_state"] != "same_version":
            continue
        pages.append({"matched_evidence_id": span["evidence_id"], "page": original})
        if len(pages) == 1 and boundary and _caption(span):
            # A figure caption is often beside the text that explains the boundary.
            ordered.sort(key=lambda candidate: (candidate[1] != doc, _caption(candidate[3]),
                                                abs(candidate[2] - page) if candidate[1] == doc and candidate[2] else 0))
    result = {"status": "candidate_pages" if pages else "candidate_passages" if passages else "no_candidate",
              "pages": pages}
    if include_passages:
        result["passages"] = passages
    return result
