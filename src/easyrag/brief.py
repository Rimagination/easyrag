"""Compact first-turn evidence from the ordinary scoped search and PDF reader."""
from __future__ import annotations

import json
import os
import re
import unicodedata

from .index import terms
from .page_rank import prefer_language
from .query_plan import focus_for
from .research import open_lookup_page, rerank_lookup
from .retrieval import _query_terms, search_interactive
from .source_links import metadata_doi, normalize_doi


def excerpt(page, query, variants):
    """One contiguous, reproducible excerpt. Keep the grid intact for tables."""
    text = page.get("text", "")
    focus = page.get("focus")
    if page.get("status") != "opened" or len(text) <= 2600 or focus == "table":
        return page
    # Preserve a dense comparison on a long page when the groups, units
    # and measurements need not occur in the same short text window.
    if (focus in ("methods", "best") and len(text) <= 8500
            and (len(text) <= 5200 or len(re.findall(r"\d+(?:\.\d+)?", text)) >= 12)):
        return page
    words = {word for q in (query, *variants) for word in _query_terms(q)}
    starts = [0, *[m.end() for m in re.finditer("\n", text)]]
    # Slide across original lines so scientific names, units and signs survive.
    # Leave room on either side for group labels and section headers.
    candidates = []
    for offset in range(0, len(text), 350):
        window = text[offset:offset + 1150]
        overlap = len(words.intersection(terms(window)))
        score = overlap + min(4, len(re.findall(r"\d+(?:\.\d+)?", window))) * .35
        if focus == "abstract" and re.search(r"摘\s*要|\babstract\b", window, re.I):
            score += 10
        candidates.append((score, -offset))
    center = -max(candidates)[1] + 575
    if focus == "abstract":
        headings = list(re.finditer(r"摘\s*要|\babstract\b", text, re.I))
        preferred = [m for m in headings if ("摘" in m[0]) == bool(re.search(r"[\u3400-\u9fff]", query))]
        if headings:
            center = (preferred or headings)[0].start() + 1200
    left = max(0, min(len(text) - 2600, center - 1300))
    start = max(pos for pos in starts if pos <= left)
    if left - start > 250:
        start = left
    end = min(len(text), left + 2600)
    if end < len(text):
        nl = text.find("\n", end, end + 250)
        if nl != -1:
            end = nl
    return {**page, "text": text[start:end], "text_start": start, "text_end": end,
            "truncated": True, "excerpt": True}


def _page_passages(index, paper, page, terms_wanted):
    """Only bind a passage when its source, version, page and visible words all match."""
    first = paper["evidence"][0]
    digest = page.get("file_sha256")
    if (not digest or digest != first["locator"].get("file_sha256")
            or page.get("document_id") != paper["document_id"]
            or first["metadata"].get("synthetic")):
        return []
    # Use the PDF indexer's normalization, preserving signs, digits and word boundaries.
    visible = " ".join(unicodedata.normalize("NFKC", page["text"]).split())
    matches = []
    with index.connect() as db:
        rows = db.execute("""
            SELECT e.id, e.quote FROM evidence e JOIN documents d ON d.id=e.document_id
            WHERE d.id=? AND d.source=? AND d.file_sha256=? AND e.page=?
            ORDER BY e.ordinal LIMIT 100
        """, (paper["document_id"], first["source"], digest, page["physical_page"]))
        for row in rows:
            quote = row["quote"]
            literal = " ".join(unicodedata.normalize("NFKC", quote).split())
            if not literal or visible.count(literal) != 1:
                continue
            score = len(terms_wanted.intersection(terms(literal)))
            matches.append((score, {"evidence_id": row["id"], "physical_page": page["physical_page"],
                                    "quote": quote}))
    return [item for _, item in sorted(matches, key=lambda m: -m[0])[:2]]


def bind_passages(index, paper, page, query, variants, *, include_text=False):
    """Keep citation options beside their own evidence. Never transfer the first hit's ID."""
    if page.get("status") != "opened" or page.get("source_state") != "same_version":
        return
    wanted = {word for q in (query, *variants) for word in _query_terms(q)}
    for part in (page, page.get("nearby_page")):
        if not part:
            continue
        items = _page_passages(index, paper, part, wanted)
        if not include_text:
            # A short anchor distinguishes spans without repeating the full page.
            for item in items:
                text = item.pop("quote")
                item["starts_with"] = text[:64]
                if len(text) > 64:
                    item["ends_with"] = text[-48:]
        part["passages"] = items


def comparison_passages(index, result, query, variants):
    """Give the host original passages to compare, without asserting they support a claim."""
    focus = focus_for(query)
    if focus == "table":
        return  # Table cells require their actual headers and units.
    hints = [*variants, " ".join(result.get("expansion_terms") or [])]
    attempted = 0
    for paper in result["documents"][:6]:
        if not paper.get("evidence"):
            continue
        first = paper["evidence"][0]
        digest = first["locator"].get("file_sha256")
        if not digest or not first["locator"].get("physical_page") or first["metadata"].get("synthetic"):
            continue
        page = open_lookup_page(index, paper, focus, query, hints)
        if page["status"] == "not_applicable":
            continue
        attempted += 1
        bind_passages(index, paper, page, query, hints, include_text=True)
        paper["original"] = {k: page[k] for k in ("status", "source_state", "physical_page",
                                                 "file_sha256", "passages") if k in page}
        nearby = page.get("nearby_page", {})
        if nearby.get("passages"):
            paper["original"]["nearby_page"] = {"physical_page": nearby["physical_page"],
                                                "passages": nearby["passages"][:1]}
        if attempted == 3:
            break


def compact_result(result, query, variants, *, index=None):
    """Preserve document and evidence bindings. Never mark previews as original pages."""
    docs = []
    for doc in result["documents"]:
        first = doc["evidence"][0]
        fields = {k: doc[k] for k in ("document_id", "title", "match_kind", "has_local_file",
                                      "additional_records") if k in doc}
        metadata = first.get("metadata") or {}
        if doi := metadata_doi(metadata):
            fields["doi"] = normalize_doi(doi)
        if date := re.search(r"\b(?:19|20)\d{2}\b", str(metadata.get("date") or "")):
            fields["year"] = date[0]
        if first.get("kind") in {"metadata", "abstract"} and not first["locator"].get("path"):
            fields.update(match_kind="metadata", has_local_file=False)
        fields.update(source=first["source"], evidence_id=first["evidence_id"],
                      physical_page=first["locator"].get("physical_page"))
        fields["evidence_state"] = first.get("evidence_state", "candidate")
        if first.get("work_id"):
            fields["work_id"] = first["work_id"]
        if first.get("metadata", {}).get("synthetic"):
            fields["synthetic"] = True
        if not docs and result.get("original_page", {}).get("status") != "opened":
            fields["preview"] = first["quote"][:350]
        docs.append(fields)
    out = {k: result[k] for k in ("profile", "searched_sources", "warning", "cached_ranking", "requested_evidence_role",
                                   "requested_dois", "lookup_message", "rerank", "keyword_retry", "semantic_retry") if k in result}
    out["documents"] = docs
    if "original_page" in result:
        out["original_page"] = excerpt(result["original_page"], query, variants)
        if index is not None:
            bind_passages(index, result["documents"][0], out["original_page"], query, variants)
    return out


def prepare(index, query, *, focus="auto", profile="auto", limit=3, sources=(), variants=(), document_ids=()):
    """Prefetch evidence for a host before its first model turn. No answer keys or model calls for generation."""
    allowed = json.loads(os.environ.get("EASYRAG_WORKSPACE_SOURCES", "[]"))
    if allowed:
        if any(s not in allowed for s in sources) or any(index.document(d)["source"] not in allowed for d in document_ids):
            raise ValueError("Source outside the current research project")
        sources = sources or allowed
    if focus == "auto":
        focus = focus_for(query)
    if focus not in ("abstract", "methods", "table", "best"):
        raise ValueError("Choose auto, abstract, methods, table or best")
    result = search_interactive(index, query, profile, limit, sources, variants, document_ids=document_ids,
                                _page_ranks=not variants and focus != "abstract", _lookup=True)
    hints = list(variants)
    if result.get("expansion_terms"):
        hints.append(" ".join(result["expansion_terms"]))
    if result["documents"]:
        if not document_ids:
            rerank_lookup(result, query, variants)
            if not result.get("rerank") and not variants:
                prefer_language(result, query)
        result["original_page"] = open_lookup_page(index, result["documents"][0], focus, query, hints)
    return compact_result(result, query, hints, index=index)
