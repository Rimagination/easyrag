"""Read-only coverage indicators for each physical page of one authorized document."""
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
import json
import os
import re

import pypdfium2 as pdfium
from pypdfium2.raw import FPDF_PAGEOBJ_IMAGE

from .documents import CAPTION, _PDFIUM_LOCK
from .index import source_state
from .page_evidence import has_layers
from .source_links import open_exact_pdf


@contextmanager
def snapshot(index, document_id, allowed=()):
    """Resolve permission, current evidence and document version on every call."""
    with index.connect() as db:
        doc = db.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
        if doc is None or allowed and doc["source"] not in allowed:
            raise ValueError("Document is outside the current source scope or no longer indexed.")
        if not doc["path"] or not doc["file_sha256"]:
            raise ValueError("A local indexed original is required for section navigation.")
        entries = []
        for row in db.execute(
            "SELECT id,ordinal,page,quote,location FROM evidence WHERE document_id=? "
            "ORDER BY COALESCE(page,0),ordinal", (document_id,)):
            loc = json.loads(row["location"])
            if loc.get("kind") in {"metadata", "abstract"} and not row["page"]:
                continue
            if doc["pages"] and not row["page"]:
                continue  # Do not attach manager notes to the first or last PDF page.
            entries.append((row["page"], row["id"], row["quote"], loc))
        layers = {}
        if has_layers(db):
            layers = dict(db.execute(
                "SELECT page,json_extract(payload,'$.status') FROM page_layers "
                "WHERE document_id=? AND file_sha256=?", (document_id, doc["file_sha256"])))
    if not doc["path"].lower().endswith(".pdf"):
        if source_state(doc) != "same_version":
            raise ValueError("The original is missing or changed. Refresh this source.")
        yield doc, entries, layers, None
        return
    proof = dict(source=doc["source"], document_id=document_id, file_sha256=doc["file_sha256"])
    with open_exact_pdf(index, proof, current_source=True) as (_, stream, before):
        with _PDFIUM_LOCK, pdfium.PdfDocument(stream) as pdf:
            if len(pdf) != doc["pages"]:
                raise ValueError("Page count changed. Refresh this source.")
            yield doc, entries, layers, pdf
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("The PDF changed during reading. Refresh this source.")


def _mark(text):
    return re.sub(r"(?:^|\s)(?:page\s*)?\d+$", " #", " ".join(text.split()).casefold())


def repeated_edges(entries, count):
    """Suppress recurring running titles and folios as headings, never as quotations."""
    if count < 3:
        return set()
    edges = defaultdict(list)
    for page, _, quote, loc in entries:
        if page and not loc.get("page_layer") and loc["kind"] != "heading":
            edges[page].extend(line.strip() for line in quote.splitlines() if line.strip())
    occurrences = Counter()
    for lines in edges.values():
        if lines:
            occurrences.update({_mark(s) for s in (lines[0], lines[-1]) if len(s) <= 130})
    return {t for t, n in occurrences.items() if n >= 3 and n * 2 >= count}


def page_report(doc, entries, layers, *, native=None, first=1, stop=None, edges=None):
    """Screen the index cheaply. An explicit audit can inspect the selected PDF pages too."""
    stop = stop if stop is not None else doc["pages"] + 1
    empty = set(json.loads(doc["empty_pages"]))
    if edges is None:
        edges = repeated_edges(entries, doc["pages"])
    by_page = defaultdict(list)
    for page, _, text, loc in entries:
        if page and first <= page < stop:
            by_page[page].append((text, loc))
    out = []
    for number in range(first, stop):
        rows = by_page[number]
        layer = layers.get(number)
        body = [s for text, loc in rows if loc["kind"] not in ("heading", "caption", "metadata")
                for s in text.splitlines() if _mark(s) not in edges
                and not (loc.get("parser") == "pdfium" and CAPTION.match(s.strip()))]
        chars = sum(c.isalnum() for s in body for c in s)
        broken = sum(c == "\ufffd" or "\ue000" <= c <= "\uf8ff" for s in body for c in s)
        recovered = any(loc.get("page_layer") and text.strip() for text, loc in rows)
        row = dict(physical_page=number, indexed_chars=chars, blocks=len(rows))
        if layer:
            row["layer"] = layer
        if number in empty:
            row["originally_textless"] = True
        if not chars and layer in {"blank", "cover"}:
            status = layer
        elif not chars and layer in {"table", "figure"}:
            status = "visual_only"
        elif broken >= 3 and broken * 20 >= chars:
            status = "suspect_encoding"
        elif not chars:
            status = "no_text" if not rows else "labels_only"
        elif chars < 48:
            status = "sparse"
        else:
            status = "recovered" if recovered else "text"
        if native is not None:
            try:
                with closing(native[number-1]) as page, closing(page.get_textpage()) as tp:
                    actual = sum(c.isalnum() for c in tp.get_text_bounded())
                    row["native_chars"] = actual
                    indexed = sum(c.isalnum() for text, loc in rows if not loc.get("page_layer")
                                  for c in text)
                    if actual >= 96 and max(indexed, chars) * 2 < actual:
                        status = "index_gap"
                    if actual < 48 and not recovered and layer not in {"blank", "cover", "table", "figure"}:
                        row["has_image"] = any(True for _ in page.get_objects(filter=[FPDF_PAGEOBJ_IMAGE]))
                        if row["has_image"] and chars < 48:
                            status = "image_with_little_text"
            except (pdfium.PdfiumError, ValueError, IndexError, OSError):
                status = "page_unreadable"
        row["status"] = status
        if status not in {"blank", "cover", "text", "recovered"}:
            row["check"] = ("read_table" if layer == "table" else "inspect_original_or_ocr")
        out.append(row)
    return out


def summary(rows):
    flagged = [r["physical_page"] for r in rows if r.get("check")]
    return dict(counts=dict(Counter(r["status"] for r in rows)), review_count=len(flagged),
                review_pages=flagged[:30], more_review_pages=len(flagged) > 30)


def coverage(index, document_id, *, allowed=(), first_page=1, limit=50):
    if first_page < 1 or not 1 <= limit <= 100:
        raise ValueError("Use a positive physical page and a limit of 1–100.")
    with snapshot(index, document_id, allowed) as (doc, entries, layers, pdf):
        if pdf is None or first_page > doc["pages"]:
            raise ValueError("Choose an existing physical PDF page.")
        stop = min(first_page + limit, doc["pages"] + 1)
        rows = page_report(doc, entries, layers, native=pdf, first=first_page, stop=stop)
        return dict(document_id=document_id, file_sha256=doc["file_sha256"], source=doc["source"],
                    physical_pages=doc["pages"], pages=rows, range_summary=summary(rows),
                    next_page=stop if stop <= doc["pages"] else None,
                    note="Coverage signals only. Inspect suspect pages before inferring a missing result.")
