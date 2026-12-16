"""Bounded, server-local handoff of unresolved table cells to an image-capable host."""

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import file_digest, sha256
from math import isfinite
import re
from threading import Lock
from time import monotonic
from typing import Literal
from unicodedata import normalize
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .index import source_state
from .table_answer import add_verified, format_answer
from .table_axes import printed_row_path, select_axes


class TableReading(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    slot: int = Field(ge=1)
    view_id: str = Field(min_length=1, max_length=64)
    verdict: Literal["read", "unclear", "conflict", "not_visible"]
    row_labels: list[str] = Field(default_factory=list, max_length=8)
    column_labels: list[str] = Field(default_factory=list, max_length=8)
    value: str | None = Field(default=None, min_length=1, max_length=500)


@dataclass
class Review:
    document_id: str
    digest: str
    source: str
    answer: dict
    areas: dict
    expires: float
    views: dict = field(default_factory=dict)
    decisions: dict = field(default_factory=dict)


def _box(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4 and
            all(type(x) in (int, float) and isfinite(x) for x in box) and
            0 <= box[0] < box[2] and 0 <= box[1] < box[3])


def _risk(cell):
    """Catch some geometrically valid but unreadable or merged native PDF cells."""
    text = cell.get("text") or ""
    if re.search(r"\(cid:\d+\)|\ufffd", text):
        return "damaged_text"
    box = cell["bbox"]
    # A single PDF region cannot independently establish its own row and value.
    # Keep other columns and request an image check instead of trimming the label.
    for label in cell.get("row_label_path", ()):
        if label.get("text") == text and _box(label.get("bbox")) and tuple(label["bbox"]) == tuple(box):
            return "row_label_is_value"
    if box[3] - box[1] >= 18:
        values = text.split()
        if len(values) >= 2 and (all(re.fullmatch(r"[+-]?\d+\.\d+(?:[Ee][+-]?\d+)?(?:\[\d+\])?", t)
                                      for t in values) or len(set(values)) == 1 and values[0].isalpha()):
            return "possible_merged_rows"
    # The first data row can be misinterpreted as column headings.
    axis = cell.get("column_label", "").strip()
    prefix = re.fullmatch(r"(.{3,}?)\s+[IVX]+", axis)
    if prefix and text.strip() != axis and re.fullmatch(re.escape(prefix[1]) + r"\s+[IVX]+", text.strip()):
        return "possible_header_shift"
    return None


def _screen(answer, cells):
    flagged = {(c["physical_page"], c["table"], c["row"], c["column"]): risk
               for c in cells if (risk := _risk(c))}
    if not flagged:
        return answer
    rows, citations = [], []
    for item in answer["records"]:
        if not item.get("citation"):
            rows.append(item)
            continue
        ref = answer["citations"][item["citation"] - 1]
        coord = tuple(ref[k] for k in ("physical_page", "table", "row", "column"))
        reason = flagged.get(coord)
        if not reason:
            reason = next((r for k, r in flagged.items() if k[:2] == coord[:2] and
                           (r == "possible_header_shift" or r == "possible_merged_rows" and k[2] == coord[2])), None)
        if reason:
            rows.append(dict(entity=item["entity"], metric=item["metric"], status="missing", review_reason=reason))
        else:
            citations.append({**ref, "number": len(citations)+1})
            rows.append({**item, "citation": len(citations)})
    return format_answer(rows, citations)


def _named_pages(index, search, paper):
    """Locate a table within one explicitly selected paper."""
    from .pdf_tables import table_caption, table_key, table_references

    query = search.get("query", "")
    keys = table_references(query)
    if len(keys) != 1 or not paper.get("evidence"):
        return None
    did = paper["document_id"]
    title = re.sub(r"_[\u3400-\u9fff]{2,5}$", "", paper["title"])
    if not (search.get("document_ids") == [did] or len(search.get("requested_dois", [])) == 1
            or len(title) >= 10 and title.casefold() in query.casefold()):
        return None
    span = paper["evidence"][0]
    loc = span["locator"]
    digest = loc.get("file_sha256")
    if not digest or not (loc.get("path") or "").lower().endswith(".pdf") or span.get("metadata", {}).get("synthetic"):
        return None
    with index.connect() as db:
        parts = db.execute("""
            SELECT e.page,e.quote FROM evidence e JOIN documents d ON d.id=e.document_id
            WHERE d.id=? AND d.source=? AND d.file_sha256=? AND e.page IS NOT NULL
        """, (did, span["source"], digest))
        pages = {page for page, quote in parts for line in quote.splitlines()
                 if (label := table_caption(line)) and table_key(label) in keys}
    return sorted(pages), next(iter(keys)), digest, loc["path"]


def _named_grid(index, search, paper, pending=()):
    """Resolve exact axes, or offer a bounded preview of a uniquely named table."""
    target = _named_pages(index, search, paper)
    if not target:
        return None
    pages, key, digest, pdf_path = target
    if len(pages) != 1:
        return None
    page = pages.pop()
    did = paper["document_id"]
    query = search["query"]
    try:
        result = index.read_page(did, page, tables=True, follow_tables=False)
    except (OSError, ValueError):
        return None
    if result.get("source_state") != "same_version" or result.get("file_sha256") != digest:
        return None
    grids = [(i, t) for i, t in enumerate(result.get("tables", []), 1) if t.get("table_key") == key]
    if len(grids) != 1:
        return None
    number, table = grids[0]
    handoff = dict(next_step="review_text", tool="easyrag_read_page", document_id=did, physical_pages=[page],
                   tables=True, table=number, table_label=table.get("table_label"), title=paper["title"])
    rows = table.get("rows") or []
    quotes = [e["quote"] for e in result.get("evidence", [])] if len(result["tables"]) == 1 else []
    selection = select_axes(table, query, quotes) or {}
    if "reason" in selection:
        return {**handoff, **selection, "next_step": "clarify_axes"}
    picks = selection.get("positions")
    if pending:
        # Do not discard a requested field just because another field was easy to match.
        if not picks or len(pending) != len(picks):
            return None
        if not (table.get("paired_rows") or table.get("grouped_rows")):
            for item in pending:
                leaf = item["metric"].split(" › ")[-1]
                if sum(item["entity"] in a and leaf in b for a, b in picks.values()) != 1:
                    return None
    # Coordinates, not the printed table number, are used for read-back.
    if picks:
        positions = [(page, number, i+1, j+1) for i, j in picks]
    else:
        if table.get("continued") or table.get("wrapped_lines") or sum(map(len, rows)) > 60:
            return handoff
        positions = [(page, number, r, c) for r, row in enumerate(rows, 1) if r > (table.get("header_rows") or 1)
                     for c, value in enumerate(row, 1) if c > 1 and value]
    if not 0 < len(positions) <= 24:
        return handoff
    cells, records, citations = [], [], []
    for coords, proof in index.read_cells(did, positions).items():
        cell = proof["cell"]
        _, _, r, c = coords
        placeholder = picks and proof["verification"].get("issues") == ["source_placeholder"]
        if (proof["source_state"] != "same_version" or proof["file_sha256"] != digest
                or proof.get("table_label") != table.get("table_label")
                or (proof["verification"]["status"] != "located" and not placeholder)
                or cell.get("role") != "native_cell"
                or (cell["row"], cell["column"]) != (r, c) or cell["text"] != rows[r-1][c-1]
                or not cell.get("row_label") or not cell.get("column_label") or _risk(cell)):
            continue
        if picks:
            i, j = r-1, c-1
            expected = (printed_row_path(table, i, j), table["column_paths"][j])
            if (cell["bbox"] != table["cell_boxes"][i][j] or proof.get("physical_page") != page
                    or proof.get("table") != number or proof.get("document_id") != did
                    or any(not path or [{**p, "physical_page": page} for p in path] != cell[axis + "_label_path"]
                           for axis, path in zip(("row", "column"), expected))):
                continue
            entity, metric = picks[i, j]
            record = dict(entity=entity, metric=metric)
            if table.get("paired_rows"):
                record["metric"], record["statistic"] = metric.rsplit(" › ", 1)
            add_verified(record, citations, proof, pdf_path, "source_placeholder" if placeholder else "located")
            records.append(record)
            if placeholder:
                continue
        # Keep every level of a multi-column stub (e.g. width and treatment).
        entry = {k: cell[k] for k in ("row", "column", "row_label", "column_label", "text")}
        for axis in ("row", "column"):
            path = [p["text"] for p in cell.get(axis + "_label_path", [])]
            if len(path) > 1:
                entry[axis + "_labels"] = path
        cells.append(entry)
    if picks and len(records) == len(picks):
        answer = format_answer(records, citations)
        if not answer["complete"]:
            answer["handoff"] = {**handoff, "reason": "printed_placeholder"}
        return {"resolved": answer}
    if cells:
        handoff.update(verified_cells=cells, headers=rows[0], file_sha256=digest)
    return handoff


def _area(record, cells):
    """A nearby cell is a spatial hint only. Never infer its neighbor's value."""
    row = [c for c in cells if c.get("requested_entity", c.get("row_label")) == record["entity"]]
    exact = [c for c in row if c.get("requested_metric", c.get("column_label")) == record["metric"]]
    anchors = exact or row or cells
    if not anchors or len({(c["physical_page"], c["table"]) for c in anchors}) != 1:
        return None
    anchor = anchors[0]
    page = anchor["physical_page"]
    same = [c for c in cells if c["physical_page"] == page and c["table"] == anchor["table"]]
    # If the row is missing, a single known row cannot say where the requested one is.
    if not row:
        return None
    labels = [p for c in same for p in c.get("column_label_path", [])
              if p.get("physical_page", page) == page and _box(p.get("bbox"))]
    if not labels:
        return None
    boxes = [c["bbox"] for c in row if c in same] + [p["bbox"] for p in labels]
    boxes.extend(p["bbox"] for c in row if c in same for p in c.get("row_label_path", [])
                 if p.get("physical_page", page) == page and not p.get("panel_title") and _box(p.get("bbox")))
    # A repeated header on a continuation may shift, so keep the whole row width.
    top = max(0, min(b[1] for b in boxes) - 12)
    bottom = max(b[3] for b in boxes) + 10
    # When we already know the target column, avoid unrelated text in a second column.
    left, right = (max(0, min(b[0] for b in boxes)-16), max(b[2] for b in boxes)+16) if exact else (0, None)
    return page, top, bottom, left, right


def _merge_areas(areas):
    # Only combine overlapping nearby rows with a shared header. The first
    # anchor limits each group, preventing a chain from expanding to a full page.
    groups = []
    for slot, area in sorted(areas.items(), key=lambda pair: pair[1][:3]):
        page, top, bottom, left, right = area
        if not groups or groups[-1][0][:2] != (page, top) or bottom - groups[-1][0][2] > 90:
            groups.append((area, []))
        groups[-1][1].append((slot, bottom, left, right))
    for (page, top, *_), rows in groups:
        right = None if any(r[3] is None for r in rows) else max(r[3] for r in rows)
        box = (page, top, max(r[1] for r in rows), min(r[2] for r in rows), right)
        for slot, *_ in rows:
            areas[slot] = box


def _image_box(path, area, digest):
    from pypdfium2 import PdfDocument
    from .documents import _PDFIUM_LOCK

    page, top, bottom, left, right = area
    with open(path, "rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("The original PDF changed. Repeat the scoped query.")
        stream.seek(0)
        with _PDFIUM_LOCK, PdfDocument(stream) as doc:
            width, height = doc[page - 1].get_size()
    if top >= height or bottom - top > height * .72:
        raise ValueError("No compact table region. Inspect the source page instead.")
    return [left, top, min(width, right or width), min(height, bottom)]


def _matches_labels(requested, labels):
    # Search tolerates substrings ("对照" matches "非对照"). Visual confirmation cannot.
    def key(t):
        t = re.sub(r"\s+", "", normalize("NFKC", t)).casefold()
        return re.sub(r"(?<=\d)[~至–—−](?=\d)", "-", t)
    parts = iter(key(text) for text in labels)
    for name in re.split(r"\s*›\s*", requested):
        expected = key(name)
        if not expected or not any(s == expected or (
                s.startswith(expected) and re.fullmatch(r"\((?:%|°c|°|mm|cm|m|km|s|h|g|kg|mg|m/s)\)",
                                                        s[len(expected):])) for s in parts):
            return False
    return True


def _validate_reading(reading, record, title=None):
    if reading.verdict != "read":
        if reading.value is not None:
            raise ValueError("An unresolved cell cannot carry a value.")
        return
    if reading.value and re.search(
            r"\]\s*[\[(]|<[^0-9 ]|[\r\n]", reading.value):
        raise ValueError("Supply plain cell text, without markup or line breaks.")
    if not reading.value or re.fullmatch(r"[-−–—/…]+|N\s*/?\s*A|未报告|缺失|未列出", reading.value, re.I):
        raise ValueError("A blank or placeholder must stay unresolved.")
    for key, labels in (("entity", reading.row_labels), ("metric", reading.column_labels)):
        if key == "entity" and title and labels == [title]:
            continue
        if not labels or any(not t or len(t) > 250 for t in labels) or not _matches_labels(record[key], labels):
            raise ValueError("Printed row and column labels must match the requested cell.")


def _title_context(review, slot):
    # Only accept a panel title already verified for this exact entity and physical page.
    row = review.answer["records"][slot - 1]
    for other in review.answer["records"]:
        if other["entity"] != row["entity"] or not other.get("citation"):
            continue
        ref = review.answer["citations"][other["citation"] - 1]
        if ref["physical_page"] == review.areas[slot][0]:
            for label in other.get("row_label_path", ()):
                if label.get("panel_title") and row["entity"] in label["text"]:
                    return label["text"]


class TableReviews:
    """Hold only compact answers and crop coordinates, never images or full search results."""

    def __init__(self, index, allowed_sources=()):
        self.index = index
        self.allowed = frozenset(allowed_sources)
        self.sessions = OrderedDict()
        self.lock = Lock()

    def _prune(self):
        now = monotonic()
        while self.sessions and next(iter(self.sessions.values())).expires <= now:
            self.sessions.popitem(last=False)

    def _get(self, key):
        self._prune()
        if key not in self.sessions:
            raise ValueError("Unknown or expired table review. Repeat the original scoped query.")
        return self.sessions[key]

    def _document(self, review):
        with self.index.connect() as db:
            doc = db.execute("SELECT * FROM documents WHERE id=?", (review.document_id,)).fetchone()
        if (not doc or doc["source"] != review.source or self.allowed and doc["source"] not in self.allowed
                or doc["file_sha256"] != review.digest or not doc["path"]):
            raise ValueError("The table source or its scope changed. Repeat the scoped query.")
        return doc

    def begin(self, search, answer, *, images=True):
        follow = search.get("evidence_follow_up") or {}
        reason = follow.get("stop_reason", "unresolved")
        if search.get("ambiguous_tables") or reason == "ambiguous_table_source":
            unresolved = [dict(entity=r["entity"], metric=r["metric"], status="missing") for r in answer["records"]]
            return {**format_answer(unresolved, []), "handoff": {
                "next_step": "disambiguate_source", "candidates": search.get("ambiguous_tables", [])[:5]}}
        docs = search.get("documents", [])
        evidence = (docs[0].get("evidence") or [{}])[0] if docs else {}
        loc = evidence.get("locator", {})
        doc_id = evidence.get("document_id") or (docs[0]["document_id"] if docs else None)
        digest = loc.get("file_sha256")
        cells = [c for c in evidence.get("table_cells", []) if c.get("file_sha256") == digest
                 and c.get("physical_page") and _box(c.get("bbox"))]
        answer = _screen(answer, cells)
        if answer["complete"]:
            return answer
        missing = [i for i, item in enumerate(answer["records"], 1) if item["status"] == "missing"]
        reason = next((row["review_reason"] for row in answer["records"] if "review_reason" in row),
                      "readback_unverified" if reason == "verified" else reason)
        fallback = {"next_step": "refine_search", "reason": reason, "slots": missing}
        if (not answer["citations"] and docs and not any("review_reason" in r for r in answer["records"])
                and (grid := _named_grid(self.index, search, docs[0], answer["records"]))):
            if "resolved" in grid:
                return grid["resolved"]
            label = grid["table_label"] or "原表"
            hint = f"已定位 PDF 第 {grid['physical_pages'][0]} 页的{label}。" + grid.pop("message", "请按原表行列核对所问条件。")
            return {**answer, "answer_markdown": hint, "handoff": {**fallback, **grid}}
        if not missing or not doc_id or not digest or not (loc.get("path") or "").lower().endswith(".pdf"):
            return {**answer, "handoff": fallback}
        pages = sorted({c["physical_page"] for c in cells})
        if not pages:
            # A title or cross-reference can point to a page, never directly to a verified value.
            if loc.get("physical_page") and (evidence.get("kind") == "caption" or
                    re.match(r"^\s*(?:续?表|table)\s*[a-zA-Z-]*\d", evidence.get("quote", ""), re.I)):
                fallback.update(next_step="review_text", tool="easyrag_read_page", document_id=doc_id,
                                physical_pages=[loc["physical_page"]], tables=True)
            return {**answer, "handoff": fallback}
        fallback.update(next_step="review_text", tool="easyrag_read_page", document_id=doc_id,
                        physical_pages=pages, tables=True)
        if not images or len(answer["records"]) > 64:
            return {**answer, "handoff": fallback}
        areas = {i: area for i in missing if (area := _area(answer["records"][i - 1], cells))}
        _merge_areas(areas)
        size = loc.get("page_size")
        if size and len(size) == 2:
            areas = {i: a for i, a in areas.items() if a[0] != loc.get("physical_page")
                     or (a[1] < size[1] and a[2] - a[1] <= size[1] * .72)}
        if not areas:
            return {**answer, "handoff": fallback}
        key = uuid4().hex
        with self.lock:
            self._prune()
            if len(self.sessions) >= 32:
                self.sessions.popitem(last=False)
            self.sessions[key] = Review(doc_id, digest, evidence["source"], deepcopy(answer), areas, monotonic() + 900)
        groups = {}
        for i, area in areas.items():
            groups.setdefault(area, []).append(i)
        return {**answer, "handoff": {
            "next_step": "review_regions", "review_id": key, "document_id": doc_id,
            "tool": "easyrag_table_view", "record_tool": "easyrag_record_table_review",
            "reason": reason, "physical_pages": pages,
            "regions": [{"physical_page": area[0], "slots": slots} for area, slots in groups.items()],
            "text_only_slots": [i for i in missing if i not in areas], "expires_in_seconds": 900,
        }}

    def view(self, key, slot):
        with self.lock:
            review = self._get(key)
            if slot not in review.areas or slot in review.decisions:
                raise ValueError("Select an outstanding slot in this review.")
            area = review.areas[slot]
            slots = [i for i, a in review.areas.items() if a == area and i not in review.decisions]
        doc = self._document(review)
        box = _image_box(doc["path"], area, review.digest)
        locator, png = self.index.render_page(review.document_id, area[0], dpi=160, bbox=box)
        if locator["file_sha256"] != review.digest or locator["source_state"] != "same_version":
            raise ValueError("Source version changed since the table search.")
        view_id = sha256((key + str(area)).encode() + png).hexdigest()
        ref = {"document_id": review.document_id, "file_sha256": review.digest, "physical_page": area[0],
               "bbox": box, "bbox_origin": "top-left", "bbox_unit": "pdf-point", "dpi": 160,
               "image_sha256": sha256(png).hexdigest(), "url": locator["uri"]}
        with self.lock:
            self._get(key).views[view_id] = (area, ref)
        targets = [{"slot": i, "entity": review.answer["records"][i-1]["entity"],
                    "metric": review.answer["records"][i-1]["metric"]} for i in slots]
        for target in targets:
            if title := _title_context(review, target["slot"]):
                target["verified_panel_title"] = title
        return {"view_id": view_id, "targets": targets, "source": ref}, png

    def record(self, key, readings):
        with self.lock:
            review = self._get(key)
        doc = self._document(review)
        if source_state(doc) != "same_version":
            raise ValueError("The original PDF changed. Repeat the scoped query.")
        with self.lock:
            self._get(key)
            pending = {}
            for reading in readings:
                slot = reading.slot
                view = review.views.get(reading.view_id)
                if not view or review.areas.get(slot) != view[0] or slot in pending or slot in review.decisions:
                    raise ValueError("Use one fresh decision for each slot in its own rendered region.")
                _validate_reading(reading, review.answer["records"][slot-1], _title_context(review, slot))
                pending[slot] = reading
            review.decisions.update(pending)
            return _summary(review)


def _summary(review):
    records = deepcopy(review.answer["records"])
    citations = list(review.answer["citations"])
    for slot, reading in review.decisions.items():
        item = records[slot - 1]
        if reading.verdict != "read":
            item["review_reason"] = reading.verdict
            continue
        ref = review.views[reading.view_id][1]
        citations.append({**ref, "number": len(citations) + 1, "via": "agent_visual"})
        item.update(status="agent_read", value=reading.value, citation=len(citations),
                    row_label_path=[{"text": t} for t in reading.row_labels],
                    column_label_path=[{"text": t} for t in reading.column_labels])
    result = format_answer(records, citations)
    result["coverage_complete"] = not any(r["status"] == "missing" for r in records)
    result["pending_slots"] = sorted(review.areas.keys() - review.decisions.keys())
    result["next_step"] = ("review_regions" if result["pending_slots"] else
                           "answer_with_attribution" if result["coverage_complete"] else "report_partial")
    return result
