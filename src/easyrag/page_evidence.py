"""Version-checked page OCR, table cells and labeled figure values."""

from __future__ import annotations

import hashlib
import json
from math import isfinite
from pathlib import Path
import re


_PAGE_SCHEMA = """
CREATE TABLE IF NOT EXISTS page_layers (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL,
    file_sha256 TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (document_id, page)
)
"""
_DECIMAL = re.compile(r"(?<![\w.])[-+−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?%?(?![\w.])")


def has_layers(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE name='page_layers' AND type='table'").fetchone() is not None


def load_page_layer(db, document_id, page):
    if not has_layers(db):
        return None
    return db.execute("SELECT payload FROM page_layers WHERE document_id=? AND page=?",
                      (document_id, page)).fetchone()


def _validate_box(box, size):
    if not isinstance(box, list) or len(box) != 4 or any(type(v) not in {float, int} or not isfinite(v) for v in box):
        raise ValueError("A page region needs four finite PDF coordinates")
    left, top, right, bottom = box
    if not (0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]):
        raise ValueError("Page evidence lies outside the original PDF geometry")


def _validate_page(item):
    size = item["page_size"]
    if len(size) != 2 or any(type(v) not in {float, int} or not isfinite(v) or v <= 0 for v in size):
        raise ValueError("Page evidence requires positive PDF dimensions")
    if type(item["physical_page"]) is not int or item["physical_page"] < 1:
        raise ValueError("Page evidence requires a one-based physical page")
    if item["status"] not in {"blank", "cover", "text", "figure", "table"}:
        raise ValueError("Unknown page evidence classification")
    if not re.fullmatch(r"[0-9a-f]{64}", item["file_sha256"]):
        raise ValueError("Expected an original PDF SHA-256 digest")
    for block in item.get("blocks", []):
        _validate_box(block["bbox"], size)
        if block["kind"] not in {"text", "heading", "table", "caption"} or not (
            isinstance(block["text"], str) and block["text"].strip()
        ):
            raise ValueError("OCR evidence requires text")
    for number, table in enumerate(item.get("tables", []), 1):
        if table["table"] != number:
            raise ValueError("Table numbering must match the order on the page")
        _validate_box(table["bbox"], size)
        occupied = set()
        for cell in table["cells"]:
            _validate_box(cell["bbox"], size)
            row, column = cell["row"], cell["column"]
            rows, columns = cell.get("row_span", 1), cell.get("column_span", 1)
            if any(type(value) is not int or not 1 <= value <= 1000 for value in (row, column, rows, columns)):
                raise ValueError("Cell row, column and spans must be positive integers")
            if rows * columns > 1000:
                raise ValueError("Cell span is too large")
            locations = {(r, c) for r in range(row, row + rows) for c in range(column, column + columns)}
            if occupied.intersection(locations):
                raise ValueError("Overlapping table cells")
            occupied.update(locations)
    for figure in item.get("figures", []):
        _validate_box(figure["bbox"], size)
        for field in figure.get("fields", []):
            _validate_box(field["bbox"], size)


def import_page_layers(index, manifest: Path):
    from pypdfium2 import PdfDocument

    from .documents import _PDFIUM_LOCK
    from .index import digest_file, encoded

    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if data.get("schema") != "easyrag.page-evidence.v1" or not isinstance(data.get("pages"), list):
        raise ValueError("Expected an EasyRAG page evidence manifest")
    totals = {"updated": 0, "unchanged": 0, "unmatched": [], "spans": 0}
    verified_paths = {}
    changed_sources = set()
    visited = set()
    with index.connect(write=True) as db:
        db.execute(_PAGE_SCHEMA)
        for item in data["pages"]:
            _validate_page(item)
            version, page = item["file_sha256"], item["physical_page"]
            if (version, page) in visited:
                raise ValueError("The manifest has duplicate page versions")
            visited.add((version, page))
            documents = db.execute(
                "SELECT * FROM documents WHERE file_sha256=? AND pages>=? ORDER BY id", (version, page)
            ).fetchall()
            if not documents:
                totals["unmatched"].append({"file_sha256": version, "physical_page": page})
            for doc in documents:
                path = Path(doc["path"])
                if path not in verified_paths:
                    if digest_file(path) != version:
                        raise ValueError(f"The indexed PDF changed before OCR import: {path}")
                    verified_paths[path] = {}
                if page not in verified_paths[path]:
                    with _PDFIUM_LOCK, PdfDocument(path) as original:
                        if page > len(original):
                            raise ValueError("Page evidence is outside the original PDF")
                        verified_paths[path][page] = original[page - 1].get_size()
                if any(abs(a - b) > 0.05 for a, b in zip(verified_paths[path][page], item["page_size"])):
                    raise ValueError("Page evidence dimensions differ from the original PDF")
                doc_id = doc["id"]
                payload = json.dumps(item, ensure_ascii=False, sort_keys=True)
                old = load_page_layer(db, doc_id, page)
                if old and payload == old["payload"]:
                    totals["unchanged"] += 1
                    continue
                db.execute("""DELETE FROM evidence WHERE document_id=? AND page=?
                              AND json_extract(location,'$.page_layer')=1""", (doc_id, page))
                ordinal = db.execute("SELECT COALESCE(MAX(ordinal), -1)+1 FROM evidence WHERE document_id=?",
                                     (doc_id,)).fetchone()[0]
                for offset, block in enumerate(item.get("blocks", [])):
                    location = json.dumps({**block, "text": None, "page_layer": True, "page_size": item["page_size"],
                                           "parser": item.get("parser", "ocr")}, ensure_ascii=False, sort_keys=True)
                    quote = block["text"]
                    identifier = hashlib.sha256(f"{doc_id}\0{version}\0{page}\0{offset}\0{quote}".encode()).hexdigest()[:32]
                    tokens = encoded(quote)
                    inserted = db.execute("""INSERT INTO evidence(id,document_id,ordinal,page,location,quote,token_text)
                                             VALUES(?,?,?,?,?,?,?)""",
                                          (identifier, doc_id, ordinal + offset, page, location, quote, tokens))
                    db.execute("INSERT INTO evidence_fts(rowid,token_text,title_terms,section_terms) VALUES(?,?,?,?)",
                               (inserted.lastrowid, tokens, encoded(doc["title"]), encoded(block.get("section") or "")))
                    totals["spans"] += 1
                db.execute("INSERT OR REPLACE INTO page_layers VALUES(?,?,?,?)", (doc_id, page, version, payload))
                totals["updated"] += 1
                changed_sources.add(doc["source"])
    if changed_sources:
        from .knowledge_sync import on_refresh
        totals.update(on_refresh(index, changed_sources))
    return totals


def numeric_values(text):
    return [match[0] for match in _DECIMAL.finditer(text)]


def printed_column_path(table, row, column):
    paths = table.get("record_column_paths")
    columns = paths[row] if paths else table.get("column_paths", ())
    return columns[column] if column < len(columns) else []


def native_cells(table):
    """Adapt ruled PDF tables and imported Docling cells to one-based coordinates."""
    if "rows" in table:
        from .table_axes import printed_row_path, recover_axes

        table = recover_axes(table)
        rows, boxes = table["rows"], table["cell_boxes"]
        for row, columns in enumerate(rows, 1):
            for column, text in enumerate(columns, 1):
                bbox = boxes[row - 1][column - 1]
                if text is not None and bbox:
                    row_path = printed_row_path(table, row - 1, column - 1)
                    column_path = printed_column_path(table, row - 1, column - 1)
                    yield {"row": row, "column": column, "row_span": 1, "column_span": 1,
                           "text": text, "bbox": bbox,
                           "role": "column_header" if row <= table.get("header_rows", 0) else "native_cell",
                           **_cell_labels(row_path, column_path), "numeric_values": numeric_values(text)}
        return
    from .layout import _box
    from .pdf_tables import _stub_columns

    if not table.get("page_size"):
        return
    cells = sorted((cell for cell in table.get("cells", []) if cell.get("bbox") and cell.get("text")),
                   key=lambda value: (value["start_row_offset_idx"], value["start_col_offset_idx"]))
    height = table["page_size"][1]

    def covers(value, axis, index):
        start = value[f"start_{axis}_offset_idx"]
        return start <= index < start + value[f"{axis}_span"]

    def labels(values):
        return [{"text": value["text"], "bbox": _box(value["bbox"], height)} for value in values]

    data = {}
    for cell in cells:
        if not cell.get("column_header"):
            row = data.setdefault(cell["start_row_offset_idx"], {})
            row[cell["start_col_offset_idx"]] = cell["text"]
    width = 1 + max((max(row) for row in data.values()), default=-1)
    stubs = _stub_columns([[row.get(column) for column in range(width)] for row in data.values()])
    for cell in cells:
        row, column = cell["start_row_offset_idx"], cell["start_col_offset_idx"]
        text = cell["text"]
        column_path = labels(value for value in cells if value.get("column_header")
                             and value["start_row_offset_idx"] < row and covers(value, "col", column))
        row_path = labels(sorted((value for value in cells if not value.get("column_header")
                                  and value["start_col_offset_idx"] < column and covers(value, "row", row)
                                  and (value.get("row_header") or value["start_col_offset_idx"] < stubs)),
                                 key=lambda value: value["start_col_offset_idx"]))
        yield {"row": row + 1, "column": column + 1, "row_span": cell["row_span"],
               "column_span": cell["col_span"], "text": text, "bbox": _box(cell["bbox"], height),
               "role": "column_header" if cell.get("column_header") else "native_cell",
               **_cell_labels(row_path, column_path), "numeric_values": numeric_values(text)}


def _cell_labels(row_path, column_path):
    return {"row_label": row_path[-1]["text"] if row_path else None,
            "column_label": column_path[-1]["text"] if column_path else None,
            "row_label_path": row_path, "column_label_path": column_path}
