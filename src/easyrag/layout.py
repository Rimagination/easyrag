"""Use a DoclingDocument JSON export without requiring a second model runtime."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .documents import Block, Document, _pdf_labels, _push_heading, split_text


def load_layouts(root: Path | None) -> dict[int, Path]:
    if root is None:
        return {}
    if not root.is_dir():
        raise ValueError(f"Docling export folder is unavailable: {root}")
    layouts = {}
    for path in sorted(root.rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data.get("schema_name") != "DoclingDocument":
            continue
        origin = data.get("origin") or {}
        if origin.get("mimetype") == "application/pdf" and isinstance(origin.get("binary_hash"), int):
            layouts[origin["binary_hash"]] = path
    return layouts


def export_for(layouts: dict[int, Path], sha256: str | None) -> Path | None:
    return layouts.get(int(sha256[-16:], 16)) if sha256 else None


def _box(box: dict | None, height: float) -> list[float] | None:
    if not box:
        return None
    l, t, r, b = (float(box[key]) for key in ("l", "t", "r", "b"))
    if box.get("coord_origin") == "BOTTOMLEFT":
        t, b = height - t, height - b
    return [min(l, r), min(t, b), max(l, r), max(t, b)]


def parse_layout(path: Path, source: Path, sha256: str) -> Document:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("origin", {}).get("binary_hash") != int(sha256[-16:], 16):
        raise ValueError("Docling export belongs to a different PDF")
    pages = data.get("pages") or {}
    if not isinstance(pages, dict) or not pages:
        raise ValueError("Docling export has no page geometry")
    labels = _pdf_labels(source)
    footer_labels = {}
    for node in data.get("texts", []):
        label = node.get("text", "").strip()
        if node.get("label") == "page_footer" and re.fullmatch(r"(?:[0-9]{1,5}|[IVXLCDMivxlcdm]{1,9})", label):
            for prov in node.get("prov", []):
                footer_labels.setdefault(prov.get("page_no"), set()).add(label)
    for page, labels_found in footer_labels.items():
        if len(labels_found) == 1:
            labels.setdefault(page, labels_found.pop())
    blocks = []
    indexed_pages = set()
    levels = {}

    def collect(node, value, kind, table=None):
        if not node.get("prov") or not value.strip():
            return
        for prov in node["prov"]:
            page = prov.get("page_no")
            geometry = pages.get(str(page), {}).get("size")
            if not geometry:
                continue
            size = [float(geometry["width"]), float(geometry["height"])]
            bbox = _box(prov.get("bbox"), size[1])
            span = prov.get("charspan")
            quote = value
            if kind != "table" and isinstance(span, list) and len(span) == 2 and span[1] > span[0]:
                quote = value[slice(*span)]
                if not quote.strip() and len(node["prov"]) == 1:
                    quote = value
            for fragment in split_text(quote, 1600 if kind == "table" else 980):
                blocks.append(Block(fragment, kind, page, labels.get(page), None, bbox, size,
                                    node.get("self_ref"), parser="docling", table=table))
                indexed_pages.add(page)

    for node in data.get("texts", []):
        label = node.get("label")
        text = node.get("text", "")
        if node.get("content_layer") == "furniture" or not text:
            continue
        if label in {"title", "section_header"}:
            level = node.get("level")
            levels[node.get("self_ref")] = level if isinstance(level, int) and level >= 1 else 1
        collect(node, text, ({"title": "heading", "section_header": "heading",
                               "caption": "caption"}.get(label, "text")))

    for node in data.get("tables", []):
        content = node.get("data", {})
        grid = content.get("grid", [])
        refs = [item.get("$ref", "") for item in node.get("captions", [])]
        caption = " ".join(text["text"] for text in data.get("texts", [])
                           if text.get("self_ref") in refs and text.get("text"))
        rows = [" | ".join(str(cell.get("text", "")) for cell in row) for row in grid]
        cells = [{key: cell[key] for key in (
            "text", "bbox", "row_span", "col_span", "start_row_offset_idx", "start_col_offset_idx",
            "column_header", "row_header",
        ) if key in cell} for cell in content.get("table_cells", [])]
        collect(node, (caption + "\n" if caption else "") + "\n".join(rows), "table", cells)
    count = max(map(int, pages))
    blocks.sort(key=lambda block: (block.page or 0, block.bbox[1] if block.bbox else 0))
    path, section_path = [], ()
    for block in blocks:
        if block.kind == "heading":
            section_path = _push_heading(path, levels.get(block.location, 1), block.text)
        block.section_path = section_path
        block.section = section_path[-1] if section_path else None
    return Document(blocks, count, sorted(set(range(1, count+1)) - indexed_pages))
