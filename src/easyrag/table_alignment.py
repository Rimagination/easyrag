"""Verify OCR axes against native PDF text. Never publish pixels alone as located values."""
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
from tempfile import NamedTemporaryFile
from unicodedata import normalize

from .documents import table_pdf_rect
from .pdf_tables import _bbox, _glyph_groups, _rows_in
from .table_axes import _repeat

# Disjoint from native, reconstructed and indexed grid numbers. Fits in JS integers.
BOUND_START = 1 << 48


def _id(data):
    return BOUND_START + int(sha256(data).hexdigest()[:12], 16)


def _directory(home):
    return Path(os.getenv("EASYRAG_AUX_HOME") or home / "page-assist") / "bound"


def save_grid(home, digest, page, grid):
    data = json.dumps([digest, page, grid], sort_keys=True, ensure_ascii=False).encode()
    table = _id(data)
    root = _directory(home)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{table}.json"
    if not target.is_file() or target.read_bytes() != data:
        with NamedTemporaryFile(dir=root, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, target)
    return table


def load_grid(home, payload, table):
    data = (_directory(home) / f"{table}.json").read_bytes()
    if _id(data) != table:
        raise ValueError("Table evidence changed")
    digest, page, grid = json.loads(data)
    if digest != payload["file_sha256"] or page != payload["physical_page"]:
        raise ValueError("Table evidence does not belong to this PDF page")
    return grid


def _norm(s):
    s = normalize("NFKC", s).replace("−", "-")
    return re.sub(r"\s+", "", re.sub(r"[_^]\{(\d+)\}", r"\1", s))


def _numeric(text):
    return re.match(r"^[+−–-]?\d", text.strip())


def _lines(page, native, box):
    """PDFMiner supplies positions. Read the literal in each rectangle with PDFium."""
    with closing(native.get_textpage()) as tp:
        lines = []
        for line in _rows_in(page, tuple(box)):
            parts = []
            for chars in _glyph_groups(line, 6):
                bbox = _bbox(chars)
                text = tp.get_text_bounded(*table_pdf_rect(native, bbox))
                parts.append(dict(text=" ".join(text.split()), bbox=bbox, physical_page=page.page_number))
            if parts:
                lines.append(parts)
    return lines


def _center(label):
    left, _, right, _ = label["bbox"]
    return (left+right)/2


def _body(rows, lines, first):
    """Match rows in order without using the model's inferred vertical spans."""
    width = len(rows[0])
    body = {}
    top = None
    previous = -1
    for i, row in enumerate(rows[first:], first):
        if not all(_numeric(x) for x in row[-2:]):
            continue
        matches = []
        for n, line in enumerate(lines):
            if len(line) not in (width, width-1):
                continue
            line = ([None] if len(line) < width else []) + line
            if all(_norm(a["text"]) == _norm(b) for a, b in zip(line[1:], row[1:])):
                matches.append((n, line))
        if len(matches) != 1 or matches[0][0] <= previous:
            continue
        previous, body[i] = matches[0]
        if top is None:
            top = previous
    return top, body


def _row_labels(rows, body, stub):
    if stub == 1:
        return {i: [line[0]] for i, line in body.items()
                if line[0] and line[0]["text"] and _norm(rows[i][0]) == _norm(line[0]["text"])}
    # A centered code is often emitted one row late by an OCR decoder.
    # Require repeated, complete treatment cycles and one printed code per cycle.
    ids = list(body)
    cycle = _repeat([rows[i][1] for i in ids])
    if not cycle or ids != list(range(ids[0], ids[0]+len(ids))):
        return {}
    paths = {}
    for offset in range(0, len(ids), cycle):
        group = ids[offset:offset+cycle]
        labels = [body[i][0] for i in group if body[i][0]]
        proposed = [_norm(rows[i][0]) for i in group if rows[i][0]]
        if len(labels) != 1 or [_norm(labels[0]["text"])] != proposed:
            continue
        for i in group:
            paths[i] = [labels[0], body[i][1]]
    return paths


def _header_matches(prediction, printed):
    proposed, actual = _norm(prediction), _norm(printed)
    # A middle dot in a compound unit may be a space in the model text.
    # Keep the PDF spelling, and never drop decimal marks or exponents.
    if "/" in printed and "/" in prediction and "·" in printed:
        name, unit = prediction.rsplit("/", 1)
        unit = re.sub(r"(?<=[A-Za-z])\s+(?=[A-Za-z])", "·", unit)
        if _norm(name+"/"+unit) == actual:
            return True
    if not actual or not proposed.startswith(actual):
        return False
    # Some PDFs print a Chinese heading and its translation on separate lines.
    # Do not accept an arbitrary prefix ("A" for "AICc", or "1" for "10").
    suffix = proposed[len(actual):]
    return not suffix or bool(re.search(r"[\u3400-\u9fff]", actual) and re.match("[A-Za-z]", suffix))


def _headers(part, first, stub, lines, centers):
    rows = part["rows"]
    width = len(centers)
    paths = [[] for _ in centers]
    if first not in (1, 2):
        return paths
    bottom = rows[first-1]
    # Match independently by label and position. A row-spanning control
    # column may be absent from the second line of the header.
    for j in range(stub, width):
        if not bottom[j]:
            continue
        candidates = []
        for n, line in enumerate(lines):
            for label in line:
                if not label["text"] or abs(_center(label)-centers[j]) > 14:
                    continue
                if _header_matches(bottom[j], label["text"]):
                    candidates.append(label)
                    continue
                # A one-letter index abbreviation can occupy its own line.
                if any(re.fullmatch(r"\([A-Za-z]\)", _norm(x["text"]))
                       and abs(_center(x)-_center(label)) < 4
                       and _norm(label["text"]+x["text"]) == _norm(bottom[j])
                       for after in lines[n+1:] for x in after):
                    candidates.append(label)
        if len(candidates) == 1:
            paths[j] = candidates
    # A single printed header cannot certify two distinct columns.
    paths = [path if paths.count(path) == 1 else [] for path in paths]
    if first == 2:
        # Resolve each upper label over its actual column span. A repeated
        # leaf such as 'percentage' is not a sufficient label by itself.
        spans = {s["column"]-1: s["column_span"] for s in part["spans"] if s["row"] == 1}
        for j in range(stub, width):
            if not rows[0][j]:
                continue
            end = j + spans.get(j, 1)
            mid = (centers[j]+centers[end-1])/2
            parents = [x for line in lines for x in line if _norm(x["text"]) == _norm(rows[0][j])
                       and abs(_center(x)-mid) < 18]
            if len(parents) == 1:
                for k in range(j, end):
                    if paths[k] and parents[0]["bbox"][3] <= paths[k][0]["bbox"][1]+1:
                        paths[k].insert(0, parents[0])
        paths = [p if len(p) == 2 else [] for p in paths]
    return paths


def _align(part, lines, previous, label):
    rows = part["rows"]
    width = len(rows[0])
    if width < 3:
        return None
    first = next((i for i, row in enumerate(rows) if all(_numeric(x) for x in row[-2:])), None)
    if first is None:
        return None
    stub = 1 if _numeric(rows[first][1]) else 2
    # A standalone control above a repeated site treatment has no site
    # label. Do not assign it a neighbor's treatment, or rotate the cycle.
    start = first
    if stub == 2 and first and rows[first][0] and not rows[first][1]:
        control = [_norm(t) for t in rows[first] if t]
        if sum([_norm(v["text"]) for v in line] == control for line in lines) != 1:
            return None
        start += 1
    top, body = _body(rows, lines, start)
    if len(body) < 2 or len(body) * 2 < len(rows)-first:
        return None
    if stub == 2:
        # A trailing significance panel is outside the repeated treatment
        # cycles. Never skip a missing observation inside the data section.
        end = start + len(body)
        if list(body) != list(range(start, end)) or any(
                row[1] or not all(re.fullmatch(r"\*+|ns", v, re.I) for v in row[2:])
                for row in rows[end:]):
            return None
    row_paths = _row_labels(rows, body, stub)
    if not row_paths:
        return None
    centers = [0]*stub + [median(_center(row[j]) for row in body.values()) for j in range(stub, width)]
    if any(abs(_center(row[j])-centers[j]) > 18 for row in body.values() for j in range(stub, width)):
        return None
    cycle = []
    if stub == 2:
        treatments = [_norm(rows[i][1]) for i in body]
        cycle = treatments[:_repeat(treatments)]
    if first:
        columns = _headers(part, first, stub, lines[:top], centers)
    else:
        if (not previous or previous["stub"] != stub or len(previous["centers"]) != width
                or previous["physical_page"] != part["physical_page"]-1
                or previous["table_label"] != label or previous.get("cycle", []) != cycle
                or any(abs(x-y) > 5 for x, y in zip(centers, previous["centers"]))):
            return None
        columns = previous["column_paths"]
    if not any(columns):
        return None
    grid = dict(source="paddleocr_vl+pdf", physical_page=part["physical_page"], table_label=label,
                header_rows=first, column_paths=columns, row_paths=[row_paths.get(i, []) for i in range(len(rows))],
                rows=[[None]*width for _ in rows], cell_boxes=[[None]*width for _ in rows],
                centers=centers, stub=stub, cycle=cycle, continued=previous is not None)
    for i in row_paths:
        for j in range(stub, width):
            if columns[j]:
                grid["rows"][i][j] = body[i][j]["text"]
                grid["cell_boxes"][i][j] = body[i][j]["bbox"]
    if not first:
        grid.update(header_physical_page=previous["physical_page"], continued_from_physical_page=previous["physical_page"],
                    continuation_method="printed_caption_and_column_centers")
    return grid


def _ruled(page, native, part, label):
    """Check multi-line cells when independent PDF rules delimit the model's grid."""
    from .pdf_tables import merge_edges

    rows = part["rows"]
    height, width = len(rows), len(rows[0])
    top = next((i for i, row in enumerate(rows) if all(_numeric(x) for x in row[-2:])), None)
    if not top or width < 3 or any(s["column_span"] > 1 or s["row"] > top or
                                 s["row"]+s["row_span"]-1 > top for s in part["spans"]):
        return None
    crop = page.crop(tuple(part["bbox"]), strict=False)
    lines = merge_edges(crop.horizontal_edges, 1, 1, 2, 2)
    ys = sorted({e["top"] for e in lines if e["width"] >= crop.width*.55})
    cuts = sorted({e["x0"] for e in merge_edges(crop.vertical_edges, 1, 1, 2, 2)
                   if e["height"] >= crop.height*.55 and crop.bbox[0]+5 < e["x0"] < crop.bbox[2]-5})
    if len(ys) != height+1 or len(cuts) != width-1:
        return None
    xs = [crop.bbox[0], *cuts, crop.bbox[2]]
    columns = [[] for _ in range(width)]
    paths = [[] for _ in rows]
    values = [[None]*width for _ in rows]
    boxes = [[None]*width for _ in rows]
    with closing(native.get_textpage()) as text:
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                if not value or (i < top and not j):
                    continue
                box = [xs[j]+.5, ys[i]+.5, xs[j+1]-.5, ys[i+1]-.5]
                actual = " ".join(text.get_text_bounded(*table_pdf_rect(native, box)).split())
                if not actual or _norm(actual) != _norm(value):
                    continue
                ref = dict(text=actual, bbox=box, physical_page=page.page_number)
                if i < top:
                    columns[j].append(ref)
                elif j == 0:
                    paths[i] = [ref]
                elif paths[i] and len(columns[j]) == top:
                    values[i][j], boxes[i][j] = actual, box
    if not any(any(line) for line in values):
        return None
    return dict(source="paddleocr_vl+pdf", physical_page=page.page_number, table_label=label,
                header_rows=top, column_paths=columns, row_paths=paths, rows=values,
                cell_boxes=boxes, centers=[(a+b)/2 for a, b in zip(xs, xs[1:])], stub=1)


def align(index, doc_id, digest, parts, label):
    import pdfplumber
    import pypdfium2 as pdfium

    with index.connect() as db:
        doc = db.execute("SELECT path,file_sha256 FROM documents WHERE id=?", (doc_id,)).fetchone()
    if not doc or doc["file_sha256"] != digest:
        raise ValueError("Document changed")
    numbers = [p["physical_page"] for p in parts]
    grids = []
    with pdfplumber.open(doc["path"], pages=numbers, unicode_norm="NFKC") as pdf, closing(
            pdfium.PdfDocument(doc["path"])) as original:
        for page, part in zip(pdf.pages, parts, strict=True):
            with closing(original[page.page_number-1]) as native:
                ruled = _ruled(page, native, part, label)
                if not ruled:
                    lines = _lines(page, native, part["bbox"])
                    ruled = _align(part, lines, grids[-1] if grids else None, label)
            grids.append(ruled)
    return grids
