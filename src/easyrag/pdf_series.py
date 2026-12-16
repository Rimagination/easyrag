"""Reconstruct tabulated month series and verify their physical page breaks."""

import re
from collections import Counter
from contextlib import closing
from statistics import median
import unicodedata

from .pdf_tables import (
    _bbox, _cells, _label, _page_captions, _rows_in, _tabbed_parts, _text, _visible_glyphs,
    is_continuation, table_caption, table_key,
)


_CHINESE_MONTHS = dict(zip(
    ("一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "十一", "十二"),
    range(1, 13), strict=True,
))
_NUMBER = re.compile(r"[−+\-]?\d+(?:[.．]\d+)?%?")


def _compact(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or ""))


def month_number(text):
    label = _compact(text)
    if not label.endswith("月"):
        return None
    name = label[:-1]
    if name.isdecimal():
        value = int(name)
        return value if 1 <= value <= 12 else None
    return _CHINESE_MONTHS.get(name)


def _number_glyphs(glyphs):
    ordered = sorted(glyphs, key=lambda glyph: glyph["x0"])
    text = _compact("".join(glyph["text"] for glyph in ordered))
    if _NUMBER.fullmatch(text):
        return text
    return None


def _anchors(lines):
    rows = []
    for line in lines:
        parts = _tabbed_parts(line)
        for i, leading in enumerate(parts[:2]):
            if i and any(char["text"].isalnum() for char in parts[0]):
                break
            if month := month_number(_text(leading)):
                rows.append((month, leading, parts[i + 1:]))
                break
    return sorted(rows, key=lambda item: _bbox(item[1])[1])


def _center(box):
    return (box[0] + box[2]) / 2


def _ordinal_columns(rows):
    complete = [[_bbox(stub), *map(_bbox, values)] for _, stub, values in rows
                if len(values) >= 2 and all(_number_glyphs(value) for value in values)]
    if len(complete) < 3:
        return None
    width, support = Counter(map(len, complete)).most_common(1)[0]
    if support < 3 or support * 2 < len(rows):
        return None
    reference = [boxes for boxes in complete if len(boxes) == width]
    centers = [median(_center(box) for box in col) for col in zip(*reference, strict=True)]
    if any(b - a < 18 for a, b in zip(centers, centers[1:])):
        return None
    if any(abs(_center(box) - center) > 10 for row in reference for box, center in zip(row, centers, strict=True)):
        return None
    return centers


def _cuts(centers):
    return [(a + b) / 2 for a, b in zip(centers, centers[1:])]


def _leaf(glyphs, center):
    text = _text(glyphs)
    if not text:
        return None
    tight = [glyph for glyph in glyphs if abs((glyph["x0"] + glyph["x1"]) / 2 - center) <= 14]
    if number := _number_glyphs(tight):
        return _label(number, _bbox(tight))
    normalized = re.sub(r"\s+(?=[\u3400-\u9fff])", "", text)
    normalized = re.sub(r"(?<=[\u3400-\u9fff])\s+", "", normalized)
    if not re.search(r"[\u3400-\u9fff]", normalized) or len(normalized) > 25:
        return None
    label = _label(normalized.replace("勻", "匀"), _bbox(glyphs))
    if label["text"] != normalized:
        label["printed_text"] = normalized
    return label


def _month_head(page):
    end = page.bbox[3]
    lines = _rows_in(page, (page.bbox[0], end - page.height * .5, page.bbox[2], end))
    all_rows = _anchors(lines)
    captions = _page_captions(page)
    if len(all_rows) < 3 or not captions:
        return None
    last_caption = captions[-1]
    rows = [row for row in all_rows if _bbox(row[1])[1] > last_caption["bottom"]]
    if len(rows) < 3 or _bbox(rows[-1][1])[3] < end - page.height * .15:
        return None
    if any(b[0] <= a[0] for a, b in zip(rows, rows[1:])) or rows[-1][0] - rows[-2][0] != 1:
        return None
    if not (centers := _ordinal_columns(rows)):
        return None
    upper = last_caption["bottom"]
    lower = _bbox(rows[0][1])[1] - 4
    for original in lines:
        box = _bbox(original)
        if not box or not upper + 13 <= box[1] < lower:
            continue
        projected = _cells(_visible_glyphs(original), _cuts(centers))
        stub = _compact(_text(projected[0]))
        if stub.endswith("月") and len(stub) <= 5 and sum(
            _number_glyphs(cell) is not None for cell in projected[1:]) >= max(2, len(centers) - 2):
            lower = box[1] - 4
            break
    if not 5 <= lower - upper <= 115:
        return None
    upper = max(upper, lower - 58)
    heading_glyphs = _visible_glyphs([char for glyphs in lines for char in glyphs
                                     if upper <= char["top"] and char["bottom"] <= lower])
    headers = [_leaf(part, center) for part, center in zip(_cells(heading_glyphs, _cuts(centers)), centers, strict=True)]
    if not all(headers[1:]) or len({header["text"] for header in headers[1:]}) != len(centers) - 1:
        return None
    match = table_caption(last_caption["text"])
    key = table_key(match)
    extra = re.match(r"\s+(\d{1,2})\s+(?=[^\W\d_])", match.string[match.end():])
    if extra and "-" in key and any(
        other is not last_caption and 0 < last_caption["top"] - other["top"] <= 25
        and table_key(sibling) == key and (digits := re.match(r"\s+(\d{1,2})\s+(?=[^\W\d_])",
                                                              sibling.string[sibling.end():]))
        and digits[1] == extra[1] for other in captions if (sibling := table_caption(other["text"]))
    ):
        key += extra[1]
    return last_caption, key, rows[-1][0], centers, headers


def _project_columns(old, rows, offset):
    new = _ordinal_columns(rows)
    if not new or len(old) != len(new):
        return [center + offset for center in old]
    scale = (new[-1] - new[0]) / (old[-1] - old[0])
    if not .92 <= scale <= 1.08 or abs(new[0] - old[0] - offset) > 5:
        return None
    if any(abs(a - (new[0] + (b - old[0]) * scale)) > 8 for a, b in zip(new, old, strict=True)):
        return None
    return new


def _first_glyph_shape(pdf_page, rect):
    """Return the silhouette of the first printed glyph in a tight label crop."""
    import numpy as np

    width, height = pdf_page.get_size()
    x0, y0, x1, y1 = rect
    if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
        return set()
    with closing(pdf_page.render(scale=6, crop=(x0, height - y1, width - x1, y0))) as bitmap:
        pixels = bitmap.to_numpy()
        gray = pixels.mean(axis=2) if pixels.ndim == 3 else pixels
        ink = gray < 155
    if ink.size == 0:
        return set()
    ink[ink.mean(axis=1) > .48] = False
    active = np.flatnonzero(np.any(ink, axis=0))
    runs = np.split(active, np.flatnonzero(np.diff(active) > 3) + 1)
    first = next((run for run in runs if len(run) >= 10), None)
    if first is None:
        return set()
    glyph = ink[:, first[0]:first[-1] + 1]
    vertical = np.flatnonzero(np.any(glyph, axis=1))
    if len(vertical) < 10:
        return set()
    glyph = glyph[vertical[0]:vertical[-1] + 1]
    y = np.floor((np.arange(36) + .5) * glyph.shape[0] / 36).astype(int)
    x = np.floor((np.arange(36) + .5) * glyph.shape[1] / 36).astype(int)
    shape = set(zip(*np.nonzero(glyph[np.ix_(y, x)]), strict=True))
    return shape if 50 <= len(shape) <= 700 else set()


def _shape_similarity(a, b):
    if not a or not b:
        return 0.0
    return max(len(a & shifted) / len(a | shifted) for dx in range(-2, 3) for dy in range(-2, 3)
               if (shifted := {(x + dx, y + dy) for x, y in b}))


def _verified_month_gap(path, page, rows, lines, center):
    """Independently verify an unreadable 十 before a readable month suffix."""
    import pypdfium2

    spans = [(left, right) for left, right in zip(rows, rows[1:])
             if left[0] == 10 and right[0] == 12
             and _compact(_text(left[1])).startswith("十") and _compact(_text(right[1])).startswith("十")]
    if len(spans) != 1 or not path:
        return None
    left, right = spans[0]
    y0, y1 = (_bbox(row[1])[1] for row in (left, right))
    if not 22 <= y1 - y0 <= 54:
        return None
    expected = "十一月"
    uncertain = []
    for line in lines:
        parts = _tabbed_parts(line)
        if not parts:
            continue
        b = _bbox(parts[0])
        if abs(b[1] - (y0 + y1) / 2) > 4 or abs(_center(b) - center) > 6:
            continue
        text = _compact(_text(parts[0]))
        if re.fullmatch(r"[^\u3400-\u9fff]{1,4}" + re.escape(expected[1:]), text):
            uncertain.append((parts, text))
    if len(uncertain) != 1:
        return None
    parts, printed = uncertain[0]
    stubs = left[1], parts[0], right[1]
    fonts = [{char["fontname"] for char in stub if char["text"].strip()} for stub in stubs]
    if not set.intersection(*fonts):
        return None
    boxes = [_bbox(stub) for stub in stubs]
    x0, x1 = min(b[0] for b in boxes) - 10, max(b[2] for b in boxes) + 8
    try:
        with pypdfium2.PdfDocument(path) as document, closing(document[page.page_number - 1]) as original:
            shapes = [_first_glyph_shape(original, (x0, b[1] - 3.5, x1, b[3] + 3.5)) for b in boxes]
    except (OSError, ValueError, pypdfium2.PdfiumError):
        return None
    before, target, after = shapes
    if (_shape_similarity(before, after) < .75 or min(_shape_similarity(target, peer) for peer in (before, after)) < .72):
        return None
    return (left[0] + 1, parts[0], parts[1:]), expected, printed


def continued_month_series(previous, page, path=None):
    if not any(char["text"] == "\ue5ce" for char in page.chars):
        return None
    if not (head := _month_head(previous)):
        return None
    caption, key, last, centers, headers = head
    match = table_caption(caption["text"])
    cap = next((line["top"] for line in _page_captions(page)
                if not is_continuation(line["text"]) and table_key(table_caption(line["text"])) != key), page.bbox[3])
    limit = min(cap, page.bbox[1] + .33 * page.height)
    lines = _rows_in(page, (page.bbox[0], page.bbox[1], page.bbox[2], limit))
    rows = _anchors(lines)
    if len(rows) < 2 or rows[0][0] != last + 1 or rows[1][0] - rows[0][0] > 2:
        return None
    if any(a[0] >= b[0] for a, b in zip(rows, rows[1:])):
        return None
    offset = median(_center(_bbox(stub)) - centers[0] for _, stub, _ in rows)
    if abs(offset) > 32 or any(abs(_center(_bbox(stub)) - centers[0] - offset) > 6 for _, stub, _ in rows):
        return None
    if not (shifted := _project_columns(centers, rows, offset)):
        return None
    verified = _verified_month_gap(path, page, rows, lines, shifted[0])
    if verified:
        rows = sorted([*rows, verified[0]], key=lambda item: _bbox(item[1])[1])
    cuts = _cuts(shifted)
    result, boxes, paths = [], [], []
    glyphs = _visible_glyphs([char for line in lines for char in line])
    for _, stub, value_parts in rows:
        box = _bbox(stub)
        y = (box[1] + box[3]) / 2
        body = [char for char in glyphs if abs((char["top"] + char["bottom"]) / 2 - y) <= 7
                and shifted[0] - 26 <= char["x0"] <= shifted[-1] + 24]
        cells = _cells(body, cuts)
        values = [_number_glyphs(part) for part in cells[1:]]
        if sum(value is not None for value in values) < max(2, len(values) - 1):
            continue
        if any(abs(_center(_bbox(part)) - center) > 10
               for part, value, center in zip(cells[1:], values, shifted[1:], strict=True) if value):
            continue
        if len(value_parts) > len(values):
            continue
        restored = verified and stub is verified[0][1]
        label = verified[1] if restored else _compact(_text(stub))
        result.append([label, *values])
        boxes.append([box, *[_bbox(part) if value else None for part, value in zip(cells[1:], values, strict=True)]])
        row_label = _label(label, box)
        if restored:
            row_label.update(printed_text=verified[2], label_verification="matching_printed_glyph")
        paths.append([row_label])
    if len(result) < 2:
        return None
    visible = [box for row in boxes for box in row if box]
    original = [min(b[0] for b in visible), min(b[1] for b in visible),
                max(b[2] for b in visible), max(b[3] for b in visible)]
    head_page = previous.page_number
    label = match[0]
    if key != table_key(match):
        label += key.removeprefix(table_key(match))
    return {"table_label": label, "table_key": key, "caption": caption["text"], "continued": True,
            "continuation_status": "linked", "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": "consecutive_months_and_aligned_printed_columns", "header_physical_page": head_page,
            "continued_from_physical_page": head_page, "caption_physical_page": head_page, "bbox": original,
            "bbox_origin": "top-left", "header_rows": 0, "rows": result, "cell_boxes": boxes, "row_paths": paths,
            "column_paths": [[{**label, "physical_page": head_page}] if label else [] for label in headers],
            "source": "pdf-tabbed-month-series"}
