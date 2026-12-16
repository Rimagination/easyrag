"""Read repeated table column and row groups from their printed page geometry."""

import re
import unicodedata
from statistics import median

from .pdf_tables import (
    _bbox, _glyph_groups, _label, _MEASURE, _page_captions, _rows_in, _text,
    _visible_glyphs, is_continuation, table_caption, table_key,
)


def _key(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or "")).casefold()


def _xy(part):
    box = part["bbox"]
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _lines(page, top, bottom, gap=9):
    if top >= bottom:
        return []
    lines = []
    for raw in _rows_in(page, (page.bbox[0], top, page.bbox[2], bottom)):
        parts = [_label(value, _bbox(group)) for group in _glyph_groups(_visible_glyphs(raw), gap)
                 if (value := _text(group))]
        if parts:
            lines.append(parts)
    return sorted(lines, key=lambda parts: min(p["bbox"][1] for p in parts))


def _is_value(part):
    return part["text"] in {"-", "–", "—", "/", "NA", "ND"} or bool(_MEASURE.fullmatch(part["text"]))


def _collinear(expected, printed, *, tolerance=8):
    return len(expected) == len(printed) and all(abs(a - _xy(b)[0]) <= tolerance
                                                for a, b in zip(expected, printed, strict=True))


def _numbered_parent(label):
    plain = re.split(r"\s*[:：]", label["text"], maxsplit=1)[0].strip()
    return {**label, "text": plain} if re.fullmatch(r"(?:[\u3400-\u9fff]{1,12}|[A-Za-z]{2,24})\s*[A-Za-z]?\d+", plain) else None


def _group_schema(page):
    captions = _page_captions(page)
    for caption in reversed(captions):
        if caption["top"] < page.height * .28 or is_continuation(caption["text"]):
            continue
        match = table_caption(caption["text"])
        key = table_key(match)
        after = min((item["top"] for item in captions if item["top"] > caption["top"] + 16
                     and table_key(table_caption(item["text"])) != key), default=page.height)
        lines = _lines(page, caption["bottom"], min(after, caption["bottom"] + 110))
        for i, band in enumerate(lines):
            parents = [_numbered_parent(label) for label in band]
            if not 2 <= len(parents) <= 8 or not all(parents):
                continue
            for j, leaves in enumerate(lines[i + 1:i + 5], start=i + 1):
                size, rest = divmod(len(leaves), len(parents))
                if rest or not 2 <= size <= 5:
                    continue
                names = [_key(label["text"]) for label in leaves]
                if len(set(names[:size])) != size or names != names[:size] * len(parents):
                    continue
                if not all(p["bbox"][0] - 4 <= _xy(leaf)[0] <= p["bbox"][2] + 4
                           for p, leaf in zip((p for p in parents for _ in range(size)), leaves, strict=True)):
                    continue
                stub = next((row for row in lines[i + 1:j] if len(row) == 2
                             and row[-1]["bbox"][2] + 6 < leaves[0]["bbox"][0]), None)
                if stub is None:
                    continue
                centers = [_xy(label)[0] for label in (*stub, *leaves)]
                columns = [[label] for label in stub] + [
                    [parents[k // size], leaf] for k, leaf in enumerate(leaves)]
                return caption, key, centers, columns, max(label["bbox"][3] for label in leaves)
    return None


def _group_records(page, centers, top, bottom, *, first=False):
    """Read measured lines and any group identifier printed in the left stub."""
    rows, identifiers = [], []
    width = len(centers) - 2
    for parts in _lines(page, top, bottom):
        # Group identifiers can be set on a separate baseline or in the row.
        left = parts[0]
        if abs(_xy(left)[0] - centers[0]) <= 7 and re.fullmatch(r"[a-zA-Z]|\d{1,3}", left["text"]):
            identifiers.append({**left, "physical_page": page.page_number})
            parts = parts[1:]
        if len(parts) != width + 1 or not all(_is_value(part) for part in parts[1:]) or _is_value(parts[0]):
            continue
        if not _collinear(centers[1:], parts):
            continue
        y = _xy(parts[0])[1]
        if not rows and not first and y > page.height * .19:
            return [], []
        if rows and y - _xy(rows[-1][0])[1] > 29:
            break
        rows.append(parts)
    return rows, identifiers


def _group_paths(pages_of_rows, identifiers):
    flattened = [(page, row) for page, rows in pages_of_rows for row in rows]
    stubs = [_key(row[0]["text"]) for _, row in flattened]
    if not stubs:
        return {}
    length = next((i for i in range(2, min(len(stubs), 9)) if stubs[i] == stubs[0]), 0)
    if not length or len(stubs) < 2 * length or len(set(stubs[:length])) != length:
        return {}
    if any(name != stubs[i % length] for i, name in enumerate(stubs)):
        return {}
    batches = []
    all_tokens = [item for labels in identifiers.values() for item in labels]
    for start in range(0, len(flattened), length):
        batch = flattened[start:start + length]
        labels = []
        for number in {number for number, _ in batch}:
            y = [_xy(row[0])[1] for p, row in batch if p == number]
            labels.extend(label for label in identifiers[number] if min(y) - 5 <= _xy(label)[1] <= max(y) + 5)
        batches.append((batch, labels))
    confirmed = [labels[0] for _, labels in batches if len(labels) == 1]
    if len(confirmed) < 2 or len(confirmed) != len({label["text"] for label in confirmed}):
        return {}
    if any(sum(label is item for _, labels in batches for label in labels) > 1 for item in all_tokens):
        return {}
    proven = {}
    for batch, labels in batches:
        if len(labels) == 1:
            for page, row in batch:
                proven[(page, row[0]["bbox"][1])] = [labels[0], row[0]]
    return proven


def continued_group_grid(pages):
    """Follow an ordered, ruled-by-position sequence from a hierarchical header."""
    if len(pages) < 2 or sum(len(row) >= 5 and all(_is_value(part) for part in row[-4:])
                            for row in _lines(pages[-1], pages[-1].bbox[1], pages[-1].height * .22)) < 2:
        return None
    for start in range(len(pages) - 2, -1, -1):
        anchor = pages[start]
        schema = _group_schema(anchor)
        if not schema:
            continue
        caption, key, centers, columns, bottom = schema
        spans, all_ids = [], {}
        for page in pages[start:]:
            first = page is anchor
            top = bottom if first else page.bbox[1]
            another_caption = next((cap["top"] for cap in _page_captions(page) if cap["top"] > top
                                    and table_key(table_caption(cap["text"])) != key), page.height)
            rows, ids = _group_records(page, centers, top, another_caption, first=first)
            if not rows or abs(page.width - anchor.width) > 2:
                break
            spans.append((page.page_number, rows))
            all_ids[page.page_number] = ids
            if page is not pages[-1] and rows[-1][0]["bbox"][3] < page.height * .83:
                break
        target = pages[-1].page_number
        if not spans or spans[-1][0] != target:
            continue
        paths = _group_paths(spans, all_ids)
        records = [(row, paths[(target, row[0]["bbox"][1])]) for row in spans[-1][1]
                   if (target, row[0]["bbox"][1]) in paths]
        if not records:
            continue
        # Inherited group labels can have an earlier physical page. The value
        # and its row position stay on the target page.
        rows = [[path[0]["text"], *(part["text"] for part in row)] for row, path in records]
        boxes = [[path[0]["bbox"] if path[0]["physical_page"] == target else None,
                  *(part["bbox"] for part in row)] for row, path in records]
        visible = [box for row in boxes for box in row if box]
        return {"table_label": table_caption(caption["text"])[0], "table_key": key,
                "caption": caption["text"], "continued": True,
                "continuation_status": "linked", "continuation_method": "adjacent_pdf_geometry",
                "continuation_basis": "repeated_row_groups_and_aligned_column_leaves",
                "header_physical_page": anchor.page_number, "continued_from_physical_page": target - 1,
                "caption_physical_page": anchor.page_number,
                "bbox": [min(b[0] for b in visible), min(b[1] for b in visible),
                         max(b[2] for b in visible), max(b[3] for b in visible)],
                "bbox_origin": "top-left", "header_rows": 0, "rows": rows, "cell_boxes": boxes,
                "row_paths": [path for _, path in records],
                "column_paths": [[{**label, "physical_page": anchor.page_number} for label in col] for col in columns],
                "source": "pdf-repeated-groups"}
    return None


def _staggered_panel(page, top, bottom):
    lines = _lines(page, top, bottom, gap=12)
    body = []
    first = None
    centers = None
    for i, (left, values) in enumerate(zip(lines, lines[1:])):
        if len(left) != 1 or not 3 <= len(values) <= 16 or not all(_is_value(part) for part in values):
            continue
        stub = left[0]
        x, y = _xy(stub)
        gap = _xy(values[0])[1] - y
        if (not 2 <= gap <= 11 or stub["bbox"][2] + 16 >= values[0]["bbox"][0]
                or not re.search(r"[\u3400-\u9fffA-Za-z]{2,}", stub["text"]) or _is_value(stub)):
            continue
        if centers is None:
            first = i
            centers = [_xy(part)[0] for part in values]
        if not _collinear(centers, values, tolerance=6):
            break
        if body and (y - _xy(body[-1][0])[1] > 28 or abs(stub["bbox"][0] - body[-1][0]["bbox"][0]) > 3):
            break
        body.append([stub, *values])
    if len(body) < 3 or first is None:
        return None
    if len({_key(row[0]["text"]) for row in body}) != len(body):
        return None
    header_zone = lines[:first]
    headers = []
    for center in centers:
        candidates = [part for row in header_zone[-8:] for part in row
                      if abs(_xy(part)[0] - center) <= 11 and part["bbox"][2] - part["bbox"][0] <= 46]
        if not candidates:
            return None
        headers.append(max(candidates, key=lambda part: _xy(part)[1]))
    if len({_key(part["text"]) for part in headers}) != len(centers):
        return None
    stub_headers = [part for row in header_zone[-8:] for part in row if part["bbox"][2] < centers[0] - 26
                    and abs(part["bbox"][0] - body[0][0]["bbox"][0]) <= 4]
    if not stub_headers:
        return None
    return [stub_headers[-1], *headers], centers, body


def continued_staggered_grid(previous, page):
    """Read a label and its numeric cells when their baselines do not coincide."""
    markers = [line for line in page.extract_text_lines(return_chars=False)
               if line["top"] < page.height * .2 and re.fullmatch(r"(?:续\s*表|continued)", line["text"].strip(), re.I)]
    if not markers:
        return None
    captions = _page_captions(previous)
    if not captions or captions[-1]["top"] < previous.height * .38:
        return None
    caption = captions[-1]
    match = table_caption(caption["text"])
    old = _staggered_panel(previous, caption["bottom"], previous.height)
    if old is None or old[2][-1][0]["bbox"][3] < .82 * previous.height:
        return None
    top = markers[0]["bottom"]
    limit = next((item["top"] for item in _page_captions(page) if item["top"] > top), page.height)
    new = _staggered_panel(page, top, limit)
    if new is None or [_key(h["text"]) for h in old[0]] != [_key(h["text"]) for h in new[0]]:
        return None
    offsets = [b - a for a, b in zip(old[1], new[1], strict=True)]
    shift = median(offsets)
    if abs(shift) > 30 or any(abs(offset - shift) > 4 for offset in offsets):
        return None
    headers, _, body = new
    if body[0][0]["bbox"][1] > .24 * page.height:
        return None
    if {_key(row[0]["text"]) for row in old[2]} & {_key(row[0]["text"]) for row in body}:
        return None
    rows = [[label["text"] for label in row] for row in body]
    boxes = [[label["bbox"] for label in row] for row in body]
    visible = [box for row in boxes for box in row]
    return {"table_label": match[0], "table_key": table_key(match), "caption": caption["text"], "continued": True,
            "continuation_status": "linked", "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": "printed_continuation_and_repeated_staggered_headers",
            "header_physical_page": page.page_number, "continued_from_physical_page": previous.page_number,
            "caption_physical_page": previous.page_number,
            "bbox": [min(b[0] for b in visible), min(b[1] for b in visible),
                     max(b[2] for b in visible), max(b[3] for b in visible)],
            "bbox_origin": "top-left", "header_rows": 0, "rows": rows, "cell_boxes": boxes,
            "row_paths": [[row[0]] for row in body], "column_paths": [[label] for label in headers],
            "source": "pdf-staggered-repeated-header"}


def _wide_numeric_rows(lines, centers=None, *, stub_tolerance=13):
    rows = []
    for row in lines:
        if len(row) < 5 or _is_value(row[0]) or not all(_is_value(part) for part in row[1:]):
            continue
        if centers is None:
            centers = [_xy(part)[0] for part in row]
        if (abs(centers[0] - _xy(row[0])[0]) > stub_tolerance or
                not _collinear(centers[1:], row[1:], tolerance=13)):
            if rows:
                break
            continue
        if rows and _xy(row[0])[1] - _xy(rows[-1][0])[1] > 65:
            break
        rows.append(row)
    return centers, rows


def _split_printed_terms(page, label):
    left, top, right, bottom = label["bbox"]
    parts = [[]]
    chars = [char for row in _rows_in(page, (left - .5, top - .5, right + .5, bottom + .5)) for char in row]
    for glyph in sorted(chars, key=lambda char: char["x0"]):
        if glyph["text"] == "/":
            parts.append([])
        elif glyph["text"] not in "() ":
            parts[-1].append(glyph)
    return [_label(text, _bbox(part)) for part in parts if (text := _text(part))]


def _wide_headers(previous, lines, centers):
    for upper, lower in reversed(list(zip(lines, lines[1:]))):
        if len(upper) == len(lower) == len(centers) and all(
            re.fullmatch(r"\d{1,2}[./-]\d{1,2}[./-]\d{4}", item["text"]) for item in upper[1:-1]
        ) and all(re.fullmatch(r"[A-Z]", item["text"]) for item in lower[1:-1]):
            if _collinear(centers, upper, tolerance=30) and _collinear(centers, lower, tolerance=30):
                return [[upper[0]], *[[_label(
                    a["text"] + " " + b["text"] if i < len(upper) - 1 else a["text"],
                    [min(a["bbox"][0], b["bbox"][0]), a["bbox"][1], max(a["bbox"][2], b["bbox"][2]), b["bbox"][3]],
                )] for i, (a, b) in enumerate(zip(upper[1:], lower[1:], strict=True), 1)]], "dated_parameter_rows"
        if len(upper) != len(lower) + 1 or not 2 <= len(lower) <= 6:
            continue
        terms = [_split_printed_terms(previous, item) for item in lower]
        if any(not 2 <= len(labels) <= 4 for labels in terms):
            continue
        names = tuple(_key(item["text"]) for item in terms[0])
        if (len(set(names)) != len(names) or any(tuple(_key(item["text"]) for item in group) != names for group in terms)
                or len(centers) != 1 + sum(map(len, terms))):
            continue
        # The slash labels describe all fields of a single printed group.
        step = len(names)
        for i, (parent, leaf) in enumerate(zip(upper[1:], lower, strict=True)):
            group = centers[1 + step * i:1 + step * (i + 1)]
            if not min(group) - 12 <= _xy(parent)[0] <= max(group) + 12 or abs(_xy(leaf)[0] - median(group)) > 15:
                break
        else:
            return [[upper[0]], *[[parent, leaf] for parent, group in zip(upper[1:], terms, strict=True)
                                  for leaf in group]], "repeated_statistic_panel"
    return None


def _row_keys(rows):
    return [_key(row[0]["text"]) for row in rows]


def _row_heading(lines, start, stop, first_value_center, number):
    labels = [row[0] for row in lines if len(row) == 1 and start < _xy(row[0])[1] < stop
              and row[0]["bbox"][2] < first_value_center - 15]
    if not labels or len(labels) > 2:
        return None
    value = " ".join(item["text"] for item in labels)
    if not re.fullmatch(r"[A-Za-z]+(?:[- ]+[A-Za-z]+){1,6}", value):
        return None
    return {"text": value, "physical_page": number,
            "bbox": [min(item["bbox"][0] for item in labels), labels[0]["bbox"][1],
                     max(item["bbox"][2] for item in labels), labels[-1]["bbox"][3]]}


def _statistic_tail(previous, page, before, after, centers, first, parent):
    keys = _row_keys(first)
    _, second = _wide_numeric_rows([line for line in before if _xy(line[0])[1] > _xy(first[-1][0])[1]], centers)
    _, leading = _wide_numeric_rows(after, centers)
    if not leading or (second or first)[-1][0]["bbox"][3] < previous.height * .68:
        return []
    if second:
        heading = _row_heading(before, _xy(first[-1][0])[1], _xy(second[0][0])[1], centers[1], previous.page_number)
        second_keys = _row_keys(second)
        if heading and len(second_keys) < len(keys) and keys == second_keys + _row_keys(leading):
            return [(heading, row) for row in leading]
        return []
    _, trailing = _wide_numeric_rows([line for line in after if _xy(line[0])[1] > _xy(leading[-1][0])[1]], centers)
    if trailing:
        heading = _row_heading(after, _xy(leading[-1][0])[1], _xy(trailing[0][0])[1], centers[1], page.page_number)
        complete_keys = keys + _row_keys(leading)
        if heading and len(set(complete_keys)) == len(complete_keys) and complete_keys == _row_keys(trailing):
            return [(parent, row) for row in leading] + [(heading, row) for row in trailing]
        return []
    heading = _row_heading(before, _xy(first[-1][0])[1], previous.height * .88, centers[1], previous.page_number)
    if heading and keys == _row_keys(leading):
        return [(heading, row) for row in leading]
    return []


def _parameter_rows(lines, centers):
    _, rows = _wide_numeric_rows(lines, centers, stub_tolerance=25)
    records = []
    for row in rows:
        label = row[0]
        key = _key(label["text"])
        if re.fullmatch(r"[a-z]=[+-]?\d+(?:\.\d+)?", key):
            # A printed subscript can have its own baseline in the PDF.
            x0, top, _, bottom = label["bbox"]
            subscripts = [line[0] for line in lines if len(line) == 1 and
                          re.fullmatch(r"[a-z]", line[0]["text"], re.I) and
                          x0 < _xy(line[0])[0] < x0 + 15 and 0 < line[0]["bbox"][1] - top < 8 and
                          line[0]["bbox"][3] <= bottom + 6]
            if len(subscripts) == 1:
                glyph = subscripts[0]
                name, value = label["text"].split("=", 1)
                label = _label(name.rstrip() + glyph["text"] + " = " + value.strip(),
                               [x0, top, label["bbox"][2], max(bottom, glyph["bbox"][3])])
                row = [label, *row[1:]]
                key = _key(label["text"])
        if not re.fullmatch(r"[a-z]{1,12}=[+-]?\d+(?:\.\d+)?", key):
            break
        records.append(row)
    return records


def _wide_grid(caption, caption_page, header_page, previous, paths, basis, records):
    boxes = [[label["bbox"] for label in row] for _, row in records]
    visible = [box for row in boxes for box in row]
    match = table_caption(caption["text"])
    return {"table_label": match[0], "table_key": table_key(match), "caption": caption["text"], "continued": True,
            "continuation_status": "linked", "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": basis + "_and_matching_value_centers",
            "header_physical_page": header_page, "continued_from_physical_page": previous.page_number,
            "caption_physical_page": caption_page,
            "bbox": [min(b[0] for b in visible), min(b[1] for b in visible),
                     max(b[2] for b in visible), max(b[3] for b in visible)],
            "bbox_origin": "top-left", "header_rows": 0,
            "rows": [[part["text"] for part in row] for _, row in records], "cell_boxes": boxes,
            "row_paths": [[parent, row[0]] if parent else [row[0]] for parent, row in records],
            "column_paths": [[{**label, "physical_page": header_page} for label in col] for col in paths],
            "source": "pdf-wide-stacked-header"}


def _date_panel_tail(root, previous, page, caption, root_rows, first_grid, centers):
    """A second date panel repeats the first panel's printed parameter sequence."""
    lines = _lines(previous, first_grid["bbox"][3], previous.height)
    for i in range(len(lines) - 2):
        header = _wide_headers(previous, lines[i:i + 2], centers)
        if not header or header[1] != "dated_parameter_rows":
            continue
        paths, basis = header
        first_title = _key(first_grid["column_paths"][0][0]["text"])
        new_title = _key(paths[0][0]["text"])
        if first_title == new_title or not first_title.startswith("period") or not new_title.startswith("period"):
            continue
        old = _parameter_rows(lines[i + 2:], centers)
        end = next((item["top"] for item in _page_captions(page)), page.height)
        new = _parameter_rows(_lines(page, page.bbox[1], min(end, page.height * .65)), centers)
        if len(old) < 2 or len(new) < 2 or _xy(new[0][0])[1] > page.height * .26:
            continue
        expected = _row_keys(root_rows) + [_key(row[0]) for row in first_grid["rows"]]
        printed = _row_keys(old + new)
        if printed == expected[:len(printed)] and len(set(printed)) == len(printed):
            return _wide_grid(caption, root.page_number, previous.page_number, previous, paths,
                              basis + "_with_repeated_parameter_sequence", [(None, row) for row in new])
    return None


def continued_wide_grid(pages):
    """Read a verified numeric continuation with a two-line printed header."""
    previous, page = pages[-2:]
    if previous.width < previous.height or abs(previous.width - page.width) > 2:
        return None
    captions = _page_captions(previous)
    if not captions:
        if len(pages) < 3 or not (first_grid := continued_wide_grid(pages[-3:-1])):
            return None
        if not first_grid["continuation_basis"].startswith("dated_parameter_rows"):
            return None
        root = pages[-3]
        caption = _page_captions(root)[-1]
        lines = _lines(root, caption["bottom"], root.height)
        centers, _ = _wide_numeric_rows(lines)
        return _date_panel_tail(root, previous, page, caption, _parameter_rows(lines, centers), first_grid, centers)

    caption = captions[-1]
    lines = _lines(previous, caption["bottom"], previous.height)
    centers, old = _wide_numeric_rows(lines)
    if len(old) < 2:
        return None
    above = [row for row in lines if row[0]["bbox"][1] < old[0][0]["bbox"][1]]
    header = _wide_headers(previous, above, centers)
    if not header:
        return None
    paths, basis = header
    next_caption = next((item["top"] for item in _page_captions(page)), page.height)
    if basis == "dated_parameter_rows":
        rows = _parameter_rows(_lines(page, page.bbox[1], min(next_caption, page.height * .48)), centers)
        if len(old) < 3 or len(rows) < 2 or old[-1][0]["bbox"][3] < previous.height * .68:
            return None
        anchors = [_key(row[0]["text"]).split("=", 1) for row in (old[-1], *rows)]
        if any(len(item) != 2 for item in anchors) or len({item[0] for item in anchors}) != 1:
            return None
        if any(float(a[1]) >= float(b[1]) for a, b in zip(anchors, anchors[1:])):
            return None
        records = [(None, row) for row in rows]
    else:
        parent = {**paths[0][0], "physical_page": previous.page_number}
        records = _statistic_tail(previous, page, lines,
                                  _lines(page, page.bbox[1], min(next_caption, page.height * .66)),
                                  centers, old, parent)
    if not records or records[0][1][0]["bbox"][1] > page.height * .26:
        return None
    return _wide_grid(caption, previous.page_number, previous.page_number, previous, paths, basis, records)
