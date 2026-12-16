"""Recover cells from printed rules and unoccupied space between glyphs."""

from bisect import bisect_right
import re
from statistics import median

from pdfplumber.table import merge_edges

from .pdf_tables import (
    _bbox, _cells, _glyph_groups, _grid_paths, _label, _MEASURE, _page_captions, _positioned_grid, _rows_in,
    _segmented_rules, _text, is_continuation, table_caption, table_key,
)


def _gaps(intervals, minimum):
    right = None
    for start, end in sorted(intervals):
        if right is not None and start - right >= minimum:
            yield right, start
        right = end if right is None else max(right, end)


def _captioned(grid, line, source):
    match = table_caption(line["text"])
    return {**grid, "caption": line["text"], "table_label": match[0], "table_key": table_key(match),
            "continued": True, "continuation_status": "self_contained", "source": source}


def _header_guided_cuts(header, body):
    headings = [_bbox(group) for row in header for group in _glyph_groups(row, 9)]
    partitions = list(_gaps([(b[0], b[2]) for b in headings], 8))
    if not 2 <= len(partitions) <= 12:
        return []
    marks = [(char["x0"], char["x1"]) for row in body for char in row if char["text"].strip()]
    for side in (min(box[0] for box in headings), max(box[2] for box in headings)):
        marks.append((side, side))
    whitespace = list(_gaps(marks, 2))
    cuts = []
    for left, right in partitions:
        gaps = [(max(a, left), min(b, right)) for a, b in whitespace if min(b, right) - max(a, left) >= 2]
        if not gaps:
            return []
        a, b = max(gaps, key=lambda gap: (gap[1] - gap[0], -abs(sum(gap) - left - right)))
        cuts.append((a + b) / 2)
    return cuts


def _coded_indicator_grid(box, headers, rows):
    column = next((j for j, chars in enumerate(headers) if _text(chars) == "三级指标"), None)
    if column is None:
        return None
    records = [(row, match[1]) for row in rows
               if (match := re.match(r"^([A-Z][0-9]{2,5})\s*[^\W\d_]", _text(row[column]) or ""))]
    if len(records) < 3 or len({key for _, key in records}) != len(records):
        return None
    data = [row for row, _ in records]
    paths = [[_label(key, _bbox(row[column]))] for row, key in records]
    return _positioned_grid(box, headers, data, paths)


def _wrapped_grid(page, box, separator, *, prior_header=None, printed_cuts=()):
    left, top, right, bottom = box
    header = prior_header or _rows_in(page, (left, top, right, separator))
    body = _rows_in(page, (left, separator, right, bottom))
    if not header or len(body) < 4 or not (cuts := printed_cuts or _header_guided_cuts(header, body)):
        return None
    headers = _cells([char for row in header for char in row], cuts)
    if not all(_text(chars) for chars in headers):
        return None
    key_column = next((i for i, chars in enumerate(headers)
                       if re.fullmatch(r"学者|地区[/／]国家|国家[/／]地区|二级指标|亚区分级|地点(?:site)?",
                                       re.sub(r"\s+", "", _text(chars)), re.I)), 0)
    rows = [_cells(row, cuts) for row in body]
    if grid := _coded_indicator_grid(box, headers, rows):
        return grid
    groups = []
    for chars in (cells[key_column] for cells in rows if cells[key_column]):
        if groups and _bbox(chars)[1] - _bbox(groups[-1])[3] <= median(c["height"] for c in chars) * .65:
            groups[-1].extend(chars)
        else:
            groups.append(list(chars))
    if not groups:
        return None
    stubs = [_text(chars) for chars in groups]
    if len(set(stubs)) != len(stubs):
        return None
    if re.fullmatch(r"序号|编号|(?:no\.?|id)", _text(headers[key_column]), re.I):
        if not all(stub.isdecimal() for stub in stubs):
            return None
        if any(int(next_) != int(previous) + 1 for previous, next_ in zip(stubs, stubs[1:])):
            return None
    spaces = list(_gaps([(char["top"], char["bottom"]) for line in body for char in line if char["text"].strip()], 1.5))
    boundaries = []
    for first, second in zip(groups, groups[1:]):
        a, b = _bbox(first), _bbox(second)
        allowed = [(y + z) / 2 for y, z in spaces if a[3] - .2 <= y < z <= b[1] + .2]
        if not allowed:
            return None
        boundaries.append(min(allowed, key=lambda cut: abs(cut - (a[1] + a[3] + b[1] + b[3]) / 4)))
    data = [[[] for _ in headers] for _ in groups]
    for cells in rows:
        for j, chars in enumerate(cells):
            if chars:
                bounds = _bbox(chars)
                data[bisect_right(boundaries, (bounds[1] + bounds[3]) / 2)][j].extend(chars)
    if len(groups) == 1 and not all(data[0]):
        return None
    if any(_text(row[key_column]) != stub or sum(bool(chars) for chars in row) * 3 < len(row) * 2
           for row, stub in zip(data, stubs, strict=True)):
        return None
    if _text(headers[key_column]) == "学者":
        for i in range(len(data) - 2, -1, -1):
            first, second = data[i:i + 2]
            if (re.fullmatch(r"(?:19|20)\d\d", _text(first[0]) or "")
                    and re.fullmatch(r"年后|年代", _text(second[0]) or "")
                    and all(re.fullmatch(r"[A-Z][a-z]{2,24}", _text(row[key_column]) or "")
                            for row in (first, second))):
                data[i:i + 2] = [[a + b for a, b in zip(first, second, strict=True)]]
                groups[i:i + 2] = [groups[i] + groups[i + 1]]
                stubs[i:i + 2] = [_text(groups[i])]
    paths = [[_label(stub, _bbox(chars))] for stub, chars in zip(stubs, groups, strict=True)]
    return _positioned_grid(box, headers, data, paths)


def _taxonomy_grid(page, top, separator, bottom, columns):
    headers = [_read_chars(page, left, top, right, separator) for left, right in columns]
    labels = [re.sub(r"\s+", "", _text(chars) or "") for chars in headers]
    species = next((j for j, label in enumerate(labels)
                    if re.fullmatch(r"(?:种(?:名)?|species|种(?:名)?species)", label, re.I)), None)
    if species is None or not all(labels):
        return None
    row_edges = []
    for x0, x1 in columns:
        edges = [separator]
        for edge in sorted(page.horizontal_edges, key=lambda e: e["top"]):
            y = edge["top"]
            if edges[-1] + 3 < y < bottom - 3 and edge["x0"] <= x0 + 2 and edge["x1"] >= x1 - 2:
                edges.append(y)
        row_edges.append([*edges, bottom])
    data = []
    for y0, y1 in zip(row_edges[species], row_edges[species][1:]):
        y = (y0 + y1) / 2
        row = []
        for (left, right), edges in zip(columns, row_edges, strict=True):
            i = bisect_right(edges, y) - 1
            row.append(_read_chars(page, left, edges[i], right, edges[i + 1]))
        data.append(row)
    keys = [_text(row[species]) for row in data]
    if sum(bool(key) for key in keys) < 2:
        return None
    paths = [[_label(key, _bbox(row[species]))] if key else [] for key, row in zip(keys, data, strict=True)]
    return _taxonomy_headings(_positioned_grid([columns[0][0], top, columns[-1][1], bottom], headers, data, paths), headers)


def _taxonomy_headings(grid, headings):
    for j, chars in enumerate(headings):
        if re.fullmatch(r"(?:科family|属genus|属genera|种species)", re.sub(r"\s+", "", _text(chars) or ""), re.I):
            cjk = [char for char in chars if re.fullmatch(r"[科属种]", char["text"])]
            if cjk:
                grid["column_paths"][j] = [_label(_text(cjk), _bbox(cjk))]
    return grid


def _same_baseline_taxonomy(page, box, separator):
    left, top, right, bottom = box
    header = _rows_in(page, (left, top, right, separator))
    body = _rows_in(page, (left, separator, right, bottom))
    if not (cuts := _header_guided_cuts(header, body)):
        return None
    headings = _cells([char for line in header for char in line], cuts)
    species = next((i for i, chars in enumerate(headings) if re.fullmatch(
        r"(?:种(?:名)?|物种|species)(?:\s+species)?", _text(chars) or "", re.I)), None)
    if species is None or not all(_text(chars) for chars in headings):
        return None
    data = []
    row_paths = []
    for line in body:
        row = _cells(line, cuts)
        printed = _text(row[species])
        if not printed or not re.search(r"\b[A-Z][a-z]{2,}\s+[a-z]{2,}\b", printed):
            continue
        data.append(row)
        row_paths.append([_label(printed, _bbox(row[species]))])
    if len(data) < 3 or len(data) * 2 < len(body):
        return None
    return _taxonomy_headings(_positioned_grid(box, headings, data, row_paths), headings)


def _read_chars(page, left, top, right, bottom):
    return [char for row in _rows_in(page, (left, top, right, bottom)) for char in row]


def _caption_rules(page, caption, limit, *, caption_gap=24):
    rules = sorted((rule["top"], rule["x0"], rule["x1"])
                   for rule in merge_edges(page.horizontal_edges, 2, 2, 2, 2) if rule["width"] >= 80)
    center = (caption["x0"] + caption["x1"]) / 2
    top = next(((y, x0, x1) for y, x0, x1 in rules if 0 <= y - caption["bottom"] <= caption_gap
                and x0 < center < x1), None)
    if top is None:
        return None
    y0, left, right = top
    levels = [y for y, x0, x1 in rules if y0 + 6 < y < limit
              and abs(left - x0) <= 3 and abs(right - x1) <= 3]
    return left, y0, right, levels


def terminal_row_continuation(previous, page):
    captions = _page_captions(previous)
    if not captions or abs(previous.width - page.width) > 2:
        return None
    caption = captions[-1]
    if is_continuation(caption["text"]) or caption["top"] < previous.height * .5:
        return None
    outline = _caption_rules(previous, caption, previous.height, caption_gap=35)
    if not outline or len(outline[3]) != 1:
        return None
    left, top, right, (separator,) = outline
    within = [line["top"] for line in _page_captions(page) if not is_continuation(line["text"])]
    limit = min([page.height * .22, *within])
    rules = sorted({edge["top"] for edge in merge_edges(page.horizontal_edges, 2, 2, 2, 2)
                    if edge["top"] <= limit and abs(edge["x0"] - left) <= 4 and abs(edge["x1"] - right) <= 4})
    if len(rules) != 2:
        return None
    old_rows = _rows_in(previous, (left, separator, right, previous.height * .91))
    new_rows = _rows_in(page, (left, rules[0], right, rules[1]))
    if len(old_rows) < 2 or len(new_rows) != 1:
        return None
    header = _rows_in(previous, (left, top, right, separator))
    if not (cuts := _header_guided_cuts(header, [*old_rows, *new_rows])):
        return None
    headings = _cells([char for line in header for char in line], cuts)
    data = [_cells(line, cuts) for line in [*old_rows, *new_rows]]
    stubs = [_text(row[0]) for row in data]
    if not all(_text(chars) for chars in headings) or not all(stubs) or len(set(stubs)) != len(stubs):
        return None
    if not all(_MEASURE.fullmatch(_text(cell) or "") for row in data for cell in row[1:]):
        return None
    row = data[-1]
    grid = _positioned_grid((left, rules[0], right, rules[1]), headings, [row], [[_label(stubs[-1], _bbox(row[0]))]])
    for path in grid["column_paths"]:
        for part in path:
            part["physical_page"] = previous.page_number
    return {**_captioned(grid, caption, "pdf-aligned-closed-terminal-row"), "continuation_status": "linked",
            "header_physical_page": previous.page_number, "caption_physical_page": previous.page_number,
            "continued_from_physical_page": previous.page_number, "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": "unfinished_header_and_aligned_closing_rules"}


def _ruled_header(page, header, body, left, top, right, separator):
    parents = []
    inner_cuts = []
    for edge in page.horizontal_edges:
        x0, x1, y = edge["x0"], edge["x1"], edge["top"]
        if not top + 3 < y < separator - 3 or not left + 12 < x0 < x1 < right - 12:
            continue
        above = [char for line in header for char in line if x0 < (char["x0"] + char["x1"]) / 2 < x1
                 and char["bottom"] <= y + 1]
        names = [_bbox(run) for line in header for run in _glyph_groups(line, 7)
                 if (box := _bbox(run)) and box[0] >= x0 - 1 and box[2] <= x1 + 1 and box[1] >= y - 1]
        if not above or len(names) < 2:
            continue
        names.sort()
        if any(a[2] + 4 >= b[0] or abs(a[1] - b[1]) > 4 for a, b in zip(names, names[1:])):
            continue
        parents.append((x0, x1, above))
        inner_cuts.extend((a[2] + b[0]) / 2 for a, b in zip(names, names[1:]))
    if parents:
        glyph_boxes = [_bbox(run) for line in header for run in _glyph_groups(line, 9)]
        outer_cuts = []
        for a, b in _gaps([(box[0], box[2]) for box in glyph_boxes], 8):
            edges = [x for x0, x1, _ in parents for x in (x0, x1) if a - 1 <= x <= b + 1]
            if len(edges) > 1:
                return None
            if not any(x0 <= (a + b) / 2 <= x1 for x0, x1, _ in parents) or edges:
                outer_cuts.append(edges[0] if edges else (a + b) / 2)
    else:
        outer_cuts = _header_guided_cuts(header, body)
    cuts = sorted(set(outer_cuts + inner_cuts))
    parent_chars = {id(char) for _, _, glyphs in parents for char in glyphs}
    headings = _cells([char for line in header for char in line if id(char) not in parent_chars], cuts)
    if len(headings) < 3 or not all(headings):
        return None
    paths = []
    for chars in headings:
        box = _bbox(chars)
        path = []
        for a, b, parent in parents:
            if a <= box[0] and box[2] <= b:
                printed = _text(parent)
                normalized = re.sub(r"◦(?=[CF]\b)", "°", printed)
                label = _label(normalized, _bbox(parent))
                if normalized != printed:
                    label["printed_text"] = printed
                path.append(label)
        paths.append([*path, _label(_text(chars), box)])
    return cuts, headings, paths


def _rows_between_printed_rules(page, caption, outline, captions):
    left, top, right, levels = outline
    if len(levels) < 3 or not 6 <= levels[0] - top <= 65:
        return None
    separator = levels[0]
    limit = next((line["top"] for line in captions if line["top"] >= separator + 1), page.height)
    levels = [y for y in levels if y < limit]
    if len(levels) < 3:
        return None
    header = _rows_in(page, (left, top, right, separator))
    body = _rows_in(page, (left, separator, right, levels[-1]))
    if not (layout := _ruled_header(page, header, body, left, top, right, separator)):
        return None
    cuts, headings, paths = layout
    key = 1 if re.match(r"(?:id\b|sl\.\s*no\b|序号)", _text(headings[0]), re.I) else 0
    data, labels = [], []
    active = None
    for upper, lower in zip(levels, levels[1:]):
        lines = _rows_in(page, (left, upper, right, lower))
        if not lines:
            break
        if len(lines) == 1:
            text, box = _text(lines[0]), _bbox(lines[0])
            if (re.fullmatch(r"[A-Za-z]+(?:[- ]+[A-Za-z]+){1,7}", text or "")
                    and abs((box[0] + box[2] - left - right) / 2) < .12 * (right - left)):
                active = _label(text, box)
                continue
        chars = [char for line in lines for char in line]
        row = _cells(chars, cuts)
        crossed = {j for line in lines for run in _glyph_groups(line, 2)
                   for j, cut in enumerate(cuts) if (box := _bbox(run)) and box[0] + .3 < cut < box[2] - .3}
        for j in crossed:
            row[j] = row[j + 1] = []
        stub = _text(row[key])
        if not stub or sum(bool(_text(cell)) for cell in row) < 2:
            continue
        data.append(row)
        labels.append([*([active] if active else []), _label(stub, _bbox(row[key]))])
    if len(data) < 2:
        return None
    grid = _positioned_grid((left, top, right, levels[-1]), headings, data, labels)
    grid["column_paths"] = paths
    return _captioned(grid, caption, "pdf-printed-row-and-column-rules")


def ruled_continuation_rows(page, captions):
    for caption in captions:
        if is_continuation(caption["text"]) and (outline := _caption_rules(page, caption, page.height)):
            if grid := _rows_between_printed_rules(page, caption, outline, captions):
                yield grid


def _serial_frame_grid(page, frame):
    left, top, right, bottom = frame.bbox
    separator = frame.rows[0].bbox[3]
    header = _rows_in(page, (left, top, right, separator))
    body = _rows_in(page, (left, separator, right, bottom))
    if not (cuts := _header_guided_cuts(header, body)):
        return None
    headings = _cells([char for line in header for char in line], cuts)
    if not all(_text(chars) for chars in headings) or not re.fullmatch(
        r"sl\.?\s*no\.?|(?:serial\s+)?no\.?|序号", _text(headings[0]), re.I
    ):
        return None
    starts = []
    for line in body:
        stub = _cells(line, cuts)[0]
        if stub and (match := re.fullmatch(r"(\d{1,4})\.{0,2}", _text(stub) or "")):
            starts.append((int(match[1]), _bbox(line)[1] - 1))
    if len(starts) < 2 or any(b[0] - a[0] != 1 for a, b in zip(starts, starts[1:])):
        return None
    data = []
    for (_, y0), (_, y1) in zip(starts, [*starts[1:], (0, bottom)], strict=True):
        lines = [line for line in body if y0 <= _bbox(line)[1] < y1]
        columns = _cells([glyph for line in lines for glyph in line], cuts)
        if not all(_text(cell) for cell in columns[:2]):
            return None
        data.append(columns)
    names = [[_label(_text(row[1]), _bbox(row[1]))] for row in data]
    return _positioned_grid(frame.bbox, headings, data, names), [n for n, _ in starts]


def _framed_page_tables(page):
    horizontal = merge_edges(page.horizontal_edges, 2, 2, 2, 2)
    vertical = merge_edges(page.vertical_edges, 2, 2, 2, 2)
    if len(horizontal) * len(vertical) > 20_000:
        return
    for frame in page.find_tables():
        if frame.bbox[2] - frame.bbox[0] < page.width * .5:
            continue
        rows = frame.extract()
        if len(rows) == 2 and len(rows[0]) == 1:
            if serial := _serial_frame_grid(page, frame):
                yield serial
            continue
        if len(rows) < 3 or len(rows[0]) < 3 or not all(rows[0]):
            continue
        rows = [[re.sub(r"\s+", " ", cell).strip() if cell else None for cell in row] for row in rows]
        boxes = [[list(box) if box else None for box in row.cells] for row in frame.rows]
        grid = _grid_paths({"bbox": list(frame.bbox), "bbox_origin": "top-left", "rows": rows, "cell_boxes": boxes})
        if grid["header_rows"] == 1 and all(grid["column_paths"]):
            grid["row_paths"] = [[], *[[_label(row[0], box[0])] if row[0] and box[0] else []
                                       for row, box in zip(rows[1:], boxes[1:], strict=True)]]
            yield grid, []


def repeated_frame_continuation(pages):
    page = pages[-1]
    frames = [(grid, numbers) for grid, numbers in _framed_page_tables(page) if grid["bbox"][1] <= page.height * .25]
    if len(frames) != 1:
        return None
    tail, numbers = frames[0]
    if any(line["bottom"] <= tail["bbox"][1] for line in _page_captions(page)):
        return None
    identity = tuple((label[-1]["text"].casefold(), round(label[-1]["bbox"][0], 1)) for label in tail["column_paths"])
    next_first = numbers[0] if numbers else None
    for prior in reversed(pages[:-1]):
        compatible = [(grid, sequence) for grid, sequence in _framed_page_tables(prior)
                      if grid["bbox"][3] >= prior.height * .72 and len(grid["column_paths"]) == len(identity)
                      and all(path[-1]["text"].casefold() == name and abs(path[-1]["bbox"][0] - x) < 3
                              for path, (name, x) in zip(grid["column_paths"], identity, strict=True))]
        if len(compatible) != 1:
            return None
        head, previous_numbers = compatible[0]
        if previous_numbers:
            printed_marker = any(re.fullmatch(r"table\s+cont(?:inued)?\.+", line["text"].strip(), re.I)
                                 for line in prior.extract_text_lines(return_chars=False) if line["top"] >= head["bbox"][3])
            if next_first != previous_numbers[-1] + 1 and not (printed_marker and next_first == previous_numbers[-1]):
                return None
            next_first = previous_numbers[0]
        captions = [line for line in _page_captions(prior) if 0 <= head["bbox"][1] - line["bottom"] <= 50]
        if len(captions) == 1 and not is_continuation(captions[0]["text"]):
            return {**_captioned(tail, captions[0], "pdf-repeated-framed-header"), "continuation_status": "linked",
                    "header_physical_page": page.page_number, "continuation_head_physical_page": prior.page_number,
                    "caption_physical_page": prior.page_number, "continued_from_physical_page": page.page_number - 1,
                    "continuation_method": "adjacent_pdf_geometry", "continuation_basis": "matching_printed_frame_headers"}
        if len(captions) > 1:
            return None
    return None


def continued_text_grid(pages, target):
    """Use a prior printed header for an explicitly labeled, headerless continuation."""
    by_page = {page.page_number: page for page in pages}
    page = by_page[target]
    captions = [line for line in page.extract_text_lines(return_chars=False) if table_caption(line["text"])]
    for i, caption in enumerate(captions):
        if not is_continuation(caption["text"]):
            continue
        limit = captions[i + 1]["top"] if i + 1 < len(captions) else page.bbox[3]
        outline = _caption_rules(page, caption, limit)
        if not outline or len(outline[3]) != 1:
            continue
        left, upper, right, (bottom,) = outline
        key = table_key(table_caption(caption["text"]))
        for number in range(target - 1, max(target - 3, min(by_page)) - 1, -1):
            previous = by_page[number]
            headings = [line for line in previous.extract_text_lines(return_chars=False)
                        if (label := table_caption(line["text"])) and table_key(label) == key
                        and not is_continuation(line["text"])]
            if len(headings) != 1:
                continue
            prior = _caption_rules(previous, headings[0], previous.bbox[3])
            if not prior:
                continue
            x0, y0, x1, levels = prior
            if not levels or not 7 <= levels[0] - y0 <= 65 or abs((x1 - x0) - (right - left)) > 4:
                continue
            header = _rows_in(previous, (x0, y0, x1, levels[0]))
            shift = left - x0
            aligned = [[{**char, "x0": char["x0"] + shift, "x1": char["x1"] + shift} for char in row]
                       for row in header]
            box = (left, upper, right, bottom)
            if grid := _wrapped_grid(page, box, upper, prior_header=aligned):
                for column in grid["column_paths"]:
                    for label in column:
                        a, b, c, d = label["bbox"]
                        label.update(bbox=[a - shift, b, c - shift, d], physical_page=number)
                return {**_captioned(grid, caption, "pdf-inherited-text-header"),
                        "continuation_status": "linked", "header_physical_page": number,
                        "continued_from_physical_page": target - 1,
                        "continuation_method": "adjacent_pdf_geometry",
                        "continuation_basis": "printed_header_and_aligned_rules"}
    return None


def continuation_grids(page):
    captions = [line for line in page.extract_text_lines(return_chars=False) if table_caption(line["text"])]
    rules = list(merge_edges(page.horizontal_edges, 2, 2, 2, 2))
    rules = sorted((rule["top"], rule["x0"], rule["x1"]) for rule in rules if rule["width"] >= 80)
    segments = list(_segmented_rules(page))
    for i, caption in enumerate(captions):
        if not is_continuation(caption["text"]):
            continue
        limit = captions[i + 1]["top"] if i + 1 < len(captions) else page.height
        for top, left, right in rules:
            if not 0 <= top - caption["bottom"] <= 24 or not left < (caption["x0"] + caption["x1"]) / 2 < right:
                continue
            matching = [y for y, x0, x1 in rules if top + 6 < y < limit
                        and abs(left - x0) <= 3 and abs(right - x1) <= 3]
            if len(matching) < 2 or matching[0] - top > 70:
                continue
            separator, bottom = matching[0], matching[-1]
            bands = next((bands for y, bands in segments if abs(top - y) <= 2
                          and abs(left - bands[0][0]) <= 2 and abs(right - bands[-1][1]) <= 2), [])
            if bands and (grid := _taxonomy_grid(page, top, separator, bottom, bands)):
                yield _captioned(grid, caption, "pdf-merged-cell-rules")
            elif len(matching) == 2 and (grid := _same_baseline_taxonomy(page, (left, top, right, bottom), separator)):
                yield _captioned(grid, caption, "pdf-taxonomy-on-printed-baselines")
            else:
                leaves = next((leaf for y, leaf in segments if abs(y - separator) <= 2
                               and len(leaf) == len(bands) and all(
                                    abs(a - x) <= 2 and abs(b - z) <= 2
                                    for (a, b), (x, z) in zip(leaf, bands, strict=True))), [])
                seams = [(b + x) / 2 for (_, b), (x, _) in zip(leaves, leaves[1:])]
                if grid := _wrapped_grid(page, (left, top, right, bottom), separator, printed_cuts=seams):
                    yield _captioned(grid, caption, "pdf-separated-glyphs")
            break


def framed_continuations(page):
    if len(page.horizontal_edges) * len(page.vertical_edges) > 100_000:
        return
    captions = [line for line in page.extract_text_lines(return_chars=False)
                if table_caption(line["text"]) and is_continuation(line["text"])]
    for table in page.find_tables() if captions else ():
        x0, y0, x1, y1 = table.bbox
        near = [line for line in captions if x0 <= line["x0"] < x1 and y0 <= line["top"] < y1]
        if len(near) != 1:
            continue
        caption = near[0]
        raw = table.extract()
        boxes = [row.cells for row in table.rows]
        start = next((i for i, row in enumerate(raw[:-1]) if sum(bool(value) for value in row) >= 3
                      and min((b[1] for b in boxes[i] if b), default=0) >= caption["bottom"] - 1), None)
        if start is None:
            continue
        columns = [j for j, label in enumerate(raw[start]) if label]
        rows = [[row[j] or None for j in columns] for row in raw[start:]]
        cells = [[list(row[j]) if row[j] else None for j in columns] for row in boxes[start:]]
        grid = _grid_paths({"bbox": list(table.bbox), "bbox_origin": "top-left", "rows": rows, "cell_boxes": cells})
        if grid["header_rows"]:
            for j, label in enumerate(rows[0]):
                if re.fullmatch(r"crop|species|作物|物种", re.sub(r"\s+", "", label), re.I):
                    grid["row_paths"] = [[]] * grid["header_rows"] + [
                        [_label(row[j], box[j])] if row[j] and box[j] else []
                        for row, box in zip(rows[grid["header_rows"]:], cells[grid["header_rows"]:], strict=True)
                    ]
                    break
            yield _captioned(grid, caption, "pdf-framed-continuation")


def _rule_cuts(page, y, left, right):
    edges = sorted({(round(edge["x0"], 1), round(edge["x1"], 1)) for edge in page.horizontal_edges
                    if abs(edge["top"] - y) <= 1.5 and edge["width"] >= 10
                    and left - 1 <= edge["x0"] < edge["x1"] <= right + 1})
    if not edges or edges[0][0] > left + 3 or edges[-1][1] < right - 3:
        return None
    cuts = []
    end = edges[0][1]
    for x0, x1 in edges[1:]:
        if x1 <= end + 1:
            continue
        if abs(end - x0) > 3:
            return None
        cuts.append((end + x0) / 2)
        end = x1
    return cuts


def _ordinal_frame(page, left, top, right, separator):
    cuts = _rule_cuts(page, separator, left, right)
    upper = _rule_cuts(page, top, left, right)
    if not cuts or not upper or len(cuts) < 6:
        return None
    header = _read_chars(page, left, top + 1, right, separator - 1)
    if not re.fullmatch(r"(?:id|no\.?|number|序号|编号)", _text(_cells(header, cuts)[0]) or "", re.I):
        return None
    column_paths = []
    intervals = [left, *cuts, right]
    for start, end in zip(intervals, intervals[1:]):
        a = max(border for border in [left, *upper] if border <= start + 2)
        b = min(border for border in [*upper, right] if border >= end - 2)
        if b - a > end - start + 4:
            horizontal = [edge["top"] for edge in page.horizontal_edges if top + 8 < edge["top"] < separator - 8
                          and a - 2 <= edge["x0"] < edge["x1"] <= b + 2]
            if not horizontal:
                return None
            divide = min(horizontal)
            labels = [_read_chars(page, a, top + 1, b, divide - 1),
                      _read_chars(page, start, divide + 1, end, separator - 1)]
        else:
            labels = [_read_chars(page, start, top + 1, end, separator - 1)]
        if any(not _text(chars) for chars in labels):
            return None
        column_paths.append([_label(_text(chars), _bbox(chars)) | {"physical_page": page.page_number} for chars in labels])
    return cuts, column_paths


def _ordinal_rows(page, left, right, cuts, top, bottom):
    body = sorted(_rows_in(page, (left, top, right, bottom)), key=lambda line: _bbox(line)[1])
    records = []
    for line in body:
        cells = _cells(line, cuts)
        key = _text(cells[0]) or ""
        if re.fullmatch(r"\d{1,4}", key):
            numeric = [_text(group) for group in cells[-4:]]
            if not all(_MEASURE.fullmatch(value or "") for value in numeric) or not all(cells):
                break
            records.append(cells)
        elif records and not cells[0] and not any(cells[-4:]):
            for record, extra in zip(records[-1][1:-4], cells[1:-4], strict=True):
                record.extend(extra)
        elif records:
            break
    return records


def _numbered_frame_order(rows, rules, *, previous=None):
    last = previous
    for row in rows:
        if last:
            prior, current = int(_text(last[0])), int(_text(row[0]))
            if current != prior + 1:
                before, after = _bbox(last[0])[3], _bbox(row[0])[1]
                reset = current == 1 and _text(last[1]) != _text(row[1]) and any(before < y < after for y in rules)
                if not reset:
                    return False
        last = row
    return True


def _ordinal_outline(root, older):
    captions = _page_captions(root)
    if captions:
        caption = captions[-1]
        if is_continuation(caption["text"]):
            return None
        outline = _caption_rules(root, caption, root.height, caption_gap=68)
        return (root, caption, outline) if outline else None
    if not older or not (prior_captions := _page_captions(older)):
        return None
    caption = prior_captions[-1]
    if caption["top"] < older.height * .65 or is_continuation(caption["text"]):
        return None
    rules = sorted((r["top"], r["x0"], r["x1"]) for r in merge_edges(root.horizontal_edges, 2, 2, 2, 2)
                   if r["width"] >= root.width * .45)
    if len(rules) < 2 or rules[0][0] > root.height * .22:
        return None
    top, left, right = rules[0]
    levels = [y for y, x0, x1 in rules[1:] if abs(x0 - left) <= 3 and abs(x1 - right) <= 3]
    return (older, caption, (left, top, right, levels)) if levels else None


def numbered_frame_continuation(pages):
    """Carry printed, segmented headers across a sequence of numbered records."""
    page = pages[-1]
    if page.width <= page.height:
        return None
    for j, root in reversed(list(enumerate(pages[:-1]))):
        if not (outline := _ordinal_outline(root, pages[j - 1] if j else None)):
            continue
        caption_page, caption, (left, top, right, levels) = outline
        if not levels or not (layout := _ordinal_frame(root, left, top, right, levels[0])):
            continue
        cuts, paths = layout
        old = _ordinal_rows(root, left, right, cuts, levels[0], root.height * .9)
        if len(old) < 3 or not _numbered_frame_order(old, levels[1:]):
            continue
        stub_columns = [i for i, path in enumerate(paths)
                        if re.fullmatch(r"(?:location|site|station|地点|站点)", path[-1]["text"], re.I)]
        if not stub_columns:
            stub_columns = [i for i in range(1, len(cuts) - 3)
                            if all(not _MEASURE.fullmatch(_text(row[i]) or "") for row in old)]
        if not stub_columns:
            continue
        last = old[-1]
        for following in pages[j + 1:]:
            if abs(following.width - root.width) > 2:
                break
            bottom = next((item["top"] for item in _page_captions(following)), following.height * .9)
            if bottom <= following.height * .12:
                break
            current = _ordinal_rows(following, left, right, cuts, following.height * .12,
                                    min(bottom, following.height * .9))
            if len(current) < 2 or _bbox(current[0][0])[1] > following.height * .27:
                break
            rules = [r["top"] for r in merge_edges(following.horizontal_edges, 2, 2, 2, 2)
                     if abs(r["x0"] - left) <= 3 and abs(r["x1"] - right) <= 3]
            if not _numbered_frame_order(current, rules, previous=last):
                break
            last = current[-1]
            if following.page_number == page.page_number:
                row_paths = [[_label(_text(row[i]), _bbox(row[i])) for i in stub_columns] for row in current]
                grid = _positioned_grid((left, _bbox(current[0][0])[1], right, _bbox(current[-1][0])[3]),
                                        [[] for _ in paths], current, row_paths)
                grid.update(header_rows=0, rows=grid["rows"][1:], cell_boxes=grid["cell_boxes"][1:],
                            row_paths=row_paths, column_paths=paths)
                return {**_captioned(grid, caption, "pdf-numbered-ruled-frame"), "continuation_status": "linked",
                        "header_physical_page": root.page_number, "caption_physical_page": caption_page.page_number,
                        "continued_from_physical_page": page.page_number - 1, "continuation_method": "adjacent_pdf_geometry",
                        "continuation_basis": "printed_column_rules_and_consecutive_row_numbers"}
            if bottom < following.height * .9:
                break
    return None


def _grouped_text_panel(page, left, top, right, separator, bottom, *, body_right=None):
    cuts = _rule_cuts(page, top, left, right)
    if not cuts or len(cuts) != 2:
        return None
    headings = _cells(_read_chars(page, left, top + 1, right, separator - 1), cuts)
    terms = [_text(cell) or "" for cell in headings]
    group = re.fullmatch(r"([A-Za-z][A-Za-z -]{1,22}|[\u3400-\u9fff]{2,12})\s*(\d{1,3})", terms[0])
    if not group or not all(terms[1:]):
        return None
    body_right = body_right or right
    body_cuts = _rule_cuts(page, bottom, left, body_right)
    if body_cuts is None or len(body_cuts) != len(cuts) or any(abs(a - b) > 20 for a, b in zip(body_cuts, cuts, strict=True)):
        return None
    records = []
    for line in sorted(_rows_in(page, (left, separator + 1, body_right, bottom - 1)), key=lambda row: _bbox(row)[1]):
        stub, number, value = _cells(line, body_cuts)
        if not stub and value and _MEASURE.fullmatch(_text(number) or ""):
            records.append([number, value])
        elif not stub and not number and value and records:
            records[-1][1].extend(value)
        else:
            return None
    if len(records) < 2:
        return None
    return group[1].strip().casefold(), int(group[2]), headings, records


def _grouped_text_continuation(previous, page, *, predecessor=None, ordinal_after=None):
    """Follow numbered panels that repeat the same headers and numeric row keys."""
    if previous.width <= previous.height or abs(previous.width - page.width) > 2:
        return None
    captions = _page_captions(previous)
    if not captions or is_continuation(captions[-1]["text"]):
        return None
    caption = captions[-1]
    outline = _caption_rules(previous, caption, previous.height, caption_gap=32)
    if not outline or len(outline[3]) != 2:
        return None
    left, top, right, (separator, bottom) = outline
    if not (head := _grouped_text_panel(previous, left, top, right, separator, bottom)):
        return None
    group, number, headings, records = head
    if ordinal_after is not None:
        number = ordinal_after
    keys = [_text(row[0]) for row in records]
    rules = sorted((e["top"], e["x0"], e["x1"]) for e in merge_edges(page.horizontal_edges, 2, 2, 2, 2)
                   if abs(e["x0"] - left) <= 4 and abs(e["x1"] - right) <= 45)
    if len(rules) < 3 or rules[0][0] > page.height * .22:
        return None
    data, row_paths, all_columns = [], [], []
    first, last = rules[0][0], 0
    next_caption = min((item["top"] for item in _page_captions(page)), default=page.height)
    for top_rule, separator_rule, bottom_rule in zip(rules[::3], rules[1::3], rules[2::3]):
        y, a, b = top_rule
        if bottom_rule[0] > next_caption or abs(b - bottom_rule[2]) > 8:
            break
        fragment = _grouped_text_panel(page, a, y, b, separator_rule[0], bottom_rule[0], body_right=bottom_rule[2])
        if not fragment:
            break
        prefix, ordinal, header, rows = fragment
        if prefix != group or ordinal != number + 1 or [_text(c) for c in header[1:]] != [_text(c) for c in headings[1:]]:
            break
        if [_text(row[0]) for row in rows] != keys:
            break
        parent = _label(_text(header[0]), _bbox(header[0]))
        columns = [[_label(_text(cell), _bbox(cell))] for cell in header[1:]]
        for row in rows:
            row_paths.append([parent, _label(_text(row[0]), _bbox(row[0]))])
            all_columns.append(columns)
            data.append(row)
        last = bottom_rule[0]
        number = ordinal
    if not data:
        return None
    grid = _positioned_grid((left, first, max(_bbox(row[-1])[2] for row in data), last), headings[1:], data, row_paths)
    grid.update(header_rows=0, rows=grid["rows"][1:], cell_boxes=grid["cell_boxes"][1:],
                row_paths=row_paths, column_paths=all_columns[0], record_column_paths=all_columns)
    return {**_captioned(grid, caption, "pdf-numbered-repeated-text-panels"), "continuation_status": "linked",
            "header_physical_page": page.page_number, "caption_physical_page": previous.page_number,
            "continuation_head_physical_page": previous.page_number,
            "continued_from_physical_page": predecessor or previous.page_number, "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": "repeated_panel_header_and_exact_numeric_row_keys"}


def grouped_text_continuation(pages):
    previous, page = pages[-2:]
    if direct := _grouped_text_continuation(previous, page):
        return direct
    if len(pages) < 3 or _page_captions(previous):
        return None
    root = pages[-3]
    prior = _grouped_text_continuation(root, previous)
    if not prior or not (last := re.search(r"(\d{1,3})$", prior["row_paths"][-1][0]["text"])):
        return None
    return _grouped_text_continuation(root, page, predecessor=previous.page_number, ordinal_after=int(last[1]))


def _printed_prose(chars):
    from pdfplumber.utils import extract_text

    words = [" ".join(extract_text(row, x_tolerance=1.5, y_tolerance=8).split())
             for row in _rows_by_baseline(chars)]
    text = re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", "\n".join(words))
    return re.sub(r"(?<=-)\n(?=[A-Z])", "", text).replace("\n", " ")


def _rows_by_baseline(chars):
    glyphs = [char for char in chars if char["text"].strip()]
    if not glyphs:
        return []
    size = median(char["size"] for char in glyphs)
    large, small = [], []
    for char in sorted(glyphs, key=lambda g: g["top"]):
        if char["size"] < size * .82:
            small.append(char)
        elif not large or char["top"] - large[-1][0]["top"] > size * .33:
            large.append([char])
        else:
            large[-1].append(char)
    for glyph in small:
        def distance(row):
            reference = row[0]
            return min(abs(reference[y] - glyph[y]) for y in ("top", "bottom"))

        nearest = min(large, key=distance)
        if distance(nearest) <= size * .55:
            nearest.append(glyph)
        else:
            large.append([glyph])
    return sorted(large, key=lambda line: line[0]["top"])


def _prose_bands(page, left, right):
    return sorted((e["top"], e["x0"], e["x1"]) for e in merge_edges(page.horizontal_edges, 2, 2, 2, 2)
                  if abs(e["x0"] - left) <= 2 and abs(e["x1"] - right) <= 2)


def _prose_header(page, rules, cuts, *, latest=False):
    pairs = list(zip(rules, rules[1:]))
    for (a, left, right), (b, _, _) in reversed(pairs) if latest else pairs:
        if not 12 <= b - a <= 48:
            continue
        cells = _cells(_read_chars(page, left, a + 1, right, b - 1), cuts)
        if any(not _bbox(cell) for cell in cells) or any(_bbox(l)[2] > cut - 2 or _bbox(r)[0] < cut + 2
                                                       for l, r, cut in zip(cells, cells[1:], cuts)):
            continue
        labels = [_printed_prose(cell) for cell in cells]
        if any(not re.fullmatch(r"[A-Za-z][\w ().?/%–-]{1,46}", label) for label in labels):
            continue
        glyphs = [char for cell in cells for char in cell if char["text"].isalpha()]
        if glyphs and sum("bold" in char["fontname"].casefold() for char in glyphs) >= .8 * len(glyphs):
            return a, cells, labels
    return None


def continued_prose_rows(pages):
    """Recover printed prose cells inside continuation rows with matching rules."""
    page = pages[-1]
    previous = pages[-2]
    captions = _page_captions(page)
    until = min([page.height * .72, *(cap["top"] for cap in captions)])
    early = sorted((e["top"], e["x0"], e["x1"]) for e in merge_edges(page.horizontal_edges, 2, 2, 2, 2)
                   if page.height * .08 <= e["top"] < until and e["x0"] > 12 and e["width"] > page.width * .5)
    if len(early) < 2:
        return None
    top, left, right = early[0]
    if top > page.height * .24:
        return None
    rules = _prose_bands(page, left, right)
    local = [rule for rule in rules if rule[0] < until]
    if len(local) < 2 or not (cuts := _rule_cuts(page, top, left, right)) or len(cuts) not in (1, 2):
        return None

    def aligned(candidate, line):
        actual = _rule_cuts(candidate, *line)
        return actual and len(actual) == len(cuts) and all(abs(a - b) <= 2 for a, b in zip(actual, cuts, strict=True))

    if not all(aligned(page, rule) for rule in local):
        return None
    old = _prose_bands(previous, left, right)
    if len(old) < 2 or old[-1][0] < previous.height * .79 or not aligned(previous, old[-1]):
        return None
    for k in range(len(pages) - 2, -1, -1):
        root = pages[k]
        root_captions = _page_captions(root)
        if not root_captions:
            continue
        cap = root_captions[-1]
        if is_continuation(cap["text"]):
            return None
        root_rules = [rule for rule in _prose_bands(root, left, right) if rule[0] >= cap["bottom"]]
        if len(root_rules) < 2 or root_rules[0][0] - cap["bottom"] > 55:
            return None
        source = _prose_header(root, root_rules, cuts)
        if not source or source[0] - root_rules[0][0] > root.height * .26:
            return None
        header_page = root.page_number
        heads = source[1]
        labels = source[2]
        for bridge in pages[k + 1:-1]:
            if _page_captions(bridge):
                return None
            outline = _prose_bands(bridge, left, right)
            if len(outline) < 3 or outline[0][0] > bridge.height * .24 or outline[-1][0] < bridge.height * .79:
                return None
            if sum(bool(aligned(bridge, band)) for band in outline) < 2:
                return None
            repeated = _prose_header(bridge, outline, cuts, latest=True)
            if repeated:
                if labels != repeated[2]:
                    return None
                header_page = bridge.page_number
                heads = repeated[1]
        data, new_rows, paths = [], [], []
        for (a, _, _), (b, _, _) in zip(local, local[1:]):
            cells = _cells(_read_chars(page, left, a + 1, right, b - 1), cuts)
            row = [_printed_prose(cell) for cell in cells]
            if not all(row) or row == labels or len(row[0]) > 90 or any(len(item) < 5 for item in row[1:]):
                break
            data.append(cells)
            new_rows.append(row)
            paths.append([_label(row[0], _bbox(cells[0]))])
        if not data:
            return None
        grid = _positioned_grid((left, top, right, local[len(data)][0]), heads, data, paths)
        grid.update(header_rows=0, rows=new_rows, cell_boxes=grid["cell_boxes"][1:], row_paths=paths,
                    column_paths=[[_label(text, _bbox(chars)) | {"physical_page": header_page}]
                                  for text, chars in zip(labels, heads, strict=True)])
        return {**_captioned(grid, cap, "pdf-ruled-prose-rows"), "continuation_status": "linked",
                "header_physical_page": header_page, "caption_physical_page": root.page_number,
                "continuation_head_physical_page": root.page_number, "continued_from_physical_page": previous.page_number,
                "continuation_method": "adjacent_pdf_geometry",
                "continuation_basis": "printed_row_rule_cuts_and_original_column_headings"}
    return None


def _colored_rows(page, frame):
    first, second = frame
    rectangles = [r for r in page.rects if r.get("fill") and r["height"] >= 10 and abs(r["x0"] - first["x0"]) <= 2
                  and abs(r["x1"] - first["x1"]) <= 2 and r["non_stroking_color"] == first["non_stroking_color"]]
    pairs = []
    for left in rectangles:
        right = next((r for r in page.rects if r.get("fill") and abs(r["x0"] - second["x0"]) <= 2
                      and abs(r["x1"] - second["x1"]) <= 2 and abs(r["top"] - left["top"]) <= 2
                      and abs(r["bottom"] - left["bottom"]) <= 2
                      and r["non_stroking_color"] == second["non_stroking_color"]), None)
        if right:
            pairs.append((left, right))
    return sorted(pairs, key=lambda pair: pair[0]["top"])


def _colored_cells(page, pair):
    return [_read_chars(page, r["x0"] + 2, r["top"] + 1, r["x1"] - 2, r["bottom"] - 1) for r in pair]


def _colored_opening(page, caption):
    where = [r for r in page.rects if r.get("fill") and page.width * .24 <= r["width"] <= page.width * .65
             and 10 <= r["height"] <= 48 and 0 <= r["top"] - caption["bottom"] <= 48
             and r.get("non_stroking_color") is not None]
    for left in where:
        for right in where:
            if (not -1 <= right["x0"] - left["x1"] <= 4 or abs(right["top"] - left["top"]) > 1
                    or abs(right["bottom"] - left["bottom"]) > 1
                    or right["non_stroking_color"] == left["non_stroking_color"]):
                continue
            heads = _colored_cells(page, (left, right))
            titles = [_printed_prose(part) for part in heads]
            if all(3 <= len(label) <= 45 and re.search(r"[A-Za-z]", label) for label in titles):
                return (left, right), heads, titles
    return None


def continued_colored_rows(pages):
    """Recover action-style rows identified by printed bands spanning colored columns."""
    current = pages[-1]
    if current.width >= current.height:
        return None
    for j, source in reversed(list(enumerate(pages[:-1]))):
        captions = _page_captions(source)
        if not captions or is_continuation(captions[-1]["text"]):
            continue
        caption = captions[-1]
        if not (opening := _colored_opening(source, caption)):
            continue
        frame, heads, titles = opening
        original = _colored_rows(source, frame)
        if len(original) < 2 or original[-1][0]["bottom"] < source.height * .75:
            continue
        left, right = frame[0]["x0"], frame[1]["x1"]
        for page in pages[j + 1:]:
            pairs = _colored_rows(page, frame)
            if not pairs or pairs[0][0]["top"] > page.height * .24:
                break
            limit = min((c["top"] for c in _page_captions(page)), default=page.height)
            if page.page_number != current.page_number:
                if limit < page.height or pairs[-1][0]["bottom"] < page.height * .79:
                    break
                continue
            groups = [r for r in page.rects if r.get("fill") and abs(r["x0"] - left) <= 2
                      and abs(r["x1"] - right) <= 2 and 9 <= r["height"] <= 48
                      and pairs[0][0]["top"] <= r["top"] < limit
                      and r["non_stroking_color"] not in (frame[0]["non_stroking_color"], frame[1]["non_stroking_color"])]
            if len(groups) < 2 or len({str(r["non_stroking_color"]) for r in groups}) != 1:
                break
            data, labels, values = [], [], []
            for group in groups:
                pair = next((pair for pair in pairs if -.5 <= pair[0]["top"] - group["bottom"] <= 3), None)
                if not pair or pair[0]["bottom"] >= min(limit, page.height * .89):
                    continue
                chars = _read_chars(page, left + 2, group["top"] + 1, right - 2, group["bottom"] - 1)
                label = _printed_prose(chars)
                cells = _colored_cells(page, pair)
                row = [_printed_prose(cell) for cell in cells]
                if label and all(row):
                    labels.append([_label(label, _bbox(chars))])
                    data.append(cells)
                    values.append(row)
            if not data or len({r[0]["text"] for r in labels}) != len(data):
                break
            grid = _positioned_grid((left, pairs[0][0]["top"], right, pairs[-1][0]["bottom"]), heads, data, labels)
            grid.update(header_rows=0, rows=values, cell_boxes=grid["cell_boxes"][1:], row_paths=labels,
                        column_paths=[[_label(t, _bbox(head)) | {"physical_page": source.page_number}]
                                      for t, head in zip(titles, heads, strict=True)])
            return {**_captioned(grid, caption, "pdf-colored-table-sections"), "continuation_status": "linked",
                    "header_physical_page": source.page_number, "caption_physical_page": source.page_number,
                    "continued_from_physical_page": page.page_number - 1, "continuation_method": "adjacent_pdf_geometry",
                    "continuation_basis": "matching_colored_columns_and_printed_full_width_row_headings"}
    return None


def _open_matrix_border(page, left, right, low, high):
    rules = sorted((edge["top"], edge["x0"], edge["x1"])
                   for edge in merge_edges(page.horizontal_edges, 2, 2, 2, 2)
                   if low <= edge["top"] <= high and edge["width"] >= 25)
    return [(y, x1, n0) for y, x0, x1 in rules if abs(x0 - left) <= 3
            for other, n0, n1 in rules if abs(y - other) <= 2 and abs(n1 - right) <= 3 and n0 - x1 >= 35]


def _sparse_matrix_records(page, left, right, top, bottom, cuts):
    rows = []
    for line in _rows_in(page, (left, top, right, bottom)):
        cells = _cells(line, cuts)
        values = [_text(chars) for chars in cells[1:-1] if chars]
        ends = (_text(cells[0]), _text(cells[-1]))
        if all(ends) and values and all(re.fullmatch(r"[✓✔✗✖●○]", value or "") for value in values):
            rows.append(cells)
    return rows


def continued_sparse_matrix(previous, page):
    """Link framed checkmark rows to the parent column labels on the preceding page."""
    captions = _page_captions(previous)
    if not captions or abs(previous.width - page.width) > 3:
        return None
    caption = captions[-1]
    if is_continuation(caption["text"]) or not (frame := _caption_rules(previous, caption, previous.height)):
        return None
    left, top, right, levels = frame
    if len(levels) != 1:
        return None
    separator = levels[0]
    older = _open_matrix_border(previous, left, right, previous.height * .79, previous.height * .95)
    newer = _open_matrix_border(page, left, right, page.height * .08, page.height * .24)
    matches = [(a, b) for a in older for b in newer if max(abs(a[1] - b[1]), abs(a[2] - b[2])) <= 3]
    if len(matches) != 1:
        return None
    (old_end, _, _), (entry, first_cut, last_cut) = matches[0]
    end = next((e["top"] for e in merge_edges(page.horizontal_edges, 2, 2, 2, 2)
                if entry + 14 < e["top"] < page.height * .45 and abs(e["x0"] - left) <= 3
                and abs(e["x1"] - right) <= 3), None)
    if end is None or any(c["top"] < end for c in _page_captions(page)):
        return None
    header = _rows_in(previous, (left, top + 1, right, separator - 1))
    if len(header) != 2:
        return None
    upper = _cells(header[0], [first_cut, last_cut])
    leaves = _glyph_groups([c for c in header[1] if first_cut < c["x0"] <= c["x1"] < last_cut and c["text"].strip()], 9)
    if not 3 <= len(leaves) <= 10 or not all(_text(group) for group in [*upper, *leaves]):
        return None
    centers = [sum(_bbox(chars)[::2]) / 2 for chars in leaves]
    cuts = [first_cut, *[(a+b)/2 for a, b in zip(centers, centers[1:])], last_cut]
    old = _sparse_matrix_records(previous, left, right, separator, old_end, cuts)
    rows = _sparse_matrix_records(page, left, right, entry, end, cuts)
    if len(old) < 2 or len(rows) < 2:
        return None
    parent = _label(_text(upper[1]), _bbox(upper[1]))
    headers = [upper[0], *leaves, upper[2]]
    columns = [[_label(_text(chars), _bbox(chars))] for chars in headers]
    for path in columns[1:-1]:
        path.insert(0, parent)
    row_paths = [[_label(_printed_prose(row[0]), _bbox(row[0]))] for row in rows]
    grid = _positioned_grid((left, entry, right, end), headers, rows, row_paths)
    grid.update(header_rows=0, rows=grid["rows"][1:], cell_boxes=grid["cell_boxes"][1:], row_paths=row_paths,
                column_paths=[[{**part, "physical_page": previous.page_number} for part in path] for path in columns])
    return {**_captioned(grid, caption, "pdf-framed-checkmark-rows"), "continuation_status": "linked",
            "header_physical_page": previous.page_number, "caption_physical_page": previous.page_number,
            "continued_from_physical_page": previous.page_number, "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": "matching_open_matrix_borders_and_printed_checkbox_columns"}


def _paragraph_table_rows(page, left, right, top, bottom, cuts):
    positioned = [(line, _bbox(line)) for line in _rows_in(page, (left, top, right, bottom)) if _bbox(line)]
    positioned.sort(key=lambda pair: pair[1][1])
    gaps = [b[1] - a[1] for (_, a), (_, b) in zip(positioned, positioned[1:]) if 7 <= b[1] - a[1] <= 30]
    if len(gaps) < 4:
        return []
    pitch = median(gaps)
    rows = []
    last = None
    for line, box in positioned:
        columns = _cells(line, cuts)
        if all(columns) and (last is None or box[1] - last >= pitch * 1.16):
            rows.append(columns)
        elif rows:
            for chars, extra in zip(rows[-1], columns, strict=True):
                chars.extend(extra)
        if box[3] - box[1] >= 7:
            last = box[1]
    return rows


def continued_spaced_paragraphs(previous, page):
    """Read a prose table whose PDF separates rows by vertical space."""
    captions = _page_captions(previous)
    if not captions or abs(previous.width - page.width) > 3:
        return None
    caption = captions[-1]
    if is_continuation(caption["text"]) or not (outline := _caption_rules(previous, caption, previous.height)):
        return None
    left, top, right, levels = outline
    if len(levels) != 1:
        return None
    separator = levels[0]
    cuts = _rule_cuts(previous, separator, left, right)
    if not cuts or not 1 <= len(cuts) <= 3:
        return None
    end = next((e["top"] for e in sorted(merge_edges(page.horizontal_edges, 2, 2, 2, 2), key=lambda e: e["top"])
                if page.height * .18 <= e["top"] <= page.height * .56
                and abs(left - e["x0"]) <= 2 and abs(right - e["x1"]) <= 2), None)
    if not end or any(c["top"] < end for c in _page_captions(page)):
        return None
    closing_cuts = _rule_cuts(page, end, left, right)
    if not closing_cuts or len(closing_cuts) != len(cuts) or any(abs(a - b) > 2 for a, b in zip(cuts, closing_cuts, strict=True)):
        return None
    end_of_old = previous.height * .93
    before = _paragraph_table_rows(previous, left, right, separator + 1, end_of_old, cuts)
    after = _paragraph_table_rows(page, left, right, page.height * .105, end - 1, cuts)
    if len(before) < 2 or len(after) < 2 or _bbox(before[-1][-1])[3] < previous.height * .82:
        return None
    if _bbox(after[0][0])[1] > page.height * .24:
        return None
    header = _cells(_read_chars(previous, left, top + 1, right, separator - 1), cuts)
    headings = [_printed_prose(chars) for chars in header]
    if any(not 3 <= len(name) <= 48 for name in headings):
        return None
    values = [[_printed_prose(value) for value in row] for row in after]
    if any(not 2 <= len(row[0]) <= 100 or any(len(value) < 4 for value in row[1:]) for row in values):
        return None
    names = [[_label(values[i][0], _bbox(row[0]))] for i, row in enumerate(after)]
    grid = _positioned_grid((left, _bbox(after[0][0])[1], right, end), header, after, names)
    grid.update(header_rows=0, rows=values, cell_boxes=grid["cell_boxes"][1:], row_paths=names,
                column_paths=[[_label(text, _bbox(chars)) | {"physical_page": previous.page_number}]
                              for text, chars in zip(headings, header, strict=True)])
    return {**_captioned(grid, caption, "pdf-spaced-prose-cells"), "continuation_status": "linked",
            "header_physical_page": previous.page_number, "caption_physical_page": previous.page_number,
            "continued_from_physical_page": previous.page_number, "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": "matching_segmented_closing_rule_and_paragraph_row_spacing"}


def _row_aligned_outline(page, caption):
    rules = sorted((e["top"], e["x0"], e["x1"]) for e in merge_edges(page.horizontal_edges, 2, 2, 2, 2)
                   if e["width"] >= page.width * .58 and e["top"] > caption["bottom"])
    if len(rules) != 3 or rules[0][0] - caption["bottom"] > 125 or rules[-1][0] < page.height * .85 - 2:
        return None
    top, left, right = rules[0]
    if all(abs(l - left) <= 2 and abs(r - right) <= 2 for _, l, r in rules[1:]):
        return left, top, right, rules[1][0], rules[2][0]
    return None


def _consecutive_or_repeated(older, newer):
    previous = [_printed_prose(row[0]) for row in older]
    following = [_printed_prose(row[0]) for row in newer]
    ordinal = [re.fullmatch(r"(\d{1,3})[.．]?", value) for value in [*previous, *following]]
    if all(ordinal) and len(older) >= 3:
        ids = [int(found[1]) for found in ordinal]
        dates = [_printed_prose(row[1]) for row in [*older, *newer]]
        return ids == list(range(ids[0], ids[0] + len(ids))) and all(
            re.search(r"\d{1,2}[./-]\d{1,2}[./-]\d{4}", value) for value in dates
        )
    if len(newer) < 5 or len(newer) % 2 == 0 or previous[-1] != following[0]:
        return False
    rows = [older[-1], *newer]
    parents = [_printed_prose(row[0]) for row in rows]
    children = [_printed_prose(row[1]) for row in rows]
    first, second = children[:2]
    return first != second and parents[::2] == parents[1::2] and len(set(parents[::2])) == len(parents) // 2 and (
        children == [first, second] * (len(children) // 2)
    )


def _parameter_matrix_records(lines):
    rows = []
    for cells in lines:
        if cells[0] and all(re.fullmatch(r"[+−-]?\d+(?:\.\d+)?", _printed_prose(field)) for field in cells[1:-1]):
            rows.append(cells)
        elif rows and not any(cells[1:-1]):
            rows[-1][0].extend(cells[0])
            rows[-1][-1].extend(cells[-1])
        elif rows:
            break
    if len({_printed_prose(row[0]) for row in rows}) != len(rows):
        return []
    return rows


def continued_aligned_rows(previous, page):
    """Verify ordered records inside equal-width frames across a page break."""
    captions = _page_captions(previous)
    if not captions or abs(previous.width - page.width) > 3:
        return None
    caption = captions[-1]
    if is_continuation(caption["text"]) or not (outline := _row_aligned_outline(previous, caption)):
        return None
    left, top, right, separator, close = outline
    rules = sorted((e["top"], e["x0"], e["x1"]) for e in merge_edges(page.horizontal_edges, 2, 2, 2, 2)
                   if abs(e["width"] - (right - left)) <= 3 and .06 * page.height <= e["top"] <= .9 * page.height)
    if len(rules) < 2:
        return None
    y, a, b = rules[0]
    end = next((y1 for y1, x0, x1 in rules[1:] if abs(a - x0) <= 2 and abs(b - x1) <= 2), None)
    if end is None or end <= y + 25 or y > page.height * .24 or abs(a - left) > 45 or any(
        item["top"] < end for item in _page_captions(page)
    ):
        return None
    cuts = _rule_cuts(previous, separator, left, right)
    new_cuts = _rule_cuts(page, end, a, b)
    if not cuts or not new_cuts or not 3 <= len(cuts) <= 7 or len(cuts) != len(new_cuts):
        return None
    if any(abs(x - cut - (a - left)) > 3 for cut, x in zip(cuts, new_cuts, strict=True)):
        return None
    body = _rows_in(previous, (left, separator + 1, right, close - 1))
    if not body:
        return None
    old = [_cells(line, cuts) for line in body]
    new = [_cells(line, new_cuts) for line in _rows_in(page, (a, y + 1, b, end - 1))]
    heading_chars = [[] for _ in range(len(cuts) + 1)]
    for line in _rows_in(previous, (left, top + 1, right, separator - 1)):
        for group in _glyph_groups(line, 9):
            if box := _bbox(group):
                heading_chars[bisect_right(cuts, (box[0] + box[2]) / 2)].extend(group)
    titles = [_printed_prose(chars) for chars in heading_chars]
    if not all(titles):
        return None
    numbered = False
    if re.fullmatch(r"publication|references?|source|文献|来源", titles[-1], re.I):
        before = _parameter_matrix_records(old)
        new = _parameter_matrix_records(new)
        if len(before) < 2 or len(new) < 2:
            return None
        if new[-1][-1] and _bbox(new[-1][-1])[3] >= end - 27:
            new[-1][-1] = []
        stubs = 1
    else:
        if len(new) < 2 or any(not all(row) for row in [*old, *new]) or not _consecutive_or_repeated(old, new):
            return None
        if not all(re.fullmatch(r"[+-]?\d+(?:\.\d+)?\s*(?:°C)?", _printed_prose(row[-1])) for row in [*old, *new]):
            return None
        numbered = bool(re.fullmatch(r"\d{1,3}\.?", _printed_prose(new[0][0])))
        stubs = 1 if numbered else 2
    paths = [[_label(_printed_prose(field), _bbox(field)) for field in row[:stubs]] for row in new]
    if numbered:
        for path in paths:
            path[0]["text"] = path[0]["text"].rstrip(".．")
    grid = _positioned_grid((a, y, b, end), heading_chars, new, paths)
    grid.update(header_rows=0, rows=[[_printed_prose(c) if c else None for c in row] for row in new],
                cell_boxes=grid["cell_boxes"][1:], row_paths=paths,
                column_paths=[[_label(text, _bbox(chars)) | {"physical_page": previous.page_number}]
                              for text, chars in zip(titles, heading_chars, strict=True)])
    return {**_captioned(grid, caption, "pdf-aligned-ordered-rows"), "continuation_status": "linked",
            "header_physical_page": previous.page_number, "caption_physical_page": previous.page_number,
            "continued_from_physical_page": previous.page_number, "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": "equal_width_frames_and_verified_record_structure"}


def _publication_cells(page, bounds, cuts):
    lines = [_cells(line, cuts) for line in _rows_in(page, bounds)]
    rows = []
    pending = None
    active = None
    for line in lines:
        head = _printed_prose(line[0])
        citation_tail = re.fullmatch(r"(?:(?:et\s+)?al\.\s*)?\(?\d{4}[a-z]?\)?", head, re.I)
        if pending and citation_tail:
            for field, extra in zip(pending, line, strict=True):
                field.extend(extra)
            rows.append(pending)
            active = pending
            pending = None
        elif head and re.search(r"[A-Za-z\u3400-\u9fff]", head) and not citation_tail:
            pending = line
            active = None
        elif pending:
            pending = None
        elif active and not head:
            for field, extra in zip(active, line, strict=True):
                field.extend(extra)
    return rows


def continued_publication_rows(pages):
    """Read comparative literature tables across several pages of wrapped records."""
    page = pages[-1]
    if page.width <= page.height:
        return None
    for j, root in reversed(list(enumerate(pages[:-1]))):
        captions = _page_captions(root)
        if not captions or is_continuation(captions[-1]["text"]):
            continue
        caption = captions[-1]
        outline = _caption_rules(root, caption, root.height, caption_gap=42)
        if not outline or len(outline[3]) != 2:
            continue
        left, top, right, (split, end) = outline
        cuts = _rule_cuts(root, split, left, right)
        if not cuts or not 3 <= len(cuts) <= 8 or end < root.height * .79:
            continue
        glyphs = _cells(_read_chars(root, left, top + 1, right, split - 1), cuts)
        titles = [_printed_prose(chars) for chars in glyphs]
        if not all(titles) or not re.fullmatch(r"(?i:publication|references?|citation|study|article|文献|研究)", titles[0]):
            continue
        preceding = _publication_cells(root, (left, split, right, end), cuts)
        if len(preceding) < 2:
            continue
        anchor = _label(_printed_prose(preceding[-1][0]), _bbox(preceding[-1][0])) | {"physical_page": root.page_number}
        for part in pages[j+1:]:
            rules = _prose_bands(part, left, right)
            if len(rules) < 2 or abs(root.width - part.width) > 3:
                break
            upper, lower = rules[0], rules[-1]
            if upper[0] > part.height * .24 or lower[0] < part.height * .42 or any(
                item["top"] < lower[0] for item in _page_captions(part)
            ):
                break
            edges = [_rule_cuts(part, *rule) for rule in (upper, lower)]
            if any(not edge or len(edge) != len(cuts) or
                   any(abs(a - b) > 2 for a, b in zip(edge, cuts, strict=True)) for edge in edges):
                break
            body = (left, upper[0], right, lower[0])
            data = _publication_cells(part, body, cuts)
            leading = [[] for _ in glyphs]
            for line in _rows_in(part, body):
                segments = _cells(line, cuts)
                if segments[0]:
                    break
                for field, chars in zip(leading, segments, strict=True):
                    field.extend(chars)
            is_fragment = all(not field for field in leading[:2]) and any(
                len(_printed_prose(field)) >= 15 for field in leading[2:]
            )
            if not data and not is_fragment:
                break
            if part.page_number != page.page_number:
                if data:
                    anchor = _label(_printed_prose(data[-1][0]), _bbox(data[-1][0])) | {"physical_page": part.page_number}
                continue
            # Long cells at the lower rule can continue; retain the fully printed fields on this page.
            if data:
                for k, chars in enumerate(data[-1][1:], 1):
                    if chars and _bbox(chars)[3] >= lower[0] - 29:
                        data[-1][k] = []
            paths = [[_label(_printed_prose(row[0]), _bbox(row[0]))] for row in data]
            if is_fragment:
                data.insert(0, leading)
                paths.insert(0, [anchor])
            box = (left, upper[0], right, lower[0])
            grid = _positioned_grid(box, glyphs, data, paths)
            grid.update(header_rows=0, rows=[[_printed_prose(c) if c else None for c in row] for row in data],
                        cell_boxes=grid["cell_boxes"][1:], row_paths=paths,
                        fragment_rows=[0] if is_fragment else [],
                        column_paths=[[_label(text, _bbox(chars)) | {"physical_page": root.page_number}]
                                      for text, chars in zip(titles, glyphs, strict=True)])
            return {**_captioned(grid, caption, "pdf-continued-publication-rows"), "continuation_status": "linked",
                    "header_physical_page": root.page_number, "caption_physical_page": root.page_number,
                    "continued_from_physical_page": page.page_number - 1, "continuation_method": "adjacent_pdf_geometry",
                    "continuation_basis": "repeated_segmented_rules_and_printed_author_year_rows"}
    return None


def _grouped_stat_table(previous, page, caption, frame):
    top, left, right = frame[0]
    parent_cuts = _rule_cuts(page, top, left, right)
    if not parent_cuts or len(parent_cuts) < 2 or len(frame) < 5:
        return None
    separator = frame[1][0]
    cuts = _rule_cuts(page, separator, left, right)
    if not cuts or len(cuts) != len(parent_cuts) * 3 or any(
        abs(parent - cut) > 2 for parent, cut in zip(parent_cuts, cuts[::3], strict=True)
    ):
        return None
    head = _cells(_read_chars(page, left, top + 1, right, separator - 1), parent_cuts)
    label_pattern = re.compile(r"(.{2,40})\s+\(\s*min(?:imum)?\s*/\s*max(?:imum)?\s*/\s*mean\s*\)", re.I)
    parents = [label_pattern.fullmatch(_printed_prose(field)) for field in head[1:]]
    if not all(parents) or not head[0]:
        return None
    groups = [[_label(match[1], _bbox(field)), _label(statistic, _bbox(field))]
              for match, field in zip(parents, head[1:], strict=True) for statistic in ("min", "max", "mean")]
    paths, rows, names = [], [], []
    current_name = _label(_printed_prose(head[0]), _bbox(head[0]))
    for start, end in zip(frame[1:], frame[2:]):
        next_cuts = _rule_cuts(page, *end)
        if not next_cuts or len(next_cuts) != len(cuts) or any(
            abs(a - b) > 2 for a, b in zip(cuts, next_cuts, strict=True)
        ):
            return None
        body = _rows_in(page, (left, start[0] + 1, right, end[0] - 1))
        band = [_cells(line, cuts) for line in body]
        if band and all(row[0] and not any(row[1:]) for row in band):
            if len(names) < 2:
                return None
            fields = [char for row in band for char in row[0]]
            current_name = _label(_printed_prose(fields), _bbox(fields))
            names = []
            continue
        for row in band:
            name = _printed_prose(row[0])
            values = [_printed_prose(field) for field in row[1:]]
            if not name or name in names or not all(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value) for value in values):
                return None
            numbers = [float(value) for value in values]
            if not all(low <= mean <= high for low, high, mean in zip(numbers[::3], numbers[1::3], numbers[2::3], strict=True)):
                return None
            names.append(name)
            paths.append([current_name, _label(name, _bbox(row[0]))])
            rows.append(row)
    if len(rows) < 4 or len(names) < 2 or len({tuple(label["text"] for label in path) for path in paths}) != len(rows):
        return None
    grid = _positioned_grid((left, top, right, frame[-1][0]), [head[0], *[field for field in head[1:] for _ in range(3)]],
                            rows, paths)
    grid.update(header_rows=0, rows=[[_printed_prose(field) for field in row] for row in rows],
                cell_boxes=grid["cell_boxes"][1:], row_paths=paths,
                column_paths=[[], *groups])
    return {**_captioned(grid, caption, "pdf-grouped-min-max-mean"), "continuation_status": "linked",
            "header_physical_page": page.page_number, "caption_physical_page": previous.page_number,
            "continued_from_physical_page": previous.page_number, "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": "caption_seam_and_positioned_statistic_triplets"}


def _statistic_header_after_break(page, top, separator, left, right, cuts, *, lower_line=None):
    parent_cuts = _rule_cuts(page, top, left, right)
    if not parent_cuts or len(parent_cuts) < 2 or len(cuts) != len(parent_cuts) * 3:
        return None
    if any(abs(a - b) > 2 for a, b in zip(parent_cuts, cuts[::3], strict=True)):
        return None
    lines = _rows_in(page, (left, top + 1, right, separator - 1))
    if len(lines) == 1 and lower_line:
        lines.append(lower_line)
    if len(lines) != 2:
        return None
    parents = _cells(lines[0], parent_cuts)
    leaves = _cells(lines[1], cuts)
    groups = [_text(chars) or "" for chars in parents[1:]]
    statistics = [(_text(chars) or "").casefold() for chars in leaves[1:]]
    if (not all(groups) or len(set(groups)) != len(groups)
            or statistics != ["min", "max", "mean"] * len(groups)):
        return None
    group_labels = [_label(label, _bbox(chars)) for label, chars in zip(groups, parents[1:], strict=True)]
    stub = [_label(_text(parents[0]), _bbox(parents[0]))] if parents[0] else []
    return [stub, *[
        [group_labels[i//3], _label(_text(chars), _bbox(chars))]
        for i, chars in enumerate(leaves[1:])
    ]]


def table_after_caption_break(previous, page):
    """Bind a ruled table to a caption left at the bottom of the preceding page."""
    captions = _page_captions(previous)
    if not captions or abs(previous.width - page.width) > 3:
        return None
    caption = captions[-1]
    if caption["top"] < previous.height * .66 or is_continuation(caption["text"]):
        return None
    trailing = _rows_in(previous, (previous.bbox[0], caption["bottom"], previous.bbox[2], previous.height * .95))
    if len(trailing) > 3 or any(len(re.findall(r"\d+(?:\.\d+)?", _text(line) or "")) >= 3 for line in trailing):
        return None
    rules = sorted((e["top"], e["x0"], e["x1"]) for e in merge_edges(page.horizontal_edges, 2, 2, 2, 2)
                   if e["width"] >= page.width * .37 and e["x0"] >= 20)
    if len(rules) < 2 or rules[0][0] > page.height * .19:
        return None
    top, left, right = rules[0]
    same_width = [(y, a, b) for y, a, b in rules if abs(a - left) <= 2 and abs(b - right) <= 2]
    if any(c["top"] < same_width[-1][0] for c in _page_captions(page)):
        return None
    if len(same_width) > 3 and right - left >= page.width * .5:
        return _grouped_stat_table(previous, page, caption, same_width)
    if len(same_width) not in {2, 3}:
        return None
    open_end = len(same_width) == 2
    separator = same_width[1][0]
    end = page.height * .90 if open_end else same_width[-1][0]
    cuts = _rule_cuts(page, separator, left, right)
    if not cuts or not 2 <= len(cuts) <= 9:
        return None
    header = _cells(_read_chars(page, left, top + 1, right, separator - 1), cuts)
    titles = [_printed_prose(chars) for chars in header]
    numbered = bool(re.fullmatch(r"(?i:id|no\.?|序号)", titles[0]))
    if open_end and (not numbered or _page_captions(page)):
        return None
    body = _rows_in(page, (left, separator + 1, right, end - 1))
    stat_paths = _statistic_header_after_break(page, top, separator, left, right, cuts)
    if not stat_paths and body:
        stat_paths = _statistic_header_after_break(page, top, separator, left, right, cuts, lower_line=body[0])
        if stat_paths:
            body = body[1:]
    if not stat_paths and (right - left < page.width * .5 or any(not 2 <= len(name) <= 65 for name in titles)):
        return None
    prior = [(e["top"], e["x0"], e["x1"]) for e in merge_edges(previous.horizontal_edges, 2, 2, 2, 2)
             if e["width"] >= previous.width * .5 and e["top"] >= caption["bottom"]]
    rows = [_cells(line, cuts) for line in body]
    if prior:
        if len(prior) != 2 or any(abs(left - a) > 2 or abs(right - b) > 2 for _, a, b in prior):
            return None
        old_top, old_sep = sorted(y for y, _, _ in prior)
        old_cuts = _rule_cuts(previous, old_sep, left, right)
        if not old_cuts or len(old_cuts) != len(cuts) or any(abs(a - b) > 2 for a, b in zip(old_cuts, cuts, strict=True)):
            return None
        old_header = _cells(_read_chars(previous, left, old_top + 1, right, old_sep - 1), cuts)
        if not all(old_header) or _rows_in(previous, (left, old_sep + 3, right, previous.height * .94)):
            return None
        year_column = next((i for i, title in enumerate(titles)
                            if re.fullmatch(r"(?:year(?: of .{3,35})?|(?:建成|建设)?年份)", title, re.I)), None)
        if year_column is None or year_column == 0:
            return None
        anchors = [(_bbox(row[year_column])[1] + _bbox(row[year_column])[3]) / 2 for row in rows
                   if re.fullmatch(r"(?:19|20)\d{2}", _text(row[year_column]) or "")]
        if len(anchors) < 2 or anchors != sorted(set(anchors)):
            return None
        intervals = [(x + z) / 2 for x, z in zip(anchors, anchors[1:])]
        bands = [[] for _ in anchors]
        for line in body:
            box = _bbox(line)
            bands[bisect_right(intervals, (box[1] + box[3]) / 2)].extend(line)
        rows = [_cells(band, cuts) for band in bands]
        stub_count = 1
    else:
        value = r"[+-]?\d+(?:\.\d+)?"
        triplet = re.compile(rf"{value}(?:\s*/\s*{value}){{2}}")
        numeric = []
        for j, values in enumerate(zip(*rows, strict=True)):
            if numbered and j == 0:
                continue
            printed = [_printed_prose(chars) for chars in values]
            if all(re.fullmatch(rf"{value}(?:%| °C)?", text) for text in printed) or (
                re.search(r"\bmin\s*/\s*max\s*/\s*mean\b", titles[j], re.I)
                and all(triplet.fullmatch(text) for text in printed)
            ):
                numeric.append(j)
        if not numeric or numeric[0] < 1 or numeric != list(range(numeric[0], len(titles))):
            return None
        stub_count = numeric[0]
    if len(rows) < 2 or any(not all(row) for row in rows):
        return None
    if open_end:
        ids = [_printed_prose(row[0]) for row in rows]
        if len(ids) < 3 or not all(value.isdecimal() for value in ids):
            return None
        order = [int(value) for value in ids]
        if order != list(range(order[0], order[0]+len(order))):
            return None
    paths = [[_label(_printed_prose(field), _bbox(field)) for field in row[:stub_count]] for row in rows]
    if len({tuple(label["text"] for label in path) for path in paths}) != len(paths):
        return None
    grid = _positioned_grid((left, top, right, end), header, rows, paths)
    grid.update(rows=[titles, *[[_printed_prose(chars) for chars in row] for row in rows]],
                column_paths=stat_paths or [[_label(name, _bbox(chars))]
                                            for name, chars in zip(titles, header, strict=True)])
    return {**_captioned(grid, caption, "pdf-table-after-caption-break"), "continuation_status": "linked",
            "header_physical_page": page.page_number, "caption_physical_page": previous.page_number,
            "continued_from_physical_page": previous.page_number, "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": "caption_at_page_end_and_complete_ruled_table_at_next_page_top"}


def continued_percent_statistics(previous, page):
    captions = _page_captions(previous)
    if not captions or abs(previous.width - page.width) > 3:
        return None
    caption = captions[-1]
    if not re.search(r"percent(?:age|al)?\s+differences?", caption["text"], re.I):
        return None
    outlines = sorted((e["top"], e["x0"], e["x1"]) for e in merge_edges(page.horizontal_edges, 2, 2, 2, 2)
                      if e["width"] >= page.width*.65 and e["x0"] > 18)
    if len(outlines) < 2:
        return None
    top, left, right = outlines[0]
    end, end_left, end_right = outlines[1]
    if top > page.height*.24 or abs(end_left-left)>2 or abs(end_right-right)>3:
        return None
    major = _rule_cuts(page, top, left, right)
    minor = _rule_cuts(page, end, end_left, end_right)
    if len(major or ()) != 6 or len(minor or ()) != 12 or any(
        abs(a-b)>2 for a,b in zip(major, minor[::2], strict=True)
    ):
        return None
    head = _caption_rules(previous, caption, previous.height, caption_gap=28)
    if not head or len(head[3]) != 1:
        return None
    old_left, old_top, old_right, (old_end,) = head
    parent_cuts = _rule_cuts(previous, old_end, old_left, old_right)
    if len(parent_cuts or ()) != 2 or any(abs(a-b)>2 for a,b in zip(parent_cuts, major[::3], strict=True)):
        return None
    parents = _cells(_read_chars(previous, old_left, old_top+1, old_right, old_end-1), parent_cuts)
    lines = _rows_in(page, (left, top+1, right, end-1))
    if len(lines)<4 or parents[0] or not all(re.search(r"\bvs\b", _printed_prose(x), re.I) for x in parents[1:]):
        return None
    stats = _cells(lines[0], major)
    if stats[0] or [_printed_prose(x).casefold() for x in stats[1:]] != ["min", "max", "mean"]*2:
        return None
    data = [_cells(line, minor) for line in lines[1:]]
    paths = [[_label(_printed_prose(row[0]), _bbox(row[0]))] for row in data if row[0]]
    if len(paths) != len(data) or len({path[0]["text"] for path in paths}) != len(paths):
        return None
    values = [[_printed_prose(field) for field in row] for row in data]
    for row in values:
        if any(not re.fullmatch(rf"[+-]?\d+(?:\.\d+)?{'%' if j % 2 else ''}", number)
               for j, number in enumerate(row[1:], 1)):
            return None
    axes = [[]]
    for j, field in enumerate(stats[1:]):
        group = parents[1+j//3]
        origin = _label(_printed_prose(group), _bbox(group)) | {"physical_page": previous.page_number}
        title = _printed_prose(field)
        axes.extend([[origin, _label(f"{title} ({unit})", _bbox(field)) | {"printed_text": title}]
                     for unit in ("percentage", "absolute")])
    grid = _positioned_grid((left, top, right, end), [[], *[field for field in stats[1:] for _ in range(2)]], data, paths)
    grid.update(header_rows=0, rows=values, cell_boxes=grid["cell_boxes"][1:], row_paths=paths, column_paths=axes)
    return {**_captioned(grid, caption, "pdf-continued-percent-statistics"), "continuation_status": "linked",
            "header_physical_page": previous.page_number, "caption_physical_page": previous.page_number,
            "continued_from_physical_page": previous.page_number, "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": "aligned_two_level_frame_and_alternating_printed_percent_signs"}


def continued_banded_records(previous, page):
    """Read repeated subrows inside a printed group that spans multiple cells."""
    captions = _page_captions(previous)
    if not captions or abs(previous.width - page.width) > 3:
        return None
    caption = captions[-1]
    if is_continuation(caption["text"]) or not (frame := _caption_rules(previous, caption, previous.height)):
        return None
    left, top, right, levels = frame
    if len(levels) < 4 or levels[-1] < previous.height * .8:
        return None
    separator = levels[0]
    cuts = _rule_cuts(previous, separator, left, right)
    if not cuts or not 4 <= len(cuts) <= 9:
        return None
    header = _cells(_read_chars(previous, left, top + 1, right, separator - 1), cuts)
    heads = [_printed_prose(chars) for chars in header]
    expected_headers = (
        r"研究(?:区域|区)|study (?:area|site)|location",
        r"(?:监测|评价)?指标|metric|indicator",
        r"(?:研究|监测|评估)?方法|(?:study|research|assessment) method",
    )
    if not all(heads) or not all(re.fullmatch(pat, text, re.I) for pat, text in zip(expected_headers, heads)):
        return None
    rules = _prose_bands(page, left, right)
    if len(rules) < 3 or rules[0][0] > page.height * .24:
        return None
    limit = min((item["top"] for item in _page_captions(page)), default=page.height)
    rows, labels = [], []
    marker = re.compile(r"[^、,，;；()（）]+[（(][A-Za-z]\s*[)）]")
    sign = re.compile(r"[+\-–−](?:/[+\-–−])?")
    for begin, end in zip(rules, rules[1:]):
        y0, y1 = begin[0], end[0]
        if y1 > limit:
            break
        actual = _rule_cuts(page, *end)
        if not actual or len(actual) != len(cuts) or any(abs(a - b) > 2 for a, b in zip(actual, cuts, strict=True)):
            break
        raw = sorted(_rows_in(page, (left, y0 + 1, right, y1 - 1)), key=lambda row: _bbox(row)[1])
        lines = [_cells(line, cuts) for line in raw]
        combined = [sum(pieces, []) for pieces in zip(*lines, strict=True)]
        if not combined or not combined[0]:
            continue
        indicators = [line for line in lines if line[1]]
        # A vertically merged method must not be assigned to the nearest indicator.
        if len(indicators) < 2 or not all(
            marker.fullmatch(_printed_prose(line[1])) and line[2]
            and sign.fullmatch(_printed_prose(line[3])) and line[4] for line in indicators
        ) or any(any(line[2:5]) for line in lines if not line[1]):
            continue
        area = re.sub(r"(?<=[\u3400-\u9fff]) (?=[\u3400-\u9fff])", "", _printed_prose(combined[0]))
        parent = _label(area, _bbox(combined[0]))
        for line in indicators:
            cells = [combined[0], *line[1:5], *([] for _ in line[5:])]
            labels.append([parent, _label(_printed_prose(line[1]), _bbox(line[1]))])
            rows.append(cells)
    if len(rows) < 2 or len({tuple(part["text"] for part in path) for path in labels}) != len(rows):
        return None
    grid = _positioned_grid((left, rules[0][0], right, rules[-1][0]), header, rows, labels)
    grid.update(header_rows=0, rows=[[_printed_prose(cell) if cell else None for cell in row] for row in rows],
                cell_boxes=grid["cell_boxes"][1:], row_paths=labels,
                column_paths=[[_label(name, _bbox(chars)) | {"physical_page": previous.page_number}]
                              for name, chars in zip(heads, header, strict=True)])
    return {**_captioned(grid, caption, "pdf-banded-study-indicators"), "continuation_status": "linked",
            "header_physical_page": previous.page_number, "caption_physical_page": previous.page_number,
            "continued_from_physical_page": previous.page_number, "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": "matching_group_boundaries_and_printed_subrow_codes"}


def continued_numeric_reference_rows(pages):
    """Carry printed headers over a ruled table of numeric values and wrapped references."""
    page = pages[-1]
    if len(pages) < 2 or page.width <= page.height:
        return None
    for i in range(len(pages) - 2, -1, -1):
        root = pages[i]
        captions = _page_captions(root)
        if not captions:
            continue
        caption = captions[-1]
        if is_continuation(caption["text"]) or not (frame := _caption_rules(root, caption, root.height, caption_gap=42)):
            return None
        left, top, right, levels = frame
        if len(levels) < 2 or levels[-1] < root.height * .79:
            return None
        separator = levels[0]
        cuts = _rule_cuts(root, separator, left, right)
        if not cuts or not 4 <= len(cuts) <= 13:
            return None
        heading = _cells(_read_chars(root, left, top + 1, right, separator - 1), cuts)
        titles = [_printed_prose(field) for field in heading]
        if (not all(titles) or len(set(titles)) != len(titles)
                or not re.fullmatch(r"publication|references?|citations?|source|参考文献|来源", titles[-1], re.I)):
            return None
        for part in pages[i + 1:]:
            rules = _prose_bands(part, left, right)
            if (len(rules) < 2 or rules[0][0] > part.height * .24
                    or (part is not page and rules[-1][0] < part.height * .77)
                    or any(cap["top"] < rules[-1][0] for cap in _page_captions(part))):
                return None
            for edge in (rules[0], rules[-1]):
                actual = _rule_cuts(part, *edge)
                if not actual or len(actual) != len(cuts) or any(abs(a - b) > 2 for a, b in zip(actual, cuts, strict=True)):
                    return None
        first, last = rules[0][0], rules[-1][0]
        rows = []
        for line in _rows_in(page, (left, first + 1, right, last - 1)):
            cells = _cells(line, cuts)
            values = [_printed_prose(field) for field in cells]
            if values[0] and all(_MEASURE.fullmatch(value) for value in values[1:-1]):
                rows.append(cells)
            elif rows and not any(values[1:-1]):
                rows[-1][0].extend(cells[0])
                rows[-1][-1].extend(cells[-1])
            elif any(values[1:-1]):
                return None
        if len(rows) < 2:
            return None
        paths = [[_label(_printed_prose(row[0]), _bbox(row[0]))] for row in rows]
        if len({path[0]["text"] for path in paths}) != len(rows):
            return None
        # Bibliography blocks may continue below the page break.
        if rows[-1][-1] and _bbox(rows[-1][-1])[3] >= last - 29 and last > page.height * .8:
            rows[-1][-1] = []
        grid = _positioned_grid((left, first, right, last), heading, rows, paths)
        grid.update(header_rows=0, rows=[[_printed_prose(field) if field else None for field in row] for row in rows],
                    cell_boxes=grid["cell_boxes"][1:], row_paths=paths,
                    column_paths=[[_label(title, _bbox(field)) | {"physical_page": root.page_number}]
                                  for title, field in zip(titles, heading, strict=True)])
        return {**_captioned(grid, caption, "pdf-ruled-numeric-reference-rows"), "continuation_status": "linked",
                "header_physical_page": root.page_number, "caption_physical_page": root.page_number,
                "continued_from_physical_page": page.page_number - 1, "continuation_method": "adjacent_pdf_geometry",
                "continuation_basis": "matching_segmented_rules_and_numeric_row_anchors"}
    return None


def continued_segmented_matrix(previous, page):
    """Carry a grouped header over a repeated frame with printed cell boundaries."""
    captions = _page_captions(previous)
    if not captions or abs(previous.width - page.width) > 2:
        return None
    caption = captions[-1]
    if is_continuation(caption["text"]) or not (frame := _caption_rules(previous, caption, previous.height)):
        return None
    left, top, right, levels = frame
    if len(levels) < 4 or levels[-1] < previous.height * .8:
        return None
    prior = [(y, _rule_cuts(previous, y, left, right)) for y in levels]
    first = next((i for i, (_, cuts) in enumerate(prior) if cuts and len(cuts) >= 8), None)
    if first is None or first == 0 or len(prior) - first < 3:
        return None
    cuts = prior[first][1]

    def aligned(actual):
        return actual and len(actual) == len(cuts) and all(abs(a-b) <= 2 for a, b in zip(actual, cuts, strict=True))

    if not all(aligned(actual) for _, actual in prior[first:-1]):
        return None
    next_caption = min((cap["top"] for cap in _page_captions(page)), default=page.height)
    rules = [(y, _rule_cuts(page, y, a, b)) for y, a, b in _prose_bands(page, left, right) if y < next_caption]
    start = next((i for i, (_, actual) in enumerate(rules) if aligned(actual)), None)
    if start is None or rules[start][0] > page.height * .2 or len(rules) - start < 4:
        return None
    bottom = prior[first - 1][0]
    header_lines = _rows_in(previous, (left, top + 1, right, bottom - 1))
    if len(header_lines) < 2:
        return None
    leaves = _cells(header_lines[-1], cuts)
    labels = [_text(field) or "" for field in leaves]
    groups = [i for i, label in enumerate(labels) if re.fullmatch(r"[A-Z][A-Z0-9_-]{0,5}", label)]
    if len(groups) < 4 or len(groups) % 2 or groups != list(range(groups[0], groups[-1] + 1)):
        return None
    if groups[0] < 1 or len(set(labels[groups[0]:groups[0] + 2])) != 2 or any(
        labels[i] != labels[groups[0] + (i - groups[0]) % 2] for i in groups
    ):
        return None
    header = _cells([char for line in header_lines[:-1] for char in line], cuts)
    paths = [[_label(_printed_prose(field), _bbox(field))] if field else [] for field in header]
    walls = [left, *cuts, right]
    parents = set()
    for a, b in zip(groups[::2], groups[1::2], strict=True):
        center = (walls[a] + walls[b+1]) / 2
        names = [_label(_text(run), _bbox(run)) for line in header_lines[:-1] for run in _glyph_groups(line, 12)
                 if abs((_bbox(run)[0] + _bbox(run)[2]) / 2 - center) <= 7 and _text(run)]
        if len(names) != 1 or names[0]["text"] in parents:
            return None
        parents.add(names[0]["text"])
        for j in (a, b):
            paths[j] = [names[0], _label(labels[j], _bbox(leaves[j]))]
    if not all(paths):
        return None
    rows, row_paths = [], []
    for (upper, _), (lower, actual) in zip(rules[start:], rules[start+1:]):
        if not aligned(actual) and lower != rules[-1][0]:
            return None
        if not 10 <= lower - upper <= 70:
            return None
        fields = _cells(_read_chars(page, left, upper + 1, right, lower - 1), cuts)
        stub = [_label(_printed_prose(field), _bbox(field)) for field in fields[:groups[0]] if field]
        values = [_printed_prose(field) for field in fields[groups[0]:]]
        if len(stub) < groups[0] or not any(values) or not all(
            not value or _MEASURE.fullmatch(value) or re.fullmatch(r"[–—−-]", value) for value in values
        ):
            return None
        row_paths.append(stub)
        rows.append(fields)
    if len(rows) < 3 or len({tuple(part["text"] for part in row) for row in row_paths}) != len(rows):
        return None
    grid = _positioned_grid((left, rules[start][0], right, rules[-1][0]), header, rows, row_paths)
    grid.update(header_rows=0, rows=[[_printed_prose(field) if field else None for field in row] for row in rows],
                cell_boxes=grid["cell_boxes"][1:], row_paths=row_paths,
                column_paths=[[part | {"physical_page": previous.page_number} for part in path] for path in paths])
    return {**_captioned(grid, caption, "pdf-segmented-header-matrix"), "continuation_status": "linked",
            "header_physical_page": previous.page_number, "caption_physical_page": previous.page_number,
            "continued_from_physical_page": previous.page_number, "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": "matching_printed_cell_seams_and_repeating_column_groups"}


def continued_presence_rows(pages):
    """Carry site and treatment labels over printed presence matrices."""
    page = pages[-1]
    mark = re.compile(r"[+✓√☑]")
    for i in range(len(pages) - 2, -1, -1):
        root = pages[i]
        caps = _page_captions(root)
        if not caps:
            continue
        caption = caps[-1]
        if is_continuation(caption["text"]) or not (frame := _caption_rules(root, caption, root.height, caption_gap=80)):
            return None
        left, top, right, levels = frame
        if len(levels) != 2 or levels[-1] < root.height * .79:
            return None
        separator, _ = levels
        cuts = _rule_cuts(root, separator, left, right)
        parents = _rule_cuts(root, top, left, right)
        if not parents or not cuts or len(parents) < 2 or len(cuts) % len(parents):
            return None
        group_size = len(cuts) // len(parents)
        if not 2 <= group_size <= 5 or any(abs(a - b) > 2 for a,b in zip(parents, cuts[::group_size], strict=True)):
            return None
        lines = _rows_in(root, (left, top + 1, right, separator - 1))
        if len(lines) < 2:
            return None
        upper = _cells([char for line in lines[:-1] for char in line], parents)
        lower = _cells(lines[-1], cuts)[1:]
        codes = [_text(field) or "" for field in lower]
        first_codes = codes[:group_size]
        if (len(set(first_codes)) != group_size or codes != first_codes * len(parents)
                or not all(re.fullmatch(r"[A-Z][A-Z0-9_-]{0,4}", text) for text in first_codes)
                or not all(upper)):
            return None
        names = [_label(_printed_prose(field), _bbox(field)) for field in upper[1:]]
        if len({name["text"] for name in names}) != len(names):
            return None
        for part in pages[i+1:]:
            bands = _prose_bands(part, left, right)
            if (len(bands) != 2 or bands[0][0] > part.height * .20
                    or (part is not page and bands[-1][0] < part.height * .79)
                    or any(c["top"] < bands[-1][0] for c in _page_captions(part))):
                return None
            if any(not (actual := _rule_cuts(part, *edge)) or len(actual) != len(cuts)
                   or any(abs(a - b) > 2 for a, b in zip(actual, cuts, strict=True)) for edge in bands):
                return None
        y0, y1 = bands[0][0], bands[-1][0]
        rows, row_paths = [], []
        for line in _rows_in(page, (left, y0 + 1, right, y1 - 1)):
            row = _cells(line, cuts)
            name = _printed_prose(row[0])
            if not re.search(r"[A-Za-z\u3400-\u9fff]", name) or not any(row[1:]):
                continue
            if any(field and not mark.fullmatch(_printed_prose(field)) for field in row[1:]):
                continue
            rows.append(row)
            row_paths.append([_label(name, _bbox(row[0]))])
        if len(rows) < 4 or len({path[0]["text"] for path in row_paths}) != len(rows):
            return None
        columns = [[_label(_printed_prose(upper[0]), _bbox(upper[0]))]]
        columns += [[names[i//group_size], _label(code, _bbox(field))]
                    for i, (code, field) in enumerate(zip(codes, lower, strict=True))]
        grid = _positioned_grid((left, y0, right, y1), [upper[0], *lower], rows, row_paths)
        grid.update(header_rows=0, rows=[[_printed_prose(field) if field else None for field in row] for row in rows],
                    cell_boxes=grid["cell_boxes"][1:], row_paths=row_paths,
                    column_paths=[[part | {"physical_page": root.page_number} for part in path] for path in columns])
        return {**_captioned(grid, caption, "pdf-ruled-presence-matrix"), "continuation_status": "linked",
                "header_physical_page": root.page_number, "caption_physical_page": root.page_number,
                "continued_from_physical_page": page.page_number - 1, "continuation_method": "adjacent_pdf_geometry",
                "continuation_basis": "matching_sparse_matrix_rules_and_printed_treatment_codes"}
    return None


def continued_closed_cells(previous, page):
    """Use the previous printed header for a closed grid at the top of this page."""
    captions = _page_captions(previous)
    if not captions or abs(previous.width - page.width) > 3:
        return None
    caption = captions[-1]
    if is_continuation(caption["text"]):
        return None
    heads = [table for table in previous.find_tables() if 0 <= table.bbox[1] - caption["bottom"] <= 34
             and table.bbox[3] >= previous.height * .82]
    if len(heads) != 1:
        return None
    head = heads[0]
    first = head.rows[0].cells
    if not 2 <= len(first) <= 12 or not all(first):
        return None
    titles = [" ".join((label or "").split()) for label in head.extract()[0]]
    if not all(titles) or len(set(titles)) != len(titles) or not all(re.search(r"[A-Za-z\u3400-\u9fff]", s) for s in titles):
        return None
    left, _, right, _ = head.bbox
    limit = min((item["top"] for item in _page_captions(page)), default=page.height)
    tails = [table for table in page.find_tables() if table.bbox[1] <= page.height * .19 and table.bbox[3] < limit
             and abs(table.bbox[0] - left) < 5 and abs(table.bbox[2] - right) < 5]
    if len(tails) != 1:
        return None
    tail = tails[0]
    a, top, b, lower = tail.bbox
    matches = [row.cells for row in tail.rows if len(row.cells) == len(first) and all(row.cells) and all(
        abs(old[0] - new[0]) <= 5 and abs(old[2] - new[2]) <= 5 for old, new in zip(first, row.cells, strict=True)
    )]
    if len(matches) != len(tail.rows):
        return None
    boundaries = [box[0] for box in matches[0]] + [b]
    vertical = merge_edges(page.vertical_edges, 2, 2, 2, 2)
    starters = [[edge["top"] for edge in vertical
                 if abs(edge["x0"] - x) <= 6 and edge["top"] < top - 5 and abs(edge["bottom"] - lower) <= 3]
                for x in boundaries]
    body = []
    if all(starters):
        beginnings = [min(starts) for starts in starters]
        if max(beginnings) - min(beginnings) <= 2 and max(beginnings) >= page.height * .08:
            start = max(beginnings)
            raw = _rows_in(page, (a - 1, start + 1, b + 1, top - 1))
            if len(raw) == 1:
                body.append(_cells(raw[0], boundaries[1:-1]))
    for row in matches:
        body.append([_read_chars(page, box[0] - (6 if i == 0 else 0), box[1], box[2], box[3])
                     for i, box in enumerate(row)])
    if len(body) < 2 or any(not all(row) for row in body):
        return None
    key_columns = 2 if len(first) > 2 and re.fullmatch(r"(?:序号|编号|no\.?|id|number)", titles[0], re.I) else 1
    paths = [[_label(_printed_prose(field), _bbox(field)) for field in row[:key_columns]] for row in body]
    if len({tuple(label["text"] for label in path) for path in paths}) != len(paths):
        return None
    headings = [_read_chars(previous, box[0], box[1], box[2], box[3]) for box in first]
    grid = _positioned_grid((a, min(_bbox(row[0])[1] for row in body), b, lower), headings, body, paths)
    grid.update(header_rows=0, rows=[[_printed_prose(field) for field in row] for row in body],
                cell_boxes=grid["cell_boxes"][1:], row_paths=paths,
                column_paths=[[_label(title, _bbox(field)) | {"physical_page": previous.page_number}]
                              for title, field in zip(titles, headings, strict=True)])
    return {**_captioned(grid, caption, "pdf-closed-cells-after-break"), "continuation_status": "linked",
            "header_physical_page": previous.page_number, "caption_physical_page": previous.page_number,
            "continued_from_physical_page": previous.page_number, "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": "matching_framed_columns_and_printed_body_rows"}


def continued_repeated_prose(previous, page):
    """Match prose rows with a repeated header across an alternating paper margin."""
    caps = _page_captions(previous)
    if not caps or abs(previous.width - page.width) > 2:
        return None
    caption = caps[-1]
    if is_continuation(caption["text"]) or not (outline := _caption_rules(previous, caption, previous.height)):
        return None
    left, top, right, levels = outline
    if len(levels) < 2 or levels[-1] < previous.height * .8:
        return None
    old_cuts = _rule_cuts(previous, levels[0], left, right)
    if not old_cuts or not 2 <= len(old_cuts) <= 5:
        return None
    head = _cells(_read_chars(previous, left, top + 1, right, levels[0] - 1), old_cuts)

    def names(fields):
        return [re.sub(r"\s+", "", _printed_prose(field)).casefold() for field in fields]

    expected = names(head)
    if any(not 2 <= len(label) <= 45 for label in expected) or len(set(expected)) != len(expected):
        return None
    page_caps = _page_captions(page)
    limit = min((item["top"] for item in page_caps), default=page.height)
    for edge in sorted(merge_edges(page.horizontal_edges, 2, 2, 2, 2), key=lambda edge: edge["top"]):
        y, a, b = edge["top"], edge["x0"], edge["x1"]
        if y > min(limit, page.height * .23):
            break
        shift = a - left
        if abs(shift) > 22 or abs((b - a) - (right - left)) > 3:
            continue
        bands = [rule for rule in _prose_bands(page, a, b) if y - .5 <= rule[0] < limit]
        if len(bands) < 4 or not 10 <= bands[1][0] - y <= 55:
            continue
        actual = [_rule_cuts(page, *rule) for rule in bands]
        if any(not cuts or len(cuts) != len(old_cuts) or any(
            abs(x - old - shift) > 2 for x, old in zip(cuts, old_cuts, strict=True)
        ) for cuts in actual):
            continue
        cuts = actual[1]
        header = _cells(_read_chars(page, a, y + 1, b, bands[1][0] - 1), cuts)
        if names(header) != expected:
            continue
        rows = [_cells(_read_chars(page, a, u[0] + 1, b, v[0] - 1), cuts) for u, v in zip(bands[1:], bands[2:])]
        if any(not all(row) for row in rows):
            continue
        paths = [[_label(_printed_prose(row[0]), _bbox(row[0]))] for row in rows]
        if len({path[0]["text"] for path in paths}) != len(rows):
            continue
        grid = _positioned_grid((a, y, b, bands[-1][0]), header, rows, paths)
        grid.update(header_rows=0, rows=[[_printed_prose(field) for field in row] for row in rows],
                    cell_boxes=grid["cell_boxes"][1:], row_paths=paths,
                    column_paths=[[_label(_printed_prose(field), _bbox(field))] for field in header])
        return {**_captioned(grid, caption, "pdf-repeated-prose-frames"), "continuation_status": "linked",
                "header_physical_page": page.page_number, "caption_physical_page": previous.page_number,
                "continued_from_physical_page": previous.page_number, "continuation_method": "adjacent_pdf_geometry",
                "continuation_basis": "repeated_printed_headers_and_translated_column_rules"}
    return None


def continued_parallel_stat_frames(previous, page):
    """Read two statistic blocks whose shared printed header precedes a page break."""
    heads = [frame for frame in previous.find_tables()
             if len(frame.rows) == 1 and frame.bbox[3] > previous.height * .81]
    if len(heads) != 1 or abs(previous.width - page.width) > 3:
        return None
    head = heads[0]
    entries = [(text, box) for text, box in zip(head.extract()[0], head.rows[0].cells, strict=True) if text and box]
    if len(entries) != 8:
        return None
    low, high = entries[:4], entries[4:]
    if any([text.casefold().strip() for text, _ in team[1:]] != ["min", "max", "mean"] for team in (low, high)):
        return None
    match = re.fullmatch(r"(.{2,55})\s+(Growing Season)", " ".join(low[0][0].split()), re.I)
    opposing = " ".join(high[0][0].split())
    if not match or not re.fullmatch(r"Non[-\s]Growing Season", opposing, re.I):
        return None
    left, _, right, _ = head.bbox
    captions = _page_captions(page)
    limit = min((item["top"] for item in captions), default=page.height)
    tails = [frame for frame in page.find_tables() if frame.bbox[1] < page.height * .22 and frame.bbox[3] < limit
             and abs(frame.bbox[0] - left) < 2 and abs(frame.bbox[2] - right) < 2]
    if len(tails) != 1:
        return None
    tail = tails[0]
    body, row_paths = [], []
    for row in tail.rows:
        occupied = []
        for _, bbox in entries:
            matching = [cell for cell in row.cells if cell and abs(cell[0] - bbox[0]) <= 2 and abs(cell[2] - bbox[2]) <= 2]
            if len(matching) != 1:
                return None
            x0, y0, x1, y1 = matching[0]
            occupied.append(_read_chars(page, x0, y0, x1, y1))
        labels = [_printed_prose(field) for field in occupied]
        if not labels[0] or labels[0].casefold() != labels[4].casefold() or not all(
            re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value) for value in [*labels[1:4], *labels[5:]]
        ):
            return None
        body.append([*occupied[:4], *occupied[5:]])
        row_paths.append([_label(labels[0], _bbox(occupied[0]))])
    if len(body) < 2 or len({path[0]["text"] for path in row_paths}) != len(body):
        return None
    subject, season = match.groups()
    printed = [low[0], *low[1:], *high[1:]]
    glyphs = [_read_chars(previous, *box) for _, box in printed]
    paths = [[]]
    for parent, group in ((season, low), (opposing, high)):
        origin = {"physical_page": previous.page_number}
        group_label = _label(parent, group[0][1]) | origin
        paths.extend([[group_label, _label(text, box) | origin] for text, box in group[1:]])
    grid = _positioned_grid(tail.bbox, glyphs, body, row_paths)
    grid.update(header_rows=0, rows=[[_printed_prose(field) for field in row] for row in body],
                cell_boxes=grid["cell_boxes"][1:], row_paths=row_paths, column_paths=paths)
    return {**grid, "caption": subject, "table_label": subject, "table_key": subject.casefold(),
            "source": "pdf-parallel-season-frames", "continued": True, "continuation_status": "linked",
            "header_physical_page": previous.page_number, "caption_physical_page": previous.page_number,
            "continued_from_physical_page": previous.page_number, "continuation_method": "adjacent_pdf_geometry",
            "continuation_basis": "matching_parallel_statistic_cells_and_printed_seasons"}
