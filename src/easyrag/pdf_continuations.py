"""Join a headerless PDF fragment to a verified header across physical page breaks."""

from decimal import Decimal
from functools import lru_cache
from itertools import groupby
import re
from statistics import median
import unicodedata

from pdfplumber.table import merge_edges

from .pdf_tables import (
    _bbox, _cells, _glyph_groups, _label, _make_table, _MEASURE, _overlaps, _page_captions, _row_paths, _rows_in, _segmented_rules,
    _text, _tiered_after_caption, extract_page_tables, is_continuation, repair_table_paths, table_caption,
    table_key, table_stub_columns,
)


LOOKAROUND = 8
_PAGE_NUMBER = re.compile(r"^[\s–—\-第]*(?:\d{1,5}|[IVXLCDM]{1,8})(?:\s*页)?[\s–—\-]*$", re.I)
_NUMBER = re.compile(r"(?<!\w)[−+\-]?\d+(?:[.,]\d+)?")
_ORDERED_KEY = re.compile(
    r"^(?:序号|编号|年份|年度|年次|月份|月|时间|杆塔号|塔号|(?:样本|测点|点位)编号|month|year|no\.?|(?:sample|site|station)(?:id)?)$"
    r"|^(?:距.*距离|distance(?:to|from|\(|$))", re.I)
_ROW_IDENTIFIER = re.compile(r"([A-Za-z]*)([+\-−–]?\d+(?:\.\d+)?)([#月]?)")


def _intervals(table):
    data = table["cell_boxes"][table.get("header_rows", 0):]
    if not data:
        return []
    columns = [list(filter(None, column)) for column in zip(*data)]
    return [[median(box[side] for box in column) for side in (0, 2)] if column else None
            for column in columns]


def _measured(text):
    return bool(text and (_MEASURE.fullmatch(text.strip()) or text.strip() in {"-", "—", "–", "/", "NA", "ND"}))


def _table_shape(table):
    header = table.get("header_rows", 0)
    data = table.get("rows", [])[header:]
    reference = _intervals(table) if len(data) >= 2 else []
    if not 3 <= len(reference) <= 16 or any(column is None for column in reference):
        return None
    numeric = [i for i, column in enumerate(zip(*data))
               if sum(_measured(text) for text in column) >= max(2, len(data) * .65)]
    if len(numeric) < 2:
        return None
    return reference, numeric


def _is_head(table):
    if not table.get("table_key") or not table.get("header_rows"):
        return False
    shape = _table_shape(table)
    paths = table.get("column_paths", [])
    if not shape or len(paths) != len(shape[0]):
        return False
    named = [tuple(re.sub(r"\s+", "", label["text"]).casefold() for label in paths[i])
             for i in shape[1]]
    return all(named) and len(set(named)) == len(named)


def _printed_columns(table):
    if not table.get("header_rows"):
        return ()
    return tuple(tuple(re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", part["text"])).casefold()
                       for part in path) for path in table.get("column_paths", ()))


def _printed_rows(table):
    table = repair_table_paths(table)
    header = table.get("header_rows", 0)
    return tuple(tuple(re.sub(r"\s+", "", unicodedata.normalize("NFKC", part["text"])).casefold()
                       for part in path) for path in table.get("row_paths", ())[header:])


def _repeat_chain(tables, pages, target):
    """Link adjacent pages by the printed table number and one unchanged axis."""
    for tail in tables(target):
        key = tail.get("table_key")
        signature = _printed_columns(tail)
        if not tail.get("continued") or not key or sum(bool(path) for path in signature) < 2:
            continue
        chain = [(target, tail)]
        root = target
        basis = "repeated_printed_header"
        row_keys = _printed_rows(tail)
        for number in range(target - 1, max(min(pages), target - LOOKAROUND) - 1, -1):
            earlier = [table for table in tables(number) if table.get("table_key") == key and (
                _printed_columns(table) == signature
                or table.get("header_rows") and len(set(filter(None, row_keys))) >= 3
                and _printed_rows(table) == row_keys
            )]
            if len(earlier) != 1:
                break
            chain.append((number, earlier[0]))
            if _printed_columns(earlier[0]) != signature:
                basis = "repeated_printed_rows"
            if not earlier[0].get("continued"):
                root = number
                break
        if root == target:
            continue
        related = sorted(chain)
        return tail, {**tail, "continuation_status": "linked", "continuation_basis": basis,
                      "continuation_method": "adjacent_pdf_geometry", "header_physical_page": root,
                      "continued_from_physical_page": target - 1, "related_physical_pages": [p for p, _ in related],
                      "related_tables": [{"physical_page": p, "table": tables(p).index(t) + 1} for p, t in related]}
    return None


def _at_bottom(page, table, lines):
    bottom = table["bbox"][3]
    return bottom >= page.height * .81 and not any(
        bottom + 5 < line["top"] < page.height * .93 and not _PAGE_NUMBER.fullmatch(line["text"])
        for line in lines
    )


def _reaches_footer(page, table, lines):
    bottom = table["bbox"][3]
    shape = _table_shape(table)
    minimum = max(3, len(shape[1]) - 1) if shape else 3
    return bottom >= page.height * .72 and not any(
        bottom + 5 < line["top"] < page.height * .92
        and not _PAGE_NUMBER.fullmatch(line["text"])
        and not re.search(r"www\.cnki|rights reserved|copyright", line["text"], re.I)
        and not (line["x0"] >= table["bbox"][0] - 3 and line["x1"] <= table["bbox"][2] + 3
                 and len(_NUMBER.findall(line["text"])) >= minimum
                 and not table_caption(line["text"]))
        and not (shape and line["x1"] < shape[0][shape[1][0]][0]
                 and re.fullmatch(r"[\u3400-\u9fff ]{1,7}", line["text"]))
        for line in lines
    )


def _ruled_page_top(page, lines, width=None):
    """Yield original grids bounded by three consistent rules before any new caption."""
    new_caption = next((line["top"] for line in lines if table_caption(line["text"])), page.height)
    rules = sorted((edge for edge in merge_edges(page.horizontal_edges, 2, 2, 2, 2)
                    if edge["width"] >= max(90, page.width * .35) and edge["top"] < new_caption),
                   key=lambda edge: edge["top"])
    for i, upper in enumerate(rules):
        left, top, right = upper["x0"], upper["top"], upper["x1"]
        if top > page.height * .24 or width is not None and abs(right - left - width) > 5:
            continue
        peers = [rule["top"] for rule in rules[i + 1:]
                 if abs(rule["x0"] - left) <= 3 and abs(rule["x1"] - right) <= 3
                 and rule["top"] > top + 6]
        if len(peers) < 2 or not 7 <= peers[0] - top <= 63:
            continue
        header = [line for line in lines if top <= line["top"] < peers[0]
                  and line["x0"] < right and left < line["x1"]]
        if not header or header[0]["top"] - top > 17:
            continue
        for bottom in reversed(peers[1:]):
            grid = _make_table(page, (max(page.bbox[0], left - 2), top,
                                      min(page.bbox[2], right + 2), bottom), peers[0], rules,
                               [y for y in peers[1:] if y < bottom])
            if grid and grid["header_rows"]:
                yield grid
                break


def _same_printed_header(head, tail):
    previous, current = _printed_columns(head), _printed_columns(tail)
    if len(previous) != len(current) or len(previous) < 3:
        return False
    leaves = [(old[-1], new[-1] if new else "") for old, new in zip(previous, current, strict=True) if old]
    return len(leaves) >= 3 and all(old == new for old, new in leaves)


def _wide_rules(page):
    return sorted((edge for edge in merge_edges(page.horizontal_edges, 2, 2, 2, 2)
                   if edge["width"] > page.width * .4), key=lambda edge: edge["top"])


def _matching_rule(a, b):
    return abs(a["x0"] - b["x0"]) <= 3 and abs(a["x1"] - b["x1"]) <= 3


def _open_caption_head(previous, page, old_lines, new_lines):
    """Verify a table whose first page has the header rule and no closing rule."""
    captions = _page_captions(previous)
    if not captions:
        return None
    caption = captions[-1]
    if caption["top"] < previous.height * .55 or is_continuation(caption["text"]):
        return None
    rules = _wide_rules(previous)
    for i, top in enumerate(rules):
        if not 0 <= top["top"] - caption["bottom"] <= 84:
            continue
        matching = [other for other in rules[i + 1:] if _matching_rule(top, other)
                    and other["top"] - top["top"] > 6]
        if len(matching) != 1 or matching[0]["top"] - top["top"] > 60:
            continue
        separator = matching[0]["top"]
        body = [line for line in old_lines if separator < line["top"] < previous.height * .94
                and len(_NUMBER.findall(line["text"])) >= 4 and line["x0"] >= top["x0"] - 3]
        if len(body) < 2 or body[-1]["bottom"] < .86 * previous.height:
            continue
        for tail in _ruled_page_top(page, new_lines, top["width"]):
            intervals = _intervals(tail)
            if not intervals or any(box is None for box in intervals):
                continue
            shift = top["x0"] - tail["bbox"][0] - 2
            header_bounds = [path[-1]["bbox"] if path and path[-1].get("bbox") else None
                             for path in tail["column_paths"]]
            cuts = [((a[2] + b[0]) / 2 if a and b and a[2] <= b[0] else (before[1] + after[0]) / 2) + shift
                    for a, b, before, after in zip(header_bounds, header_bounds[1:], intervals, intervals[1:])]
            glyphs = [char for row in _rows_in(previous, (top["x0"] - 2, top["top"], previous.width, separator))
                      for char in row]
            columns = _cells(glyphs, cuts)
            header = {"header_rows": 1, "column_paths": [[_label(text, _bbox(cell))] if (text := _text(cell)) else []
                                                          for cell in columns]}
            if _same_printed_header(header, tail):
                ref = table_caption(caption["text"])
                return _continued_grid(tail, ref[0], table_key(ref), caption["text"], previous.page_number,
                                       page.page_number, "repeated_header_after_open_page_break")
    return None


def _variable_label(glyphs):
    label = "".join(char["text"].strip() for char in sorted(glyphs, key=lambda glyph: glyph["x0"]))
    return label if re.fullmatch(r"[A-Za-z]\d{1,3}", label) else None


def _matrix_fragment(previous, page, old_lines, new_lines, heads):
    """Read a later ruled matrix panel that prints a new set of column subscripts."""
    if not heads or not (head := heads[-1]).get("caption"):
        return None
    rules = _wide_rules(previous)
    for i in range(len(rules) - 2, -1, -1):
        upper, separator = rules[i:i + 2]
        top, middle = upper["top"], separator["top"]
        if top <= head["bbox"][1] + 60 or not 8 <= middle - top <= 40 or not _matching_rule(upper, separator):
            continue
        if any(table_caption(line["text"]) for line in old_lines if head["bbox"][1] < line["top"] < top):
            continue
        left, right = upper["x0"], upper["x1"]
        upper_box = (left - 2, top, right + 2, previous.height * .95)
        prior = _make_table(previous, upper_box, middle, rules, [])
        if prior is None or not (shape := _table_shape(prior)):
            continue
        intervals, numeric = shape
        numeric = [column for column in numeric if column]
        if len(numeric) < 4 or numeric != list(range(1, len(intervals))):
            continue
        cuts = [(a[1] + b[0]) / 2 for a, b in zip(intervals, intervals[1:])]
        glyphs = [char for row in _rows_in(previous, (left, top, right, middle + 2)) for char in row]
        columns = _cells(glyphs, cuts)
        names = [_variable_label(cell) for cell in columns[1:]]
        if not all(names) or len(set(names)) != len(names):
            continue
        old_stub = _matrix_rows(previous, (left, middle + 2, right, previous.height * .95), cuts)
        if len(old_stub) < 3:
            continue
        previous_keys = [re.fullmatch(r"([A-Za-z])(\d{1,3})", label) for label, *_ in old_stub]
        if any(a[1] != b[1] or int(a[2]) + 1 != int(b[2]) for a, b in zip(previous_keys, previous_keys[1:])):
            continue
        root, last = previous_keys[-1][1], int(previous_keys[-1][2])
        limit = next((line["top"] for line in new_lines if table_caption(line["text"])), page.height)
        end = min(limit, page.height * .32)
        new_rows = _matrix_rows(page, (left, page.height * .08, right, end), cuts)
        if len(new_rows) < 2 or new_rows[0][2][0][1] > page.height * .21:
            continue
        if any(label != f"{root}{last + 1 + j}" for j, (label, *_) in enumerate(new_rows)):
            continue
        rows = [row for _, row, _ in new_rows]
        boxes = [box for _, _, box in new_rows]
        visible = [box for row in boxes for box in row if box]
        tail = {"bbox": [min(box[0] for box in visible), min(box[1] for box in visible),
                         max(box[2] for box in visible), max(box[3] for box in visible)],
                "bbox_origin": "top-left", "header_rows": 0, "rows": rows, "cell_boxes": boxes,
                "row_paths": [[_label(label, box[0])] for label, _, box in new_rows],
                "column_paths": [], "source": "pdf-positioned-matrix-panel"}
        if not _aligned(intervals, _intervals(tail)):
            continue
        head_page = previous.page_number
        result = _continued_grid(tail, head["table_label"], head["table_key"], head["caption"],
                                 head_page, head_page, "ruled_matrix_panel_and_consecutive_rows")
        return {**result, "column_paths": [[], *[[_label(name, _bbox(cell)) | {"physical_page": head_page}]
                                                 for name, cell in zip(names, columns[1:], strict=True)]]}
    return None


def _matrix_rows(page, bbox, cuts):
    glyphs = [char for line in _rows_in(page, bbox) for char in line if char["text"].strip()]
    keys = sorted((char for char in glyphs if char["x1"] < cuts[0] and re.fullmatch("[A-Za-z]", char["text"])),
                  key=lambda char: char["top"])
    rows = []
    for anchor in keys:
        y = (anchor["top"] + anchor["bottom"]) / 2
        line = [char for char in glyphs if abs((char["top"] + char["bottom"]) / 2 - y) <= 8]
        cells = _cells(line, cuts)
        label = _variable_label(cells[0])
        numbers = [_text(cell) for cell in cells[1:]]
        if label and sum(_measured(number) for number in numbers) >= .8 * len(numbers):
            rows.append((label, [label, *numbers], [_bbox(cell) for cell in cells]))
    return rows


def _repeated_text_header_values(previous, page, old_lines, lines, heads):
    """Verify a repeated text header and rows with a value on the same printed baseline."""
    if not heads or not (head := heads[-1]).get("caption"):
        return None
    left, _, right, end = head["bbox"]
    if end < .81 * previous.height or any(
        end + 5 < line["top"] < .93 * previous.height and not _PAGE_NUMBER.fullmatch(line["text"])
        and (line["x0"] < left - 2 or line["x1"] > right + 2 or line["top"] > end + 45
             or table_caption(line["text"]) or re.match(r"^\d+(?:\.\d+){1,4}\s+[\u3400-\u9fff]", line["text"]))
        for line in old_lines
    ):
        return None
    paths = head.get("column_paths", ())
    if not 3 <= len(paths) <= 8 or not all(len(path) == 1 for path in paths):
        return None
    bottom = min(page.height * .25, next((line["top"] for line in lines if table_caption(line["text"])), page.height))
    if bottom < page.height * .13:
        return None
    wide_prior, wide_next = _wide_rules(previous), _wide_rules(page)
    offsets = {0, *(new["x0"] - old["x0"] for old in wide_prior if old["top"] < .10 * previous.height
                    for new in wide_next if new["top"] < .10 * page.height and abs(new["width"] - old["width"]) <= 2
                    and abs(new["x0"] - old["x0"]) <= 30)}
    labels = [path[0]["bbox"] for path in paths]
    if any(a[2] + 1 >= b[0] for a, b in zip(labels, labels[1:])):
        return None
    heading_height = max(box[3] for box in labels) - min(box[1] for box in labels)
    for offset in sorted(offsets, key=abs):
        a, b = max(page.bbox[0], left + offset - 1), min(page.bbox[2], right + offset + 1)
        cuts = [(x[2] + y[0]) / 2 + offset for x, y in zip(labels, labels[1:])]
        top_lines = _rows_in(page, (a, .06 * page.height, b, bottom))
        for index, first in enumerate(top_lines[:6]):
            start = _bbox(first)[1]
            if start > .18 * page.height:
                break
            last = next((i for i in range(index + 1, len(top_lines))
                         if _bbox(top_lines[i])[1] > start + heading_height + 3), len(top_lines))
            chars = [char for row in top_lines[index:last] for char in row]
            parts = _cells(chars, cuts)
            header = {"header_rows": 1, "column_paths": [[_label(t, _bbox(cell))] if (t := _text(cell)) else []
                                                          for cell in parts]}
            if not _same_printed_header(head, header):
                continue
            split = max(_bbox(row)[3] for row in top_lines[index:last])
            limit = next((line["top"] for line in lines if line["top"] > split and (
                table_caption(line["text"]) or re.match(r"^\d+(?:\.\d+){1,4}\s+[\u3400-\u9fff]", line["text"])
            )), page.height * .68)
            rows, boxes = [], []
            body = _rows_in(page, (a, split + 2, b, limit))
            for line in body:
                columns = _cells(line, cuts)
                label, value = _text(columns[0]), _text(columns[-1])
                if not label or not _MEASURE.fullmatch(value or "") or _MEASURE.fullmatch(label):
                    continue
                # A projected cut can run into the methods column of a visually split row.
                if len(_glyph_groups(columns[0], 7)) != 1 or re.match(r"[A-Z]{1,4}\s+\d", label):
                    continue
                rows.append([label, value])
                boxes.append([_bbox(columns[0]), _bbox(columns[-1])])
            if len(rows) < 2 or len({row[0] for row in rows}) != len(rows):
                continue
            grid = {"bbox": [a, start, b, max(row[1][3] for row in boxes)], "bbox_origin": "top-left",
                    "header_rows": 0, "rows": rows, "cell_boxes": boxes, "source": "pdf-aligned-text-and-values",
                    "column_paths": [header["column_paths"][0], header["column_paths"][-1]],
                    "row_paths": [[_label(row[0], box[0])] for row, box in zip(rows, boxes, strict=True)]}
            return _continued_grid(grid, head["table_label"], head["table_key"], head["caption"],
                                   previous.page_number, page.page_number, "repeated_text_header_and_same_baseline")
    return None


def _continued_grid(grid, label, key, caption, head_page, page, basis):
    return {**repair_table_paths(grid), "table_label": label, "table_key": key, "caption": caption or "",
            "continued": True, "continuation_head_physical_page": head_page,
            "continuation_status": "linked", "continuation_basis": basis,
            "continuation_method": "adjacent_pdf_geometry", "header_physical_page": page,
            "caption_physical_page": head_page,
            "continued_from_physical_page": head_page}


def _printed_body_rules(page, left, right):
    for y, bands in _segmented_rules(page):
        if abs(bands[0][0] - left) <= 3 and abs(bands[-1][1] - right) <= 3:
            yield y, bands
    for edge in page.horizontal_edges:
        if abs(edge["x0"] - left) <= 3 and abs(edge["x1"] - right) <= 3:
            yield edge["top"], [(edge["x0"], edge["x1"])]


def _ruled_body_paths(head, previous, page, fragment, numeric):
    """Use matching printed rules to bound a headerless block and its merged row keys."""
    left, _, right, old_bottom = head["bbox"]
    left, right = left + 2, right - 2
    old_rules = [bands for y, bands in _printed_body_rules(previous, left, right)
                 if old_bottom - 16 <= y <= previous.height * .92]
    if not old_rules:
        return None
    _, top, _, bottom = fragment["bbox"]
    rules = sorted({y for y, bands in _printed_body_rules(page, left, right)
                    if top < y <= bottom + 8 and any(
                        len(bands) == len(old) and all(abs(a - x) <= 3 and abs(b - z) <= 3
                                                     for (a, b), (x, z) in zip(bands, old, strict=True))
                        for old in old_rules)})
    if not rules or not bottom - 2 <= rules[-1] <= bottom + 8:
        return None
    if top > page.height * .13 or old_bottom < previous.height * .82 or len(fragment["rows"]) < 3:
        return None

    leaves = [labels[-1]["text"] if labels else None for labels in head["column_paths"]]
    stubs = max(table_stub_columns(head["rows"][head["header_rows"]:], leaves), numeric[0])
    if stubs == 0:
        return None
    paths = _row_paths(fragment["rows"], fragment["cell_boxes"], stubs, [], leaves)
    boundaries = [top - 2, *rules[:-1], rules[-1] + 2]
    for start, end in zip(boundaries, boundaries[1:]):
        members = [i for i, boxes in enumerate(fragment["cell_boxes"])
                   if start <= min(box[1] for box in boxes if box) < end]
        for column in reversed(range(stubs - 1)):
            anchors = [(row[column], boxes[column]) for i, (row, boxes) in
                       enumerate(zip(fragment["rows"], fragment["cell_boxes"], strict=True))
                       if i in members and row[column]]
            if len(anchors) == 1:
                label, box = anchors[0]
                for i in members:
                    if not fragment["rows"][i][column]:
                        paths[i] = [{"text": label, "bbox": box}, *paths[i]]
    return paths


def _collapsed_group_fragment(head, page, lines, intervals, numeric):
    """Read a ruled row group whose values span the paired columns above it."""
    paths = head["column_paths"]
    if len(paths) < 8 or len(paths[0]) > 1 or not all(i in numeric for i in range(2, len(paths))):
        return None
    numeric = range(2, len(paths))
    if len(paths[1]) != 1 or any(len(paths[i]) != 2 for i in numeric):
        return None
    groups = [list(columns) for _, columns in groupby(numeric, lambda i: paths[i][0]["text"])]
    if len(groups) < 3 or any(len(group) != 2 for group in groups):
        return None
    signatures = {tuple(paths[i][1]["text"] for i in group) for group in groups}
    if len(signatures) != 1:
        return None
    left, _, right, _ = head["bbox"]
    cutoff = next((line["top"] for line in lines if table_caption(line["text"])), page.height * .34)
    rules = sorted({y for y, _ in _printed_body_rules(page, left + 2, right - 2)
                    if page.height * .09 < y < cutoff})
    centers = [sum(bounds) / 2 for bounds in intervals]
    full_cuts = [(a + b) / 2 for a, b in zip(centers, centers[1:])]
    parent_centers = [*centers[:2], *((centers[a] + centers[b]) / 2 for a, b in groups)]
    parent_cuts = [(a + b) / 2 for a, b in zip(parent_centers, parent_centers[1:])]
    for upper, lower in zip(rules, rules[1:]):
        if lower - upper < 30 or upper > page.height * .23:
            continue
        preceding = _rows_in(page, (left, upper - 23, right, upper))
        if not preceding or not all(_measured(_text(_cells(preceding[-1], full_cuts)[i])) for i in numeric):
            continue
        rows, boxes, labels = [], [], []
        for line in _rows_in(page, (left, upper, right, lower)):
            cells = _cells(line, parent_cuts)
            text, coords = [_text(cell) for cell in cells], [_bbox(cell) for cell in cells]
            if text[0] and coords[0]:
                labels.append({"text": text[0], "bbox": coords[0]})
            if text[0] and not any(text[1:]):
                continue
            if (not text[1] or not all(_measured(x) for x in text[2:])
                    or not all(abs((box[0] + box[2]) / 2 - center) <= 5
                               for box, center in zip(coords[2:], parent_centers[2:], strict=True))):
                break
            rows.append(text)
            boxes.append(coords)
        else:
            if len(rows) >= 3 and len(labels) == 1 and len({row[1] for row in rows}) == len(rows):
                return {"bbox": [left, upper, right, lower], "bbox_origin": "top-left",
                        "rows": rows, "cell_boxes": boxes, "header_rows": 0,
                        "source": "pdf-positioned-merged-columns",
                        "row_paths": [[labels[0], {"text": row[1], "bbox": coords[1]}]
                                      for row, coords in zip(rows, boxes, strict=True)],
                        "column_paths": [*paths[:2], *[[paths[group[0]][0]] for group in groups]]}
    return None


def adjacent_page_grids(previous_page, page):
    previous_lines = sorted(previous_page.extract_text_lines(return_chars=False), key=lambda line: line["top"])
    lines = sorted(page.extract_text_lines(return_chars=False), key=lambda line: line["top"])
    heads = [grid for grid in extract_page_tables(previous_page) if grid.get("table_label") and grid.get("header_rows")]
    seen = set()
    for head in reversed(heads):
        if not _is_head(head) or not _reaches_footer(previous_page, head, previous_lines):
            continue
        width = head["bbox"][2] - head["bbox"][0] - 4
        for grid in _ruled_page_top(page, lines, width):
            if _same_printed_header(head, grid):
                seen.add(tuple(grid["bbox"]))
                yield _continued_grid(grid, head["table_label"], head["table_key"],
                                      head.get("caption"), previous_page.page_number, page.page_number,
                                      "repeated_header_and_matching_rules")
        if seen:
            return
        # An unmarked headerless table must pass the ordered-row-key test.
        if shape := _table_shape(head):
            old, numeric = shape
            fragment = _infer_from_text(page, lines, old, numeric, head["table_key"], False)
            if fragment and _aligned(old, _intervals(fragment)):
                inherited = _with_labels(fragment, head, previous_page.page_number, previous_page.page_number)
                inherited.update(caption=head.get("caption", ""), caption_physical_page=previous_page.page_number)
                if paths := _ruled_body_paths(head, previous_page, page, fragment, numeric):
                    yield {**inherited, "row_paths": paths, "continuation_basis": "matching_body_rules_and_columns"}
                    return
                if basis := _continuation_basis(head, head, fragment, numeric, False, lines):
                    yield {**inherited, "continuation_basis": basis}
                    return
            if merged := _collapsed_group_fragment(head, page, lines, old, numeric):
                merged["column_paths"] = [[{**label, "physical_page": previous_page.page_number} for label in column]
                                          for column in merged["column_paths"]]
                result = _continued_grid(merged, head["table_label"], head["table_key"], head.get("caption", ""),
                                         previous_page.page_number, previous_page.page_number,
                                         "ruled_body_with_centered_group_columns")
                yield result
                return
    if opened := _open_caption_head(previous_page, page, previous_lines, lines):
        yield opened
        return
    if panel := _matrix_fragment(previous_page, page, previous_lines, lines, heads):
        yield panel
        return
    if text_values := _repeated_text_header_values(previous_page, page, previous_lines, lines, heads):
        yield text_values
        return
    # A table caption can be stranded at the foot of the previous page.
    captions = [(line, cap) for line in previous_lines if (cap := table_caption(line["text"]))]
    if not captions or not heads:
        return
    last_line, last = captions[-1]
    key = table_key(last)
    previous = heads[-1]
    if (last_line["top"] < previous_page.height * .81 or last_line["top"] <= previous["bbox"][3]
            or key == previous.get("table_key") or is_continuation(last_line["text"])):
        return
    prior_prose = [line["text"] for line in previous_lines if line["top"] >= last_line["top"] and len(line["text"]) > 24]
    next_prose = next((line for line in lines if len(line["text"]) > 24), None)
    if (not prior_prose or prior_prose[-1].rstrip().endswith((".", "。", "!", "?"))
            or not next_prose or next_prose["top"] > page.height * .13
            or not re.match(r"^[a-z]", next_prose["text"]) or not next_prose["text"].endswith(".")):
        return
    grid = _tiered_after_caption(page, next_prose)
    if (grid and abs((grid["bbox"][2] - grid["bbox"][0]) - (previous["bbox"][2] - previous["bbox"][0])) <= 8
            and not any(table_caption(line["text"]) for line in lines if line["top"] < grid["bbox"][1])):
        yield _continued_grid(grid, last[0], key, last_line["text"], previous_page.page_number, page.page_number,
                              "caption_before_page_break")


def _new_caption_before(lines, top, key):
    captions = [(table_key(cap), is_continuation(line["text"])) for line in lines
                if line["bottom"] <= top + 1 and (cap := table_caption(line["text"]))]
    return bool(captions and (any(other != key for other, _ in captions) or not any(marked for _, marked in captions)))


def _near_continuation_caption(lines, top, key):
    return any(0 <= top - line["bottom"] <= 60 and is_continuation(line["text"])
               and (caption := table_caption(line["text"])) and table_key(caption) == key
               for line in lines)


def _aligned(old, new):
    """The same printed column may have left-, center-, or right-aligned text."""
    if len(old) != len(new) or not all(new):
        return False
    errors = [[new[i][0] - a, (sum(new[i]) - a - b) / 2, new[i][1] - b]
              for i, (a, b) in enumerate(old)]
    # Odd/even page margins can translate a table, but all columns must agree.
    for offset in (0, *(median(col) for col in zip(*errors))):
        if abs(offset) <= 28 and all(min(abs(error - offset) for error in column) <= 6
                                     for column in errors):
            return True
    return False


def _row_identifier(value):
    found = _ROW_IDENTIFIER.fullmatch(re.sub(r"\s+", "", value or ""))
    if found:
        return found[1].casefold(), found[3], Decimal(found[2].replace("−", "-").replace("–", "-"))
    return None


def _row_identity(head, previous, rows):
    """Test a printed ordered key independently of the columns' geometry."""
    if len(previous["rows"]) < 3 or len(rows) < 2:
        return "unknown"
    agrees = False
    for i, path in enumerate(head.get("column_paths", [])):
        if not path or not _ORDERED_KEY.search(re.sub(r"\s+", "", path[-1]["text"])):
            continue
        tail = [_row_identifier(row[i]) for row in previous["rows"][-3:]]
        start = [_row_identifier(row[i]) for row in rows[:2]]
        if any(item is None for item in tail) or len({item[:2] for item in tail}) != 1:
            continue
        step = tail[1][2] - tail[0][2]
        if not step or tail[2][2] - tail[1][2] != step:
            continue
        if any(item is None for item in start):
            continue
        prefix = tail[-1][:2]
        if any(item[:2] != prefix or item[2] != tail[-1][2] + step * offset
               for offset, item in enumerate(start, 1)):
            return "conflict"
        agrees = True
    return "continuous" if agrees else "unknown"


def _continuation_basis(head, previous, table, numeric, marked, lines):
    rows = table["rows"]
    if len(rows) < 2 or any(sum(_measured(row[i]) for i in numeric) < len(numeric) * .75 for row in rows[:3]):
        return None
    if any(table_caption(line["text"]) for line in lines if table["bbox"][1] + 1 < line["top"] < table["bbox"][3] - 1):
        return None
    identity = _row_identity(head, previous, rows)
    if identity == "conflict":
        return None
    if marked:
        return "explicit_continuation_caption"
    if identity == "continuous":
        return "continuous_ordered_row_key"
    return None


def _infer_from_text(page, lines, old, numeric, key, marked, *, detached=False):
    # A loose table has no vertical ruling on this page. Use the previous
    # page's exact column gutters and stop at other content.
    # Adjacent ruled cells can share an edge. Only allow that edge to
    # split an unverified fragment, never as a reason to inherit a header.
    gaps = (right[0] - left[1] for left, right in zip(old, old[1:]))
    if any(gap < 0 if detached else gap <= 3 for gap in gaps):
        return None
    cuts = [(left[1] + right[0]) / 2 for left, right in zip(old, old[1:])]
    chars_rows = _rows_in(page, tuple(page.bbox))
    output, boxes = [], []
    for chars in chars_rows:
        original = _text(chars)
        bounds = _bbox(chars)
        if not original or not bounds:
            continue
        groups = _cells(chars, cuts)
        row, row_boxes = [_text(group) for group in groups], [_bbox(group) for group in groups]
        valid = (bounds[0] >= old[0][0] - 18 and bounds[2] <= old[-1][1] + 18
                 and sum(_measured(row[i]) for i in numeric) >= max(2, len(numeric) * .75)
                 and not any(char["x0"] + 1 < cut < char["x1"] - 1 for char in chars for cut in cuts
                             if char["text"].strip()))
        if not valid:
            if output:
                break
            continue
        if not output and (bounds[1] > page.height * (.36 if marked else .23)
                           or _new_caption_before(lines, bounds[1], key)):
            return None
        if output:
            gap = bounds[1] - max(b[3] for b in boxes[-1] if b)
            if gap > 24:
                break
        output.append(row)
        boxes.append(row_boxes)
    if len(output) < 2:
        return None
    points = [box for row in boxes for box in row if box]
    bbox = [min(box[0] for box in points), min(box[1] for box in points),
            max(box[2] for box in points), max(box[3] for box in points)]
    return {"bbox": bbox, "bbox_origin": "top-left", "rows": output, "cell_boxes": boxes,
            "source": "pdf-positioned-text", "header_rows": 0}


def _fragment(page, lines, tables, head, previous):
    key = head["table_key"]
    shape = _table_shape(previous)
    if shape is None:
        return None
    old, numeric = shape
    marked = any((caption := table_caption(line["text"])) and table_key(caption) == key
                 and is_continuation(line["text"]) for line in lines if line["top"] < page.height * .32)
    candidates = [table for table in tables if not table.get("header_rows")
                  and table["bbox"][1] <= page.height * (.36 if marked else .23)
                  and table.get("table_key") in (None, key)
                  and not _new_caption_before(lines, table["bbox"][1], key)]
    for table in candidates:
        reference = _intervals(table)
        explicit = _near_continuation_caption(lines, table["bbox"][1], key)
        if _aligned(old, reference) and (basis := _continuation_basis(head, previous, table, numeric, explicit, lines)):
            return {**table, "continuation_basis": basis}
    table = _infer_from_text(page, lines, old, numeric, key, marked)
    if table and _aligned(old, _intervals(table)) and (
        basis := _continuation_basis(head, previous, table, numeric,
                                     _near_continuation_caption(lines, table["bbox"][1], key), lines)
    ):
        # A separately verified header on the new page always wins.
        if not any(t.get("header_rows") and _overlaps(t["bbox"], table["bbox"]) for t in tables):
            return {**table, "continuation_basis": basis}
    return None


def _with_labels(table, head, head_page, previous_page):
    labels = [[{**label, "physical_page": head_page} for label in column]
              for column in head["column_paths"]]
    leaves = [path[-1]["text"] if path else None for path in labels]
    stubs = table_stub_columns(head["rows"][head["header_rows"]:], leaves)
    return {**table, "table_label": head["table_label"], "table_key": head["table_key"], "continued": True,
            "continuation_method": "adjacent_pdf_geometry", "header_physical_page": head_page,
            "continuation_status": "linked",
            "continued_from_physical_page": previous_page, "column_paths": labels,
            "row_paths": _row_paths(table["rows"], table["cell_boxes"], stubs, [], leaves)}


def _replace_fragment(tables, fragment):
    box = fragment["bbox"]
    retained = [table for table in tables
                if not (_overlaps(table["bbox"], box) and not table.get("header_rows"))]
    return sorted([*retained, fragment], key=lambda t: (t["bbox"][1], t["bbox"][0]))


def _starts_with_rows(page, lines):
    return sum(len(_NUMBER.findall(line["text"])) >= 3
               for line in lines if line["top"] < page.height * .32) >= 2


def _surface_unverified_fragments(result, page):
    return [{**table, "continuation_status": "unverified", "continuation_reason": "no_confirmed_header"}
            if not table.get("header_rows") and not table.get("header_physical_page")
            and table["bbox"][1] < page.height * .36 and _table_shape(table) else table
            for table in result]


def tables_with_continuations(pages, target):
    page_by_number = {page.page_number: page for page in pages}

    @lru_cache(maxsize=None)
    def tables(number):
        return extract_page_tables(page_by_number[number])

    @lru_cache(maxsize=None)
    def lines(number):
        return sorted(page_by_number[number].extract_text_lines(return_chars=False), key=lambda line: line["top"])

    result = tables(target)
    if repeated := _repeat_chain(tables, page_by_number, target):
        tail, linked = repeated
        return [linked if table is tail else table for table in result]
    # Consider the closest prior anchor first. Every intervening seam must pass.
    for start in range(target, max(target - LOOKAROUND, min(page_by_number)) - 1, -1):
        page = page_by_number[start]
        if start < target and not _starts_with_rows(page_by_number[start + 1], lines(start + 1)):
            break
        for head in reversed(tables(start)):
            if not _is_head(head) or not _at_bottom(page, head, lines(start)):
                continue
            related = {start: (tables(start), head)}
            previous = head
            for number in range(start + 1, min(start + LOOKAROUND, max(page_by_number)) + 1):
                new_page = page_by_number[number]
                if abs(new_page.width - page.width) > 2 or abs(new_page.height - page.height) > 2:
                    break
                fragment = _fragment(new_page, lines(number), tables(number), head, previous)
                if fragment is None:
                    break
                previous = _with_labels(fragment, head, start, number - 1)
                related[number] = (_replace_fragment(tables(number), previous), previous)
                if not _at_bottom(new_page, previous, lines(number)):
                    break
            if target not in related or len(related) == 1:
                continue
            linked = [{"physical_page": number, "table": entries.index(table) + 1}
                      for number, (entries, table) in related.items()]
            entries, table = related[target]
            enriched = {**table, "header_physical_page": start, "related_physical_pages": list(related),
                        "related_tables": linked}
            if start == target:
                result = [enriched if item is head else item for item in result]
            else:
                return _surface_unverified_fragments(_replace_fragment(result, enriched), page_by_number[target])
        # A distinct caption before the new page's data blocks unrelated older tables.
        if start < target and any(table.get("table_key") and table.get("header_rows") for table in tables(start)):
            break
    # Do not renumber previously archived tables. A caption below a
    # headerless block starts a new table and cannot label the block above.
    if target - 1 in page_by_number and _starts_with_rows(page_by_number[target], lines(target)):
        page = page_by_number[target]
        previous = page_by_number[target - 1]
        if (abs(previous.width - page.width) <= 2 and abs(previous.height - page.height) <= 2
                and any(table_caption(line["text"]) for line in lines(target))):
            heads = tables(target - 1)
            if heads and _is_head(heads[-1]) and _at_bottom(previous, heads[-1], lines(target - 1)):
                head = heads[-1]
                shape = _table_shape(head)
                if shape:
                    block = _infer_from_text(page, lines(target), *shape, head["table_key"], False,
                                             detached=True)
                    if (block and not any(_overlaps(block["bbox"], t["bbox"]) for t in result)
                            and any(table_caption(line["text"]) and line["top"] > block["bbox"][3]
                                    for line in lines(target))):
                        result = [*result, {**block, "continuation_status": "unverified",
                                            "continuation_reason": "no_confirmed_header"}]
    return _surface_unverified_fragments(result, page_by_number[target])
