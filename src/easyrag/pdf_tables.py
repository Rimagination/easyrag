"""Recover native PDF tables from ruling and the positions of printed glyphs."""

import re
from bisect import bisect_right
from collections import Counter
from copy import copy
from statistics import median

from pdfplumber.table import merge_edges
from pdfplumber.utils import extract_text


TABLE_REFERENCE = re.compile(
    r"(?:(?<![\w])(?:table(?:\s+no\.?|\.)?|tab\.)\s*|(?:续\s*)?(?:附\s*)?表\s*)"
    r"([A-Za-z]?\d+(?:\s*[-–—.．－]\s*\d+)*(?:[A-Za-z](?![A-Za-z]))?)",
    re.I,
)
_CONTINUED = re.compile(
    r"^续\s*(?:附\s*)?表|^continued\s+(?:table|tab\.)|[（(]\s*(?:续\s*表?|cont(?:inued)?\.?)\s*[)）]|\bcontinued\s*$", re.I)
_CONTINUED_SUFFIX = re.compile(r"[\s.,:：]*(?:cont(?:inued)?\.?|续\s*表?)[\s。]*", re.I)
_MEASURE = re.compile(r"^[\s<(≤>≥~≈−+\-]*[.,]?\d[\d\s.,±×^%/*+−–—eE()<>≤≥~\-]*[A-Za-z*†‡]{0,3}$")
_ROW_KEY = re.compile(
    r"^(?:序号|编号|年份|年度|位置|点位|站点|监测点|样本编号|"
    r"site|station|sample\s*id|year|no\.?)$|^(?:距.*距离|(?:array\s+|sampling\s+)?distance\b)", re.I)
_PROSE_AFTER_LABEL = re.compile(
    r"^(?:[)）,，;；]|的|中|可见|可以|显示|表明|所示|为|给出|列出|汇总了|"
    r"(?:shows?|reports?|summari[sz]es?|lists?|gives?|presents?|provides?)\b)",
    re.I,
)
_DUPLICATE_CELSIUS = re.compile(r"\((?:°C){2,}\)", re.I)
RECOVERED_TABLE_START = 1001
INDEXED_TABLE_START = 2001


def table_key(match):
    number = re.sub(r"[\s.．–—－]+", lambda group: "-" if group[0].strip() else "", match[1]).casefold()
    return "appendix-" + number if re.search(r"附\s*表", match[0]) else number


def table_caption(text):
    text = re.sub(r"^continued\s+(?=table\b|tab\.)", "", text.lstrip().replace("\ue5e5", " "), flags=re.I)
    match = TABLE_REFERENCE.match(text)
    if match and not re.search(r"\.{4,}\s*\d+\s*$", text) and not _PROSE_AFTER_LABEL.match(text[match.end():].lstrip()):
        return match
    return None


def table_references(text):
    return dict.fromkeys(table_key(match) for match in TABLE_REFERENCE.finditer(text))


def _overlaps(first, second):
    return (min(first[2], second[2]) > max(first[0], second[0])
            and min(first[3], second[3]) > max(first[1], second[1]))


def is_continuation(caption):
    caption = caption.strip()
    if _CONTINUED.search(caption):
        return True
    reference = table_caption(caption)
    return bool(reference and _CONTINUED_SUFFIX.fullmatch(caption, reference.end()))


def _page_captions(page):
    lines = page.extract_text_lines(return_chars=False)
    captions = [line for line in lines if table_caption(line["text"])]
    for line in lines:
        if not re.fullmatch(r"(?:续\s*)?表", line["text"].strip()):
            continue
        near = sorted((part for part in lines if abs(part["top"] - line["top"]) <= 5
                       and 0 <= part["x0"] - line["x1"] <= 18), key=lambda part: part["x0"])
        if not near or not re.fullmatch(r"\d+(?:\s*[-–—.]\s*\d+)*", near[0]["text"].strip()):
            continue
        group = near[0]
        title = next((part for part in lines if 0 <= part["x0"] - group["x1"] <= 20
                      and abs(part["top"] - line["top"]) <= 4 and len(part["text"]) >= 3), None)
        if title:
            captions.append({**line, "x1": title["x1"], "bottom": max(group["bottom"], title["bottom"]),
                             "text": f'{line["text"]} {group["text"]} {title["text"]}'})
    return sorted(captions, key=lambda caption: caption["top"])


def _attach_caption(table, captions):
    x0, top, x1, bottom = table["bbox"]
    near = [line for line in captions if x0 < line["x1"] and line["x0"] < x1
            and 0 <= top - line["bottom"] <= 42]
    if not near:
        return table
    line = max(near, key=lambda item: item["bottom"])
    match = table_caption(line["text"])
    key = table_key(match)
    return {**table, "caption": line["text"], "table_label": match[0], "table_key": key,
            "continued": any(is_continuation(item["text"]) and table_key(table_caption(item["text"])) == key
                             for item in near)}


def _rows_in(page, box):
    # A text map can reference the same glyph once for each letter of a ligature.
    return [list({id(char): char for char in line["chars"]}.values()) for line in page.within_bbox(box, strict=False)
            .extract_text_lines(return_chars=True) if line["chars"]]


def _column_breaks(rows):
    chars = [char for row in rows for char in row if char["text"].strip()]
    if not chars:
        return []
    gap = max(7, median(char["x1"] - char["x0"] for char in chars) * 1.35)
    splits = []
    right = min(char["x0"] for char in chars)
    for char in sorted(chars, key=lambda item: item["x0"]):
        if char["x0"] - right >= gap:
            splits.append((char["x0"] + right) / 2)
        right = max(right, char["x1"])
    return splits


def _cells(row, breaks):
    columns = [[] for _ in range(len(breaks) + 1)]
    for char in row:
        columns[bisect_right(breaks, (char["x0"] + char["x1"]) / 2)].append(char)
    return [chars if any(char["text"].strip() for char in chars) else [] for chars in columns]


def _text(chars):
    return " ".join(extract_text(chars, x_tolerance=1.5, y_tolerance=4).split()) if chars else None


def _bbox(chars):
    chars = [char for char in chars if char["text"].strip()]
    if not chars:
        return None
    return [min(c["x0"] for c in chars), min(c["top"] for c in chars),
            max(c["x1"] for c in chars), max(c["bottom"] for c in chars)]


def _header_columns(lines, breaks):
    columns = [[] for _ in range(len(breaks) + 1)]
    for line in lines:
        for group in _glyph_groups(line, 7):
            box = _bbox(group)
            if not box:
                continue
            column = bisect_right(breaks, box[0])
            if column == bisect_right(breaks, box[2]):
                columns[column].extend(group)
    if not all(columns):
        # Narrow stub headings can be closer than the ordinary word gap.
        # Accept a split only where every boundary lies in visible whitespace.
        split = _cells([c for line in lines for c in line], breaks)
        boxes = [_bbox(chars) for chars in split]
        if all(boxes) and all(right[0] - left[2] >= 4 for left, right in zip(boxes, boxes[1:])):
            return split
    return columns


def _glyph_groups(line, gap):
    groups = []
    for char in sorted((char for char in line if char["text"].strip()), key=lambda item: item["x0"]):
        if not groups or char["x0"] - groups[-1][-1]["x1"] >= gap:
            groups.append([])
        groups[-1].append(char)
    return groups


def _body_rows(page, box, internal_rules):
    lines = _rows_in(page, box)
    if not internal_rules or len(internal_rules) * 2 < len(lines) - 2:
        return lines
    # Full-width rules separate physical rows. Keep superscripts and second
    # text baselines in the same band as the data they annotate.
    x0, top, x1, bottom = box
    bands = [top, *internal_rules, bottom]
    if any(end - start < 7 for start, end in zip(bands, bands[1:])):
        return lines
    return [chars for start, end in zip(bands, bands[1:])
            if (chars := [char for row in _rows_in(page, (x0, start, x1, end)) for char in row])]


def _stub_columns(rows):
    width = max(map(len, rows), default=0)
    for column in range(width):
        values = [row[column] for row in rows if column < len(row) and row[column]]
        numbers = sum(bool(_MEASURE.fullmatch(value)) for value in values)
        if numbers >= 2 and numbers * 2 >= len(values):
            return column
    return min(width, 1)


def table_stub_columns(rows, header):
    stubs = _stub_columns(rows)
    if (stubs == 0 and len(header) >= 3 and (header[1] or "").startswith("是否")
            and all(len(row) >= 3 and row[0] and row[1] for row in rows)
            and {row[1] for row in rows} in ({"有", "无"}, {"是", "否"})
            and len({(row[0], row[1]) for row in rows}) == len(rows)):
        return 2
    if stubs < len(header) and _ROW_KEY.search((header[stubs] or "").strip()):
        return stubs + 1 + _stub_columns([row[stubs + 1:] for row in rows])
    return stubs


_EXPLICIT_DEPTH = re.compile(r"^(?:[a-z ]{1,20}\s*)?depth\b|^(?:[\u3400-\u9fff]{1,6})?(?:深度|分层)(?:$|\s*[(（/])", re.I)
_EXPLICIT_POSITION = re.compile(
    r"^(?:positions?|placement|locations?|sample\s+(?:type|area)|样本(?:类型|区域))$|"
    r"^(?:取样|采样)?位置[/()\s]*$", re.I)
_DEPTH_ROW = re.compile(r"\s*(\d+)\s*[-–—~～至]\s*(\d+)(?:\s*cm)?\s*", re.I)
_POINT_DEPTH_ROW = re.compile(r"\s*(\d+(?:\.\d+)?)\s*cm\s*", re.I)
_DEPTH_BAND = re.compile(rf"(?:{_DEPTH_ROW.pattern})|表层|surface(?:\s*layer)?", re.I)
_MEASURED_ROW_KEY = re.compile(r"^(?:深度|取样深度|分层深度|depth|samplingdepth|月份|month|风速|成分|principalcomponent|"
                               r"吸收量(?:/[\w]+)?|arraydistance)(?:\(.*\))?$", re.I)
_MEASURED_ROW_LABEL = re.compile(r"(?:\d+(?:\.\d+)?)(?:\s*[-–—~～至]\s*\d+(?:\.\d+)?)?\s*(?:cm|m/s|m|毫米|厘米|月)?", re.I)
_DATE_ROW_KEY = re.compile(r"^(?:时间|日期|年月|period|date|time)$", re.I)
_DATE_ROW_LABEL = re.compile(r"(?:19|20)\d\d(?:[.\-/]|年)(?:0?[1-9]|1[0-2])(?:月|[.\-/]\d{1,2})?")
_EXPLICIT_ROW_KEY = re.compile(r"^(?:(?:建设|建成|学习|工作|使用)?年限|年份|(?:construction\s+)?age\b|years?\b|id\b|编号)|量化值", re.I)
_RANK_KEY = re.compile(r"^(?:排名|名次|序\s*号|模式|类别|科(?:\s*family)?$|rank\b|family\b|category\b|microclimatic\s*parameters?)", re.I)
_NAMED_ROW_KEY = re.compile(r"^(?:机构|单位|名称|作物|草种配置|物种|种(?:\s*species)?$|crops?\b|species\b|institution\b|organi[sz]ation\b|name\b)", re.I)
_AREA_KEY = re.compile(r"^(?:区域|区组|位置|area\b|position\b)", re.I)
_CLASS_KEY = re.compile(r"^(?:纲|class\b)", re.I)
_ORDER_KEY = re.compile(r"^(?:目|order\b)", re.I)


def _centered_group_rows(rows, boxes, headers, group_label):
    leaves = [i for i in range(headers, len(rows)) if len(rows[i]) >= 2 and rows[i][1] and boxes[i][1]]
    if not leaves:
        return {}
    groups = [j for j, i in enumerate(leaves) if rows[i][1] == rows[leaves[0]][1]]
    if len(groups) < 2 or groups[1] < 2:
        return {}
    roles = [rows[i][1] for i in leaves[:groups[1]]]
    if len(roles) != len(set(roles)):
        return {}
    repaired = {}
    for start, end in zip(groups, [*groups[1:], len(leaves)], strict=True):
        identifiers = leaves[start:end]
        if [rows[i][1] for i in identifiers] != roles:
            continue
        span = range(identifiers[0], leaves[end] if end < len(leaves) else len(rows))
        anchors = [_label(rows[i][0], boxes[i][0]) for i in span if rows[i][0] and boxes[i][0]
                   and group_label.fullmatch(rows[i][0])]
        if len(anchors) == 1:
            repaired.update({i: [anchors[0], _label(rows[i][1], boxes[i][1])] for i in identifiers})
    return repaired


def repair_table_paths(table):
    if table.get("caption") and is_continuation(table["caption"]) and not table.get("continued"):
        table = {**table, "continued": True}
    columns = table.get("column_paths", ())
    if any(_DUPLICATE_CELSIUS.search(label["text"]) for column in columns for label in column):
        table = {**table, "column_paths": [
            [{**label, "text": _DUPLICATE_CELSIUS.sub("(°C)", label["text"])} for label in column]
            for column in columns
        ]}
    table = depth_row_keys(table)
    rows, headers = table.get("rows", ()), table.get("header_rows", 0)
    paths = table.get("row_paths", ())
    headings = [" ".join(part["text"] for part in path) for path in table.get("column_paths", ())[:3]]
    if not headers or not headings or len(paths) != len(rows):
        return table
    depth_header, _, group_header = headings[0].partition(" ")
    if _EXPLICIT_DEPTH.search(depth_header) and _EXPLICIT_POSITION.fullmatch(group_header):
        if separated := _centered_depth_stubs(rows, paths, headers):
            return {**table, "row_paths": separated}
    if len(headings) >= 3 and headings[0] == headings[1]:
        boxes = table["cell_boxes"]
        parent = None
        fixed = list(paths)
        for i in range(headers, len(rows)):
            row, bounds = rows[i], boxes[i]
            if row[0] and bounds[0]:
                parent = _label(row[0], bounds[0])
            if parent and row[1] and bounds[1] and parent["bbox"][1] <= bounds[1][1] < parent["bbox"][3]:
                fixed[i] = [parent, _label(row[1], bounds[1])]
        if fixed != list(paths):
            return {**table, "row_paths": fixed}
    if len(headings) >= 2 and re.fullmatch(r"年(?:份)?|year", headings[0], re.I) and re.fullmatch(
        r"月(?:份)?|month", headings[1], re.I,
    ):
        data = list(zip(rows[headers:], table["cell_boxes"][headers:], strict=True))
        years = [_label(row[0], boxes[0]) for row, boxes in data if row[0] and boxes[0]
                 and re.fullmatch(r"(?:19|20)\d{2}(?:\s*年)?", row[0])]
        months = [int(match[1]) for row, _ in data if (match := re.fullmatch(r"(1[0-2]|[1-9])\s*月?", row[1] or ""))]
        if len(years) == 1 and len(months) >= 2 and months == sorted(set(months)):
            scoped = [[years[0], _label(row[1], boxes[1])] if row[1] and boxes[1] else path
                      for (row, boxes), path in zip(data, paths[headers:], strict=True)]
            return {**table, "row_paths": [*paths[:headers], *scoped]}
    if len(headings) >= 2 and re.fullmatch(r"(?:采样|取样)?(?:时间|日期)|(?:sampling )?date", headings[0], re.I) and re.fullmatch(
        r"(?:样品|样本)(?:名|名称)?|处理(?:组)?|sample(?: name)?|treatments?", headings[1], re.I,
    ):
        dates = re.compile(r"(?:19|20)\d{2}\s*(?:年|[-/])\s*\d{1,2}\s*(?:月|[-/])\s*\d{1,2}(?:\s*日)?")
        if rebuilt := _centered_group_rows(rows, table["cell_boxes"], headers, dates):
            return {**table, "row_paths": [rebuilt.get(i, path) for i, path in enumerate(paths)]}
    if len(headings) >= 2 and _EXPLICIT_ROW_KEY.search(headings[0]) and _AREA_KEY.search(headings[1]):
        rebuilt = _centered_group_rows(rows, table["cell_boxes"], headers, re.compile(r"\d+\s*(?:年|years?)?", re.I))
        if rebuilt:
            return {**table, "row_paths": [rebuilt.get(i, path) for i, path in enumerate(paths)]}
    first_path = table["column_paths"][0]
    first_leaf = first_path[-1]["text"] if first_path else ""
    depth_leaf = re.fullmatch(r"(?:分层(?:深度)?|深度)\s*\(\s*cm\s*\)", first_leaf, re.I)
    if _EXPLICIT_ROW_KEY.search(headings[0]):
        key = 0
    elif (not any(paths[headers:]) and (
          _MEASURED_ROW_KEY.fullmatch(re.sub(r"\s+", "", headings[0]))
          or depth_leaf) and all(
          not row[0] or _MEASURED_ROW_LABEL.fullmatch(row[0])
          or depth_leaf and re.fullmatch(r"平均|均值|mean|average", row[0], re.I) for row in rows[headers:]
    )):
        key = 0
    elif (not any(paths[headers:]) and _DATE_ROW_KEY.fullmatch(headings[0].strip())
          and all(not row[0] or _DATE_ROW_LABEL.fullmatch(row[0].strip()) for row in rows[headers:])):
        key = 0
    elif len(headings) == 3 and _CLASS_KEY.search(headings[1]) and _ORDER_KEY.search(headings[2]):
        key = 2
    elif len(headings) >= 2 and _RANK_KEY.search(headings[0]) and _NAMED_ROW_KEY.search(headings[1]):
        key = 1
    elif not any(paths[headers:]) and (identifier := next(
        (i for i, heading in enumerate(headings) if re.fullmatch(r"编号|(?:sample|site|station)\s*id", heading.strip(), re.I)),
        None,
    )) is not None:
        key = identifier
    else:
        return table
    data = list(zip(rows[headers:], table["cell_boxes"][headers:], paths[headers:], strict=True))
    if not all(len(row) > key for row, _, _ in data):
        return table
    keys = [row[key] for row, boxes, _ in data if row[key] and boxes[key]]
    if len(keys) < 2 or key == 0 and len(keys) != len(set(keys)):
        return table
    fixed = []
    inherited = None
    for row, boxes, path in data:
        if key == 0 and path:
            fixed.append(path)
            continue
        if key == 1 and row[0] and boxes[0]:
            inherited = _label(row[0], boxes[0])
        leaf = [_label(row[key], boxes[key])] if row[key] and boxes[key] else []
        if key == 2:
            fixed.append([*path, *(label for label in leaf if label["text"] not in {part["text"] for part in path})])
            continue
        # Preserve a parent only if its physical box actually spans this row.
        parent = inherited if leaf and inherited and _overlaps(
            [inherited["bbox"][0], boxes[key][1], inherited["bbox"][2], boxes[key][3]], inherited["bbox"]
        ) else None
        fixed.append([parent, *leaf] if parent else leaf)
    return {**table, "row_paths": [*paths[:headers], *fixed]}


def _grouped_depth_paths(rows, boxes, headers):
    """Bind centered metric labels to contiguous repeated depth sequences."""
    groups = []
    for i in range(headers, len(rows)):
        match = _DEPTH_ROW.fullmatch(rows[i][1] or "") or _POINT_DEPTH_ROW.fullmatch(rows[i][1] or "")
        if not match or not boxes[i][1]:
            continue
        band = match.groups()
        if not groups or band == groups[0][0][1] or any(
            not row[0] or any(row[1:]) for row in rows[groups[-1][-1][0] + 1:i]
        ):
            groups.append([])
        groups[-1].append((i, band))
    if len(groups) < 2 or len(groups[0]) < 2:
        return {}
    reference = [band for _, band in groups[0]]
    paths = {}
    for group in groups:
        bands = [band for _, band in group]
        if len(bands) < 2 or bands != reference[:len(bands)]:
            continue
        labels = [_label(rows[i][0], boxes[i][0]) for i in range(group[0][0], group[-1][0] + 1)
                  if rows[i][0] and boxes[i][0]]
        if len(labels) == 1:
            paths.update({i: [labels[0], _label(rows[i][1], boxes[i][1])] for i, _ in group})
    return paths


def _centered_depth_stubs(rows, paths, headers):
    """Separate centered depth labels from the repeated sample labels beside them."""
    anchors, samples = [], []
    for i, (row, path) in enumerate(zip(rows, paths, strict=True)):
        if i < headers or len(path) != 1:
            continue
        label = path[0]
        if _DEPTH_ROW.fullmatch(label["text"]) and not any(row[1:]):
            anchors.append(label)
        elif any(row[1:]):
            samples.append((i, label))
    if len(anchors) < 2:
        return None
    width, remainder = divmod(len(samples), len(anchors))
    if remainder or width < 2:
        return None
    first = [label["text"] for _, label in samples[:width]]
    if len(set(first)) != width:
        return None
    fixed = list(paths)
    for group, anchor in enumerate(anchors):
        siblings = samples[group*width:(group+1)*width]
        if [label["text"] for _, label in siblings] != first:
            return None
        y = (anchor["bbox"][1] + anchor["bbox"][3]) / 2
        if not siblings[0][1]["bbox"][1] <= y <= siblings[-1][1]["bbox"][3]:
            return None
        for i, label in siblings:
            fixed[i] = [anchor, label]
    return fixed


def depth_row_keys(table):
    """Recover an explicitly labeled depth/position stub missed by numeric inference."""
    rows = table.get("rows", ())
    paths = table.get("row_paths", ())
    headings = table.get("column_paths", ())
    headers = table.get("header_rows", 0)
    if not headers or not rows or len(paths) != len(rows):
        return table
    labels = [path[-1]["text"] if path else "" for path in headings[:2]]
    if len(labels) != 2:
        return table
    if _EXPLICIT_DEPTH.search(labels[1]):
        reconstructed = _grouped_depth_paths(rows, table["cell_boxes"], headers)
        return {**table, "row_paths": [reconstructed.get(i, path) for i, path in enumerate(paths)]} if reconstructed else table
    position = _EXPLICIT_POSITION.fullmatch(labels[1]) or _EXPLICIT_POSITION.fullmatch(re.sub(r"\s+", "", labels[1]))
    parameter = re.fullmatch(r"(?:样品)?粒度\s*参数|grain\s*size\s*parameter", labels[1], re.I)
    if any(paths[headers:]) or not _EXPLICIT_DEPTH.search(labels[0]) or not (position or parameter):
        return table
    centered = _centered_group_rows(rows, table["cell_boxes"], headers, _DEPTH_BAND)
    if centered:
        return {**table, "row_paths": [centered.get(i, path) for i, path in enumerate(paths)]}
    if not position or headers >= len(rows) or not _DEPTH_ROW.fullmatch(rows[headers][0] or ""):
        return table
    active = None
    reconstructed = [[] for _ in range(headers)]
    for row, boxes in zip(rows[headers:], table["cell_boxes"][headers:], strict=True):
        if row[0] and boxes[0]:
            active = _label(row[0], boxes[0]) if _DEPTH_ROW.fullmatch(row[0]) else None
        reconstructed.append([active, _label(row[1], boxes[1])] if active and row[1] and boxes[1] else [])
    return {**table, "row_paths": reconstructed} if any(reconstructed) else table


def _label(text, bbox):
    return {"text": text, "bbox": bbox}


def _header_paths(page, box, rules, breaks, leaves, stubs):
    x0, top, x1, bottom = box
    paths = [[] for _ in leaves]
    # A partial rule below a group title spans its child columns.
    for edge in sorted(rules, key=lambda e: e["top"]):
        if not top + 5 < edge["top"] < bottom - 3 or edge["width"] >= x1 - x0 - 10:
            continue
        start = max(stubs, bisect_right(breaks, edge["x0"] + 5))
        end = bisect_right(breaks, edge["x1"] - 5)
        if start >= end or not all(leaves[start:end + 1]):
            continue
        group_lines = _rows_in(page, (max(x0, edge["x0"]), top, min(x1, edge["x1"]), edge["top"]))
        if not group_lines:
            continue
        groups = _glyph_groups(group_lines[-1], 14)
        labels = [_label(_text(group), _bbox(group)) for group in groups]
        centers = [(label["bbox"][0] + label["bbox"][2]) / 2 for label in labels]
        divisions = [(left + right) / 2 for left, right in zip(centers, centers[1:])]
        children = [[] for _ in labels]
        for col in range(start, end + 1):
            bbox = _bbox(leaves[col])
            children[bisect_right(divisions, (bbox[0] + bbox[2]) / 2)].append(col)
        if any(len(columns) < 2 for columns in children):
            continue
        for label, columns in zip(labels, children):
            if not label["text"]:
                continue
            for col in columns:
                if label not in paths[col] and label["text"] != _text(leaves[col]):
                    paths[col].append(label)
    for column, path in enumerate(paths):
        # A group title can sit directly above the leaf of its middle column.
        leaf = [char for char in leaves[column] if not any(
            label["bbox"][0] <= char["x0"] and char["x1"] <= label["bbox"][2]
            and label["bbox"][1] <= char["top"] and char["bottom"] <= label["bbox"][3]
            for label in path
        )]
        leaves[column] = leaf if _bbox(leaf) else []
        if leaves[column]:
            path.append(_label(_text(leaf), _bbox(leaf)))
    return paths


def _is_unit_header(text):
    return bool(re.fullmatch(r"(?:单位\s*(?:units?)?|units?)", (text or "").strip(), re.I))


def _row_paths(rows, boxes, stubs, body_rules, header):
    paths = [[] for _ in rows]
    for column in range(stubs):
        if column < len(header) and _is_unit_header(header[column]):
            continue
        anchors = [(i, _label(row[column], boxes[i][column])) for i, row in enumerate(rows)
                   if row[column] and boxes[i][column]]
        labels = dict(anchors)
        if column < stubs - 1 and 1 < len(anchors) < len(rows):
            positions = [label["bbox"][1] for _, label in anchors]
            edges = sorted({e["top"] for e in body_rules
                            if e["x0"] <= min(label["bbox"][0] for _, label in anchors) + 3
                            and e["x1"] >= max(label["bbox"][2] for _, label in anchors) - 3})
            boundaries = [[edge for edge in edges if start + 3 < edge < end - 3]
                          for start, end in zip(positions, positions[1:])]
            if boundaries and all(len(gap) == 1 for gap in boundaries):
                for i, row_boxes in enumerate(boxes):
                    visible = [box for box in row_boxes if box]
                    if visible:
                        top = min(box[1] for box in visible)
                        labels[i] = anchors[bisect_right([gap[0] for gap in boundaries], top)][1]
            elif anchors[0][0] == 0:
                starts = [i for i, _ in anchors]
                labels = {i: anchors[bisect_right(starts, i) - 1][1] for i in range(len(rows))}
        for i, label in labels.items():
            paths[i].append(label)
    return paths


def _make_table(page, box, separator, rules, internal_rules):
    x0, top, x1, bottom = box
    header = _rows_in(page, (x0, top, x1, separator))
    body = _body_rows(page, (x0, separator, x1, bottom), internal_rules)
    if not header or len(body) < 2:
        return None
    dividers = sorted({round(edge["x0"], 1) for edge in page.vertical_edges
                       if x0 + 5 < edge["x0"] < x1 - 5 and edge["top"] < separator - 7
                       and abs(edge["bottom"] - separator) <= 3})
    if 2 <= len(dividers) <= 8 and len(dividers) > len(_column_breaks(body)):
        if table := _stub_banded_table(box, header, body, dividers):
            return table
    for breaks in (_column_breaks([header[-1], *body]), _column_breaks(body)):
        table = _assemble_table(page, box, separator, rules, header, body, breaks)
        if table:
            return table
    return _wrapped_ruling_table(box, header, body)


def _positioned_grid(box, headers, data, row_paths):
    header_labels = [_text(cell) for cell in headers]
    header_boxes = [_bbox(cell) for cell in headers]
    return {
        "bbox": list(box), "bbox_origin": "top-left", "header_rows": 1, "source": "pdf-ruling-and-text",
        "rows": [header_labels, *[[_text(cell) for cell in row] for row in data]],
        "cell_boxes": [header_boxes, *[[_bbox(cell) for cell in row] for row in data]],
        "column_paths": [[_label(label, bounds)] if label and bounds else []
                         for label, bounds in zip(header_labels, header_boxes, strict=True)],
        "row_paths": [[], *row_paths], "overhead_labels": [],
    }


def _stub_banded_table(box, header, body, dividers):
    """Use printed header dividers and vertically centered, wrapped row keys."""
    columns = [_cells(row, dividers) for row in body]
    size = median(char["height"] for row in body for char in row if char["text"].strip())
    keys = []
    for row in columns:
        if not row[0]:
            continue
        if keys and min(char["top"] for char in row[0]) - max(char["bottom"] for char in keys[-1]) < size * 0.80:
            keys[-1].extend(row[0])
        else:
            keys.append(list(row[0]))
    if len(keys) < 2:
        return None
    centers = [(_bbox(group)[1] + _bbox(group)[3]) / 2 for group in keys]
    cuts = [(a + b) / 2 for a, b in zip(centers, centers[1:])]
    if min(b - a for a, b in zip(centers, centers[1:])) < 2 * size:
        return None
    bands = [[[] for _ in range(len(dividers) + 1)] for _ in keys]
    for columns_in_line in columns:
        for col, chars in enumerate(columns_in_line[1:], 1):
            if not chars:
                continue
            bounds = _bbox(chars)
            if bounds:
                bands[bisect_right(cuts, (bounds[1] + bounds[3]) / 2)][col].extend(chars)
    for band, key in zip(bands, keys, strict=True):
        band[0] = key
    # The final header baseline names the subdivided columns. A heading
    # centered above the dividing rules describes the group, not an individual cell.
    headers = _cells(header[-1], dividers)
    if not headers[0]:
        headers[0] = [char for line in header[:-1] for char in _cells(line, dividers)[0]]
    if not all(headers[1:]) or sum(all(row[1:]) for row in bands) < 2:
        return None
    paths = [[_label(_text(key), _bbox(key))] for key in keys]
    return _positioned_grid(box, headers, bands, paths)


def _staggered_data(box, header, body, breaks):
    """Join alternating label and value baselines when this layout repeats."""
    if len(breaks) < 3:
        return None
    rows = [_cells(line, breaks) for line in body]
    positions = [min(char["top"] for char in line) for line in body]
    glyph = median(char["height"] for line in body for char in line if char["text"].strip())
    numeric = [sum(bool(_MEASURE.fullmatch((_text(cell) or "").replace(" ", ""))) for cell in row[1:])
               for row in rows]
    pairs = {i + 1: i for i in range(len(rows) - 1) if rows[i][0] and not numeric[i] and numeric[i + 1] >= 3
             and positions[i + 1] - positions[i] <= glyph * 1.1
             and (i == 0 or positions[i + 1] - positions[i] + 2 < positions[i] - positions[i - 1])}
    if len(pairs) < 2 or len(pairs) * 3 < len(rows):
        return None
    joined = []
    for i, row in enumerate(rows):
        if i in pairs:
            prior = rows[pairs[i]]
            joined.append([before + after for before, after in zip(prior, row, strict=True)])
        elif i not in pairs.values() and numeric[i] >= 3:
            joined.append(row)
    headers = [[] for _ in rows[0]]
    for line in header:
        for dest, chars in zip(headers, _cells(line, breaks), strict=True):
            dest.extend(chars)
    if not all(headers) or not all(row[0] for row in joined):
        return None
    names = [_text(cell) for cell in headers]
    stubs = table_stub_columns([[_text(cell) for cell in row] for row in joined], names)
    keys = {0, *range(stubs)}
    keys.update(i for i, name in enumerate(names) if re.match(r"季节|season\b", name or "", re.I))
    paths = [[_label(_text(row[i]), _bbox(row[i])) for i in sorted(keys) if _bbox(row[i])] for row in joined]
    return _positioned_grid(box, headers, joined, paths)


def _wrapped_ruling_table(box, header, body):
    """Bind wrapped lines to a ruled grid using the printed column positions."""
    breaks = _column_breaks(body)
    # Text-heavy columns can overlap in x across different rows. The ruled
    # header still supplies the column divisions when its own labels are spaced.
    label_groups = [
        [group for group in _glyph_groups(row, 13) if re.search(r"[^\W\d_]", _text(group) or "")]
        for row in header
    ]
    longest = max(label_groups, key=len)
    if len(breaks) + 1 < len(longest) <= 9:
        centers = [(_bbox(group)[0] + _bbox(group)[2]) / 2 for group in longest]
        proposed = [(left + right) / 2 for left, right in zip(centers, centers[1:])]
        if len(breaks) == 1 and abs(breaks[0] - proposed[0]) < 45:
            proposed[0] = breaks[0]
        breaks = [min(breaks, key=lambda point: abs(point - boundary))
                  if any(abs(point - boundary) < 20 for point in breaks) else boundary for boundary in proposed]
    if not 1 <= len(breaks) <= 15:
        return None
    width = len(breaks) + 1
    columns = [_cells(row, breaks) for row in body]
    header_cells = [[] for _ in range(width)]
    for line in label_groups:
        for group in line:
            bounds = _bbox(group)
            header_cells[bisect_right(breaks, (bounds[0] + bounds[2]) / 2)].extend(group)
    labels = [_text(cell) for cell in header_cells]
    if sum(bool(label) for label in labels) < 2 or not all(labels[1:]):
        return None
    data_lines = [i for i, row in enumerate(columns) if _MEASURE.fullmatch(_text(row[-1]) or "")]
    anchors = [i for i, row in enumerate(columns) if row[0] and sum(map(bool, row)) >= 2]
    numeric_rows = len(data_lines) >= 2 and len(data_lines) > len(anchors)
    if not numeric_rows:
        data_lines = anchors
    if len(data_lines) < 2:
        return None
    bands = [[[] for _ in range(width)] for _ in data_lines]
    y = [min(char["top"] for char in row) for row in body]
    centers = [min(char["top"] for char in columns[i][-1]) if numeric_rows else y[i] for i in data_lines]
    gap = median(end - start for start, end in zip(centers, centers[1:]))
    repeated_stubs = []
    for i, row in enumerate(columns):
        if numeric_rows:
            target = min(range(len(data_lines)), key=lambda j: abs(y[i] - centers[j]))
            if abs(y[i] - centers[target]) > gap * 0.52:
                continue
        else:
            target = bisect_right(data_lines, i) - 1
        if target < 0:
            continue
        for j, cell in enumerate(row):
            bands[target][j].extend(cell)
        if row[0]:
            repeated_stubs.append((target, row[0]))
    text = [[_text(cell) for cell in row] for row in bands]
    if not all(sum(bool(cell) for cell in row) >= 2 for row in text):
        return None
    boxes = [[_bbox(cell) for cell in row] for row in bands]
    header_boxes = [_bbox(cell) for cell in header_cells]
    column_paths = [[_label(label, bbox)] if label and bbox else []
                    for label, bbox in zip(labels, header_boxes, strict=True)]
    stubs = table_stub_columns(text, labels)
    row_paths = _row_paths(text, boxes, stubs, [], labels)
    # A repeated series of identical sublabels identifies a centered group
    # header in the adjacent stub. Preserve its source box instead of copying a
    # different group's label into rows where the stub was blank.
    if numeric_rows and width >= 3 and 2 <= len(repeated_stubs) < len(text) / 2:
        groups = [(i, _text(chars), _bbox(chars)) for i, chars in repeated_stubs]
        for i, row in enumerate(text):
            if not row[1] or not boxes[i][1]:
                continue
            at, label, bbox = min(groups, key=lambda group: abs(i - group[0]))
            repeated = any(0 <= other + i - at < len(text) and other != at and
                           text[other + i - at][1] == row[1] for other, _, _ in groups)
            if repeated and label and bbox:
                row_paths[i] = [_label(label, bbox), _label(row[1], boxes[i][1])]
    return {"bbox": list(box), "bbox_origin": "top-left", "rows": [labels, *text],
            "cell_boxes": [header_boxes, *boxes], "source": "pdf-ruling-and-text", "header_rows": 1,
            "column_paths": column_paths, "row_paths": [[], *row_paths], "overhead_labels": [],
            "wrapped_lines": True}


def _assemble_table(page, box, separator, rules, header, body, breaks):
    if not 1 <= len(breaks) <= 15:
        return None
    if reconstructed := _staggered_data(box, header, body, breaks):
        return reconstructed
    columns = [_cells(row, breaks) for row in body]
    filled = [sum(map(bool, row)) for row in columns]
    if sum(count >= 2 for count in filled) * 5 < 4 * len(body):
        return None
    data = [[_text(chars) for chars in row] for row in columns]
    stubs = _stub_columns(data)
    header_cells = _header_columns(header, breaks)
    if (sum(map(bool, header_cells)) < 2 or not all(header_cells[stubs:])
            or sum(all(row[stubs:]) for row in columns) < 2):
        return None
    paths = _header_paths(page, (box[0], box[1], box[2], separator), rules, breaks, header_cells, stubs)
    rows = [[_text(chars) for chars in header_cells], *data]
    stubs = table_stub_columns(data, rows[0])
    boxes = [[_bbox(chars) for chars in row] for row in [header_cells, *columns]]
    if len(rows[0]) == 2 and not any(re.search(r"\d", value or "") for row in rows[1:] for value in row):
        return None
    return {"bbox": list(box), "bbox_origin": "top-left", "rows": rows, "cell_boxes": boxes,
            "source": "pdf-ruling-and-text", "header_rows": 1,
            "column_paths": paths,
            "row_paths": [[], *_row_paths(data, boxes[1:], stubs,
                                          [e for e in rules if separator < e["top"] < box[3]], rows[0])],
            "overhead_labels": [{"text": _text(row), "bbox": _bbox(row)} for row in header[:-1]]}


def _grid_paths(table):
    rows, boxes = table["rows"], table["cell_boxes"]
    header = bool(rows and sum(bool(v and not _MEASURE.fullmatch(v)) for v in rows[0]) >= 2
                  and not any(v and _MEASURE.fullmatch(v) for v in rows[0][1:]))
    header_count = int(header)
    if header:
        # A vertically merged first-row heading can cover the leaf-header row.
        bottom = max((box[3] for box in boxes[0] if box), default=0)
        for row in boxes[1:3]:
            if min((box[1] for box in row if box), default=bottom) >= bottom - 1:
                break
            header_count += 1
    data = rows[header_count:]
    paths = _grid_column_paths(rows, boxes, header_count)
    stubs = table_stub_columns(data, [path[-1]["text"] if path else None for path in paths])
    table.update(header_rows=header_count, column_paths=paths,
                 row_paths=[[] for _ in range(header_count)] + _row_paths(data, boxes[header_count:],
                                                                        stubs, [], rows[0] if header else []))
    return table


def _grid_column_paths(rows, boxes, header_count):
    paths = [[] for _ in rows[0]]
    if not header_count:
        return paths
    for column, path in enumerate(paths):
        visible = [row[column] for row in boxes[header_count:] if row[column]]
        center = median((box[0] + box[2]) / 2 for box in visible) if visible else None
        for i in range(header_count):
            for j, box in enumerate(boxes[i]):
                if box and rows[i][j] and (j == column if center is None else box[0] <= center < box[2]):
                    path.append(_label(rows[i][j].replace("\n", " "), box))
    return paths


def _align_baselines(page):
    """Repair horizontal glyphs whose font puts the whole character below its baseline."""
    if getattr(page, "rotation", 0):
        return page
    # A broken descent sometimes affects every Latin glyph but leaves CJK
    # text on the same printed line intact. Use the page's valid font metrics.
    offsets, misplaced = [], Counter()
    for char in page.chars:
        matrix = char.get("matrix")
        if (not matrix or not char.get("upright") or matrix[1] or matrix[2]
                or matrix[3] <= 0 or not char.get("height") or not char["text"].isalnum()):
            continue
        ascent = (char["y1"] - matrix[5]) / char["height"]
        if .6 <= ascent <= .95:
            offsets.append(ascent)
        elif -.15 <= ascent <= 0 and char["text"].isascii():
            misplaced[char["fontname"]] += 1
    fonts = {font for font, n in misplaced.items() if n >= 3}
    if not offsets or not fonts:
        return page
    fraction = median(offsets)
    # Keep the original page and its text cache untouched for non-table reads.
    layer = page.filter(lambda obj: True)
    for i, char in enumerate(layer.chars):
        if (char["fontname"] not in fonts or not char.get("matrix") or not char.get("upright")
                or char["matrix"][1] or char["matrix"][2] or char["matrix"][3] <= 0):
            continue
        offset = char["matrix"][5] - char["y1"]
        if 0 <= offset <= .15 * char["height"]:
            dy = offset + fraction * char["height"]
            layer.chars[i] = dict(char, y0=char["y0"]+dy, y1=char["y1"]+dy,
                                  top=char["top"]-dy, bottom=char["bottom"]-dy, doctop=char["doctop"]-dy)
    return layer


def extract_page_tables(page):
    page = _align_baselines(page)
    captions = _page_captions(page)
    # Engineering drawings can yield millions of candidate line intersections
    # in the native grid finder. The caption/rule parser still runs on them.
    native = page.find_tables() if len(page.horizontal_edges) * len(page.vertical_edges) <= 100_000 else ()
    tables = [_attach_caption(_grid_paths({
        "bbox": list(table.bbox), "bbox_origin": "top-left", "rows": table.extract(),
        "cell_boxes": [[list(cell) if cell else None for cell in row.cells] for row in table.rows],
    }), captions) for table in native if table.rows]
    if not captions:
        return tables
    rules = sorted((edge for edge in merge_edges(page.horizontal_edges, 2, 2, 2, 2)
                    if edge["width"] >= 80), key=lambda edge: edge["top"])
    for caption in captions:
        top = next((edge for edge in rules if 0 <= edge["top"] - caption["bottom"] <= 42
                    and edge["x0"] < caption["x1"] and caption["x0"] < edge["x1"]), None)
        if top is None:
            continue
        next_caption = min((line["top"] for line in captions if line["top"] > top["top"]),
                           default=page.height)
        matching = [edge for edge in rules if top["top"] + 7 < edge["top"] < next_caption
                    and abs(edge["x0"] - top["x0"]) <= 4 and abs(edge["x1"] - top["x1"]) <= 4]
        if len(matching) < 2 or matching[0]["top"] - top["top"] > 60:
            continue
        for bottom in reversed(matching[1:]):
            box = (max(page.bbox[0], top["x0"] - 2), top["top"],
                   min(page.bbox[2], top["x1"] + 2), bottom["top"])
            overlapping = [table for table in tables if _overlaps(box, table["bbox"])]
            if any((table.get("header_rows") or is_continuation(caption["text"]))
                   and table["bbox"][1] < matching[0]["top"] - 2
                   and table["bbox"][3] > matching[0]["top"] + 8
                   and len(table["rows"]) > table.get("header_rows", 0) for table in overlapping):
                continue
            recovered = _make_table(page, box, matching[0]["top"], rules,
                                    [edge["top"] for edge in matching[1:] if edge["top"] < bottom["top"]])
            if recovered:
                tables = [table for table in tables if table not in overlapping]
                tables.append(_attach_caption(recovered, captions))
                break
    return [_separate_stubs(page, grid) or grid
            for grid in sorted(tables, key=lambda table: (table["bbox"][1], table["bbox"][0]))]


def _separate_stubs(page, grid):
    """Recover two row descriptors swallowed by the first numeric column.

    Require printed rules for the parent headers, a complete set of leaf
    headings, and a repeating sequence of row codes aligned with the numbers.
    Keep the existing data column numbers for saved cell references.
    """
    from .table_axes import _repeat

    rows = grid.get("rows", ())
    if (not grid.get("wrapped_lines") or grid.get("continued") or grid.get("header_rows") != 1
            or len(rows) < 5 or len(rows[0]) < 3 or not all(re.search(r"\d[.]\d", r[0] or "") for r in rows[1:])):
        return None
    left, top, right, bottom = grid["bbox"]
    first = grid["cell_boxes"][1][1]
    if not first:
        return None
    rules = [(y, groups) for y, groups in _segmented_rules(page)
             if top+3 < y < first[1]-3 and left+20 < groups[0][0] and abs(groups[-1][1]-right) <= 5]
    if len(rules) != 1:
        return None
    middle, groups = rules[0]
    split = groups[0][0]
    end = next((e["top"] for e in page.horizontal_edges if middle < e["top"] < first[1]
                and e["x0"] <= left+4 and e["x1"] >= right-4), None)
    if not end:
        return None
    columns = []
    for start, stop in groups:
        head = page.within_bbox((start, top, stop, middle), strict=False).chars
        leaves = _glyph_groups(page.within_bbox((start, middle, stop, end), strict=False).chars, 5)
        if not _text(head) or not leaves:
            return None
        columns.extend([_label(_text(head), _bbox(head)), _label(_text(part), _bbox(part))] for part in leaves)
    if len(columns) != len(rows[0]):
        return None
    data = _rows_in(page, (split, end, right, bottom))
    stub = _glyph_groups(page.within_bbox((left, end, split, bottom), strict=False).chars, 6)
    if len(stub) != 2 or len(data) != len(rows)-1:
        return None
    limits = [_bbox(line) for line in data]
    if not all(limits):
        return None
    centers = [(box[1]+box[3])/2 for box in limits]
    cuts = [(a+b)/2 for a, b in zip(centers, centers[1:])]
    codes = [[] for _ in data]
    for char in stub[1]:
        codes[bisect_right(cuts, (char["top"]+char["bottom"])/2)].append(char)
    cycle = _repeat([_text(code) for code in codes])
    if not cycle:
        return None
    parents = [[] for _ in range(len(data)//cycle)]
    for char in stub[0]:
        parents[bisect_right(cuts, (char["top"]+char["bottom"])/2)//cycle].append(char)
    if not all(parents) or len(set(map(_text, parents))) != len(parents):
        return None
    fixed = [[p[-1]["text"] for p in columns]]
    boxes = [[p[-1]["bbox"] for p in columns]]
    paths = [[]]
    for i, line in enumerate(data):
        cells = _glyph_groups(line, 1.5)
        values = [_text(c) for c in cells]
        if (len(cells) != len(columns) or not all(re.match(r"^[+−–-]?\d", v or "") for v in values)
                or "".join(values[1:]) != "".join("".join((v or "").split()) for v in rows[i+1][1:])):
            return None
        for cell, path in zip(cells, columns, strict=True):
            box = _bbox(cell)
            label = path[-1]["bbox"]
            if not box[0] <= (label[0]+label[2])/2 <= box[2]:
                return None
        paths.append([_label(_text(part), _bbox(part)) for part in (parents[i//cycle], codes[i])])
        fixed.append(values)
        boxes.append([_bbox(cell) for cell in cells])
    return {**grid, "rows": fixed, "cell_boxes": boxes, "row_paths": paths, "column_paths": columns,
            "segmented_rows": True, "wrapped_lines": False}


def _joined_year_column(grid):
    if grid.get("header_rows") != 1 or grid.get("continued"):
        return None
    columns = grid.get("column_paths", ())
    year = next((i for i, path in enumerate(columns) if path and
                 re.fullmatch(r"年份(?:\s+year)?|year", path[-1]["text"], re.I)), None)
    if year is None or not any(re.fullmatch(r"(?:19|20)\d\d\s+(?:19|20)\d\d", row[year] or "")
                               for row in grid["rows"][1:] if len(row) > year):
        return None
    return year


def _repeated_leaves(grid):
    cols = grid.get("column_paths", ())
    if not grid.get("overhead_labels") or any(len(path) != 1 for path in cols):
        return ()
    leaves = [path[0]["text"].strip() for path in cols]
    for start in range(3):
        usable = leaves[start:]
        for width in range(2, len(usable) // 2 + 1):
            repeat, rest = divmod(len(usable), width)
            if not rest and len(set(usable[:width])) == width and usable == usable[:width] * repeat:
                return tuple(range(at, at + width) for at in range(start, len(leaves), width))
    return ()


_PARALLEL_RECORD = re.compile(r"^(?:评价指标|指标编号|样本编号|编号|(?:record|sample|site)\s*id)$", re.I)


def _parallel_record_columns(grid):
    paths = grid.get("column_paths", ())
    if grid.get("header_rows") != 1 or len(paths) != 4 or any(len(path) != 1 for path in paths):
        return None
    headers = [path[0]["text"].strip() for path in paths]
    if headers[:2] != headers[2:] or not _PARALLEL_RECORD.fullmatch(headers[0]):
        return None
    data = []
    seen = set()
    for start in (0, 2):
        count = 0
        for row, coords in zip(grid["rows"][1:], grid["cell_boxes"][1:], strict=True):
            key, value = row[start:start + 2]
            boxes = coords[start:start + 2]
            if key is None and value is None:
                continue
            if (not re.fullmatch(r"[A-Z][A-Z0-9-]{1,18}", key or "") or key in seen
                    or not _MEASURE.fullmatch(value or "") or not all(boxes)):
                return None
            seen.add(key)
            count += 1
            label = _label(key, boxes[0])
            # Each half has its own independently printed header.
            data.append((row[start:start + 2], boxes, [label], paths[start:start + 2]))
        if count < 3:
            return None
    # Separate the two across-table logical ranges to preserve the coordinates
    # of their repeated labels. Expose both with one logical value column.
    rows, boxes, labels, value_headers = zip(*data, strict=True)
    return {**grid, "rows": [grid["rows"][0][:2], *rows], "cell_boxes": [grid["cell_boxes"][0][:2], *boxes],
            "row_paths": [[], *labels], "column_paths": paths[:2],
            "record_column_paths": [paths[:2], *value_headers],
            "source": "pdf-parallel-record-columns"}


_LEAF_HEADINGS = (
    re.compile(r"(?<!\d)(?:19|20)\d{2}(?:\s*年)?(?!\d)"),
    re.compile(r"(?<!\d)(?:1[0-2]|[1-9])\s*月\s*(?:3[01]|[12]\d|[1-9])\s*日"),
)


def collapsed_subcolumns(grid):
    """Find axes where several dates were flattened into one printed header."""
    if grid.get("header_rows") != 1:
        return {}
    found = {}
    for j, path in enumerate(grid.get("column_paths", [])):
        if not path or not path[-1].get("bbox"):
            continue
        for pattern in _LEAF_HEADINGS:
            tokens = tuple(re.sub(r"\s+", "", match[0]) for match in pattern.finditer(path[-1]["text"]))
            if 2 <= len(tokens) <= 12 and len(tokens) == len(set(tokens)):
                found[j] = (pattern, tokens)
                break
    return found


def _unpack_subcolumns(page, grid, collapsed):
    """Split by the centers of labels printed above the cells, preserving each source box."""
    paths, rows, boxes = [], [[] for _ in grid["rows"]], [[] for _ in grid["rows"]]
    for j, path in enumerate(grid["column_paths"]):
        if j not in collapsed:
            paths.append(path)
            for i, row in enumerate(grid["rows"]):
                rows[i].append(row[j])
                boxes[i].append(grid["cell_boxes"][i][j])
            continue
        pattern, tokens = collapsed[j]
        header = path[-1]
        lines = _rows_in(page, header["bbox"])
        leaf_groups = None
        for line in lines:
            for gap in (4, 7, 11):
                hits = [group for group in _glyph_groups(line, gap)
                        if pattern.fullmatch((_text(group) or "").strip())]
                if tuple(re.sub(r"\s+", "", _text(group)) for group in hits) == tokens:
                    leaf_groups = hits
                    break
            if leaf_groups:
                break
        if not leaf_groups:
            return None
        leaves = [_label(_text(chars), _bbox(chars)) for chars in leaf_groups]
        centers = [(leaf["bbox"][0] + leaf["bbox"][2]) / 2 for leaf in leaves]
        cuts = [(left + right) / 2 for left, right in zip(centers, centers[1:])]
        parent = next((group for line in lines for group in _glyph_groups(line, 11)
                       if not pattern.search(_text(group) or "") and _bbox(group)[3] <= leaves[0]["bbox"][1] + 1), None)
        parents = path[:-1] or ([_label(_text(parent), _bbox(parent))] if parent else [])
        paths.extend([*parents, leaf] for leaf in leaves)
        rows[0].extend(leaf["text"] for leaf in leaves)
        boxes[0].extend(leaf["bbox"] for leaf in leaves)
        for i in range(1, len(rows)):
            original_box = grid["cell_boxes"][i][j]
            chars = [char for line in _rows_in(page, original_box) for char in line] if original_box else []
            if any(char["x0"] + .7 < cut < char["x1"] - .7 for char in chars for cut in cuts if char["text"].strip()):
                return None
            parts = _cells(chars, cuts)
            texts = [_text(part) for part in parts]
            rows[i].extend(texts)
            boxes[i].extend(_bbox(part) for part in parts)
    return {**grid, "rows": rows, "cell_boxes": boxes, "column_paths": paths, "source": "pdf-positioned-subcolumns"}


_VARIABLE_CODE = re.compile(r"[A-Z][A-Z0-9_]{1,11}")


def _joined_variable_column(grid):
    for column, path in enumerate(grid.get("column_paths", ())):
        if not path or not re.fullmatch(r"variable|变量|变量名", path[-1]["text"].strip(), re.I):
            continue
        if any(len(codes) >= 3 and all(_VARIABLE_CODE.fullmatch(code) for code in codes)
               for row in grid.get("rows", ())[grid.get("header_rows", 0):]
               if column < len(row) and (codes := (row[column] or "").split())):
            return column
    return None


def _recover_variable_rows(page, grid, column):
    if grid.get("header_rows") != 1 or grid.get("continued"):
        return None
    header_boxes = grid["cell_boxes"][0]
    if not all(header_boxes):
        return None
    box = grid["bbox"]
    centers = [(b[0] + b[2]) / 2 for b in header_boxes]
    if sorted(set(centers)) != centers:
        return None
    breaks = [(a + b) / 2 for a, b in zip(centers, centers[1:])]
    top = max(b[3] for b in header_boxes)
    lines = [_cells(line, breaks) for line in _rows_in(page, (box[0], top, box[2], box[3]))]
    anchors = [(_bbox(row[column]), _text(row[column])) for row in lines
               if row[column] and _VARIABLE_CODE.fullmatch(_text(row[column]) or "")]
    if len(anchors) < 4 or len({label for _, label in anchors}) != len(anchors):
        return None
    midpoint = [(b[1] + b[3]) / 2 for b, _ in anchors]
    if sorted(set(midpoint)) != midpoint:
        return None
    cuts = [(a + b) / 2 for a, b in zip(midpoint, midpoint[1:])]
    bands = [[[] for _ in header_boxes] for _ in anchors]
    for line in lines:
        for j, chars in enumerate(line):
            if bounds := _bbox(chars):
                y = (bounds[1] + bounds[3]) / 2
                bands[bisect_right(cuts, y)][j].extend(chars)
    if any(_text(row[column]) != label for row, (_, label) in zip(bands, anchors, strict=True)):
        return None
    return {**grid, "rows": [grid["rows"][0], *[[_text(cell) for cell in row] for row in bands]],
            "cell_boxes": [header_boxes, *[[_bbox(cell) for cell in row] for row in bands]],
            "row_paths": [[], *[[_label(label, bounds)] for bounds, label in anchors]],
            "source": "pdf-positioned-variable-rows"}


def _recover_group_headings(page, grid, blocks):
    columns = grid["column_paths"]
    parents = [None] * len(blocks)
    for header in grid["overhead_labels"]:
        if not header.get("bbox"):
            continue
        for line in _rows_in(page, header["bbox"]):
            for group in _glyph_groups(line, 12):
                box = _bbox(group)
                center = (box[0] + box[2]) / 2
                for i, block in enumerate(blocks):
                    if columns[block[0]][0]["bbox"][0] - 8 <= center <= columns[block[-1]][0]["bbox"][2] + 8:
                        label = _label(_text(group), box)
                        if parents[i] is not None and parents[i] != label:
                            return None
                        parents[i] = label
    if not all(parents) or len({p["text"] for p in parents}) != len(parents):
        return None
    paths = [list(path) for path in columns]
    for block, parent in zip(blocks, parents, strict=True):
        for i in block:
            paths[i].insert(0, parent)
    return {**grid, "column_paths": paths, "source": "pdf-positioned-group-headings"}


def _has_unread_header_bands(grid):
    paths = grid.get("column_paths", ())
    if not grid.get("table_key") or grid.get("header_rows") != 1 or len(paths) < 3:
        return False
    if len(grid["rows"]) < 4:
        return False
    if sum(len(path) == 2 and bool(re.fullmatch(r"0\d{2}", path[0]["text"])) for path in paths) >= 4:
        return True
    if len(paths[0]) == 1 and len(paths) >= 5 and all(
        len(path) == 2 and path[0]["text"].isdigit() and path[-1]["text"].casefold() in {"f", "p"}
        for path in paths[1:]
    ):
        return True
    if any(len(path) != 1 for path in paths):
        return False
    repeated = len({path[0]["text"] for path in paths}) <= len(paths) - 2
    return bool(grid.get("overhead_labels") or repeated)


def _ruled_year_groups(page, grid):
    """Reunite year digits split between a group label and its first leaf."""
    paths = grid["column_paths"]
    broken = {i for i, path in enumerate(paths) if len(path) == 2 and re.fullmatch(r"0\d{2}", path[0]["text"])}
    if len(broken) < 4:
        return None
    left, top, right, _ = grid["bbox"]
    head = grid["cell_boxes"][0]
    end = max((box[3] for box in head if box), default=top)
    recovered = {}
    signature = None
    dates = []
    for edge in sorted(merge_edges(page.horizontal_edges, 2, 2, 2, 2), key=lambda rule: rule["x0"]):
        a, y, b = edge["x0"], edge["top"], edge["x1"]
        if not top + 4 < y < end - 3 or a < left - 2 or b > right + 2:
            continue
        indexes = [i for i in sorted(broken) if head[i] and a - 2 <= sum(head[i][::2])/2 <= b + 2]
        if not indexes:
            continue
        upper = _rows_in(page, (a - 2, top + 1, b + 2, y))
        lower = _rows_in(page, (a - 2, y + 1, b + 2, end + 1))
        if len(indexes) < 2 or len(upper) != 1 or len(lower) != 1 or any(i in recovered for i in indexes):
            return None
        year = _text(upper[0]) or ""
        leaves = _glyph_groups(lower[0], 8)
        words = [_text(chars) or "" for chars in leaves]
        if (not re.fullmatch(r"(?:19|20)\d{2}", year) or len(words) != len(indexes) or not all(words)
                or any(paths[i][0]["text"] != year[1:] for i in indexes)
                or signature is not None and words != signature):
            return None
        signature = words
        dates.append(int(year))
        parent = _label(year, _bbox(upper[0]))
        recovered.update({i: [parent, _label(leaf, _bbox(chars))]
                          for i, leaf, chars in zip(indexes, words, leaves, strict=True)})
    if recovered.keys() != broken or len(dates) < 2 or dates != sorted(set(dates)):
        return None
    return {**grid, "column_paths": [recovered.get(i, path) for i, path in enumerate(paths)],
            "source": "pdf-positioned-year-headers"}


def _ruled_header_bands(page, grid):
    """Recover column groups separated from their leaves by a printed rule."""
    if years := _ruled_year_groups(page, grid):
        return years
    left, top, right, _ = grid["bbox"]
    head = grid["cell_boxes"][0]
    if not all(head):
        return None
    end = max(box[3] for box in head)
    partial = [e for e in merge_edges(page.horizontal_edges, 2, 2, 2, 2)
               if top + 5 < e["top"] < end - 4 and e["x0"] >= left - 2 and e["x1"] <= right + 2]
    tracks = {}
    for edge in partial:
        tracks.setdefault(round(edge["top"]), []).append(edge)
    joined = []
    for fragments in tracks.values():
        a, *rest = sorted(fragments, key=lambda edge: edge["x0"])
        if rest and all(0 <= later["x0"] - earlier["x1"] <= 20 for earlier, later in zip([a, *rest], rest)):
            x1 = rest[-1]["x1"]
            joined.append({**a, "x1": x1, "width": x1 - a["x0"]})
    rules = [e for e in [*partial, *joined]
             if e["width"] >= (right - left) * .45
             and e["x0"] >= left - 2 and e["x1"] <= right + 2
             and (e["x0"] > left + 7 or e["x1"] < right - 7)]
    for rule in rules:
        a, y, b = rule["x0"], rule["top"], rule["x1"]
        upper = _rows_in(page, (a, top, b, y))
        lower = _rows_in(page, (a, y, b, end + 1))
        if len(upper) == 2 and len(lower) == 1 and all(
            char["text"].isdigit() for char in upper[1] if char["text"].strip()
        ) and abs(_bbox(upper[1])[1] - _bbox(upper[0])[1]) <= 5:
            merged = _glyph_groups(sorted(upper[0] + upper[1], key=lambda char: char["x0"]), 13)
            if all(re.fullmatch(r"(?:[A-Z][a-z]?\d*){2,4}", re.sub(r"\s+", "", _text(run) or ""))
                   for run in merged):
                upper = [sorted(upper[0] + upper[1], key=lambda char: char["x0"])]
        if len(upper) != 1 or len(lower) != 1:
            continue
        parents = [_label(_text(run), _bbox(run)) for run in _glyph_groups(upper[0], 13)]
        leaves = [_label(_text(run), _bbox(run)) for run in _glyph_groups(lower[0], 12)]
        if len(parents) < 2 or len(leaves) < len(parents) or any(not p["text"] for p in parents + leaves):
            continue
        if len({parent["text"] for parent in parents}) != len(parents):
            continue
        centers = [(group["bbox"][0] + group["bbox"][2]) / 2 for group in parents]
        divides = [(x + z) / 2 for x, z in zip(centers, centers[1:])]
        children = [[] for _ in parents]
        columns = {}
        for leaf in leaves:
            lo, _, hi, _ = leaf["bbox"]
            center = (lo + hi) / 2
            available = [j for j, (x0, _, x1, _) in enumerate(head) if x0 - 1 <= center <= x1 + 1]
            if len(available) != 1 or available[0] in columns:
                break
            parent_index = bisect_right(divides, center)
            children[parent_index].append(leaf["text"])
            columns[available[0]] = [parents[parent_index], leaf]
        else:
            repeated = (len(children[0]) >= 2 and len(set(children[0])) == len(children[0])
                        and all(items == children[0] for items in children))
            short_codes = all(len(items) == 1 and re.fullmatch(r"[A-Z][A-Z0-9_-]{0,5}", items[0]) for items in children)
            if repeated or short_codes:
                paths = [columns.get(j, path) for j, path in enumerate(grid["column_paths"])]
                return {**grid, "column_paths": paths, "source": "pdf-sectioned-column-headers"}
    return None


def can_recover_page(indexed_tables):
    return not indexed_tables or any(table.get("continued") or _joined_year_column(table) is not None or _repeated_leaves(table)
                                     or _joined_variable_column(table) is not None
                                     or collapsed_subcolumns(table)
                                     or _parallel_record_columns(table) or _has_unread_header_bands(table) or _numbered_appendix_part(table)
                                     or _uncertainty_pair_start(table)
                                     for table in indexed_tables)


_UNCERTAINTY_PREFIX = re.compile(r"[+−-]?\d+(?:\.\d+)?\s*±")
_UNCERTAINTY_TAIL = re.compile(r"\d+(?:\.\d+)?[A-Za-z*†‡]{0,3}")


def _uncertainty_pair_start(grid):
    rows = grid["rows"]
    header = grid.get("header_rows", 0)
    return (header > 0 and len(rows) - header >= 4 and len(rows[header]) >= 3
            and all(_UNCERTAINTY_PREFIX.fullmatch(value or "") for value in rows[header][1:]))


def _stacked_uncertainty_grid(page, grid):
    """Join printed mean and uncertainty lines inside the same physical row."""
    if not _uncertainty_pair_start(grid):
        return None
    headers = grid["header_rows"]
    rows = grid["rows"][headers:]
    boxes = grid["cell_boxes"][headers:]
    if len(rows) % 2:
        return None
    rules = page.horizontal_edges
    fixed, bounds, labels = [], [], []
    for i in range(0, len(rows), 2):
        head, tail = rows[i:i+2]
        upper, lower = boxes[i:i+2]
        if (len(head) != len(tail) or bool(head[0]) == bool(tail[0])
                or not all(_UNCERTAINTY_PREFIX.fullmatch(value or "") for value in head[1:])
                or not all(_UNCERTAINTY_TAIL.fullmatch(value or "") for value in tail[1:])
                or not all(box for box in [*upper[1:], *lower[1:]])):
            return None
        pitch = [b[1] - a[1] for a, b in zip(upper[1:], lower[1:], strict=True)]
        line_gap = median(pitch)
        if (any(step <= 0 or step > 30 for step in pitch)
                or sum(abs(step - line_gap) <= 4 for step in pitch) < len(pitch)-1):
            return None
        left, right = min(x[0] for x in upper[1:]), max(x[2] for x in upper[1:])
        if any(edge["x0"] <= left+3 and edge["x1"] >= right-3
               and min(x[3] for x in upper[1:]) <= edge["top"] <= max(x[1] for x in lower[1:])
               for edge in rules):
            return None
        label, box = (head[0], upper[0]) if head[0] else (tail[0], lower[0])
        if not box or any(path[0]["text"] == label for path in labels):
            return None
        fixed.append([label, *(a.rstrip().replace(" ", "")+b for a,b in zip(head[1:],tail[1:],strict=True))])
        bounds.append([box, *(_union_box(a,b) for a,b in zip(upper[1:],lower[1:],strict=True))])
        labels.append([_label(label, box)])
    return {**grid, "rows": [*grid["rows"][:headers], *fixed],
            "cell_boxes": [*grid["cell_boxes"][:headers], *bounds],
            "row_paths": [*grid["row_paths"][:headers], *labels], "source": "pdf-stacked-uncertainty"}


def _year_banded_grid(page, grid, year):
    """Use the printed year column when multi-line rows have been joined."""
    columns = grid["column_paths"]
    header_boxes = grid["cell_boxes"][0]
    if not all(header_boxes):
        return None
    box = grid["bbox"]
    header = _rows_in(page, (box[0], box[1], box[2], min(bounds[3] for bounds in header_boxes) + 0.5))
    if not header:
        return None
    groups = _glyph_groups(header[0], 11)
    if len(groups) != len(columns):
        return None
    heading_boxes = [_bbox(group) for group in groups]
    breaks = [bounds[0] - 8 for bounds in heading_boxes[1:]]
    start = max(bounds[3] for bounds in header_boxes)
    lines = _rows_in(page, (box[0], start, box[2], box[3]))
    year_box = heading_boxes[year]
    anchors = [group for line in lines for group in _glyph_groups(line, 4)
               if year_box[0] - 8 <= _bbox(group)[0] <= year_box[2]
               and re.fullmatch(r"(?:19|20)\d\d", _text(group) or "")]
    anchors.sort(key=lambda chars: _bbox(chars)[1])
    tops = [_bbox(chars)[1] for chars in anchors]
    if len(anchors) < 3 or len(set(tops)) != len(anchors):
        return None
    cuts = [(a + b) / 2 for a, b in zip(tops, tops[1:])]
    bands = [[[] for _ in columns] for _ in anchors]
    for line in lines:
        for col, chars in enumerate(_cells(line, breaks)):
            if bounds := _bbox(chars):
                bands[bisect_right(cuts, bounds[1])][col].extend(chars)
    if any(not row[0] for row in bands):
        return None
    for row, chars in zip(bands, anchors, strict=True):
        row[year] = chars
    paths = [[_label(_text(row[0]), _bbox(row[0]))] for row in bands]
    table = _positioned_grid(box, groups, bands, paths)
    return {**table, **{key: grid[key] for key in ("caption", "table_label", "table_key") if key in grid},
            "source": "pdf-positioned-year-rows"}


def _key_value_grids(page):
    lines = page.extract_text_lines(return_chars=False)
    captions = [line for line in lines if table_caption(line["text"])]
    rules = sorted((edge for edge in page.horizontal_edges if edge["width"] >= 145), key=lambda edge: edge["top"])
    checked = set()
    for caption in captions:
        if is_continuation(caption["text"]):
            continue
        pairs = [(top, bottom) for top in rules if 0 <= top["top"] - caption["bottom"] <= 25
                 and top["x0"] < caption["x1"] and caption["x0"] < top["x1"]
                 for bottom in rules if 20 <= bottom["top"] - top["top"] <= 220
                 and abs(bottom["x0"] - top["x0"]) < 4 and abs(bottom["x1"] - top["x1"]) < 4]
        if not pairs:
            continue
        top, bottom = max(pairs, key=lambda pair: (pair[0]["width"], pair[1]["top"] - pair[0]["top"]))
        box = (max(page.bbox[0], top["x0"] - 2), top["top"], min(page.bbox[2], top["x1"] + 2), bottom["top"])
        if any(_overlaps(box, old) for old in checked):
            continue
        checked.add(box)
        cropped = page.crop(box)
        fonts = Counter(char["fontname"] for char in cropped.chars if char["text"].strip())
        for font, _ in fonts.most_common(2):
            layer = cropped.filter(lambda obj: obj["object_type"] == "char" and obj["fontname"] == font)
            rows = [_glyph_groups(row, 28) for row in _rows_in(layer, box)]
            pairs = [row for row in rows if len(row) == 2 and re.search(r"[^\W\d_]", _text(row[0]) or "")
                     and _MEASURE.fullmatch((_text(row[1]) or "").replace(" ", ""))]
            if len(pairs) < 3 or len(pairs) * 2 < len(rows) or len({_text(row[0]) for row in pairs}) != len(pairs):
                continue
            # The printed caption identifies the value series in a two-column
            # table without a separate header. Keep its original box and text.
            match = table_caption(caption["text"])
            header = _label(caption["text"], [caption[k] for k in ("x0", "top", "x1", "bottom")])
            table = _positioned_grid(box, [[], []], pairs,
                                     [[_label(_text(row[0]), _bbox(row[0]))] for row in pairs])
            table["column_paths"][1] = [header]
            yield {**table, "key_value_table": True, "caption": caption["text"], "table_label": match[0],
                   "table_key": table_key(match), "source": "pdf-positioned-key-values"}
            break


def _segmented_rules(page):
    """Retain the seams between adjacent printed ruling segments."""
    levels = {}
    for edge in sorted(page.horizontal_edges, key=lambda item: item["top"]):
        if edge["width"] < 20:
            continue
        y = edge["top"]
        nearest = next((top for top in reversed(levels) if abs(y - top) <= 2), y)
        segments = levels.setdefault(nearest, [])
        interval = edge["x0"], edge["x1"]
        if not any(abs(start - interval[0]) < 2 and abs(end - interval[1]) < 2 for start, end in segments):
            segments.append(interval)
    for y, raw in levels.items():
        bands = sorted(raw)
        if len(bands) >= 2 and all(-2 <= next_start - end <= 4 for (_, end), (next_start, _) in zip(bands, bands[1:])):
            yield y, bands


def _ruled_continuations(page):
    """Recover printed columns where line joining erased the actual seams."""
    rules = list(_segmented_rules(page))
    captions = [line for line in page.extract_text_lines(return_chars=False)
                if (match := table_caption(line["text"])) and is_continuation(line["text"])]
    for caption in captions:
        match = table_caption(caption["text"])
        for i, (top, bands) in enumerate(rules):
            if not 0 <= top - caption["bottom"] <= 210 or not 3 <= len(bands) <= 24:
                continue
            left, right = bands[0][0], bands[-1][1]
            if not left <= (caption["x0"] + caption["x1"]) / 2 <= right:
                continue
            others = [(y, segments) for y, segments in rules[i + 1:]
                      if abs(segments[0][0] - left) <= 3 and abs(segments[-1][1] - right) <= 3]
            if len(others) < 2:
                continue
            divider, middle = others[0]
            if not 6 <= divider - top <= 58 or len(middle) != len(bands):
                continue
            if any(abs(first[1] - second[1]) > 3 for first, second in zip(bands, middle)):
                continue
            bottom = others[1][0]
            cuts = [(end + next_start) / 2 for (_, end), (next_start, _) in zip(bands, bands[1:])]
            header_glyphs = [glyph for line in _rows_in(page, (left, top, right, divider)) for glyph in line]
            header = _cells(header_glyphs, cuts)
            names = [_text(cell) for cell in header]
            if not all(names) or len(set(names)) != len(names):
                continue
            body = _rows_in(page, (left, divider, right, bottom))
            if len(body) < 2:
                continue
            body_columns = [_cells(line, cuts) for line in body]
            texts = [[_text(cell) for cell in row] for row in body_columns]
            numeric = [j for j in range(len(names)) if sum(bool(cell[j] and _MEASURE.fullmatch(cell[j])) for cell in texts) >= 2]
            if not numeric:
                body_cells = _cells([glyph for line in body for glyph in line], cuts)
                # A single wrapped record bounded by printed rules and carrying one citation.
                if not all(body_cells[1:]) or len(set(re.findall(r"\[\d+\]", _text(body_cells[-1])))) != 1:
                    continue
                if sum(bool(_MEASURE.fullmatch(_text(cell) or "")) for cell in body_cells) != 1:
                    continue
                body_columns = [body_cells]
                texts = [[_text(cell) for cell in body_cells]]
                first_measure = next(j for j, value in enumerate(texts[0]) if _MEASURE.fullmatch(value or ""))
                proof = [[_label(texts[0][j], _bbox(chars)) for j, chars in enumerate(body_cells[:first_measure])
                          if chars]]
            else:
                proof = []
                active = None
                stub = min(numeric)
                for values, chars, glyphs in zip(texts, body_columns, body, strict=True):
                    for run in _glyph_groups(glyphs, 8):
                        if _MEASURE.fullmatch(_text(run) or "") and (box := _bbox(run)) and any(
                            box[0] + 1 < cut < box[2] - 1 for cut in cuts
                        ):
                            for col in range(stub, len(names)):
                                if chars[col] and _overlaps(_bbox(chars[col]), box):
                                    values[col], chars[col] = None, []
                    if stub >= 2 and values[0] and not values[0].lstrip().startswith(("(", "（")):
                        active = _label(values[0], _bbox(chars[0]))
                    labels = [active] if active and stub == 2 else []
                    labels += [_label(value, _bbox(chars[j])) for j, value in enumerate(values[:stub])
                               if value and (not labels or j != 0)]
                    proof.append(labels)
            yield {"bbox": [left, top, right, bottom], "bbox_origin": "top-left", "header_rows": 1,
                   "rows": [names, *texts], "cell_boxes": [[_bbox(cell) for cell in row] for row in [header, *body_columns]],
                   "column_paths": [[_label(name, _bbox(chars))] for name, chars in zip(names, header, strict=True)],
                   "row_paths": [[], *proof], "caption": caption["text"], "table_label": match[0],
                   "table_key": table_key(match), "continued": True, "continuation_status": "self_contained",
                   "source": "pdf-printed-ruling-seams"}
            break


def _tiered_continuations(page):
    for caption in page.extract_text_lines(return_chars=False):
        match = table_caption(caption["text"])
        if not match or not is_continuation(caption["text"]):
            continue
        if grid := _tiered_after_caption(page, caption):
            yield {**grid, "caption": caption["text"], "table_label": match[0],
                   "table_key": table_key(match), "continued": True,
                   "continuation_status": "self_contained", "source": "pdf-tiered-ruling-seams"}


def _tiered_after_caption(page, caption):
    """Recover grouped and leaf headers from their separate printed rules."""
    rules = list(_segmented_rules(page))
    for i, (upper, groups) in enumerate(rules):
        if not 0 <= upper - caption["bottom"] <= 25:
            continue
        left, right = groups[0][0], groups[-1][1]
        if not left <= (caption["x0"] + caption["x1"]) / 2 <= right:
            continue
        for middle, splits in rules[i + 1:]:
            if not 8 <= middle - upper <= 55 or not left + 18 < splits[0][0]:
                continue
            for lower, bands in rules[i + 1:]:
                if lower - middle < 25 or not len(groups) < len(bands) <= 24 or len(splits) >= len(bands):
                    continue
                if abs(bands[0][0] - left) > 3 or abs(bands[-1][1] - right) > 3:
                    continue
                if not any(all(abs(a - x) <= 3 and abs(b - y) <= 3
                               for (a, b), (x, y) in zip(bands[j:j + len(splits)], splits, strict=True))
                           for j in range(1, len(bands) - len(splits) + 1)):
                    continue
                cols = [[j for j, (a, b) in enumerate(bands) if start - 3 <= a and b <= end + 3]
                        for start, end in groups]
                if not all(cols) or [j for group in cols for j in group] != list(range(len(bands))):
                    continue
                grid = _tiered_grid(page, (left, upper, right, lower), middle, bands, cols)
                if not grid:
                    separator = next((y for y, leaf_bands in rules if 12 < y - middle < 50 and y + 12 < lower
                                      and len(leaf_bands) == len(bands)
                                      and all(abs(a - x) <= 2 and abs(b - z) <= 2
                                              for (a, b), (x, z) in zip(leaf_bands, bands, strict=True))), None)
                    if separator is not None:
                        grid = _sparse_tiered_grid(page, (left, upper, right, lower),
                                                   middle, separator, bands, cols)
                if grid:
                    return grid
    return None


def _tiered_grid(page, bbox, middle, bands, groups):
    left, upper, right, lower = bbox
    cuts = [(end + start) / 2 for (_, end), (start, _) in zip(bands, bands[1:])]
    candidates = [_cells(line, cuts) for line in _rows_in(page, (left, middle, right, lower))]
    numerics = []
    for i, cells in enumerate(candidates):
        values = [_text(cell) for cell in cells[1:] if cell]
        if (_text(cells[0]) and len(values) >= len(cells) - 2
                and all(_MEASURE.fullmatch(value or "") or value in {"-", "−", "–", "—", "/"} for value in values)):
            numerics.append(i)
    if not numerics or numerics != list(range(numerics[0], numerics[-1] + 1)):
        return None
    if len(numerics) == 1 and (len(bands) < 4 or not all(candidates[numerics[0]])):
        return None
    data = [candidates[i] for i in numerics]
    header_end = min(char["top"] for cell in data[0] for char in cell)
    if not 6 <= header_end - middle <= 50:
        return None
    return _tiered_header_grid(page, bbox, middle, bands, groups, header_end, data)


def _tiered_header_grid(page, bbox, middle, bands, groups, header_end, data):
    upper = bbox[1]
    headers, parents = [], []
    for group in groups:
        # Singleton columns span both printed header tiers.
        for j in group:
            x0, x1 = bands[j]
            words = [char for line in _rows_in(page, (x0, upper if len(group) == 1 else middle, x1, header_end))
                     for char in line]
            headers.append(words)
        if len(group) > 1:
            x0, x1 = bands[group[0]][0], bands[group[-1]][1]
            chars = [char for line in _rows_in(page, (x0, upper, x1, middle)) for char in line]
            label = _printed_variable(chars)
            if not label:
                return None
            parents.append((group, _label(label, _bbox(chars))))
    if not all(_text(column) for column in headers):
        return None
    paths = [[_label(_text(row[0]), _bbox(row[0]))] for row in data]
    grid = _positioned_grid(bbox, headers, data, paths)
    for group, label in parents:
        for j in group:
            grid["column_paths"][j].insert(0, label)
    return grid


def _printed_variable(chars):
    text = _text(chars)
    letters = sorted((char for char in chars if char["text"].strip()), key=lambda char: char["x0"])
    if not text or not re.fullmatch(r"[A-Z]{2,6}\s*[a-z0-9]", text) or len(letters) < 3:
        return text
    base, suffix = letters[:-1], letters[-1]
    height = median(char["height"] for char in base)
    center = median((char["top"] + char["bottom"]) / 2 for char in base)
    if suffix["height"] < .90 * height and (suffix["top"] + suffix["bottom"]) / 2 >= center + .1 * height:
        return f"{''.join(char['text'] for char in base)}_{suffix['text']}"
    return text


def _sparse_tiered_grid(page, bbox, middle, separator, bands, groups):
    """Read sparse bilingual species rows bounded by printed leaf-column rules."""
    left, _, right, bottom = bbox
    cuts = [(end + start) / 2 for (_, end), (start, _) in zip(bands, bands[1:])]
    records = []
    for line in _rows_in(page, (left, separator, right, bottom)):
        row = _cells(line, cuts)
        stub = _text(row[0]) or ""
        if re.fullmatch(r"[\u3400-\u9fff\s]{2,20}", stub):
            records.append((row, False))
            continue
        if not records:
            return None
        cells, gloss = records[-1]
        if stub:
            if gloss or not re.fullmatch(r"[A-Za-z][A-Za-z .'()-]{4,70}", stub):
                return None
            records[-1] = (cells, True)
        for j, glyphs in enumerate(row[1:], 1):
            if glyphs:
                if cells[j] or not _MEASURE.fullmatch(_text(glyphs) or ""):
                    return None
                cells[j] = glyphs
    if len(records) < 3 or not all(gloss and any(row[1:]) for row, gloss in records):
        return None
    data = [row for row, _ in records]
    return _tiered_header_grid(page, bbox, middle, bands, groups, separator, data)


_UNCERTAINTY_PREFIX = re.compile(r"[-−+]?\d+(?:[.,]\d+)?\s*±")
_UNCERTAINTY_SUFFIX = re.compile(r"\d+(?:[.,]\d+)?\s*[A-Za-z*†‡]{0,4}")
_BILINGUAL_GLOSS = re.compile(r"\([A-Za-z][A-Za-z ,.'-]+\)")


def _aligned_numeric_line(before, after):
    return len(before) == len(after) and all(
        abs(sum(_bbox(left)[::2]) - sum(_bbox(right)[::2])) <= 18
        for left, right in zip(before, after, strict=True)
    )


def _wrapped_uncertainty_tables(page):
    """Join printed mean ± uncertainty baselines that share every column center."""
    printed = page.extract_text_lines(return_chars=False)
    captions = [line for line in printed if table_caption(line["text"])]
    for i, caption in enumerate(captions):
        if not is_continuation(caption["text"]):
            continue
        bottom = captions[i + 1]["top"] if i + 1 < len(captions) else page.height * .94
        if bottom <= caption["bottom"]:
            continue
        left, right = page.bbox[0], page.bbox[2]
        lines = _rows_in(page, (left, caption["bottom"], right, bottom))
        groups = [_glyph_groups(line, 6) for line in lines]
        pairs = []
        for j, line in enumerate(groups):
            prefixes = [part for part in line if _UNCERTAINTY_PREFIX.fullmatch(_text(part) or "")]
            if len(prefixes) < 3:
                continue
            for k in range(j + 1, min(j + 3, len(lines))):
                suffixes = [part for part in groups[k] if _UNCERTAINTY_SUFFIX.fullmatch(_text(part) or "")
                            and _bbox(part)[0] >= _bbox(prefixes[0])[0] - 8]
                if not _aligned_numeric_line(prefixes, suffixes):
                    continue
                if _bbox(lines[k])[1] - _bbox(lines[j])[1] > median(c["height"] for c in lines[j]) * 3:
                    continue
                boundary = _bbox(prefixes[0])[0] - 8
                row_key = [char for row in lines[j:k + 1] for char in row if char["x1"] <= boundary]
                if not _text(row_key):
                    continue
                pairs.append((j, k, prefixes, suffixes, row_key))
                break
        if len(pairs) < 2 or any(
            next_start <= end or not _aligned_numeric_line(prefix, next_prefix)
            for (_, end, prefix, _, _), (next_start, _, next_prefix, _, _) in zip(pairs, pairs[1:])
        ):
            continue
        first, _, prefixes, _, _ = pairs[0]
        if not first:
            continue
        stub_x = median(sum(_bbox(key)[::2]) / 2 for *_, key in pairs)
        centers = [stub_x, *[sum(_bbox(part)[::2]) / 2 for part in prefixes]]
        if centers != sorted(set(centers)):
            continue
        cuts = [(a + b) / 2 for a, b in zip(centers, centers[1:])]
        header = lines[:first]
        headers = _cells(header[-1], cuts)
        for j, leaf in enumerate(headers):
            if not leaf:
                headers[j] = next((parts[j] for line in reversed(header[:-1])
                                   if (parts := _cells(line, cuts))[j]), [])
        if not all(headers):
            continue
        data = [[key, *[pre + post for pre, post in zip(prefix, suffix, strict=True)]]
                for _, _, prefix, suffix, key in pairs]
        row_paths = [[_label(_text(key), _bbox(key))] for *_, key in pairs]
        box = [left, _bbox(header[0])[1], right, _bbox(lines[pairs[-1][1]])[3]]
        grid = _positioned_grid(box, headers, data, row_paths)
        for j, row in enumerate(grid["rows"][1:]):
            row[1:] = [(_text(a) or "").strip() + (_text(b) or "").strip()
                       for a, b in zip(pairs[j][2], pairs[j][3], strict=True)]
        grid["overhead_labels"] = [_label(_text(line), _bbox(line)) for line in header[:-1]]
        if blocks := _repeated_leaves(grid):
            grid = _recover_group_headings(page, grid, blocks) or grid
        match = table_caption(caption["text"])
        yield {**grid, "caption": caption["text"], "table_label": match[0], "table_key": table_key(match),
               "continued": True, "continuation_status": "self_contained", "source": "pdf-wrapped-uncertainty"}


def _wrapped_bilingual_rows(grid):
    if grid.get("header_rows") != 1 or len(grid["rows"][0]) < 3:
        return None
    body = grid["rows"][1:]
    boxes = grid["cell_boxes"][1:]
    for j in range(1, min(3, len(grid["rows"][0]) - 1)):
        glosses = [i for i in range(1, len(body)) if _BILINGUAL_GLOSS.fullmatch(body[i][j] or "")
                   and body[i - 1][j] and re.search(r"[\u3400-\u9fff]", body[i - 1][j])
                   and any(body[i][j + 1:]) and not any(body[i][:j])]
        if len(glosses) < 2 or len(glosses) * 2 != len(body):
            continue
        fixed = [list(grid["rows"][0])]
        fixed_boxes = [list(grid["cell_boxes"][0])]
        paths = [[]]
        inherited = []
        for trailer in glosses:
            lead = trailer - 1
            if labels := [_label(body[lead][c], boxes[lead][c]) for c in range(j)
                          if body[lead][c] and boxes[lead][c]]:
                inherited = labels
            names, coords = list(body[lead]), list(boxes[lead])
            for c in range(j, len(names)):
                if body[trailer][c] and boxes[trailer][c]:
                    prior, tail = names[c] or "", body[trailer][c]
                    gap = "" if c > j and re.search(r"[\u3400-\u9fff]$", prior) and re.match(r"[\u3400-\u9fff]", tail) else " "
                    names[c] = (prior + gap + tail).strip()
                    extra = boxes[trailer][c]
                    coords[c] = _union_box(coords[c], extra) if coords[c] else extra
            fixed.append(names)
            fixed_boxes.append(coords)
            paths.append([*inherited, _label(names[j], coords[j])])
        return {**grid, "rows": fixed, "cell_boxes": fixed_boxes, "row_paths": paths,
                "continuation_status": "self_contained", "source": "pdf-wrapped-bilingual-rows"}
    return None


def _stacked_parameter_rows(grid):
    """Link bilingual parameter names to the measured line printed between them."""
    if grid["header_rows"] != 1:
        return None
    body, boxes = grid["rows"], grid["cell_boxes"]
    combined = []
    for i in range(1, len(body) - 2):
        name, values, gloss = body[i:i + 3]
        if (not re.fullmatch(r"[\u3400-\u9fff][\u3400-\u9fff\d()（）/ %-]+", name[0] or "")
                or any(name[1:]) or values[0] or not any(_MEASURE.fullmatch(value or "") for value in values[1:])
                or not re.fullmatch(r"[A-Za-z][A-Za-z0-9 ,:/().%-]{7,}", gloss[0] or "")
                or any(value and not re.fullmatch(r"[a-z]", value) for value in gloss[1:])):
            continue
        above, below = boxes[i][0], boxes[i + 2][0]
        if above is None or below is None or not all(
            not box or above[1] < box[1] < below[1] and below[1] - above[1] <= 40
            for box in boxes[i + 1][1:]
        ):
            continue
        label = _label(name[0], above)
        combined.append(([name[0], *values[1:]], [above, *boxes[i + 1][1:]], [label]))
    if len(combined) < 2:
        return None
    rows, cell_boxes, paths = zip(*combined, strict=True)
    return {**grid, "rows": [body[0], *rows], "cell_boxes": [boxes[0], *cell_boxes],
            "row_paths": [[], *paths], "source": "pdf-stacked-parameter-rows"}


def _union_box(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _without_raised_reference(page, text, box):
    if not box or not re.search(r"[a-z]$", text):
        return text
    lines = _rows_in(page, box)
    if not lines:
        return text
    glyphs = [char for char in lines[-1] if char["text"].strip()]
    if len(glyphs) < 3:
        return text
    previous, last = glyphs[-2:]
    if (last["text"] == text[-1] and last["x0"] >= previous["x1"] - 1
            and last["height"] < .82 * previous["height"] and last["bottom"] < previous["bottom"] - 1):
        return text[:-1].rstrip()
    return text


def _sideways_continuations(page):
    from pdfplumber.page import Page

    glyphs = [char for char in page.chars if char["text"].isalnum()]
    turns = Counter(90 if char["matrix"][1] > 0 else 270 for char in glyphs if not char["upright"]
                    and abs(char["matrix"][0]) < .01 and abs(char["matrix"][3]) < .01)
    if not turns:
        return
    angle, count = turns.most_common(1)[0]
    if count < .65 * len(glyphs):
        return
    obj = copy(page.page_obj)
    obj.rotate = (page.rotation + angle) % 360
    obj.attrs = {**obj.attrs, "Rotate": obj.rotate}
    turned = Page(page.pdf, obj, page.page_number, page.initial_doctop)
    px, py = page.bbox[:2]
    tx, ty = turned.bbox[:2]

    def original(box):
        if not box:
            return None
        left, top, right, bottom = box
        if angle == 90:
            return [px + top - ty, py + page.height - (right - tx),
                    px + bottom - ty, py + page.height - (left - tx)]
        return [px + page.width - (bottom - ty), py + left - tx,
                px + page.width - (top - ty), py + right - tx]

    try:
        for grid in extract_page_tables(turned):
            if not grid.get("continued") or not grid.get("header_rows"):
                continue
            grid = repair_table_paths(grid)
            columns = grid["column_paths"]
            name = next((i for i, p in enumerate(columns[:3]) if p and
                         re.fullmatch(r"(?:environmental\s+)?(?:indicator|parameter|attribute)", p[-1]["text"], re.I)), None)
            if name is not None:
                for i, (row, boxes, path) in enumerate(zip(grid["rows"], grid["cell_boxes"], grid["row_paths"], strict=True)):
                    if i >= grid["header_rows"] and row[name] and boxes[name]:
                        label = _without_raised_reference(turned, row[name], boxes[name])
                        grid["row_paths"][i] = [*path, _label(label, boxes[name])]
            yield {**grid, "bbox": original(grid["bbox"]),
                   "cell_boxes": [[original(box) for box in row] for row in grid["cell_boxes"]],
                   "column_paths": [[{**label, "bbox": original(label["bbox"])} for label in path] for path in columns],
                   "row_paths": [[{**label, "bbox": original(label["bbox"])} for label in path] for path in grid["row_paths"]],
                   "overhead_labels": [], "continuation_status": "self_contained", "source": "pdf-rotated-table"}
    finally:
        turned.close()


def _tab_markers(line):
    return [glyph for glyph in line if glyph["text"] == "\ue5ce" and glyph["x1"] - glyph["x0"] >= 12]


def _visible_glyphs(line):
    return [glyph for glyph in line if glyph["text"].strip() and not re.search(r"[\ue000-\uf8ff]", glyph["text"])]


def _tabbed_parts(line):
    parts = [[]]
    for glyph in sorted(line, key=lambda item: item["x0"]):
        if glyph["text"] == "\ue5ce" and glyph["x1"] - glyph["x0"] >= 12:
            if parts[-1]:
                parts.append([])
        elif _visible_glyphs([glyph]):
            parts[-1].append(glyph)
    return [part for part in parts if part]


def _continued_duration_rows(previous, page):
    """Read the two stubs of a continued observation log using its printed tabs."""
    if not any(glyph["text"] == "\ue5ce" for glyph in page.chars):
        return None
    before, after = _page_captions(previous), _page_captions(page)
    for tail in after:
        if not is_continuation(tail["text"]) or tail["top"] > page.height * .3:
            continue
        tail_match = table_caption(tail["text"])
        key = table_key(tail_match)
        candidates = [caption for caption in before if table_key(table_caption(caption["text"])) == key
                      and not is_continuation(caption["text"])]
        if not candidates:
            continue
        header_at = candidates[-1]["bottom"]
        source = _rows_in(previous, (previous.bbox[0], header_at, previous.bbox[2], previous.bbox[3]))
        headers = next((parts for line in source
                        if (coords := _bbox(line)) and coords[1] - header_at <= 70
                        and len(parts := _tabbed_parts(line)) == 3
                        and re.search(r"样.{0,3}(?:号|点)|(?:样本|测点)编号", _text(parts[0]) or "")
                        and re.search(r"时\s*间|时\s*长", _text(parts[-1]) or "")), None)
        if not headers:
            continue
        key_pattern = re.compile(r"\d+\s*号")
        duration = re.compile(r"\d+(?:\.\d+)?\s*(?:小\s*时|分\s*钟)")

        def record(line):
            parts = [part for part in _tabbed_parts(line) if re.search(r"\w", _text(part) or "")]
            if len(parts) >= 2 and key_pattern.fullmatch(_text(parts[0]) or "") and duration.fullmatch(_text(parts[-1]) or ""):
                return [parts[0], parts[-1]]
            return None

        known = [row for line in source if (row := record(line))]
        if len(known) < 2:
            continue
        limit = next((other["top"] for other in after if table_key(table_caption(other["text"])) != key
                      and other["top"] > tail["top"]), page.height * .5)
        lines = _rows_in(page, (page.bbox[0], tail["bottom"], page.bbox[2], limit))
        found = [row for line in lines if (row := record(line))]
        if len(found) < 2:
            continue
        # A margin shift may move the table horizontally between adjacent pages.
        left, right = (median(_bbox(item[j])[0] for item in known) for j in (0, 1))
        if not all(abs((_bbox(row[0])[0] - left) - (_bbox(row[1])[0] - right)) <= 5 for row in found):
            continue
        tags = [int(re.search(r"\d+", _text(row[0]))[0]) for row in [*known, *found]]
        if not all(a + 1 == b for a, b in zip(tags, tags[1:])):
            continue
        labels = [_label(_text(part), _bbox(part)) for part in (headers[0], headers[-1])]
        paths = [[_label(_text(row[0]), _bbox(row[0]))] for row in found]
        bounds = [_bbox([glyph for part in row for glyph in part]) for row in found]
        return {"bbox": [min(b[0] for b in bounds), bounds[0][1], max(b[2] for b in bounds), bounds[-1][3]],
                "bbox_origin": "top-left", "header_rows": 0, "source": "pdf-tab-delimited-continuation",
                "rows": [[_text(part) for part in row] for row in found],
                "cell_boxes": [[_bbox(part) for part in row] for row in found],
                "row_paths": paths, "column_paths": [[{**label, "physical_page": previous.page_number}] for label in labels],
                "table_label": tail_match[0], "table_key": key, "caption": tail["text"],
                "continued": True, "continuation_status": "linked",
                "continuation_basis": "printed_headers_aligned_on_consecutive_records",
                "continuation_method": "adjacent_pdf_geometry", "header_physical_page": previous.page_number,
                "continued_from_physical_page": previous.page_number}
    return None


def _tab_delimited_continuations(page, captions):
    """Use a repeated printed tab layout when the text layer has no graphic rules."""
    if not any(glyph["text"] == "\ue5ce" for glyph in page.chars):
        return
    lines = _rows_in(page, tuple(page.bbox))
    markers = [(min(g["top"] for g in tabs), tabs) for line in lines
               if (tabs := _tab_markers(line)) and len(tabs) >= 4 and not _visible_glyphs(line)]
    for caption in captions:
        if not is_continuation(caption["text"]):
            continue
        match = table_caption(caption["text"])
        key = table_key(match)
        anchor = max(line["bottom"] for line in captions if table_key(table_caption(line["text"])) == key
                     and caption["top"] <= line["top"] <= caption["top"] + 30)
        limit = next((line["top"] for line in captions if line["top"] > anchor), page.height)
        for top, tabs in markers:
            if not 5 <= top - anchor <= 42:
                continue
            left, right = tabs[0]["x0"], tabs[-1]["x1"]
            lower = next((y for y, marks in markers if top + 35 < y < limit and len(marks) == len(tabs)
                          and abs(marks[0]["x0"] - left) <= 6 and abs(marks[-1]["x1"] - right) <= 6), None)
            if lower is None or right - left < .5 * page.width:
                continue
            body = _rows_in(page, (left, top, right, lower))
            headings = _rows_in(page, (left, anchor, right, top))
            if not headings:
                continue
            # The first actual tab on a row with a visible ancestor gives
            # the gutter between that ancestor and the leaf row names.
            first_stub = [marks[0] for line in body if len(marks := _tab_markers(line)) == len(tabs) - 1
                          and any(g["x1"] < marks[0]["x0"] + 1 for g in _visible_glyphs(line))]
            if len(first_stub) != 1:
                continue
            cuts = [(g["x0"] + g["x1"]) / 2 for g in (first_stub[0], *tabs[1:-1])]
            headers = _cells([g for line in headings for g in _visible_glyphs(line)], cuts)
            if headers[0] or not all(headers[1:]) or len(headers) < 4:
                continue
            data = [_cells(glyphs, cuts) for line in body if (glyphs := _visible_glyphs(line))]
            data = [row for row in data if row[1] and sum(bool(_MEASURE.fullmatch(_text(cell) or ""))
                                                         for cell in row[2:]) >= len(row) - 3]
            parents = [row[0] for row in data if row[0]]
            if len(data) < 3 or len(parents) != 1:
                continue
            bounds = _bbox(parents[0])
            if abs((bounds[1] + bounds[3]) / 2 - (top + lower) / 2) > 18:
                continue
            parent = _label(_text(parents[0]), bounds)
            paths = [[parent, _label(_text(row[1]), _bbox(row[1]))] for row in data]
            clean = [[*row[:2], *(cell if _MEASURE.fullmatch(_text(cell) or "") else [] for cell in row[2:])]
                     for row in data]
            grid = _positioned_grid((left, top, right, lower), headers, clean, paths)
            yield {**grid, "table_label": match[0], "table_key": key, "caption": caption["text"], "continued": True,
                   "continuation_status": "self_contained", "source": "pdf-tab-delimited-rows"}
            break


def _numbered_appendix_part(grid):
    return bool(grid.get("header_rows") and re.fullmatch(r"appendix-\d+-[1-9]\d*", grid.get("table_key") or ""))


def _continued_appendix_part(grid, previous, physical_page):
    if not _numbered_appendix_part(grid):
        return None
    root, current = grid["table_key"].rsplit("-", 1)
    if int(current) < 2:
        return None
    expected = f"{root}-{int(current) - 1}"
    def heading(path):
        return tuple(re.sub(r"及主要(?=防治措施$)", "及", re.sub(r"\s+", "", part["text"])) for part in path)

    headings = [heading(path) for path in grid["column_paths"]]
    for earlier in previous:
        if earlier.get("table_key") != expected or not earlier.get("header_rows"):
            continue
        old = [heading(path) for path in earlier["column_paths"]]
        if len(old) < 3 or old != headings or not all(headings):
            continue
        same_outer_frame = max(abs(a - b) for a, b in zip(grid["bbox"][::2], earlier["bbox"][::2], strict=True)) < 5
        same_column_starts = all(
            abs(old_path[-1]["bbox"][0] - new_path[-1]["bbox"][0]) < 5
            for old_path, new_path in zip(earlier["column_paths"], grid["column_paths"], strict=True)
        )
        if same_outer_frame or same_column_starts:
            return {**grid, "continued": True, "continuation_status": "self_contained",
                    "header_physical_page": physical_page, "caption_physical_page": physical_page,
                    "continued_from_physical_page": physical_page - 1,
                    "continuation_method": "adjacent_pdf_geometry",
                    "continuation_basis": "consecutive_appendix_parts_and_repeated_printed_headers"}
    return None


def recover_page_grids(path, page_number, indexed_tables, *, continuation_hint=False, seam_hint=False):
    """Read alternate page layouts and verify likely continuations at page breaks."""
    import pdfplumber
    from pdfplumber.utils.exceptions import PdfminerException

    from .pdf_ruled_tables import (
        continuation_grids, continued_aligned_rows, continued_banded_records, continued_closed_cells, continued_colored_rows,
        continued_numeric_reference_rows, continued_parallel_stat_frames, continued_percent_statistics, continued_presence_rows,
        continued_prose_rows, continued_publication_rows,
        continued_repeated_prose,
        continued_segmented_matrix,
        continued_spaced_paragraphs, continued_sparse_matrix, continued_text_grid, framed_continuations,
        grouped_text_continuation, numbered_frame_continuation, repeated_frame_continuation,
        ruled_continuation_rows, table_after_caption_break, terminal_row_continuation,
    )

    joined = [(table, column) for table in indexed_tables if (column := _joined_year_column(table)) is not None]
    variables = [(table, column) for table in indexed_tables if (column := _joined_variable_column(table)) is not None]
    grouped = [(table, blocks) for table in indexed_tables if (blocks := _repeated_leaves(table))]
    collapsed = [(table, columns) for table in indexed_tables if (columns := collapsed_subcolumns(table))]
    parallel = [grid for table in indexed_tables if (grid := _parallel_record_columns(table))]
    bands = [table for table in indexed_tables if _has_unread_header_bands(table)]
    uncertainty = [table for table in indexed_tables if _uncertainty_pair_start(table)]
    appendix_part = any(_numbered_appendix_part(table) for table in indexed_tables)
    continuation = any(table.get("continued") for table in indexed_tables)
    if indexed_tables and not any((joined, variables, grouped, collapsed, parallel, bands, uncertainty,
                                   appendix_part, continuation, continuation_hint, seam_hint)):
        return []
    try:
        with pdfplumber.open(path, pages=[page_number], unicode_norm="NFKC") as document:
            page = document.pages[0]
            split_grids = set()
            repaired = [found for table, year in joined if (found := _year_banded_grid(page, table, year))]
            repaired.extend(found for table, column in variables if (found := _recover_variable_rows(page, table, column)))
            repaired.extend(found for table, blocks in grouped if (found := _recover_group_headings(page, table, blocks)))
            repaired.extend(found for table, columns in collapsed if (found := _unpack_subcolumns(page, table, columns)))
            banded = [found for table in bands if (found := _ruled_header_bands(page, table))]
            combined = [_stacked_uncertainty_grid(page, grid) for grid in banded]
            repaired.extend(stacked or grid for grid, stacked in zip(banded, combined, strict=True))
            banded_boxes = {tuple(grid["bbox"]) for grid in banded}
            repaired.extend(stacked for grid in uncertainty if tuple(grid["bbox"]) not in banded_boxes
                            and (stacked := _stacked_uncertainty_grid(page, grid)))
            missing_table_identity = continuation_hint and indexed_tables and not any(t.get("table_key") for t in indexed_tables)
            original = extract_page_tables(page) if not indexed_tables or missing_table_identity else indexed_tables
            if page_number > 1 and any(_numbered_appendix_part(table) for table in original):
                with pdfplumber.open(path, pages=[page_number - 1], unicode_norm="NFKC") as prior:
                    previous = extract_page_tables(prior.pages[0])
                    repaired.extend(found for table in original
                                    if (found := _continued_appendix_part(repair_table_paths(table), previous, page_number)))
            if not indexed_tables:
                parallel = [grid for table in original if (grid := _parallel_record_columns(table))]
            repaired.extend({**table, **({"continuation_status": "self_contained"} if table.get("continued") else {})}
                            for table in parallel)
            captions = _page_captions(page) if continuation_hint or not indexed_tables else []
            continuation = continuation or any(table.get("continued") for table in original) or any(
                is_continuation(line["text"]) for line in captions)
            if not indexed_tables:
                repaired.extend(repair_table_paths(table) for table in original
                                if table.get("header_rows") and not table.get("continued"))
                if not repaired:
                    repaired.extend(_key_value_grids(page))
            if continuation:
                for table in original:
                    if table.get("continued") and table.get("header_rows") and table.get("table_label"):
                        wrapped = _wrapped_bilingual_rows(table)
                        repaired.append({**repair_table_paths(table), "continuation_status": "self_contained",
                                         "fragmented_data": wrapped is not None})
                        if wrapped:
                            split_grids.add((table.get("table_key"), tuple(table["bbox"])))
                            repaired.append(wrapped)
                for table in _ruled_continuations(page):
                    if stacked := _stacked_parameter_rows(table):
                        repaired.append(stacked)
                    repaired.append(table)
                repaired.extend(_wrapped_uncertainty_tables(page))
                repaired.extend(_tiered_continuations(page))
                repaired.extend(continuation_grids(page))
                repaired.extend(ruled_continuation_rows(page, captions or _page_captions(page)))
                repaired.extend(framed_continuations(page))
                if captions:
                    repaired.extend(_tab_delimited_continuations(page, captions))
            elif continuation_hint:
                repaired.extend(_sideways_continuations(page))
        if continuation and page_number > 1:
            from .pdf_continuations import LOOKAROUND, tables_with_continuations

            with pdfplumber.open(path, pages=range(max(1, page_number - LOOKAROUND), page_number + 1),
                                 unicode_norm="NFKC") as document:
                if continuation_hint and len(document.pages) >= 2:
                    if duration_grid := _continued_duration_rows(*document.pages[-2:]):
                        repaired.append(duration_grid)
                if text_grid := continued_text_grid(document.pages, page_number):
                    repaired.append(text_grid)
                for table in tables_with_continuations(document.pages, page_number):
                    if table.get("continuation_status") == "linked" and table.get("header_physical_page", page_number) < page_number:
                        split = (table.get("table_key"), tuple(table["bbox"])) in split_grids
                        repaired.append({**repair_table_paths(table), "fragmented_data": split})
        if seam_hint and page_number > 1:
            from .pdf_continuations import adjacent_page_grids
            from .pdf_repeated_rows import continued_group_grid, continued_staggered_grid, continued_wide_grid
            from .pdf_series import continued_month_series

            nearby = range(max(1, page_number - 3), page_number + 1)
            with pdfplumber.open(path, pages=nearby, unicode_norm="NFKC") as document:
                previous, page = document.pages[-2:]
                if month_grid := continued_month_series(previous, page, path):
                    repaired.append(month_grid)
                elif staggered := continued_staggered_grid(previous, page):
                    repaired.append(staggered)
                elif not continuation:
                    existing = list(adjacent_page_grids(previous, page))
                    if existing:
                        repaired.extend(existing)
                    elif grouped_grid := continued_group_grid(document.pages):
                        repaired.append(grouped_grid)
                    elif wide_grid := continued_wide_grid(document.pages):
                        repaired.append(wide_grid)
                    elif terminal := terminal_row_continuation(previous, page):
                        repaired.append(terminal)
                    elif ordinal_grid := numbered_frame_continuation(document.pages):
                        repaired.append(ordinal_grid)
                    elif text_panels := grouped_text_continuation(document.pages):
                        repaired.append(text_panels)
                    elif prose := continued_prose_rows(document.pages):
                        repaired.append(prose)
                    elif colored := continued_colored_rows(document.pages):
                        repaired.append(colored)
                    elif checkbox_grid := continued_sparse_matrix(previous, page):
                        repaired.append(checkbox_grid)
                    elif spaced := continued_spaced_paragraphs(previous, page):
                        repaired.append(spaced)
                    elif ordered := continued_aligned_rows(previous, page):
                        repaired.append(ordered)
                    elif publications := continued_publication_rows(document.pages):
                        repaired.append(publications)
                    elif references := continued_numeric_reference_rows(document.pages):
                        repaired.append(references)
                    elif paired_stats := continued_percent_statistics(previous, page):
                        repaired.append(paired_stats)
                    elif orphan := table_after_caption_break(previous, page):
                        repaired.append(orphan)
                    elif matrix := continued_segmented_matrix(previous, page):
                        repaired.append(matrix)
                    elif presence := continued_presence_rows(document.pages):
                        repaired.append(presence)
                    elif closed := continued_closed_cells(previous, page):
                        repaired.append(closed)
                    elif repeated_prose := continued_repeated_prose(previous, page):
                        repaired.append(repeated_prose)
                    elif parallel_stats := continued_parallel_stat_frames(previous, page):
                        repaired.append(parallel_stats)
                    elif banded := continued_banded_records(previous, page):
                        repaired.append(banded)
                    elif any(edge["width"] >= page.width * .5 and edge["top"] <= page.height * .25
                             for edge in merge_edges(page.horizontal_edges, 2, 2, 2, 2)):
                        from .pdf_continuations import LOOKAROUND

                        with pdfplumber.open(path, pages=range(max(1, page_number - LOOKAROUND), page_number + 1),
                                             unicode_norm="NFKC") as detail:
                            framed = (continued_publication_rows(detail.pages) or continued_numeric_reference_rows(detail.pages)
                                      or repeated_frame_continuation(detail.pages))
                            if framed:
                                repaired.append(framed)
        return repaired
    except (OSError, ValueError, PdfminerException, IndexError, KeyError, TypeError, RuntimeError):
        return []
