"""Recover printed axes without moving values or inventing label coordinates."""

import re
from unicodedata import normalize


def _label(grid, i, j):
    return {"text": grid["rows"][i][j], "bbox": grid["cell_boxes"][i][j]}


def printed_row_path(grid, i, j):
    paths = grid.get("row_paths", ())
    width = grid.get("panel_width")
    if width and i:
        start = j - j % width
        label = _label(grid, i, start)
        return [label] if label["text"] and label["bbox"] else []
    return paths[i] if i < len(paths) else []


def _repeat(values):
    """Require at least two identical cycles with distinct, non-empty elements."""
    if len(values) >= 4 and all(values):
        size = len(set(values))
        if size > 1 and size * 2 <= len(values) and values == values[:size] * (len(values) // size):
            return size
    return 0


def _groups(grid):
    rows, boxes = grid["rows"], grid["cell_boxes"]
    cycle = _repeat([row[1] for row in rows[1:]])
    if not cycle or cycle > 8:
        return None
    paths = [[]]
    numbered = (re.search("模型|model", rows[0][1] or "", re.I)
                and all(row[1].isdecimal() for row in rows[1:]) and boxes[0][1])
    for start in range(1, len(rows), cycle):
        group = range(start, start + cycle)
        labels = [_label(grid, i, 0) for i in group if rows[i][0]]
        # A translated label can wrap over several lines. Never carry a
        # previous species through a second Chinese name or a broken cycle.
        if (len(labels) < 2 or not re.search(r"[\u3400-\u9fff]", rows[start][0] or "")
                or any(not re.fullmatch(r"[a-zA-Z][a-zA-Z .'-]*", label["text"]) for label in labels[1:])
                or any(not label["bbox"] for label in labels) or any(not boxes[i][1] for i in group)):
            return None
        if numbered:
            labels.append(_label(grid, 0, 1))
        paths.extend([*labels, _label(grid, i, 1)] for i in group)
    return paths


_NUMBER = r"[+\-−–]?(?:\d+(?:\.\d+)?|\.\d+)"


def _pairs(grid):
    rows = grid["rows"]
    pairs = {}
    for i in range(1, len(rows)-1):
        first, second = rows[i], rows[i+1]
        if bool(first[0]) == bool(second[0]) or not any(first[1:]):
            continue
        label = _label(grid, i if first[0] else i+1, 0)
        if label["bbox"] and all(
            not a and not b or (a and b and re.fullmatch(_NUMBER + r"[*∗]*", "".join(a.split()))
                               and re.fullmatch(r"\(" + _NUMBER + r"\)", "".join(b.split())))
            for a, b in zip(first[1:], second[1:])
        ):
            pairs[i] = label
    return pairs


def recover_axes(grid):
    """Only promote repeatable structure in rectangular, single-header native grids."""
    rows, boxes = grid.get("rows"), grid.get("cell_boxes")
    if (not rows or not boxes or grid.get("header_rows") != 1 or grid.get("continued")
            or grid.get("source") == "paddleocr_vl+pdf"
            or grid.get("panel_width") or grid.get("grouped_rows") or grid.get("paired_rows") or grid.get("segmented_rows")
            or grid.get("record_column_paths") or grid.get("fragmented_data") or len(rows[0]) < 3
            or len(rows) != len(boxes) or any(len(row) != len(rows[0]) for row in (*rows, *boxes))):
        return grid
    if width := _repeat(rows[0]):
        if all(not row[j] or (boxes[i][j] and re.search(r"[a-zA-Z\u3400-\u9fff]", row[j]))
               for i, row in enumerate(rows[1:], 1) for j in range(0, len(row), width)):
            return dict(grid, panel_width=width)
    if paths := _groups(grid):
        return dict(grid, grouped_rows=True, row_paths=paths)
    if grid.get("wrapped_lines") and len(pairs := _pairs(grid)) >= 2:
        paths = list(grid.get("row_paths") or [[] for _ in rows])
        if len(paths) == len(rows):
            for i, label in pairs.items():
                paths[i] = paths[i+1] = [label]
            return dict(grid, paired_rows=list(pairs), row_paths=paths)
    return grid


_BAND = re.compile(r"(?<!\d)\d+\s*-\s*\d+\s*(?:cm|厘米)", re.I)
_MODEL = re.compile(r"(?:模型|model)\s*[(（]?(\d+)(?![\d.])", re.I)
_NOTE = re.compile(r"注\s*[:：]\s*括号内(?:数值)?(?:为|是)\s*(标准误差?|[tz]\s*值)(?=\s*[,，。；;、\n]|$)", re.I)


def _normalize(text):
    text = normalize("NFKC", text or "").casefold()
    text = re.sub(r"(?<=[a-z\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)
    return re.sub(r"\s*[-–—−~至]\s*", "-", text).replace("厘米", "cm")


def _terms(text):
    label = _normalize(text)
    if band := _BAND.match(label):
        yield r"(?<!\d)" + re.escape(band[0].replace(" ", "")[:-2]) + r"\s*cm(?![a-z])"
        return
    if han := re.match(r"[\u3400-\u9fff]{2,}", label):
        # A short plant name may also be the suffix of another species.
        yield rf"(?:(?<![\u3400-\u9fff])|(?<=[和与及在的中里])){re.escape(han[0])}"
        label = label[han.end():].strip()
    if label and not label.isnumeric():
        yield rf"(?<![a-z0-9_δ]){re.escape(label)}(?![a-z0-9_])"


def _mentioned(text, question):
    return any(re.search(pattern, question) for pattern in _terms(text))


def _covered(grid, picks, question):
    """An unrecognized row or measure must not silently shrink the requested matrix."""
    labels = set()
    for i, j in picks:
        labels.add(grid["rows"][0][j])
        if grid.get("segmented_rows"):
            labels.update(p["text"] for p in grid["column_paths"][j])
        labels.update(p["text"] for p in printed_row_path(grid, i, j))
    if grid.get("grouped_rows") and re.search("模型|model", grid["rows"][0][1] or "", re.I):
        question = _MODEL.sub(" ", question)
    terms = sorted({t for label in labels for t in _terms(label)}, key=len, reverse=True)
    if terms:
        question = re.sub("|".join(terms), " ", question)
    if grid.get("grouped_rows"):
        question = re.sub(r"(?<=\s)下的", "的", question)
    if grid.get("paired_rows"):
        question = re.sub(r"系数|括号内|[tz]\s*值|标准误差?", " ", question)
    if re.search(r"重要值|importance values?", grid.get("caption") or "", re.I):
        question = question.replace("重要值", "")
    rest = re.sub(r"分别|各自?|多少|保留|显著性|字母|负号|误差|原样|深度|[的和与及在中里为是值请两列点]", "", question)
    return not re.search(r"[\w\u3400-\u9fff]", rest)


def _statistic(text):
    return re.sub(r"\s+", "", text).replace("标准误差", "标准误").lower()


def _select_pairs(grid, question, columns, quotes):
    notes = {_statistic(match[1]) for line in quotes for match in _NOTE.finditer(line)}
    if len(notes) != 1 or not re.search(r"回归|regression", grid.get("caption") or "", re.I):
        return None
    stat = notes.pop()
    requested = {_statistic(x) for x in re.findall(r"标准误差?|[tz]\s*值", question)}
    if requested - {stat}:
        return dict(reason="statistic_mismatch", printed_statistic=stat,
                    message=f"表注写明括号内为 {stat}。无法按所问的{'、'.join(sorted(requested))}报告，请核对统计量。")
    offsets = [(0, "系数")] if "系数" in question else []
    if requested or "括号" in question:
        offsets.append((1, "括号内 " + stat))
    rows = grid["rows"]
    return {(i+k, j): (name, rows[0][j] + " › " + kind)
            for i in grid["paired_rows"] if _mentioned(name := grid["row_paths"][i][0]["text"], question)
            for j in columns for k, kind in offsets}


def _select_groups(grid, question, columns):
    headers, paths = grid["rows"][0], grid["row_paths"]
    parents = list(dict.fromkeys(path[0]["text"] for path in paths[1:]))
    leaves = list(dict.fromkeys(path[-1]["text"] for path in paths[1:]))
    chosen = [name for name in parents if _mentioned(name, question)]
    if re.search("模型|model", headers[1] or "", re.I) and all(s.isdecimal() for s in leaves):
        selected = _MODEL.findall(question)
        if not selected:
            return None
        if set(selected) - set(leaves):
            return dict(reason="unknown_model", available_models=leaves,
                        message="原表只列出模型 " + "、".join(leaves) + "，未找到所问的模型编号。")
        prefix = headers[1].split()[0] + " › "
    else:
        selected = [leaf for leaf in leaves if _mentioned(leaf, question)]
        prefix = ""
    if selected and not chosen:
        return dict(reason="ambiguous_group", groups=parents,
                    message="同一条件对应多个分组，请指定" + "、".join(parents) + "中的哪一组。")
    if chosen and not selected:
        return dict(reason="ambiguous_subgroup", groups=leaves,
                    message="请指定原表的" + headers[1] + "，可选" + "、".join(leaves) + "。")
    if len(chosen) > 1 and len(selected) > 1:
        return None  # A pairwise comparison and a full cross would differ.
    return {(i, j): (path[0]["text"] + " › " + prefix + path[-1]["text"], headers[j])
            for i, path in enumerate(paths[1:], 1)
            if path[0]["text"] in chosen and path[-1]["text"] in selected for j in columns}


def select_axes(grid, query, quotes=()):
    """Resolve a small explicit request on a single named grid. Use zero-based offsets internally."""
    from .pdf_tables import TABLE_REFERENCE

    rows = grid.get("rows")
    if (not rows or grid.get("header_rows") != 1 or grid.get("continued") or grid.get("fragmented_data")
            or grid.get("record_column_paths") or any(len(row) != len(rows[0]) for row in rows)
            or len(grid.get("column_paths", ())) != len(rows[0])
            or len(grid.get("row_paths", ())) != len(rows)):
        return None
    match = TABLE_REFERENCE.search(query)
    if not match:
        return None
    question = _normalize(query[match.end():])
    if caption := TABLE_REFERENCE.sub("", grid.get("caption") or "").strip():
        question = question.lstrip().removeprefix(_normalize(caption))
    width = grid.get("panel_width") or len(rows[0])
    start = 0 if grid.get("segmented_rows") else 2 if grid.get("grouped_rows") else 1
    columns = [j for j in range(start, width) if _mentioned(rows[0][j], question)]
    if not columns:
        return None
    if grid.get("segmented_rows"):
        picks = {(i, j): (" › ".join(part["text"] for part in path),
                          " › ".join(part["text"] for part in grid["column_paths"][j]))
                 for i, path in enumerate(grid["row_paths"][1:], 1)
                 if all(_mentioned(part["text"], question) for part in path)
                 for j in columns if _mentioned(grid["column_paths"][j][0]["text"], question)}
    elif grid.get("paired_rows"):
        picks = _select_pairs(grid, question, columns, quotes)
    elif grid.get("grouped_rows"):
        picks = _select_groups(grid, question, columns)
    elif grid.get("panel_width") or (not grid.get("wrapped_lines") and (
            _BAND.search(question) or width == 2 and all(len(p) == 1 for p in grid.get("row_paths", [])[1:]))):
        picks = {(i, block+j): (row[block], rows[0][j])
                 for i, row in enumerate(rows[1:], 1) for block in range(0, len(row), width)
                 if _mentioned(row[block], question) for j in columns}
        bands = {b.replace(" ", "") for b in _BAND.findall(question)}
        if bands and len(picks) != len(bands)*len(columns):
            return None
    else:
        return None
    if not picks or "reason" in picks:
        return picks
    if (len(picks) > 24 or len(set(picks.values())) != len(picks)
            or any(not rows[i][j] for i, j in picks) or not _covered(grid, picks, question)):
        return None
    return {"positions": picks}
