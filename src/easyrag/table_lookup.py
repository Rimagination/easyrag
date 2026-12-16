"""Match original table headers and row labels within hybrid paper candidates."""

import json
import re
import sqlite3

from .index import evidence_result, source_state
from .page_focus import _COLUMN_SLOTS, _named_rows, _normalize, _query_relevance
from .table_index import indexed_grids, indexed_layouts, native_page_recovery_hints

_GENERIC_VALUE = re.compile(r"^(?:值|数值|结果|范围|规格|(?:the )?(?:values?|results?|range|estimated value))$", re.I)
_PRINTED_VALUE = re.compile(r"[^\W_]")
_KEY = re.compile(r"(?<![A-Za-z0-9])(?:[A-Z][A-Z0-9]{1,10}|\d+[A-Z][A-Z0-9]*)(?:-[A-Z0-9]{1,10})*(?![A-Za-z0-9])")
_MEASURE = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:m|km|cm|mm|米|毫米|厘米)(?![a-z])", re.I)
_SPACE_DIGITS = re.compile(r"(?<=\d)\s+(?=\d{3}(?:\D|$))")
_MAX = re.compile(r"最高|最大|upper (?:edge|height)|maximum|\bh\s*max\b", re.I)
_MIN = re.compile(r"最低|最小|lower (?:edge|height)|minimum|\bh\s*min\b", re.I)
_DEVIATION = re.compile(r"标准差|标准误|standard deviation|standard error", re.I)
_F_VALUE = re.compile(r"\bF\s*(?:值|[- ]?values?)", re.I)
_HAN_RUN = re.compile(r"[\u3400-\u9fff]+")
_AXIS_CODE = re.compile(r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*\Z")
_GENERIC_NAMES = {"pdf", "study", "group", "doi", "table", "data", "site", "value", "years", "height",
                  "地区", "区域", "站点", "数值", "研究对象", "实验设计", "分组", "样本"}
_POSITIONS = {
    "baseline": re.compile(r"基线|前测|\b(?:baseline|pretest)\b", re.I),
    "experimental": re.compile(r"实验组|干预组|\b(?:experimental|intervention) group\b", re.I),
    "followup": re.compile(r"后测|随访|\b(?:posttest|follow[- ]?up)\b", re.I),
    "control": re.compile(r"对照|\bcontrol\b|\bCK\b", re.I),
    "before": re.compile(r"干预前|实施前|before[ -](?:intervention|installation)", re.I),
    "after": re.compile(r"干预后|实施后|after[ -](?:intervention|installation)", re.I),
}
_NUMBER_FIELD = {
    "precipitation": re.compile(r"(?:年均)?(?:降水量|降雨量|precipitation|rainfall)\s*[:=：]?\s*"
                                r"(\d+(?:\.\d+)?(?:\s*[-–~至]\s*\d+(?:\.\d+)?)?\s*(?:mm|cm|毫米|厘米))", re.I),
    "temperature": re.compile(r"(?:年均|平均)?(?:气温|温度|temperature)\s*[:=：]?\s*"
                              r"([-−]?\d+(?:\.\d+)?(?:\s*[-–~至]\s*[-−]?\d+(?:\.\d+)?)?\s*(?:°C|℃))", re.I),
}
_MULTIPLE = re.compile(r"分别|各是|各为|各有|respectively|\bboth\b|\bin each\b", re.I)


def _label_text(path):
    return " ".join(axis["text"] for axis in path)


def _measures(text):
    return set(_MEASURE.findall(_SPACE_DIGITS.sub("", text)))


def _header_matches(header, request, question):
    matches = {slot for slot in request.slots if slot in _COLUMN_SLOTS and _COLUMN_SLOTS[slot].search(header)}
    if "temperature" in matches and re.search(r"平均低温|平均最低|mean\s+min(?:imum)?", question, re.I) and not re.search(
        r"低温|最低|\bmin(?:imum)?\b", header, re.I,
    ):
        matches.remove("temperature")
    if _F_VALUE.search(question) and re.search(r"\bP(?:\s*$|\s*\d)", header) and not re.search(r"\bF\b", header):
        return set()
    if _DEVIATION.search(header) and not _DEVIATION.search(question):
        matches.difference_update({"mean", "temperature"})
    if "height" in matches:
        if (_MAX.search(question) and not _MIN.search(question) and _MIN.search(header)
                or _MIN.search(question) and not _MAX.search(question) and _MAX.search(header)):
            matches.remove("height")
    return matches


def _han(text):
    return "".join(_HAN_RUN.findall(text)).translate(str.maketrans("", "", "县市镇省"))


def _latin(text):
    return " ".join(re.findall(r"[a-z0-9]+", _normalize(text)))


def _axis_groups(paths, queries, aliases):
    """Find independently named groups from the labels actually on an axis."""
    question = " ".join(queries)
    compact = _han(question)
    english = f" {_latin(question)} "
    matched = {}

    def add(key, index):
        matched.setdefault(key, set()).add(index)

    for index, path in paths.items():
        label = _label_text(path)
        for position, pattern in _POSITIONS.items():
            if pattern.search(question) and pattern.search(label):
                add(position, index)
        for name in [label, *(item["text"] for item in path)]:
            candidate = name.strip()
            lower = _latin(aliases.get(candidate.casefold(), candidate))
            if lower not in _GENERIC_NAMES and len(lower) > 3 and f" {lower} " in english:
                add(lower, index)
            if _AXIS_CODE.fullmatch(candidate) and candidate.casefold() not in _GENERIC_NAMES and re.search(
                rf"(?<![A-Za-z0-9]){re.escape(candidate)}(?![A-Za-z0-9])", question, re.I
            ):
                add(candidate.casefold(), index)
            phrase = _han(candidate)
            for start in range(len(phrase) - 3):
                token = phrase[start:start + 4]
                if token not in _GENERIC_NAMES and token in compact:
                    add(token, index)
    groups = {frozenset(group) for group in matched.values()}
    # A geographic parent shared by its named child and other rows does not
    # create another requested value. Disjoint labels remain independent.
    return sorted((group for group in groups if not any(other < group for other in groups)), key=min)


def _data_columns(rows, row_paths, count):
    examples = list(zip(rows[count:count + 12], row_paths[count:count + 12]))
    if not examples:
        return set()
    width = max(len(row) for row, _ in examples)
    columns = set()
    for column in range(width):
        if any(column < len(row) and row[column] and row[column] not in [item["text"] for item in path]
               for row, path in examples):
            columns.add(column)
    return columns


def match_grid(grid, request, aliases, relevance):
    """Return only printed values bound to nonempty row and column paths."""
    if not grid.get("header_rows") or grid.get("continued"):
        return None
    if request.table and grid.get("table_key") != request.table:
        return None
    question = " ".join(request.queries)
    codes = set(_KEY.findall(question)) - {"PDF", "DOI", "CNKI", "TABLE", "RAG", "API"}
    measures = _measures(question)
    named = _named_rows(" ".join(aliases), aliases, request)
    column_paths = grid.get("column_paths", ())
    row_paths = grid.get("row_paths", ())
    if not column_paths or not row_paths:
        return None
    wanted = set(request.slots)
    rows = grid["rows"]
    skip = grid["header_rows"]
    groups_rows = _axis_groups({i: path for i, path in enumerate(row_paths) if i >= skip and path},
                               request.queries, aliases)
    value_columns = _data_columns(rows, row_paths, skip)
    groups_columns = _axis_groups({j: path for j, path in enumerate(column_paths) if j in value_columns and path},
                                  request.queries, {})
    if wanted:
        semantic_columns = {j for j, path in enumerate(column_paths) if j in value_columns
                            and _header_matches(_label_text(path), request, question)}
        if semantic_columns:
            # A bit of the question can also name a context column that
            # carries no requested measure (such as publication year).
            groups_columns = sorted({group & semantic_columns for group in groups_columns if group & semantic_columns},
                                    key=min)
    target_rows = set.union(set(), *map(set, groups_rows))
    target_columns = set.union(set(), *map(set, groups_columns))
    if named and not any(
        named & {label["text"].casefold() for label in path} for path in row_paths
    ):
        return None
    candidate_columns = []
    for j, path in enumerate(column_paths):
        column = _label_text(path)
        if not column or j not in value_columns or target_columns and j not in target_columns:
            continue
        axis = _header_matches(column, request, question)
        generic = bool(_GENERIC_VALUE.search(column))
        column_score = relevance(column, None)
        if axis or generic or j in target_columns or (not wanted and column_score):
            candidate_columns.append((j, path, axis, column_score, generic))
    if not candidate_columns:
        return None
    ranked_rows = []
    data = zip(rows, grid["cell_boxes"], row_paths, strict=True)
    for i, (row, boxes, row_path) in enumerate(data):
        if not row_path or i < skip or target_rows and i not in target_rows:
            continue
        label = _label_text(row_path)
        row_texts = [item["text"] for item in row_path]
        alias_keys = {raw.casefold() for raw in row_texts} & named
        row_codes = set(_KEY.findall(label)) & codes
        row_measures = measures & _measures(label)
        row_score = relevance(label, None)
        if named and not alias_keys:
            continue
        if not any((i in target_rows, alias_keys, row_codes, row_measures, row_score, target_columns)):
            continue
        offered = []
        for j, path, column_axis, column_score, generic in candidate_columns:
            if j >= len(row) or not row[j] or not boxes[j] or not _PRINTED_VALUE.search(row[j]):
                continue
            axis = column_axis | _header_matches(label, request, question) if generic else set(column_axis)
            explicit_value = {}
            if j in target_columns and not axis:
                for slot in wanted:
                    pattern = _NUMBER_FIELD.get(slot)
                    if pattern and (found := pattern.search(_normalize(row[j]))):
                        axis.add(slot)
                        explicit_value[slot] = found[1]
            if wanted and not axis:
                continue
            cell = {"row": i + 1, "column": j + 1, "text": row[j], "bbox": boxes[j],
                    "row_label_path": row_path, "column_label_path": path}
            if explicit_value:
                cell["matched_values"] = explicit_value
            offered.append((cell, axis, column_score))
        if not offered:
            continue
        strength = (len(alias_keys | row_codes), len(row_measures), row_score)
        ranked_rows.append((strength, offered, alias_keys))
    if not ranked_rows:
        return None
    ranked_rows.sort(key=lambda item: item[0], reverse=True)
    best = ranked_rows[0][0]
    selected = []
    found_slots = set()
    found_names = set()
    for strength, offered, aliases_hit in ranked_rows:
        if best[1] and not strength[1] and not target_rows:
            continue
        if not target_rows and not any(best[:2]) and strength[2] < best[2] * 0.52:
            continue
        row_slots = set.union(set(), *(axis for _, axis, _ in offered))
        if groups_rows and wanted and not wanted <= row_slots and not all(
            _GENERIC_VALUE.search(_label_text(cell["column_label_path"])) for cell, _, _ in offered):
            continue
        found_slots.update(row_slots)
        found_names.update(aliases_hit)
        selected.extend(offered)
    if not selected or len(selected) > 16 or not wanted <= found_slots or not named <= found_names:
        return None
    coordinates = {(cell["row"] - 1, cell["column"] - 1) for cell, _, _ in selected}
    if any(not any(i in group_rows and j in group_cols for i, j in coordinates)
           for group_rows in groups_rows or [{i for i, _ in coordinates}]
           for group_cols in groups_columns or [{j for _, j in coordinates}]):
        return None
    if len(coordinates) == 1 and _MULTIPLE.search(question) and (groups_rows or groups_columns):
        return None
    cells = []
    for cell, _, _ in selected[:16]:
        cells.append({
            "row": cell["row"], "column": cell["column"], "text": cell["text"], "bbox": cell["bbox"],
            "row_label": _label_text(cell["row_label_path"]), "row_label_path": cell["row_label_path"],
            "column_label": _label_text(cell["column_label_path"]), "column_label_path": cell["column_label_path"],
            **({"matched_values": cell["matched_values"]} if "matched_values" in cell else {}),
        })
    score = (len(found_names) * 0.20 + min(len(groups_rows) + len(groups_columns), 5) * 0.10
             + best[1] * 0.18 + best[2]
             + max(look for _, _, look in selected) * 0.5 + relevance(grid.get("caption", ""), None))
    return score, cells


def _imported_grid(location, caption):
    from .layout import _box
    from .pdf_tables import table_caption, table_key

    size, cells = location.get("page_size"), location.get("table") or []
    if not size or not cells:
        return None
    height = max(cell["start_row_offset_idx"] + cell["row_span"] for cell in cells)
    width = max(cell["start_col_offset_idx"] + cell["col_span"] for cell in cells)
    if not 1 < height <= 500 or not 1 < width <= 64:
        return None
    header_rows = max((cell["start_row_offset_idx"] + cell["row_span"] for cell in cells if cell.get("column_header")), default=0)
    if not 0 < header_rows < height:
        return None
    rows = [[None] * width for _ in range(height)]
    boxes = [[None] * width for _ in range(height)]
    row_paths = [[] for _ in rows]
    column_paths = [[] for _ in range(width)]
    for cell in sorted(cells, key=lambda c: (c["start_row_offset_idx"], c["start_col_offset_idx"])):
        if not cell.get("text") or not cell.get("bbox"):
            continue
        i, j = cell["start_row_offset_idx"], cell["start_col_offset_idx"]
        label = {"text": cell["text"], "bbox": _box(cell["bbox"], size[1])}
        rows[i][j], boxes[i][j] = label["text"], label["bbox"]
        if cell.get("column_header"):
            for at in range(j, j + cell["col_span"]):
                column_paths[at].append(label)
        elif i >= header_rows and (j == 0 or cell.get("row_header")):
            for at in range(i, i + cell["row_span"]):
                row_paths[at].append(label)
    key = table_caption(caption)
    return {"rows": rows, "cell_boxes": boxes, "row_paths": row_paths, "column_paths": column_paths,
            "header_rows": header_rows, "caption": caption, "table_label": key[0] if key else None,
            "table_key": table_key(key) if key else None, "source": "docling"}


def _imported_tables(db, document_id):
    from collections import defaultdict
    from .pdf_tables import table_caption

    pages = defaultdict(dict)
    for item in db.execute("""
        SELECT page,id,location,quote FROM evidence WHERE document_id=? AND page IS NOT NULL
          AND json_type(location, '$.table')='array' ORDER BY page,ordinal
    """, (document_id,)):
        location = json.loads(item["location"])
        if not location.get("location"):
            continue
        caption = next((line.strip() for line in item["quote"].splitlines() if table_caption(line)), "")
        prev = pages[item["page"]].get(location["location"])
        if not caption and prev:
            pages[item["page"]][location["location"]] = item["id"], prev[1]
            continue
        if not caption:
            from .pdf_tables import table_key

            anchor = {line.strip() for passage in db.execute("""
                SELECT quote FROM evidence WHERE document_id=? AND page=?
            """, (document_id, item["page"])) for line in passage["quote"].splitlines() if table_caption(line)}
            if len({table_key(table_caption(line)) for line in anchor}) == 1:
                caption = min(anchor, key=len)
        try:
            grid = _imported_grid(location, caption)
        except (IndexError, KeyError, TypeError, ValueError):
            grid = None
        pages[item["page"]][location["location"]] = item["id"], grid
    return pages


def focus_indexed_tables(index, result, request, cap):
    from .pdf_tables import (
        INDEXED_TABLE_START, RECOVERED_TABLE_START, can_recover_page, is_continuation,
        recover_page_grids, table_caption, table_key,
    )
    from .table_coverage import Coverage, cover_grid, table_plan

    docs = result["documents"]
    if not docs:
        plan = table_plan(request)
        result["evidence_follow_up"] = {
            "kind": "table", "complete": False, "stop_reason": "no_candidate_papers",
            **_table_obligations(plan),
        }
        return False
    slots = ",".join("?" for _ in docs)
    relevance = _query_relevance(request)
    with index.connect() as db:
        identities = {row["id"]: row for row in db.execute(f"""
            SELECT id,path,digest,file_sha256 FROM documents WHERE id IN ({slots})
        """, [doc["document_id"] for doc in docs])}
        plan = table_plan(request)
        wants_continuation = any(re.search(r"续表|续页|跨页|跨到下[一1]页|\bcontinued\s+table\b|table[^.?!]{0,24}\bcontinued\b", query, re.I)
                                 for query in request.queries)
        tail_only = request.table and any(re.search(
            r"续表(?:里|中|内)|续页(?:里|上|的)|跨页(?:的)?部分|跨到下[一1]页"
            r"|\b(?:in|from)\s+(?:the\s+)?continued\s+(?:table|part\s+of)\b",
            query, re.I,
        ) for query in request.queries)
        candidates = []
        continued = set()
        states = {}
        checked = indexed_pages = original_grids = supplemental = 0
        recovered_pages = set()

        def available(order):
            did = docs[order]["document_id"]
            if did not in states:
                states[did] = source_state(identities[did]) == "same_version"
            return states[did]

        def continuation_root(grid, page):
            return grid.get("continuation_head_physical_page", grid.get("header_physical_page", page))

        def check(order, page, eid, grids, aliases, original, *, offset=0, repaired=False):
            for number, grid in enumerate(grids, 1 + offset):
                if not grid:
                    continue
                if tail_only and not grid.get("continued"):
                    continue
                if plan:
                    assessment = cover_grid(grid, plan, aliases, relevance)
                    if assessment is None:
                        continue
                    if (order > 0 and not assessment.explicit and not original and assessment.caption_score < 0.12):
                        continue
                    cells, complete = list(assessment.cells.values()), assessment.complete
                    printed_rows = grid.get("source") == "pdf-printed-row-and-column-rules"
                    score = (complete, assessment.fraction, len(cells), -order, printed_rows,
                             assessment.caption_score, original)
                else:
                    matched = match_grid(grid, request, aliases, relevance)
                    if not matched:
                        continue
                    strength, cells = matched
                    assessment = None
                    # Unrecognized metrics cannot pass verification by emitting any numeric cell.
                    complete = False
                    score = (complete, strength - order * 0.027 + relevance(docs[order]["title"], None) * 0.25)
                if available(order):
                    candidates.append((score, order, page, eid, number, grid, cells, assessment, repaired or not original))
                    if grid.get("continuation_status") == "linked" and grid.get("header_physical_page"):
                        continued.add((order, grid.get("table_key"), continuation_root(grid, page)))

        def continuation_answers():
            for order, key, root in sorted(continued):
                if not key:
                    continue
                parts = [item for item in candidates if item[1] == order and item[7] and item[7].explicit
                         and item[5].get("table_key") == key and continuation_root(item[5], item[2]) == root]
                if len({item[2] for item in parts}) < 2 or len({item[7].expected for item in parts}) != 1:
                    continue
                expected = parts[0][7].expected
                found, conflicts = {}, set()
                for _, _, page, _, number, grid, _, assessment, _ in parts:
                    for need, cell in assessment.cells.items():
                        located = {**cell, "physical_page": page, "table": number, "table_label": grid.get("table_label")}
                        if need in found and _normalize(found[need]["text"]) != _normalize(cell["text"]):
                            conflicts.add(need)
                        else:
                            found.setdefault(need, located)
                for need in conflicts:
                    found.pop(need, None)
                merged = Coverage(expected, found, True, max(item[7].caption_score for item in parts))
                if found and len(found) > max(len(item[7].cells) for item in parts):
                    _, _, page, eid, number, grid, *_ = min(parts, key=lambda item: item[2])
                    rank = (merged.complete, merged.fraction, len(found), -order, False, merged.caption_score, True)
                    yield (rank, order, page, eid, number, grid, list(found.values()), merged, True)

        def sufficient():
            if any(item[0][0] for item in candidates):
                return True
            for joined in continuation_answers():
                if joined[7].complete:
                    candidates.append(joined)
                    return True
            return False

        def missing_entities(order):
            assessments = [item[7] for item in candidates if item[1] == order and item[7] and item[7].explicit]
            assessments.extend(item[7] for item in continuation_answers() if item[1] == order)
            if not assessments:
                return plan.entities
            best = max(assessments, key=lambda item: item.score)
            return tuple(dict.fromkeys(entity for entity, _ in best.missing))

        bounds = (0, min(2, len(docs)), min(5, len(docs)), len(docs))
        for start, end in zip(bounds, bounds[1:]):
            if start == end:
                continue
            orders = range(start, end)
            selected = [identities[docs[order]["document_id"]] for order in orders]
            try:
                stored = indexed_grids(index, selected)
            except (OSError, sqlite3.Error, ValueError):
                return False
            checked += end - start
            nearby, additional, recovery = [], [], []
            for order in orders:
                doc = docs[order]
                aliases, indexed = stored.get(doc["document_id"], ({}, []))
                indexed_pages += len(indexed)
                displayed = {span["locator"]["physical_page"]: span for span in reversed(doc["evidence"])
                             if span["locator"].get("physical_page")}
                by_page = {page: (eid, grids) for page, eid, grids in indexed}
                for page, eid, grids in indexed:
                    (nearby if page in displayed else additional).append((order, page, eid, grids, aliases, page in displayed))
                for position, (page, span) in enumerate(reversed(tuple(displayed.items()))):
                    eid, grids = by_page.get(page, (span["evidence_id"], []))
                    looks_tabular = grids or span["kind"] == "table" or any(
                        table_caption(line) for line in span["quote"].splitlines())
                    if looks_tabular and can_recover_page(grids):
                        relevance_score = max((relevance(grid.get("caption", ""), None) for grid in grids), default=0)
                        recovery.append((position, order, -relevance_score, page, eid, grids, aliases))
            for item in nearby:
                check(*item, offset=INDEXED_TABLE_START - 1)
            if not sufficient():
                supplemental += sum(len(item[3]) for item in additional)
                for item in additional:
                    check(*item, offset=INDEXED_TABLE_START - 1)
            if sufficient():
                break
            if plan:
                repaired_layouts = indexed_layouts(index, selected)
                for order in orders:
                    did = docs[order]["document_id"]
                    aliases, _ = stored.get(did, ({}, []))
                    for page, (eid, grids) in repaired_layouts.get(did, {}).items():
                        check(order, page, eid, grids, aliases, True, offset=RECOVERED_TABLE_START - 1, repaired=True)
                if sufficient():
                    break
                # Some PDFs already have imported cell coordinates in the primary index.
                # Match them before any attempt to reopen or reparse a PDF.
                for order in orders:
                    did = docs[order]["document_id"]
                    aliases, _ = stored.get(did, ({}, []))
                    for page, pages in _imported_tables(db, did).items():
                        for number, (eid, grid) in enumerate(pages.values()):
                            check(order, page, eid, [grid], aliases, True, offset=number)
                if sufficient():
                    break
                if wants_continuation or request.table:
                    for order in orders:
                        did = docs[order]["document_id"]
                        aliases, pages = stored.get(did, ({}, []))
                        by_page = {page: (eid, grids) for page, eid, grids in pages}
                        known_pages = repaired_layouts.get(did, {})
                        for part in db.execute("""
                            SELECT page, id, quote FROM evidence WHERE document_id=? AND page>1
                              AND (quote LIKE '%表%' OR quote LIKE '%tab%') ORDER BY page, ordinal
                        """, (did,)):
                            page = part["page"]
                            if page in known_pages:
                                continue
                            if any((caption := table_caption(line))
                                   and (not request.table or table_key(caption) == request.table)
                                   and (is_continuation(line) or request.table)
                                   for line in part["quote"].splitlines()):
                                eid, grids = by_page.get(page, (part["id"], []))
                                recovery.append((-1, order, -relevance(part["quote"], None), page, eid, grids, aliases))
                # A native re-read is bounded by candidate pages, never by a one-second deadline.
                # Give both leading papers a chance before opening lower-ranked papers.
                prioritized = {}
                for item in sorted(recovery):
                    prioritized.setdefault((item[1], item[3]), item)
                native_reads = 0
                for _, order, _, page, eid, grids, aliases in prioritized.values():
                    if native_reads >= 2:
                        break
                    did = docs[order]["document_id"]
                    if (did, page) in recovered_pages or page in repaired_layouts.get(did, {}) or not available(order):
                        continue
                    if plan.exact_axes or not grids and not wants_continuation:
                        from .table_coverage import _entity_has

                        passages = [row["quote"] for row in db.execute("""
                            SELECT quote FROM evidence WHERE document_id=? AND page=? ORDER BY ordinal
                        """, (did, page))]
                        text = " ".join(passages)
                        if plan.exact_axes:
                            known = {table_key(cap) for part in passages for line in part.splitlines()
                                     if (cap := table_caption(line))}
                            if request.table and known and request.table not in known:
                                continue
                            wanted = missing_entities(order)
                            parts = [tuple(fragment.strip() for fragment in re.split(r"\s+>\s+|[›→]", name))
                                     for name in wanted]
                            if parts and not any(all(len(label) == 1 or _entity_has(text, label) for label in path)
                                                 for path in parts):
                                continue
                        else:
                            headers = sum(bool(_COLUMN_SLOTS[field].search(text)) if field in _COLUMN_SLOTS
                                          else field.casefold() in text.casefold() for field in plan.metrics)
                            groups = sum(_entity_has(text, entity) for entity in plan.entities)
                            if not headers or headers < len(plan.metrics) and groups < max(2, len(plan.entities)):
                                continue
                    path = identities[did]["path"]
                    marked, seam = native_page_recovery_hints(path, page)
                    if tail_only and not (marked or seam or any(grid.get("continued") for grid in grids)):
                        continue
                    recovered_pages.add((did, page))
                    original_grids += 1
                    native_reads += 1
                    alternate = recover_page_grids(path, page, grids, continuation_hint=marked, seam_hint=seam)
                    check(order, page, eid, alternate, aliases, True, offset=RECOVERED_TABLE_START - 1, repaired=True)
                    if sufficient():
                        break
            if sufficient():
                break
        if not any(item[0][0] for item in candidates):
            candidates.extend(list(continuation_answers()))
        complete = False
        coverage = _table_obligations(plan)
        for rank, order, page, eid, number, grid, cells, assessment, supplemented in sorted(
            candidates, key=lambda item: item[0], reverse=True,
        ):
            doc = docs[order]
            identity = identities[doc["document_id"]]
            row = db.execute("""
                SELECT e.*,d.title,d.path,d.file_sha256,d.uri,d.source,d.metadata
                FROM evidence e JOIN documents d ON d.id=e.document_id
                WHERE e.id=? AND e.document_id=? AND e.page=?
            """, (eid, identity["id"], page)).fetchone()
            if row is None:
                continue
            span = evidence_result(row)
            if assessment:
                cells = [{**cell, "requested_entity": entity, "requested_metric": metric}
                         for (entity, metric), cell in assessment.cells.items()]
            else:
                cells = []
            span["table_cells"] = [{"table": number, "table_label": grid.get("table_label"),
                                    "physical_page": page, **cell, "file_sha256": identity["file_sha256"]}
                                   for cell in cells]
            span["table_physical_pages"] = sorted({cell["physical_page"] for cell in span["table_cells"]})
            complete = rank[0]
            if assessment:
                covered = assessment.cells
                planned = [_table_slot(entity, metric, covered.get((entity, metric))) for entity, metric in assessment.expected]
                coverage = {"planned_cells": planned, "located_cells": len(covered),
                            "required_cells": len(planned), "supplemented": supplemented}
                span["matched_parameters"] = list(dict.fromkeys(metric for _, metric in covered))
                span["table_coverage"] = coverage
            else:
                span["matched_parameters"] = list(request.slots)
            span["table_cell_source"] = "indexed_original_grid"
            doc["evidence"] = [span, *(old for old in doc["evidence"] if
                                        old["locator"]["physical_page"] != page)][:cap]
            if assessment and assessment.explicit and order:
                docs.insert(0, docs.pop(order))
            break
    result["evidence_follow_up"] = {
        "kind": "table", "requested": list(plan.metrics if plan else request.slots), "checked": checked,
        "complete": complete, "original_grids_checked": original_grids, "indexed_table_pages": indexed_pages,
        "stop_reason": ("verified" if complete else "candidate_evidence_exhausted" if plan
                        else "requested_axes_unresolved"), **coverage,
    }
    if plan:
        result["evidence_follow_up"]["supplemental_tables_checked"] = supplemental
    return bool(checked)


def _table_slot(entity, metric, cell=None):
    status = "source_not_reported" if cell and cell.get("source_not_reported") else "located" if cell else "missing"
    return {"entity": entity, "metric": metric, "status": status}


def _table_obligations(plan):
    if not plan or not plan.entities:
        return {"planned_cells": [], "located_cells": 0, "required_cells": None}
    tasks = [_table_slot(f"{name} · {month}月" if month else name, metric)
             for name in plan.entities for metric in plan.metrics for month in plan.months or (None,)]
    return {"planned_cells": tasks, "located_cells": 0, "required_cells": len(tasks)}
