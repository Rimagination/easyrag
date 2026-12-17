"""Cross-check original PDF table cells against phase-specific prose."""
from decimal import Decimal
import os
import re
import unicodedata

from . import conditions

_UNIT = r"(?:%|‰|°\s*C|mm|cm|kg|kWh|GWh|万吨|万千瓦时|小时)"
_NUMBER = r"[-+]?\d{1,12}(?:\.\d{1,10})?"
_AMOUNT = re.compile(rf"(?<![\d.,+±−–-])({_NUMBER})\s*({_UNIT})(?![a-z0-9/²])", re.I)
_CELL = re.compile(rf"({_NUMBER})\s*({_UNIT})?", re.I)
_CAPTION = re.compile(r"(?:\bTable\s*|表\s*)[A-Z]?\d+", re.I)
_CHANGE = re.compile(r"增幅|降幅|增量|同比|环比|百分点|(?:增加|降低|下降|减少)了?$|"
                     r"percentage points|(?:increase|decrease|reduction|change) (?:of|by)$|"
                     r"\bby$", re.I)


def _clean(value):
    return " ".join(unicodedata.normalize("NFKC", value or "").replace("−", "-").split())


def _unit(value):
    return value.replace(" ", "").lower()


def _terms(text):
    return (
        set(re.findall(r"[a-z]{4,}", text.lower())) |
        set(re.findall(r"(?=([\u4e00-\u9fff]{2}))", text))) - {
            "table", "before", "after", "during", "treatment", "phase", "period", "construction",
            "average", "mean", "annual", "with", "平均", "处理", "干预", "施工", "建设"}


def _rounded_equal(a, b):
    first, second = Decimal(a), Decimal(b)
    resolution = max(first.as_tuple().exponent, second.as_tuple().exponent)
    return abs(first - second) <= Decimal(5).scaleb(resolution - 1)


def _path(table, axis, i):
    paths = table.get(axis + "_paths", [])
    if i >= len(paths):
        return ""
    return " / ".join(_clean(p["text"]) for p in paths[i] if p and p.get("text"))


def _matches_group(label, line):
    codes = set(re.findall(r"\b[A-Z][A-Z0-9-]{1,9}\b", label))
    if codes and not codes.issubset(re.findall(r"\b[A-Z][A-Z0-9-]{1,9}\b", line)):
        return False
    expected = conditions.cues(label)
    actual = conditions.cues(line)
    if expected:
        return expected <= actual and not actual.intersection(conditions.alternatives(expected))
    # Only an explicit group name, not an arbitrary number such as a row index.
    return bool(re.fullmatch(r"[A-Z][A-Z0-9-]{1,9}|[\u4e00-\u9fff]{1,10}组", label)
                and re.search(r"(?<![A-Za-z0-9])" + re.escape(label) + r"(?![A-Za-z0-9])", line))


def _statements(pages):
    for page, text in pages.items():
        previous = ""
        for sentence in re.split(r"(?<=[。！？；;])|(?<=[.!?])\s+", _clean(text)):
            sentence = sentence.strip()
            if not 8 <= len(sentence) <= 420 or _CAPTION.search(sentence):
                previous = ""
                continue
            found = list(_AMOUNT.finditer(sentence))
            if (len(found) == 1 or (len(found) == 2 and re.search(
                    r"(?:increase|decrease|change|difference) of\s*$|增幅为\s*$|降幅为\s*$",
                    sentence[found[0].end():found[1].start()], re.I))):
                match = found[0]
                prefix = sentence[:match.start()].rstrip()
                if (not _CHANGE.search(prefix[-35:]) and not re.match(r"\s*(?:±|[–-]|至|个百分点)", sentence[match.end():])
                        and re.search(r"\b(?:was|were|is|reached|at|to|averaged)\b|为|达到|达|升至|降至", prefix, re.I)):
                    carry = previous if re.search(r"\bthis (?:figure|value|measure)\b|该值|这一数值", prefix, re.I) else ""
                    yield page, sentence, carry, match[1], _unit(match[2])
            previous = sentence


def compare(table, question, pages):
    """Only compare a unique labelled cell with a unit-bearing narrative value."""
    if table.get("continued"):
        return []
    rows = table.get("rows", [])
    statements = list(_statements(pages))
    matches = []
    query_terms = _terms(question)
    for ri, row in enumerate(rows[:120]):
        if ri < table.get("header_rows", 1):
            continue
        label = _path(table, "row", ri)
        if not label or len(label) > 90 or sum(
                _path(table, "row", r) == label for r in range(min(120, len(rows)))) != 1:
            continue
        for ci, cell in enumerate(row[:36]):
            value = _CELL.fullmatch(_clean(cell))
            if not value:
                continue
            column = _path(table, "column", ci)
            if not column or len(column) > 160 or re.search(r"标准差|standard deviation|change|difference|增幅|变化率|\bSD\b", column, re.I):
                continue
            units = {_unit(x) for x in re.findall(rf"{_UNIT}(?![a-z0-9/²])", column, re.I)}
            if value[2]:
                units.add(_unit(value[2]))
            if sum(_path(table, "column", col) == column for col in range(len(row))) != 1:
                continue
            metric = _terms(column)
            if len(units) != 1 or not metric.intersection(query_terms):
                continue
            for page, line, carry, amount, unit in statements:
                if unit not in units or not _matches_group(label, line):
                    continue
                context = carry + " " + line
                if not metric.issubset(_terms(context)) or _rounded_equal(value[1], amount):
                    continue
                if re.search(r"annual|年均", column, re.I) and re.search(r"monthly|月均", context, re.I):
                    continue
                matches.append({"table": table.get("table_label"), "row": ri + 1, "column": ci + 1,
                                "group": label, "metric": column, "cell": value[1], "unit": unit,
                                "prose_page": page, "prose_value": amount, "sentence": line})
                if len(matches) == 2:
                    return matches
    return matches


def _grids(index, proof, page):
    from .source_links import open_exact_pdf
    from .pdf_tables import extract_page_tables
    import pdfplumber

    with open_exact_pdf(index, proof, current_source=True) as (_, stream, before):
        with pdfplumber.open(stream, pages=[page]) as pdf:
            tables = extract_page_tables(pdf.pages[0]) if pdf.pages else []
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("PDF changed while reading table")
        return tables


_NOTE = re.compile(r"上表中[,，]?(?:本期|当期)([\u4e00-\u9fff]{2,10}?)(?:为)?(" + _NUMBER +
                   r")(元/千瓦时|万元|亿元|万千瓦时|亿千瓦时|%|小时|mm|kg|°C)")


def _table_note(text, question):
    # Some financial tables put full precision only in a note immediately below.
    original = _clean(text)
    text = re.sub(r"\s+", "", original)
    for note in _NOTE.finditer(text):
        label, value, unit = note.groups()
        if label not in re.sub(r"\s+", "", question):
            continue
        if text.count("上表中") != 1:
            continue
        above = re.split(r"上\s*表\s*中", original, maxsplit=1)[0][-900:]
        above = re.split(r"注\s*:", above)[0]
        above = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", above)
        cells = re.findall(re.escape(label) + r"[^0-9]{0,100}?" + re.escape(unit) +
                           r"\s*(" + _NUMBER + r")(?![\d.,])", above)
        if len(cells) == 1 and cells[0] != value:
            return {"metric": label, "unit": unit, "displayed": cells[0], "note": value,
                    "status": "rounding_consistent" if _rounded_equal(cells[0], value) else "possible_conflict"}
    return None


_SERIES = re.compile(r"(?:^|\s)(?:[-+−]?\d+(?:\.\d+)?%?\s+){2}[-+−]?\d+(?:\.\d+)?%?(?=\s|$)")
_GROUP = re.compile(r"^([a-zA-Z0-9][a-zA-Z0-9._/-]{1,36})(?:\s+|$)")


def _grouped_rows(text, question):
    """Keep short group headings with repeated, numeric rows in original reading order."""
    lines = [_clean(line) for line in text.splitlines()]
    starts = [i for i, line in enumerate(lines) if _CAPTION.match(line)]
    tokens = {re.sub(r"[^a-z0-9]", "", word.lower())
              for word in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9._/-]+", question)}
    for start in starts[:3]:
        end = next((n for n in starts if n > start), len(lines))
        first = None
        group, wanted = "", False
        matches = []
        for i in range(start + 1, min(end, start + 100)):
            line = lines[i]
            series = _SERIES.search(line)
            heading = _GROUP.match(line)
            if heading and re.search(r"\d", heading[1]) and re.search("[A-Za-z]", heading[1]):
                # Exclude ordinal column labels such as 1st, 2nd and 3rd.
                if not re.fullmatch(r"\d+(?:st|nd|rd|th)", heading[1], re.I) and (
                        line == heading[1] or (series and len(line[:series.start()].split()) > 1)):
                    group = heading[1]
                    wanted = re.sub(r"[^a-z0-9]", "", group.lower()) in tokens
            if not series:
                continue
            if first is None:
                first = i
            if not wanted or len(line) > 230:
                continue
            label = line[:series.start()].removeprefix(group).strip()
            words = set(re.findall("[a-z0-9]+", label.lower()))
            key = re.sub(r"[^a-z0-9]", "", label.lower())
            if key and (key in tokens or any(len(t) >= 4 and t in key for t in tokens)
                        or any(len(t) >= 3 and t in words for t in tokens)):
                matches.append({"group": group, "row": line})
        if matches:
            header = "\n".join(lines[start:first])[-390:]
            return {"heading_lines": header, "rows": matches[:4]}
    return None


def annotate(index, item, question, originals):
    """At most two physical pages already opened for this query. Never merge editions."""
    for part in item["passages"][:2]:
        if part.get("period_mismatch") or part.get("other_condition"):
            continue
        key = (part["document_id"], part["file_sha256"])
        source, opened = originals[key]
        pages = {p["page"]: opened[p["page"]] for p in item["passages"]
                 if (p["document_id"], p["file_sha256"]) == key}
        page = part["page"]
        if "上表" in pages[page] and (note := _table_note(pages[page], question)):
            part["table_note"] = note
            if note["status"] == "possible_conflict":
                item["possible_value_conflict"] = True
        if not part.get("check_tables"):
            continue
        if not _CAPTION.search(pages[page]):
            continue
        if grouped := _grouped_rows(pages[page], question):
            part["table_rows"] = grouped
        if not any(_statements(pages)):
            continue
        proof = {"source": source, "document_id": key[0], "file_sha256": key[1]}
        try:
            tables = _grids(index, proof, page)
        except (OSError, ValueError, IndexError, ImportError):
            # Keep the existing table review path available, including OCR.
            continue
        for table in tables:
            conflicts = compare(table, question, pages)
            if conflicts:
                part["table_prose_conflicts"] = conflicts
                item["possible_value_conflict"] = True
                break
