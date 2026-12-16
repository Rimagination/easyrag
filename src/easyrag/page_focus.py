"""Locate requested methods and table cells within the papers already retrieved."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

from .index import evidence_result, source_state
from .source_links import question_dois


def _rx(pattern):
    return re.compile(pattern, re.I)


_ASK = _rx(r"多少|多深|多高|多宽|多大|多厚|何时|哪(?:个|种|些|一|年|两|二|三|四|五)|什么|几|如何(?:采|测|布|设)|"
           r"\b(?:what|which|how many|how (?:deep|high|large|wide|thick|often|long)|when)\b")
_METHOD = _rx(r"采样|试样|取样|样本|样品采集|受试者|练习次数|采集|剪取|布设|埋设|安装|铺设|测量|监测|"
              r"sampl(?:e|ed|ing)|samples?|specimen|participants?|study groups?|harvest|mount|install|measure|"
              r"germinat|sensor|radiometer|transect|treatment plots?|experimental plots?")
_PROCEDURE = _rx(r"采[集样]|取样|[布埋]设|安装|铺[在设]|设置|分层|样本|分组|实地|"
                 r"sampl(?:e|ed|es|ing)|specimen|collect|participants?|harvest|mount|install|placed|"
                 r"setat|established|germinat|transect|radiometer")
_SECTION = _rx(r"方法|研究对象|采集|实验设计|设备|methods?|experimental.?design|data.?collection|"
               r"instrumentation|sampling")
_SECONDARY = _rx(r"摘要|引言|文献综述|参考文献|abstract|introduction|references|bibliography")
_CITED = _rx(r"\bet al\.\s*\(?\d{4}\)?|(?:据|根据)[\w]{1,12}(?:等|报道)|previous studies|according to")
_SAMPLING_ACTION = _rx(r"采集|取样|等量样品|采样|sampl|collect|"
                       r"install|mount|measur|record|测定|安装|测量")
_DIGGING = _rx(r"^\s*(?:to\s*(?:dig|excavate)|挖(?:掘|开|出)?(?:剖面|坑))")
_NUMBER = r"\d+(?:[.,]\d+)?"
_LENGTH = rf"{_NUMBER}\s*(?:mm|cm|km|m(?![a-z²2])|毫米|厘米|米)"
_RANGE = rf"{_NUMBER}\s*(?:[-–—~～至]|to)\s*{_LENGTH}"
_RANGE_VALUES = rf"{_NUMBER}\s*[-–—~～至]\s*{_NUMBER}"
_DEPTH_SERIES = _rx(rf"(?:{_RANGE_VALUES}\s*(?:cm|mm|m|厘米|毫米|米)?\s*(?:[,，、]\s*(?:and\s*)?|[和及]|and)\s*)+"
                   rf"{_RANGE}(?:\s*(?:深|分层|deep|layer|depth|levels))?")
_METHOD_SLOTS = {
    "depth": (_rx(r"深度|多深|多厚|分层|\b(?:depths?|deep|thickness|thick|below(?=\s+(?:(?:the|a)\s+)?(?:ground|surface|seabed|water)))\b"),
              _rx(rf"{_RANGE}(?:\s*(?:深|分层|deep|layer|depth))|"
                  rf"(?:深度|深至|埋深|depth(?:of)?|below)\D{{0,18}}{_LENGTH}|"
                  rf"{_LENGTH}\s*(?:深|厚|below|deep|thick|layer|depth)")),
    "diameter": (_rx(r"直径|diameters?"), _rx(rf"(?:直径|diameter|[φøϕ])\D{{0,20}}{_LENGTH}|"
                                          rf"{_LENGTH}\s*(?:直径|(?:in)?diameter)")),
    "height": (_rx(r"多高|高度|heights?|how high|above (?:the )?(?:ground|surface)"),
               _rx(rf"(?:高度|高于|height(?:of)?|mountedat|installedat)\D{{0,18}}{_LENGTH}|"
                   rf"{_LENGTH}\s*(?:高处|高|above|high|height)")),
    "dimensions": (_rx(r"尺寸|多大|规格|面积|占地|宽度|多宽|大小|dimensions?|how large|\bsize\b|area of"),
                   _rx(rf"{_NUMBER}\s*(?:mm|cm|m)?\s*[×x*]\s*{_LENGTH}|{_NUMBER}\s*(?:m[²2]|cm[²2]|平方米|公顷|ha\b)")),
    "count": (_rx(r"多少(?:个|次|组|人|名|株)|几(?:个|次|组|人|名|株|块)|how many|number of (?:samples|plots|participants|replicates)"),
              _rx(rf"{_NUMBER}\s*(?:个|组|次|人|名|株|块|participants?|subplots?|plots?|sites?|sample|replicate|points?)|"
                  r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:groups|participants?|plots?|samples?|replicates?|points?)\b")),
    "time": (_rx(r"何时|什么时间|哪(?:年|月|天|段)|时间|频率|多久|\b(?:when|dates?|frequency|how often|interval)\b"),
             _rx(r"20\d{2}\s*(?:年|[-/])\s*\d{1,2}|\d{1,2}\s*月|\d+\s*(?:min|小时|分钟|days?|h\b)|"
                 r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b")),
    "tool": (_rx(r"什么(?:工具|仪器)|哪种(?:工具|仪器|设备)|\b(?:what|which)\b.{0,24}\b(?:tool|instrument|sampler|device)\b"),
             _rx(r"取芯器|钻具|采样器|气象站|传感器|采集器|天平|辐射仪|分析仪|"
                 r"ring(?:knife|cutter)|auger|corer|shovel|sampler|"
                 r"datalogger|radiometer|anemometer|spectrometer|thermometer|camera")),
}
_TABULAR_INTENT = _rx(r"原表|表中|表里|据表|见表|(?:统计|汇总|结果|特征|配置|参数|数据|数量|对照|比较|"
                       r"结构|概况|指标|来源|清单|方差分析)表|"
                       r"哪.{0,2}表|表\s*[A-Z]?\d+|"
                       r"\b(?:which|what|in|from|according to)\s+(?:(?:the|original)\s+)*table\b|"
                       r"\b(?:in|from|according to|using)\s+the\s+(?:[\w-]+\s+){1,6}(?<!water )table\b|"
                       r"\b(?:summary|characteristics|results|statistics|configuration|specifications|original|"
                       r"diversity|outcomes|participant characteristics)\s+table\b|"
                       r"\btable\s+(?:of\b|[A-Z]?\d+)")
_COLUMN_SLOTS = {
    "height": _rx(r"高度|多高|最高点|最低点|heights?|\bh\s*(?:max|min)\b"),
    "plant_height": _rx(r"株高|草本高度|plant height"),
    "layout": _rx(r"组件排布|组件布置|module.{0,8}(?:layouts?|configurations?|arrangements?)|"
                  r"(?:array|device)\s*(?:layouts?|configurations?|arrangements?)"),
    "width": _rx(r"宽度|widths?"),
    "length": _rx(r"长度|lengths?"),
    "pitch": _rx(r"间距|行距|spacing|pitches?|between[\s-]*row(?:\s*(?:distances?|\([a-z]))"),
    "tilt": _rx(r"倾角|倾斜度|\b(?:tilt(?: angle)?s?|inclination(?: angle)?s?)\b"),
    "farmland_area": _rx(r"农地面积|耕地面积|\b(?:farmland|cropland|cultivated land)\s+area\b"),
    "occupied_area": _rx(r"占地面积|\b(?:occupied|site|park|land footprint)\s+area\b"),
    "recall": _rx(r"回忆正确率|回忆率|\brecall(?: accuracy| score)?\b"),
    "retention": _rx(r"保持率|\bretention(?: rate)?\b"),
    "biomass": _rx(r"生物量|biomass"),
    "organic_carbon": _rx(r"有机碳|\borganic carbon\b"),
    "microbial_biomass_carbon": _rx(r"微生物量碳|\bmicrobial biomass carbon\b|\bMBC\b"),
    "total_carbon": _rx(r"总碳|\btotal carbon\b|\bTC\b"),
    "organic_matter": _rx(r"有机质含量|\borganic matter\b"),
    "richness": _rx(r"丰富度|richness"),
    "shannon": _rx(r"香农(?:指数)?|(?<![a-z])shannon(?![a-z])"),
    "simpson": _rx(r"辛普森(?:指数)?|(?<![a-z])simpson(?![a-z])"),
    "evenness": _rx(r"均匀度|(?<![a-z])(?:evenness|pielou)(?![a-z])"),
    "chlorophyll_a": _rx(r"叶绿素\s*a(?![a-z])|\bchlorophyll\s*a\b"),
    "chlorophyll_b": _rx(r"叶绿素\s*(?:a\s*[、，,和与]\s*)?b(?![a-z])|"
                        r"\bchlorophyll\s*(?:a\s*(?:and|,)\s*)?b\b"),
    "ph": _rx(r"(?<![a-z])pH(?![a-z])"),
    "conductivity": _rx(r"电导率|电导|\b(?:electrical\s+conductivity|EC)\b"),
    "response_time": _rx(r"反应时(?:间)?|\b(?:response|reaction) time\b"),
    "carbon_nitrogen": _rx(r"碳氮比|\bC\s*[:∶/]\s*N\b"),
    "carbon_phosphorus": _rx(r"碳磷比|\bC\s*[:∶/]\s*P\b"),
    "nitrogen_phosphorus": _rx(r"氮磷比|\bN\s*[:∶/]\s*P\b"),
    "bulk_density": _rx(r"容重|\bbulk density\b"),
    "altitude": _rx(r"海拔|\b(?:altitude|elevation)\b"),
    "coordinates": _rx(r"经纬度|地理坐标|经度与纬度|\b(?:coordinates|longitude and latitude|latitude and longitude)\b"),
    "slope_height": _rx(r"斜面高\s*度|\bslop(?:ed|e)(?:\s+surface)?\s+height\b"),
    "ground_clearance": _rx(r"距地面\s*高度|\b(?:height above ground|ground clearance)\b"),
    "density": _rx(r"密度|density"),
    "error": _rx(r"标准误|standard error"),
    "std": _rx(r"标准差|standard deviation|\bstd(?:\b|(?=PAR))"),
    "mean": _rx(r"平均值|均值|\bmean\b|\baverage\b|\bavg(?:\b|(?=PAR))"),
    "variation": _rx(r"变异系数|coeffi\w{1,12}\s*(?:of\s*)?variation|\bCV\b"),
    "count": _rx(r"(?:样本|受试者|样点)数量|几(?:个)?(?:样本|受试者|样点)|"
                 r"(?:how many|number of)\s+(?:\w+\s+){0,2}(?:plots|samples|samples)|"
                 r"(?:plot|sample|participant)\s+count"),
    "importance": _rx(r"重要值|importance[ -]value"),
    "period": _rx(r"年份|时间段|(?:\bwhat years|\bwhich period|\btime period|\byears?\b|\bmonth,? year\b)"),
    "eigenvalue": _rx(r"特征值|\beigenvalues?\b"),
    "contribution": _rx(r"贡献率|\bcontribution (?:ratio|rate|percentage)s?\b"),
    "temperature": _rx(r"温度|temperature"),
    "precipitation": _rx(r"降雨量|降水量|\b(?:precipitation|rainfall)\b"),
    "evapotranspiration": _rx(r"参考蒸散量|蒸散量|\b(?:evapotranspiration|ET\s*ref)\b"),
    "voltage": _rx(r"电压|\bvoltage\b"),
    "current": _rx(r"电流|\b(?:short.circuit current|maximum.power current)\b"),
    "resolution": _rx(r"分辨率|(?:spatial|sensing)\s+resolution"),
    "efficiency": _rx(r"效率|\befficienc(?:y|ies)\b"),
    "paper_count": _rx(r"发文(?:数|量)|\b(?:paper|publication|article)\s+counts?\b"),
    "centrality": _rx(r"中心性|\bcentralit(?:y|ies)\b"),
    "definition": _rx(r"定义|释义|\bdefinitions?\b"),
    "description": _rx(r"描述|\bdescriptions?\b"),
    "weight": _rx(r"权重|\bweights?\b"),
    "reference": _rx(r"参考值|基准值|\breference values?\b|^reference$"),
    "range": _rx(r"取值范围|变化范围|\b(?:value ranges?|tested ranges?|ranges? (?:of values|tested))\b|^range$"),
    "power": _rx(r"功率|rated power|peak power|nominal power|\bpower \["),
}
_TABLE_VALUE = _rx(r"\d|^[A-Za-z]{1,4}$")
_PREFIX = re.compile(r"\b[A-Z][A-Z0-9]{1,10}(?:-[A-Z0-9]{1,10})+\b")
_TIME_GROUP = _rx(r"\b(\d{1,2})(?=\s*(?:-?\s*years?\b|年))")


def _normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _forms(text):
    normalized = _normalize(text)
    return normalized, re.sub(r"\s+", "", normalized)


def _matches(pattern, forms):
    return any(pattern.search(value) for value in forms)


@dataclass
class Request:
    kind: str
    slots: tuple[str, ...]
    queries: tuple[str, ...]
    table: str | None = None
    doi: str | None = None
    depth_count: int = 1


def requested_page(query, variants, table_query=None):
    from .pdf_tables import TABLE_REFERENCE, table_key

    queries = tuple(dict.fromkeys((query, *variants, *((table_query,) if table_query else ()))))
    text = " ".join(queries)
    columns = tuple(key for key, pattern in _COLUMN_SLOTS.items() if pattern.search(text))
    if table_query or _TABULAR_INTENT.search(text) or {"height", "layout"} <= set(columns) and _ASK.search(text):
        label = TABLE_REFERENCE.search(text)
        return Request("table", columns, queries, table_key(label) if label else None)
    params = tuple(key for key, (pattern, _) in _METHOD_SLOTS.items() if pattern.search(text))
    if params and _ASK.search(text) and _METHOD.search(text):
        doi = question_dois(query)
        count = _rx(r"([两二三四五2-5])(?:个|种|层)?(?:深度|分层)|\b(two|three|four|five|[2-5])\s+depths\b").search(text)
        numbers = dict(zip("两二三四五", (2, 2, 3, 4, 5))) | {"two": 2, "three": 3, "four": 4, "five": 5}
        digits = (count[1] or count[2]).casefold() if count else "1"
        return Request("method", params, queries, doi=doi[0] if doi else None,
                       depth_count=int(digits) if digits.isdecimal() else numbers[digits])
    return None


def _query_relevance(request):
    from .retrieval import _language, _query_terms

    vocabularies = [(set(_query_terms(query)), _language(query)) for query in request.queries]

    @lru_cache(maxsize=2048)
    def score(text, language):
        present = set(_query_terms(_normalize(text), 300))
        return max((len(words & present) / max(len(words), 1) for words, lang in vocabularies
                    if language is None or lang == language), default=0.0)

    return score


def _plot_design(text):
    """A locally described plot design can follow unrelated cited prose on a flattened page."""
    size = re.search(r"\b(?:applied to|divided into|established|laid out|set up|allocated to)\s+"
                     r"(?:\d+\s+)?(?P<size>\d+(?:\.\d+)?\s*(?:m2|ha))\s+(?:treatment )?(?:plots|samples)\b", text)
    if size:
        tail = text[size.end():size.end() + 225]
        count = re.search(r"\b(?:total(?: number)? of|in total|yielding)\s+(\d+\s+(?:plots|samples))\b", tail)
        if count and not _CITED.search(tail[:count.start()]):
            return {"dimensions": size["size"], "count": count[1]}
    return None


def _method_witness(row, request, score, language):
    loc = json.loads(row["location"])
    if loc["kind"] != "text" or not row["page"]:
        return None
    quote = row["quote"]
    forms = _forms(quote)
    if set(request.slots) == {"dimensions", "count"} and (design := _plot_design(forms[0])):
        path = " ".join(loc.get("section_path") or [loc.get("section") or ""])
        if not _SECONDARY.search(path):
            return design, score(quote, language) + .18
    if not _matches(_PROCEDURE, forms) or _CITED.search(quote[:110]):
        return None
    found = {}
    for slot in request.slots:
        for text in forms:
            if slot == "tool":
                if tool := _tool_witness(text):
                    found[slot] = tool
                    break
            elif slot == "depth" and request.depth_count > 1:
                series = _DEPTH_SERIES.search(text)
                if series and len(re.findall(_RANGE_VALUES, series[0])) >= request.depth_count:
                    found[slot] = series[0]
                    break
            elif hit := _METHOD_SLOTS[slot][1].search(text):
                found[slot] = hit[0]
                break
    if not found:
        return None
    path = " ".join(loc.get("section_path") or [loc.get("section") or ""])
    in_methods = bool(_SECTION.search(path) or _matches(_SECTION, forms))
    if not in_methods and _SECONDARY.search(path) and not _matches(_METHOD, forms):
        return None
    rel = score(quote, language)
    # A real procedure can appear under the preceding heading when columns or
    # glyph runs were flattened. The operation and parameter still have to agree.
    quality = rel + (0.18 if in_methods else 0) - (0.12 if _SECONDARY.search(path) and not in_methods else 0)
    return found, quality


def _tool_witness(text):
    actions = list(_SAMPLING_ACTION.finditer(text))
    options = []
    for tool in _METHOD_SLOTS["tool"][1].finditer(text):
        suffix = text[tool.end():tool.end() + 30]
        if _DIGGING.search(suffix):
            continue
        nearby = text[max(0, tool.start() - 100):tool.end() + 100]
        depth = _METHOD_SLOTS["depth"][1].search(nearby)
        distance = min((min(abs(tool.start() - action.end()), abs(tool.end() - action.start()))
                        for action in actions), default=101)
        if distance <= 100:
            options.append((distance - 20 * bool(depth), tool.start(), tool[0]))
    return min(options)[2] if options else None


def _year_coverage(parts, request):
    query = " ".join(request.queries)
    years = set(_TIME_GROUP.findall(query))
    # In a list, the unit can be printed only after the last item.
    if years and _rx(r"运行|operat").search(query):
        years |= set(re.findall(r"(?<!\d)(\d{1,2})(?=\s*(?:[、,，]|和|and|及))", query))
    if len(years) < 2:
        return 0
    for row in parts[:100]:
        text = _normalize(row["quote"])
        if not re.search(r"运行|operat", text):
            continue
        if all(re.search(rf"(?<!\d){year}(?!\d)(?=\s*(?:years?|年|[、,，]|and|和))", text) for year in years):
            return 1
    return 0


def _compound_aliases(parts):
    expanded = {}
    for part in parts:
        for line in part["quote"].splitlines()[:32]:
            for match in _PREFIX.finditer(line[:240]):
                tail = line[match.end():]
                if tail.startswith(")"):
                    continue
                tail = tail.lstrip(" ,;:")
                phrase = " ".join(tail.split()[:6])
                if len(phrase) >= 10 and re.match(r"[A-Za-z]+\s", phrase):
                    expanded.setdefault(match[0].casefold(), phrase)
    return expanded


def _table_columns(headers, request):
    if request.slots:
        columns = {slot: [i for i, head in enumerate(headers) if _COLUMN_SLOTS[slot].search(head)]
                   for slot in request.slots}
        return {slot: indices for slot, indices in columns.items() if indices}
    from .retrieval import _query_terms

    terms = set(term for query in request.queries for term in _query_terms(query))
    return {head: [i] for i, head in enumerate(headers) if len(set(_query_terms(head)) & terms) >= 1 and head}


def _named_rows(content, aliases, request):
    reference = " ".join(re.findall(r"[a-z0-9]+", _normalize(" ".join(request.queries))))
    names = set()
    for key, value in aliases.items():
        words = re.findall(r"[a-z0-9]+", _normalize(value))
        if not words or not re.search(rf"(?<![\w-]){re.escape(key)}(?![\w-])", content, re.I):
            continue
        lead = " ".join(words[:min(3, len(words))])
        if lead in reference or re.search(rf"(?<![\w-]){re.escape(key)}(?![\w-])",
                                          " ".join(request.queries), re.I):
            names.add(key)
    return names


def _cells(table, request, aliases, relevance):
    rows, paths = table.get("rows", ()), table.get("column_paths", ())
    header_count = table.get("header_rows") or 1
    if not rows:
        return []
    headers = [" ".join(label["text"] for label in path) or (rows[0][i] or "")
               for i, path in enumerate(paths)] if paths else rows[0]
    columns = _table_columns([header or "" for header in headers], request)
    if not columns or request.slots and set(columns) != set(request.slots):
        return []
    target_columns = sorted({i for indices in columns.values() for i in indices})
    stubs = table.get("row_paths") or []
    named = _named_rows(" ".join(aliases), aliases, request)
    matched_names = set()
    cells = []
    for row_index, row in enumerate(rows[header_count:], header_count):
        labels = stubs[row_index] if row_index < len(stubs) else ()
        leaf = next((part for part in row if part), "")
        label = " ".join(part["text"] for part in labels) or leaf
        alias = leaf.casefold()
        if not label or (alias not in named if named else not relevance(aliases.get(alias, label), None)):
            continue
        values = {column: row[column] for column in target_columns if column < len(row)
                  and row[column] and table["cell_boxes"][row_index][column] and _TABLE_VALUE.search(row[column])}
        if any(not values.keys() & set(indices) for indices in columns.values()):
            continue
        if alias in named:
            matched_names.add(alias)
        for column in target_columns:
            if column in values:
                cells.append({"row": row_index + 1, "column": column + 1,
                              "row_label": leaf if alias in named else label,
                              "column_label": headers[column], "text": values[column],
                              "bbox": table["cell_boxes"][row_index][column]})
    return cells if named <= matched_names else []


def _original_grid(db, paper, page, request, aliases, relevance):
    from .page_evidence import load_page_layer
    from .pdf_tables import extract_page_tables
    import pdfplumber

    doc = db.execute("SELECT path,file_sha256 FROM documents WHERE id=?", (paper,)).fetchone()
    if not doc or not doc["path"] or Path(doc["path"]).suffix.lower() != ".pdf" or source_state(doc) != "same_version":
        return []
    # The live lookup uses self-contained native grids. Continued or OCR-only
    # tables use the existing original-page and cell-reading workflow.
    layer = load_page_layer(db, paper, page)
    if layer and json.loads(layer["payload"]).get("tables"):
        return []
    with pdfplumber.open(doc["path"], pages=[page], unicode_norm="NFKC") as pdf:
        tables = extract_page_tables(pdf.pages[0]) if pdf.pages else []
    found = []
    for table_number, table in enumerate(tables, 1):
        if table.get("continued") or (request.table and table.get("table_key") != request.table):
            continue
        cells = _cells(table, request, aliases, relevance)
        found.extend({**cell, "table_label": table.get("table_label"), "table": table_number}
                     for cell in cells[:12])
    return found


def focus_pages(index, result, request, cap):
    from .pdf_tables import TABLE_REFERENCE, table_key
    from .retrieval import _language
    from .table_retrieval import _indexed_pages, _table_regions

    if request.kind == "table":
        from .table_lookup import focus_indexed_tables

        if focus_indexed_tables(index, result, request, cap):
            return
    documents = result["documents"][:3]
    if not documents:
        return
    relevance = _query_relevance(request)
    ids = [doc["document_id"] for doc in documents]
    matches = {}
    checked = []
    pending_grids = []
    with index.connect() as db:
        by_doc = defaultdict(list)
        for (did, page), rows in _indexed_pages(db, ids).items():
            by_doc[did].append((page, rows))
        for order, doc in enumerate(documents):
            did = doc["document_id"]
            if not by_doc[did]:
                continue
            checked.append(did)
            language = _language(doc["title"])
            title_score = relevance(doc["title"], language)
            all_parts = [row for _, rows in by_doc[did] for row in rows]
            if request.kind == "method":
                preferred = _year_coverage(all_parts, request)
                if request.doi:
                    metadata = doc["evidence"][0].get("metadata") or {}
                    source_doi = json.dumps(metadata, ensure_ascii=False).casefold()
                    preferred += 2 * int(request.doi in source_doi or request.doi.replace("/", "_") in doc["title"].casefold())
                for row in all_parts:
                    witness = _method_witness(row, request, relevance, language)
                    if not witness:
                        continue
                    found, quality = witness
                    # Only a passage containing every requested parameter is
                    # eligible to displace a first result as sufficient.
                    if len(found) != len(request.slots):
                        continue
                    score = preferred, quality + title_score * 0.6 - order * 0.030
                    if did not in matches or score > matches[did][0]:
                        matches[did] = (score, row["id"], found, [])
            else:
                aliases = _compound_aliases(all_parts)
                for page, rows in by_doc[did]:
                    for content, caption, count, structured in _table_regions(rows):
                        if not count and not structured:
                            continue
                        sample = " ".join(row["quote"] for row in rows if any(row["id"] == eid for _, eid in content))
                        headers = sum(bool(_COLUMN_SLOTS[key].search(sample)) for key in request.slots)
                        if request.slots and headers != len(request.slots):
                            continue
                        if request.table and not any((label := TABLE_REFERENCE.search(line)) and
                                                     table_key(label) == request.table for line, _ in caption):
                            continue
                        names = _named_rows(sample, aliases, request)
                        rank = headers + len(names) + relevance(sample, language) + title_score - order * 0.06
                        pending_grids.append((rank, did, page, content[0][1], aliases))
        # Avoid native extraction on a whole shortlisted document. If the most
        # promising grid fails, one other page can still close the evidence gap.
        seen_pages = set()
        for rank, did, page, eid, aliases in sorted(pending_grids, key=lambda item: -item[0]):
            if (did, page) in seen_pages:
                continue
            seen_pages.add((did, page))
            try:
                cells = _original_grid(db, did, page, request, aliases, relevance)
            except (OSError, ValueError):
                cells = []
            if cells:
                matches[did] = ((0, rank), eid, list(request.slots), cells)
                break
            if len(seen_pages) == 2:
                break
        promoted = []
        for doc in documents:
            did = doc["document_id"]
            if did not in matches:
                continue
            rank, eid, slots, cells = matches[did]
            row = db.execute("""
                SELECT e.*,d.title,d.path,d.file_sha256,d.uri,d.source,d.metadata
                FROM evidence e JOIN documents d ON d.id=e.document_id WHERE e.id=?
            """, (eid,)).fetchone()
            if row is None or (request.kind == "method" and source_state(row) != "same_version"):
                continue
            span = evidence_result(row)
            if slots:
                span["matched_parameters"] = slots
            if cells:
                span["table_cells"] = cells
            spans = [span, *(old for old in doc["evidence"] if old["evidence_id"] != eid)]
            doc["evidence"] = spans[:cap]
            promoted.append((rank, did))
    if promoted:
        order = {did: position for position, (_, did) in enumerate(sorted(promoted, reverse=True))}
        result["documents"][:len(documents)] = sorted(
            documents, key=lambda doc: order.get(doc["document_id"], len(order)),
        )
    result["evidence_follow_up"] = {
        "kind": request.kind,
        "requested": list(request.slots),
        "checked": len(checked),
        "complete": bool(promoted),
        "original_grids_checked": len(seen_pages),
    }
