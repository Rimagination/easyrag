"""Track the requested entity × measure cells separately for each original table."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import unicodedata
import re

from .page_focus import Request, _COLUMN_SLOTS, _normalize


_ASK_SECTION = re.compile(r"(?:原?表(?:格)?(?:\s*[A-Z]?\d+(?:[.－-]\d+)*)?(?:\s*[（(](?:含)?续表?[）)])?\s*[中里内]|(?:按|据|根据)[^。？?，,]{1,26}表[，,：:]|"
                          r"^(?:in|from|according to)\b[^,]*,(?=\s*(?:what|which|how)\b))[，,：:\s]*", re.I)
_SITE_CODE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Z0-9]{1,9}[-&][A-Z0-9-]{1,11}|"
                        r"[A-Za-z]{2,8}_[A-Za-z0-9]{2,9}|[A-Z]{1,4}\d{1,4}|"
                        r"\d{1,4}[A-Z]{1,4})(?![A-Za-z0-9])")
_SHORT_PAIR = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2,5})\s*(?:and|与|和|、|及)\s*"
                         r"([A-Z]{2,5})(?![A-Za-z0-9])")
_NAMED_UNIT = re.compile(r"(?:区域[内外]\s*)?[一二三四五六七八九十\d]{1,3}\s*号(?:样本|班级|样点|站点|组|站)")
_NAMED_PAIR = re.compile(r"\b(?:at|for|between)\s+([A-Z][a-z]+)\s+(?:and|versus)\s+([A-Z][a-z]+)"
                         r"(?=\s*(?:[?.;,]|$)|\s+(?:sites|stations|respectively)\b)")
_BINOMIAL_PAIR = re.compile(r"\b([A-Z][a-z]{2,} [a-z]{3,})\s+(?:and|versus)\s+([A-Z][a-z]{2,} [a-z]{3,})\b")
_PROPER_NAME = r"[A-Z][a-z]+(?:\s+(?:(?:of|the|for|de|van)\s+)?[A-Z][a-z]+){0,5}"
_PROPER_PAIR = re.compile(rf"\b({_PROPER_NAME})\s+(?:and|versus|与|和)\s+({_PROPER_NAME})\b")
_HAN_PART = r"(?:(?![在的和与及])[\u3400-\u9fff]){2,18}?"
_HAN_PAIR = re.compile(rf"^({_HAN_PART})(?:和|与|及|、)({_HAN_PART})(?:的|在)")
_HAN_FIELD_PAIR = re.compile(rf"^({_HAN_PART})(?:和|与|及|、)({_HAN_PART})(?:分别|各(?:是|为|有|自)|是多少|是几)")
_EN_FIELDS = (
    re.compile(r"\bwhat\s+(?:are|were|is|was)\s+the\s+([^?.,;]{2,64}?)\s*(?:entries\s+)?for\s+([^?.,;]+)", re.I),
    re.compile(r"\bwhat\s+([^?.,;]{2,46}?)\s+(?:does|did)\s+(?:it|the table)\s+(?:list|give|report)\s+for\s+([^?.,;]+)", re.I),
)
_EN_ENTITY_PAIR = re.compile(r"^([\w /%()-]{1,42}?)\s+and\s+([\w /%()-]{1,42}?)\s*$", re.I)
_YEAR_OUTPUT = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*年?(?:的)?(?:总量|产量|数值|值|\s+(?:generation|yield|value))")
_LOCAL_SCOPE = re.compile(r"(?:只看|仅看|只查|仅限于?|只在)\s*([^，,；;。]{2,28})[，,；;]")
_AGE = re.compile(r"(?<!\d)(\d{1,2})\s*(?:年(?!代)|years?\b)", re.I)
_F_VALUE = re.compile(r"\bF\s*(?:值|[- ]?values?)", re.I)
_EFFECTS = {"season": re.compile(r"季节|\bseason\b", re.I), "treatment": re.compile(r"处理|\btreatment\b", re.I)}
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_MONTH_LABEL = re.compile(r"(?<!\d)(1[0-2]|[1-9])\s*月")
_DAY_LABEL = re.compile(r"(?<!\d)(1[0-2]|[1-9])\s*月\s*(3[01]|[12]\d|[1-9])\s*[日号]")
_PLURAL_LOOKUP = re.compile(r"分别|各(?:是|为|有|自)|respectively|\bboth\b", re.I)
_METRIC_MODIFIER = re.compile(r"年均|平均|均值|平均值|\bmean\b|\baverage\b", re.I)
_COLUMN_UNITS = re.compile(r"^(?:\s*[-–—/]\s*|\s*N/?A\s*|\s*ND\s*)$", re.I)
_JOINED_YEARS = re.compile(r"^(?:19|20)\d{2}\s+(?:19|20)\d{2}(?:\s|$)")
_JOINED_RESOLUTIONS = re.compile(r"^\s*\d+(?:[.]\d+)?\s*(?:km|m|米|千米)\s+\d", re.I)
_DEPTH_BAND = re.compile(r"(?<!\d)(\d+)\s*[-–—~～至]\s*(\d+)\s*(?:cm|厘米)", re.I)
_PRINTED_BAND = re.compile(r"(?<!\d)(\d+)\s*[-–—~～至]\s*(\d+)(?!\d)")
_ROLES = {
    "control": re.compile(r"对照|\bcontrol\b|\bCK\b", re.I),
    "experimental": re.compile(r"实验组|干预组|\b(?:experimental|intervention) group\b", re.I),
    "baseline": re.compile(r"基线|前测|\b(?:baseline|pretest)\b", re.I),
    "followup": re.compile(r"后测|随访|\b(?:posttest|follow[- ]?up)\b", re.I),
    "grazing_excluded": re.compile(r"禁牧(?:区)?|\bgrazing[- ]excluded\b", re.I),
    "grazed": re.compile(r"放牧区|\bgrazed\b", re.I),
}
_MEASURE_CODES = {"AVG", "SD", "SE", "SEM", "CI", "RT", "CV", "PH"}
_AXIS_LABEL = r'\s*(?:「[^」]{1,90}」|“[^”]{1,90}”|"[^"]{1,90}")'
_AXIS_LIST = rf'{_AXIS_LABEL}(?:(?:\s*(?:[、，,]|和|与|及|and)\s*){_AXIS_LABEL})*'
_AXIS_PART = {
    name: re.compile(rf'{prefix}\s*[:：]?({_AXIS_LIST})', re.I)
    for name, prefix in (("row", r"(?:表?行|\brows?\b)"), ("column", r"(?:表?列|\bcolumns?\b)"))
}
_QUOTED = re.compile(_AXIS_LABEL)
_PATH_SEPARATOR = re.compile(r"\s+>\s+|\s*[›→]\s*")
_PAIR_JOIN = r"\s*(?:和|与|及|、)\s*"
_TIMES_FACTORS = re.compile(
    rf"^({_HAN_PART}){_PAIR_JOIN}({_HAN_PART})(?:对|在)\s*"
    rf"({_HAN_PART}){_PAIR_JOIN}({_HAN_PART})\s*的\s*([FP])\s*(?:值|统计量)(?=各|分别|是)", re.I,
)
_TREATMENT_MEASURES = re.compile(
    rf"^({_HAN_PART}){_PAIR_JOIN}({_HAN_PART})在\s*"
    rf"([^。？！,，]{{2,24}}?){_PAIR_JOIN}([^。？！,，]{{2,24}}?)(?:处理|组)?的"
    rf"({_HAN_PART})(?=各|分别|是)"
)
_ROW_FIELDS = re.compile(
    rf"^({_HAN_PART})(?:案例|班级|站点|处理)的"
    rf"({_HAN_PART}){_PAIR_JOIN}({_HAN_PART})(?=各|分别|是)"
)
_PAIR_VALUE = re.compile(
    rf"^({_HAN_PART}){_PAIR_JOIN}({_HAN_PART})(?:分别|各)(?:值多少(?:元|万元)|价值是多少|价值多少)"
)
_AXIS_TEXT = r"(?:[^。？?、，,]|(?<=\d)[,，](?=\d)|(?<=[A-Z])、(?=[A-Z]))"
_NATURAL_CROSS = re.compile(
    rf"^({_AXIS_TEXT}{{1,72}}?){_PAIR_JOIN}({_AXIS_TEXT}{{1,72}}?)的"
    rf"({_AXIS_TEXT}{{1,65}}?){_PAIR_JOIN}({_AXIS_TEXT}{{1,65}}?)"
    r"(?:分别|各自?)?(?:是多?少|是什么|为多少)[？?。]?$",
)
_EN_REPORTED_VALUE = re.compile(
    r"\bwhat\s+([\w -]{2,55}?)\s+is\s+(?:reported|listed|given)\s+for\s+([\w&' /()-]{2,70})[?]?$",
    re.I,
)
_EN_CONTINUED_COLUMN = re.compile(
    r"\b(?:in|from|under)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9 /-]{1,45})\s+column\s+for\s+"
    r"([^,?]{2,75}?\s*\((?:19|20)\d\d[a-z]?\))", re.I)
_ROW_FRAGMENT = re.compile(r"\b(?:carried over|next page|printed continuation)\b", re.I)
_EN_PAIRED_STATS = re.compile(
    r"\bfor\s+([A-Za-z][A-Za-z -]{1,25}?)\s+and\s+([A-Za-z][A-Za-z -]{1,25}?),\s*"
    r"what\s+are\s+the\s+(percentages|absolute values)\s+in\s+the\s+(min|max|mean)\s+subcolumns?\s+for\s+"
    r"([A-Za-z][A-Za-z -]{2,42}?)\s+and\s+([A-Za-z][A-Za-z -]{2,42})\s*\?",
    re.I)
_NAMED_COLUMN_QUALIFIER = re.compile(r"^(?:最大|最小|最高|最低|主观|客观|综合|调整后|校正后|初始|累计|手动|自动)")
_CATEGORY_AND_VALUE = re.compile(
    rf"^({_HAN_PART}){_PAIR_JOIN}({_HAN_PART})(?:分别|各)是什么({_HAN_PART})[，,]\s*"
    rf"({_HAN_PART})(?:各|分别)(?:是|为)多少[？?。]?$"
)
_SOURCE_NOT_REPORTED = re.compile(r"^(?:未提供|未报告|未测定)?\s*(?:not supplied|not reported|not measured)$|"
                                  r"^(?:未提供|未报告|未测定)$", re.I)
_NATURAL_GROUPS = re.compile(
    rf"^([A-Za-z0-9_-]+){_PAIR_JOIN}([A-Za-z0-9_-]+)\s*在"
    rf"([\u3400-\u9fff]{{2,16}}?){_PAIR_JOIN}([\u3400-\u9fff]{{2,16}}?)"
    rf"\s*(?:与|的)\s*(酶\s*[CN]\s*[:∶/]\s*[NP])(?=\s*(?:的|分别|各|比))", re.I,
)
_COMPARISON_FIELDS = re.compile(
    rf"^([\u3400-\u9fffA-Za-z\d-]{{2,18}}?){_PAIR_JOIN}([\u3400-\u9fffA-Za-z\d-]{{2,18}}?)"
    rf"\s*的([\u3400-\u9fffA-Za-z\d ]{{2,18}}?){_PAIR_JOIN}([\u3400-\u9fffA-Za-z\d ]{{1,18}}?)"
    r"(?=各(?:是|为)|分别|是多少)"
)
_IMPORTANCE_POSITIONS = re.compile(r"在\s*([^和与及、的，,]{2,12}?)"
                                   rf"{_PAIR_JOIN}([^和与及、的，,]{2,12}?)"
                                   r"\s*的(?:物种)?重要值")


@dataclass(frozen=True)
class QueryPlan:
    request: Request
    metrics: tuple[str, ...]
    entities: tuple[str, ...]
    minimum_entities: int
    months: tuple[str, ...] = ()
    scoped_measure: str | None = None
    qualifiers: tuple[str, ...] = ()
    dates: tuple[tuple[str, str], ...] = ()
    exact_axes: bool = False
    continuation_fragment: bool = False


@dataclass
class Coverage:
    expected: tuple[tuple[str, str], ...]
    cells: dict[tuple[str, str], dict]
    explicit: bool
    caption_score: float

    @property
    def missing(self):
        return [item for item in self.expected if item not in self.cells]

    @property
    def complete(self):
        return bool(self.expected) and not self.missing

    @property
    def fraction(self):
        return len(self.cells) / max(1, len(self.expected))

    @property
    def score(self):
        return self.complete, self.fraction, len(self.cells), self.caption_score


def _named_axes(request, entities, metrics):
    return QueryPlan(replace(request, slots=metrics), metrics, entities, len(entities), exact_axes=True)


def table_plan(request):
    for wording in request.queries:
        row, column = (_AXIS_PART[axis].search(wording) for axis in ("row", "column"))
        if row and column:
            entities = tuple(dict.fromkeys((label.strip()[1:-1] for label in _QUOTED.findall(row[1]))))
            metrics = tuple(dict.fromkeys((label.strip()[1:-1] for label in _QUOTED.findall(column[1]))))
            return _named_axes(request, entities, metrics)
    question = " ".join(request.queries)
    if request.table and _ROW_FRAGMENT.search(question) and (phrase := _EN_CONTINUED_COLUMN.search(question)):
        metric, entity = (part.strip() for part in phrase.groups())
        return replace(_named_axes(request, (entity,), (metric,)), continuation_fragment=True)
    if request.table and (phrase := _EN_PAIRED_STATS.search(question)):
        left, right, units, statistic, first, second = phrase.groups()
        qualifier = "percentage" if units.casefold() == "percentages" else "absolute"
        return _named_axes(request, (left, right), tuple(
            f"{group} › {statistic} ({qualifier})" for group in (first, second)
        ))
    asks = []
    for wording in request.queries:
        anchors = list(_ASK_SECTION.finditer(wording))
        asks.append(wording[anchors[-1].end():] if anchors and len(wording) - anchors[-1].end() >= 7 else wording)
    scopes = [_LOCAL_SCOPE.search(wording) for wording in asks]
    scope = next((match[1].strip() for match in scopes if match), "")
    asks = [_LOCAL_SCOPE.sub("", wording) for wording in asks] if scope else asks
    for wording in asks:
        if cross := _NATURAL_CROSS.fullmatch(wording.strip()):
            row_a, row_b, col_a, col_b = (part.strip() for part in cross.groups())
            if all(_NAMED_COLUMN_QUALIFIER.match(column) for column in (col_a, col_b)):
                return _named_axes(request, (row_a, row_b), (col_a, col_b))
            if all("的" in column for column in (col_a, col_b)):
                return _named_axes(request, (row_a, row_b), tuple(
                    " › ".join(part.strip() for part in column.split("的")) for column in (col_a, col_b)
                ))
            if all(re.fullmatch(r"[A-Za-z][A-Za-z0-9 /%()_-]{1,49}", label)
                   for label in (row_a, row_b, col_a, col_b)):
                return _named_axes(request, (row_a, row_b), (col_a, col_b))
        if fields := _CATEGORY_AND_VALUE.fullmatch(wording.strip()):
            row_a, row_b, col_a, col_b = fields.groups()
            return _named_axes(request, (row_a, row_b), (col_a, col_b))
        if factors := _TIMES_FACTORS.match(wording):
            left, right, first, second, statistic = factors.groups()
            return _named_axes(request, (left, right), (f"{first} › {statistic}", f"{second} › {statistic}"))
        if treatments := _TREATMENT_MEASURES.match(wording):
            left, right, first, second, metric = treatments.groups()
            # Printed experiment tables commonly put the measure above the treatment columns.
            return _named_axes(request, (left, right), (f"{metric} › {first}", f"{metric} › {second}"))
        if fields := _ROW_FIELDS.match(wording):
            row, first, second = fields.groups()
            return _named_axes(request, (row,), (first, second))
        if monetary := _PAIR_VALUE.match(wording):
            return _named_axes(request, monetary.groups(), ("价值",))
        if groups := _NATURAL_GROUPS.match(wording):
            left, right, first, second, leaf = groups.groups()
            return _named_axes(request, (left, right), (f"{first} › {leaf}", f"{second} › {leaf}"))
        if (cross := _NATURAL_CROSS.fullmatch(wording.strip())) and request.table:
            row_a, row_b, col_a, col_b = (part.strip() for part in cross.groups())
            return _named_axes(request, (row_a, row_b), (col_a, col_b))
        if (field := _EN_REPORTED_VALUE.search(wording.strip())) and request.table:
            metric, entity = field.groups()
            metric = re.sub(r"^(?:percentage|percent|proportion) of ", "", metric, flags=re.I)
            return _named_axes(request, (entity.strip(),), (metric.strip(),))
    ask = " ".join(asks)
    named_pair = next(((wording, match) for wording in asks if (match := _HAN_PAIR.search(wording))), None)
    metrics = tuple(key for key, alias in _COLUMN_SLOTS.items() if alias.search(ask))
    if len(metrics) < 2:
        metrics = request.slots
    year_outputs = tuple(dict.fromkeys(_YEAR_OUTPUT.findall(ask)))
    scope_ages = tuple(dict.fromkeys(_AGE.findall(scope)))
    if scope_ages and len(metrics) >= 3:
        metrics = tuple(metric for metric in metrics if metric != "period")
    explicit_year_summary = year_outputs and "mean" in metrics and "period" in metrics
    if explicit_year_summary:
        metrics = (*year_outputs, "mean")
    if not explicit_year_summary and "mean" in metrics and set(metrics) - {"mean", "std", "error", "variation"}:
        # E.g. mean temperature and mean pH ask for two measures, not a third
        # independent "mean" column.
        metrics = tuple(slot for slot in metrics if slot != "mean")
    if "plant_height" in metrics and "height" in metrics and not _COLUMN_SLOTS["height"].search(
        _COLUMN_SLOTS["plant_height"].sub("", ask)
    ):
        metrics = tuple(slot for slot in metrics if slot != "height")
    if {"slope_height", "ground_clearance"} <= set(metrics):
        metrics = tuple(slot for slot in metrics if slot != "height")
    if {"reference", "range"} <= set(metrics):
        # The dimensions being varied identify rows in a sensitivity table;
        # the requested outputs are their nominal values and tested ranges.
        metrics = tuple(slot for slot in metrics if slot in {"reference", "range"})
    effects = tuple(name for name, spelling in _EFFECTS.items() if spelling.search(ask)) if _F_VALUE.search(ask) else ()
    if len(effects) == 2:
        metrics = effects
    literal = ()
    english_entities = ()
    scoped_measure = None
    if len(metrics) < 2:
        if named_pair and (comparison := _COMPARISON_FIELDS.match(named_pair[0])):
            first, second, col_a, col_b = (part.strip().removesuffix("值") if i > 1 and part.strip() in {"P值", "F值"}
                                           else part.strip() for i, part in enumerate(comparison.groups()))
            return _named_axes(request, (first, second), (col_a, col_b))
        code_pair = _SHORT_PAIR.search(ask) if named_pair and "importance" in metrics else None
        if code_pair:
            return _named_axes(request, named_pair[1].groups(), code_pair.groups())
        if "importance" in metrics and (positions := _IMPORTANCE_POSITIONS.search(ask)):
            entity_pair = named_pair or next(((part, match) for part in re.split(r"[,，]", ask)
                                              if (match := _HAN_PAIR.search(part.strip()))), None)
            if entity_pair:
                return _named_axes(request, entity_pair[1].groups(), positions.groups())
        if named_pair and (fields := _HAN_FIELD_PAIR.search(named_pair[0][named_pair[1].end():])):
            literal = fields.groups()
        elif scope and len(metrics) == 1 and (pair := _SHORT_PAIR.search(ask)):
            literal, scoped_measure = pair.groups(), metrics[0]
        else:
            literal = next((pair for pair in _SHORT_PAIR.findall(ask)
                            if all(len(code) >= 3 and code not in _MEASURE_CODES for code in pair)), ())
            if not (_SITE_CODE.search(ask) or re.search(r"指标|准则|columns?|criteria|metrics?", ask, re.I)):
                literal = ()
            if not literal:
                for wording in asks:
                    specified = next((match for pattern in _EN_FIELDS if (match := pattern.search(wording))), None)
                    if not specified or not (pair := _EN_ENTITY_PAIR.fullmatch(specified[2].strip())):
                        continue
                    labels = tuple(re.split(r"\s+and\s+", re.sub(r"\s+entries$", "", specified[1].strip(), flags=re.I), flags=re.I))
                    if any(len(label.split()) > 5 or re.fullmatch(r"(?:value|results?|amount|number)s?", label, re.I)
                           for label in labels):
                        continue
                    literal = tuple(next((key for key in metrics if _COLUMN_SLOTS.get(key) and
                                          _COLUMN_SLOTS[key].search(label)), label) for label in labels)
                    english_entities = pair.groups()
                    break
        if literal:
            metrics = literal
    entities = list(dict.fromkeys([*_NAMED_UNIT.findall(ask), *_SITE_CODE.findall(ask)]))
    # Chemistry, units and common feature names are measures, not site IDs.
    entities = [value for value in entities if value not in literal and not re.fullmatch(
        r"(?:CO2|N2O|CH4|NDVI|EVI|F-?VALUE|PM2|CM2|KM2|TABLE-?\d+)", value, re.I)]
    if english_entities:
        entities = list(english_entities)
    if not entities and named_pair and (explicit_year_summary or scoped_measure or any(re.search(r"[\u3400-\u9fff]", field) for field in literal)):
        entities = list(named_pair[1].groups())
    if not entities:
        entities = list(dict.fromkeys(code for pair in _SHORT_PAIR.findall(ask) for code in pair
                                     if code not in _MEASURE_CODES and code not in literal))
    ages = list(dict.fromkeys(_AGE.findall(ask)))
    if not entities and len(ages) > 1 and re.search(r"建成|年限|construction|\bages?\b", ask, re.I):
        metrics = tuple(metric for metric in metrics if metric != "period")
        entities = ages
    years = list(dict.fromkeys(_YEAR.findall(ask)))
    if not entities and len(years) > 1:
        entities = years
    if not entities and (pair := _NAMED_PAIR.search(ask)):
        entities = list(pair.groups())
    if not entities:
        roles = [role for role, spelling in _ROLES.items() if spelling.search(ask + " " + scope)]
        if roles:
            entities = roles
        elif pair := _BINOMIAL_PAIR.search(ask):
            entities = list(pair.groups())
        elif pair := _PROPER_PAIR.search(ask):
            entities = list(pair.groups())
        elif named_pair:
            entities = list(named_pair[1].groups())
    if len(metrics) < 2 and not (literal and english_entities):
        for wording in asks:
            if cross := _NATURAL_CROSS.fullmatch(wording.strip()):
                row_a, row_b, col_a, col_b = (part.strip() for part in cross.groups())
                if "的" in col_a and "的" in col_b:
                    return _named_axes(request, (row_a, row_b), (col_a.replace("的", " › "), col_b.replace("的", " › ")))
        return None
    months = tuple(dict.fromkeys(_MONTH_LABEL.findall(ask)))
    qualifiers = scope_ages or tuple(re.findall(r"[\u3400-\u9fff]{2,}|[A-Z]{2,}(?:[-_][A-Z0-9]+)*", scope))
    if scope and not qualifiers:
        qualifiers = (scope,)
    if scope and not scope_ages:
        qualifiers = (*qualifiers, *(role for role, spelling in _ROLES.items() if spelling.search(scope)))
    return QueryPlan(replace(request, slots=metrics), metrics, tuple(entities),
                     2 if _PLURAL_LOOKUP.search(question) and len(entities) != 1 else 1, months,
                     scoped_measure, qualifiers, tuple(dict.fromkeys(_DAY_LABEL.findall(ask))))


def _entity_has(label, entity):
    if entity in _ROLES:
        return bool(_ROLES[entity].search(label))
    if entity.isdecimal() and len(entity) <= 2:
        return re.fullmatch(rf"\s*{entity}\s*(?:年|years?)?\s*", label, re.I) is not None
    if match := re.fullmatch(r"([A-Za-z]{1,5})(\d{1,3})", entity):
        return bool(re.search(rf"(?<![A-Za-z0-9]){match[1]}\s*{match[2]}(?![A-Za-z0-9])", label, re.I))
    if re.fullmatch(r"[A-Za-z0-9_&-]+", entity):
        return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(entity)}(?![A-Za-z0-9])", label, re.I))
    return re.sub(r"\s+", "", _normalize(entity)) in re.sub(r"\s+", "", _normalize(label))


def _entity_targets(paths, plan, aliases, relevance):
    from .table_lookup import _axis_groups, _label_text

    depth = set(_DEPTH_BAND.findall(" ".join(plan.request.queries)))
    if depth and any(depth & set(_PRINTED_BAND.findall(_label_text(path))) for path in paths.values()):
        paths = {i: path for i, path in paths.items() if depth & set(_PRINTED_BAND.findall(_label_text(path)))}
    if plan.entities:
        targets = []
        context = re.sub(r"\s+", "", _normalize(" ".join(plan.request.queries)))
        for entity in plan.entities:
            options = {i: path for i, path in paths.items() if _entity_has(_label_text(path), entity)}
            qualifications = {
                i: len([part for part in path if len(part["text"].strip()) >= 2
                        and not _entity_has(part["text"], entity)
                        and re.sub(r"\s+", "", _normalize(part["text"])) in context])
                for i, path in options.items()
            }
            best = max(qualifications.values(), default=0)
            targets.append((entity, {i for i, strength in qualifications.items() if strength == best}))
        return targets
    groups = _axis_groups(paths, plan.request.queries, aliases)
    if not groups and paths:
        # An implicit single group needs visible wording on at least one label.
        choices = sorted(paths, key=lambda i: relevance(_label_text(paths[i]), None), reverse=True)
        if relevance(_label_text(paths[choices[0]]), None) > 0:
            groups = [{choices[0]}]
    targets = []
    for group in groups:
        picked = sorted(group, key=lambda i: (-relevance(_label_text(paths[i]), None), i))[0]
        targets.append((_label_text(paths[picked]), group))
    return targets


def _literal_header(metric, text):
    wanted = re.sub(r"\s+", "", _normalize(metric))
    printed = re.sub(r"\s+", "", _normalize(text))
    if re.fullmatch(re.escape(wanted) + r"(?:年|[/（(].*)?", printed):
        return True
    if re.fullmatch(r"[\u3400-\u9fff]+", wanted):
        labeled = re.fullmatch(r"([\u3400-\u9fff][\u3400-\u9fff ]*)\s+[A-Z][A-Z0-9_-]{1,5}(?:\s+权重)?", text.strip())
        if labeled and re.sub(r"\s+", "", _normalize(labeled[1])) == wanted:
            return True
    han = r"[\u3400-\u9fff]+"
    if re.search(r"[a-z]", wanted) and not re.search(han, wanted):
        return re.fullmatch(rf"(?:{han})?{re.escape(wanted)}(?:{han})?", printed) is not None
    return False


def _axis_path_score(wanted, path):
    return _axis_text_score(wanted, tuple(part["text"] for part in path))


_AXIS_DASHES = str.maketrans(dict.fromkeys("‐‑‒–—−", "-"))


@lru_cache(maxsize=8192)
def _axis_text_score(wanted, texts):
    labels = [re.sub(r"\((?:°c){2,}\)", "(°c)", _normalize(text)).translate(_AXIS_DASHES) for text in texts]
    case_sensitive = [re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).translate(_AXIS_DASHES) for text in texts]
    pieces = [piece.strip() for piece in _PATH_SEPARATOR.split(wanted)]
    states = {0: 0}
    for raw in pieces:
        piece = re.sub(r"^([fp])值$", r"\1", raw, flags=re.I).translate(_AXIS_DASHES)
        token = re.sub(r"\s+", "", _normalize(piece)).casefold()
        displayed = re.sub(r"\s+", "", unicodedata.normalize("NFKC", piece))
        words = r"\s+".join(re.escape(word) for word in _normalize(piece).casefold().split())
        role = next((pattern for pattern in _ROLES.values() if pattern.search(piece)), None)
        next_states = {}
        for i, label in enumerate(labels):
            best = max((score for end, score in states.items() if end <= i), default=-1)
            if not token or best < 0:
                continue
            normalized = re.sub(r"^([fp])值$", r"\1", re.sub(r"\s+", "", label), flags=re.I)
            bilingual = re.fullmatch(r"([\u3400-\u9fff][\u3400-\u9fff ]*)\s+[a-z][a-z -]{1,45}", label)
            if token == normalized:
                strength = 5 if displayed == case_sensitive[i] else 4
            elif bilingual and token == bilingual[1].replace(" ", ""):
                strength = 4
            elif re.search(r"[\w)]\s*[*×]\s*[\w(]", label) and not re.search(r"[*×]", piece):
                continue
            elif token in {"f", "p"} or token == "价值":
                continue
            elif _literal_header(piece, label):
                strength = 3
            elif (len(token) > 1 and re.search(r"[\u3400-\u9fff]", token) and normalized.startswith(token)
                  or len(token) > 2 and re.search(rf"(?<![a-z0-9]){words}(?![a-z0-9])", label)):
                strength = 2
            elif role and role.search(label):
                strength = 1
            elif len(token) >= 3 and re.search(r"[\u3400-\u9fff]", token) and token in normalized:
                strength = 1
            else:
                continue
            next_states[i + 1] = best + strength
        states = next_states
    return max(states.values(), default=0)


def _axis_path_matches(wanted, path):
    return bool(_axis_path_score(wanted, path))


def _explicit_row_positions(grid, plan, columns):
    start = grid["header_rows"]
    value_columns = {i for i, path in columns.items() if any(_axis_path_matches(metric, path) for metric in plan.metrics)}
    stub_end = min(value_columns, default=0)
    if grid.get("source") != "pdf-printed-row-and-column-rules":
        stub_end = min(stub_end, 3)
    result = {name: [] for name in plan.entities}
    expected = {name: tuple(re.sub(r"\s+", "", _normalize(part)) for part in _PATH_SEPARATOR.split(name))
                for name in plan.entities}
    for i in range(start, len(grid["rows"])):
        if (i in grid.get("fragment_rows", ())) != plan.continuation_fragment:
            continue
        path = grid["row_paths"][i]
        actual = tuple(re.sub(r"\s+", "", _normalize(label["text"])) for label in path)
        row = grid["rows"][i]
        printed_stubs = [{"text": text, "bbox": grid["cell_boxes"][i][j]} for j, text in enumerate(row[:stub_end])
                         if text and grid["cell_boxes"][i][j]]
        for name in plan.entities:
            alternatives = [(score, labels) for labels in (path, printed_stubs)
                            if (score := _axis_path_score(name, labels))]
            if alternatives:
                score, labels = max(alternatives, key=lambda item: item[0])
                result[name].append((score * 2 + (expected[name] == actual), (i, labels)))
    return {name: _best_positions(options) for name, options in result.items()}


def _best_positions(options):
    best = max((score for score, _ in options), default=0)
    return [item for score, item in options if score == best]


def _cell(grid, row, column, metric, matched=None, row_path=None):
    from .page_evidence import printed_column_path

    rows = grid["rows"]
    if row >= len(rows) or column >= len(rows[row]):
        return None
    value = rows[row][column]
    bbox = grid["cell_boxes"][row][column]
    if not value or not bbox or _COLUMN_UNITS.fullmatch(value):
        return None
    if ((metric == "period" and _JOINED_YEARS.search(value))
            or (metric == "resolution" and _JOINED_RESOLUTIONS.search(value))):
        return None
    row_path = grid["row_paths"][row] if row_path is None else row_path
    column_path = printed_column_path(grid, row, column)
    if not row_path or not column_path:
        return None
    result = {"row": row + 1, "column": column + 1, "text": value, "bbox": bbox,
              "row_label_path": row_path, "column_label_path": column_path,
              "row_label": " ".join(label["text"] for label in row_path),
              "column_label": " ".join(label["text"] for label in column_path),
              "metric": metric}
    if _SOURCE_NOT_REPORTED.fullmatch(" ".join(value.split())):
        result["source_not_reported"] = True
    if matched is not None:
        result["matched_values"] = {metric: matched}
    return result


def _fill_orientation(grid, plan, metric_paths, entity_paths, aliases, relevance, transpose):
    from .table_lookup import _GENERIC_VALUE, _NUMBER_FIELD, _header_matches, _label_text

    question = " ".join(plan.request.queries)
    required_depth = set(_DEPTH_BAND.findall(question))
    targets = _entity_targets(entity_paths, plan, aliases, relevance)
    if not targets and not plan.entities and len(entity_paths) == 1:
        column, path = next(iter(entity_paths.items()))
        if _GENERIC_VALUE.fullmatch(_label_text(path)) or grid.get("key_value_table"):
            targets = [(_label_text(path), {column})]
    if len(targets) < plan.minimum_entities:
        return None
    names = [entity for entity, _ in targets]
    if len(names) != len(set(names)):
        return None
    present = [(entity, indexes) for entity, indexes in targets if indexes]
    if not present:
        return None
    positions = {metric: [] for metric in plan.metrics}
    for number, path in metric_paths.items():
        label = re.sub(r"(?:ffi){2,}", "ffi", _label_text(path), flags=re.I)
        if plan.scoped_measure and not _COLUMN_SLOTS[plan.scoped_measure].search(grid.get("caption", "") + " " + label):
            continue
        matches = _header_matches(label, plan.request, question)
        for metric in plan.metrics:
            if metric in _EFFECTS and _EFFECTS[metric].search(label) and sum(
                bool(pattern.search(label)) for pattern in _EFFECTS.values()
            ) == 1:
                matches.add(metric)
            elif metric not in _COLUMN_SLOTS and metric not in _EFFECTS and _literal_header(metric, path[-1]["text"]):
                matches.add(metric)
        if "paper_count" in plan.metrics and re.fullmatch(r"(?:publication )?count", label, re.I):
            matches.add("paper_count")
        if "evapotranspiration" in matches and re.search(r"minus|deficit|−|\bET\s*ref\s*-", label, re.I):
            matches.remove("evapotranspiration")
        for metric in matches:
            positions[metric].append((number, label))
    if not any(positions.values()) and not any(metric in _NUMBER_FIELD for metric in plan.metrics):
        return None
    periods = plan.months or (None,)

    def cell_key(name, metric, month):
        return (f"{name} · {month}月" if month else name), metric

    def qualifies(cell, month):
        labels = [part["text"] for part in (*cell["row_label_path"], *cell["column_label_path"])]
        path = " ".join(labels)
        dates = [date for date in plan.dates if date[0] == month]
        return ((not required_depth or required_depth & set(_PRINTED_BAND.findall(path)))
                and (month is None or month in _MONTH_LABEL.findall(path))
                and (not dates or bool(set(dates).intersection(_DAY_LABEL.findall(path))))
                and (not plan.qualifiers or any(_entity_has(label, qualifier)
                                                for qualifier in plan.qualifiers for label in labels)))

    needs = tuple(cell_key(name, metric, month) for name, _ in targets for metric in plan.metrics for month in periods)
    found = {}
    for name, entities in present:
        for metric in plan.metrics:
            axes = positions[metric]
            if _METRIC_MODIFIER.search(question):
                averaged = [item for item in axes if _METRIC_MODIFIER.search(item[1])]
                axes = averaged or axes
            cells = {month: {} for month in periods}
            for entity in sorted(entities):
                for axis, _ in axes:
                    r, c = (axis, entity) if transpose else (entity, axis)
                    if cell := _cell(grid, r, c, metric):
                        for month in periods:
                            if qualifies(cell, month):
                                cells[month][r, c] = cell
            missing_periods = [month for month in periods if not cells[month]]
            if missing_periods and (pattern := _NUMBER_FIELD.get(metric)):
                # Look only for the missing measure in a printed compound cell
                # on the same entity axis. The original cell box is preserved.
                for entity in sorted(entities):
                    for axis in metric_paths:
                        r, c = (axis, entity) if transpose else (entity, axis)
                        if (cell := _cell(grid, r, c, metric)) and (match := pattern.search(_normalize(cell["text"]))):
                            for month in missing_periods:
                                if qualifies(cell, month):
                                    cells[month][r, c] = {**cell, "matched_values": {metric: match[1]}}
            for month, options in cells.items():
                if len(options) == 1:
                    found[cell_key(name, metric, month)] = next(iter(options.values()))
    by_coordinate = defaultdict(list)
    for key, cell in found.items():
        by_coordinate[cell["row"], cell["column"]].append(key)
    for shared in by_coordinate.values():
        if len(shared) == 1:
            continue
        explicit_compound = len({name for name, _ in shared}) == 1 and all(
            metric in found[name, metric].get("matched_values", {}) for name, metric in shared
        )
        if not explicit_compound:
            for key in shared:
                del found[key]
    if not found:
        return None
    return Coverage(needs, found, bool(plan.entities), relevance(grid.get("caption", ""), None))


def cover_grid(grid, plan, aliases, relevance):
    from .table_axes import recover_axes
    from .table_lookup import _data_columns

    grid = recover_axes(grid)
    # These require a column-specific stub or a statistic for each line.
    # Resolve them in the scoped table reader instead of guessing one axis.
    if grid.get("panel_width") or grid.get("paired_rows"):
        return None
    if grid.get("fragmented_data") or plan.continuation_fragment and not grid.get("fragment_rows"):
        return None
    linked = grid.get("continuation_status") == "linked" and grid.get("header_physical_page")
    local_header = grid.get("header_rows") and (not grid.get("continued") or grid.get("continuation_status") == "self_contained")
    if not (local_header or linked):
        return None
    if plan.request.table and grid.get("table_key") != plan.request.table:
        return None
    start = grid.get("header_rows", 0)
    row_paths = {i: path for i, path in enumerate(grid.get("row_paths", ()))
                 if i >= start and path and i not in grid.get("fragment_rows", ())}
    value_columns = _data_columns(grid["rows"], grid.get("row_paths", ()), start)
    columns = {i: path for i, path in enumerate(grid.get("column_paths", ()))
               if i in value_columns and path}
    if plan.exact_axes:
        expected = tuple((row, column) for row in plan.entities for column in plan.metrics)
        # A category printed among the row descriptors can also be an
        # explicitly requested output column.
        headings = {i: path for i, path in enumerate(grid["column_paths"]) if path}
        wrapped = grid.get("wrapped_lines")
        cols = {column: _best_positions([(strength, i) for i, path in headings.items()
                                         if (strength := _axis_path_score(column, path))
                                         and (i in value_columns or strength >= 2)])
                for column in plan.metrics}
        matched = {i: headings[i] for options in cols.values() for i in options}
        rows = _explicit_row_positions(grid, plan, matched)
        found = {}
        for row, column in expected:
            if len(rows[row]) == len(cols[column]) == 1:
                i, path = rows[row][0]
                j = cols[column][0]
                cell = _cell(grid, i, j, column, row_path=path)
                if not cell:
                    continue
                if wrapped and not _literal_header(_PATH_SEPARATOR.split(column)[-1], headings[j][-1]["text"]):
                    continue
                found[row, column] = cell
        if len({(cell["row"], cell["column"]) for cell in found.values()}) != len(found):
            return None
        return Coverage(expected, found, True, relevance(grid.get("caption", ""), None)) if found else None
    candidates = [_fill_orientation(grid, plan, columns, row_paths, aliases, relevance, False),
                  _fill_orientation(grid, plan, row_paths, columns, aliases, relevance, True)]
    return max((item for item in candidates if item is not None), key=lambda item: item.score, default=None)
