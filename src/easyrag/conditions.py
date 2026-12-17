"""Conservative condition cues for numerical PDF excerpts. No value binding."""
import re

_GROUPS = (
    {"construction": r"施工期|建设期|施工期间|\bconstruction\b",
     "operation": r"运[行营]期|运营阶段|\boperati(?:on(?:al)?|ng)\s+(?:period|phase|stage|years?)\b"},
    {"before": r"干预前|处理前|实施前|建设前|\bprior to\b|\b(?:pre[- ](?:treatment|intervention|construction)|before (?:the )?(?:treatment|intervention|construction))\b",
     "after": r"干预后|处理后|实施后|建设后|\b(?:post[- ](?:treatment|intervention|construction)|(?:after|following) (?:the )?(?:treatment|intervention|construction))\b"},
    {"spring": r"春季|\bspring\b", "summer": r"夏季|\bsummer\b",
     "autumn": r"秋季|\bautumn\b", "winter": r"冬季|\bwinter\b"},
    {"wet": r"雨季|湿季|\b(?:wet|rainy) season\b", "dry": r"旱季|干季|\bdry season\b"},
    {"day": r"白天|白昼|日间|\b(?:daytime|during the day)\b", "night": r"夜间|夜晚|\bnight(?:[- ]?time)?\b"},
    {"monthly": r"当月|本月|\bmonthly\b", "cumulative": r"累计|\bcumulative\b"},
)
_CUES = {name: re.compile(expr, re.I) for group in _GROUPS for name, expr in group.items()}
_CODE = re.compile(r"\b[A-Z][A-Z0-9]{1,3}\b")
_MONTH = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*(?:年|[_./-])\s*(0?[1-9]|1[0-2])(?:\s*月|(?!\d))")


def group_codes(query):
    """Short case-sensitive labels are useful only as a set, e.g. G1 and G2."""
    codes = set(_CODE.findall(query)) - {"PDF", "AND", "OR", "DOI"}
    return codes if 2 <= len(codes) <= 5 else set()


def has_groups(text, codes):
    return bool(codes) and codes.issubset(_CODE.findall(text))


def comparison_span(text, codes):
    positions = [m for m in _CODE.finditer(text) if m[0] in codes]
    if not positions or not codes.issubset(m[0] for m in positions):
        return ""
    return text[positions[0].start():positions[-1].end()]


def months(text):
    return {f"{year}-{int(month):02}" for year, month in _MONTH.findall(text)}


def cues(text):
    found = {name for name, pattern in _CUES.items() if pattern.search(text)}
    if re.search(r"(?:建设|实施|处理|干预)前后|before and after (?:the )?(?:construction|treatment|intervention)", text, re.I):
        found.update(("before", "after"))
    if "construction" in found and found.intersection({"before", "after"}):
        stripped = re.sub(r"\b(?:(?:pre|post)[- ]|(?:before|following|after) (?:the )?)construction\b",
                          "", text, flags=re.I)
        if not _CUES["construction"].search(stripped):
            found.remove("construction")
    return found


def alternatives(labels):
    return {name for group in _GROUPS if labels.intersection(group) for name in group if name not in labels}


# Compare only repeated, explicitly named quantities in one dated report.
# A difference is a review flag, not a decision about which value is correct.
_QUANTITY = re.compile(
    r"(?P<label>总发电量|发电量|利用小时数|平均气温|平均温度|平均湿度|总降水量|"
    r"\b(?:mean temperature|total precipitation|total generation)\b)"
    r"\s*(?:为|约为|达|是|was|is|of|[:=])?\s*"
    r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>[万亿]?千瓦时|[万亿]?kwh|mwh|gwh|小时|°c|mm|%)", re.I)


def quantities(text):
    found = {}
    for match in _QUANTITY.finditer(text):
        prefix = text[max(0, match.start()-20):match.start()]
        scale = re.findall(r"累计|本月|当月|上月|去年同期|同比|环比|monthly|cumulative", prefix, re.I)
        if not scale:
            continue
        label, value, unit = match.groups()
        key = (scale[-1].lower().replace("当月", "本月"), label.lower(), unit.lower())
        found.setdefault(key, set()).add(value.rstrip("0").rstrip(".") if "." in value else value)
    return found


def differs(first, second):
    return any(len(values) == 1 and len(second.get(key, ())) == 1
               and values != second[key] for key, values in first.items())


def annotate(item, question):
    """Flag co-occurrence for review, never infer which number belongs to which phase."""
    asked = cues(question)
    dates = months(question)
    split = False
    matched = set()
    by_document = {}
    previous = {}
    relevant = False
    other = alternatives(asked)
    for part in item["passages"]:
        labels = cues(part["text"])
        report = months(part["title"])
        if dates & report:
            amounts = quantities(part["text"])
            prior = previous.setdefault(part["file_sha256"], [])
            if any(differs(other, amounts) for other in prior):
                item["possible_value_conflict"] = True
            prior.append(amounts)
        if labels:
            part["conditions"] = sorted(labels)
        if dates and report and not dates.intersection(report):
            part["period_mismatch"] = True
            continue
        if any(labels & other & group.keys() and not labels & asked & group.keys() for group in _GROUPS):
            part["other_condition"] = True
        matched.update(labels)
        relevant |= not part.get("other_condition")
        seen = by_document.setdefault(part["file_sha256"], set())
        seen.update(labels)
        split |= any(len(seen.intersection(group)) > 1 for group in _GROUPS)
    if split:
        item["separate_conditions"] = True
    if asked - matched:
        item["unconfirmed_conditions"] = sorted(asked - matched)
    if not relevant or asked - matched:
        item["next"] = "refine"
