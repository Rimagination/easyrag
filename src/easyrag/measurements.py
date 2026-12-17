"""Bind a numeric finding to its group, metric and unit in the original source."""

from decimal import Decimal
import re
import unicodedata

from pydantic import BaseModel, Field


_NUMBER = re.compile(r"(?<![\d.])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?")
_MEASUREMENT_START = re.compile(r"^(?:[<>≤≥≈~]|约\s*)?\s*[-+]?(?:\d|\.\d)")
_CLAUSE = re.compile(r"[,、;；。！？]|(?<![\d.])\.(?=\s|$)|:(?=\s)|：")


class MeasurementWitness(BaseModel):
    excerpt: str = Field(min_length=1, max_length=320, description="Exact narrow original phrase that binds the group to the value")
    group_label: str = Field(default="", max_length=100, description="Original group label within the phrase or cell headers")
    metric_label: str = Field(default="", max_length=100, description="Original metric label within the same sentence or cell headers")


def normalize(text):
    text = unicodedata.normalize("NFKC", text).translate(str.maketrans({"–": "-", "−": "-"}))
    return re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)


def literal(text):
    return re.sub(r"\s+", "", normalize(text)).casefold()


def quote_contains(value, quote):
    needle = literal(value)
    # A final full stop can terminate a sentence. Do not match inside a decimal
    # or accept a positive observation from a signed negative value.
    prefix = r"(?<![\d.+-])" if needle[:1].isdigit() else r"(?<![\d.])"
    # Whitespace removal joins a preceding page heading or numbered line to
    # a prose witness. The numeric boundary only applies to numeric starts.
    pattern = prefix + re.escape(needle) + r"(?!\d|\.\d)"
    if not needle:
        return False
    for part in re.split(r"…+|\.{3,}", quote):
        if re.search(pattern, literal(part)):
            return True
        if needle[0].isalpha() and any(re.match(pattern, literal(part[m.end():])) for m in re.finditer(r"[\d.]\r?\n", part)):
            return True
    return False


def numbers(text):
    return tuple(Decimal(match[0]) for match in _NUMBER.finditer(normalize(text)))


def is_measurement(text):
    return bool(_MEASUREMENT_START.match(normalize(text).strip()))


def cell_value(printed, value, unit):
    """Keep the printed evidence intact when value and unit are separate workbook columns."""
    if not value.strip():
        return None
    cell, amount, suffix = (re.sub(r"\s+", "", normalize(t)) for t in (printed, value, unit))
    if suffix and re.match(r"[%‰°μa-zA-Z\u3400-\u9fff]", suffix):
        if cell == amount + suffix and _NUMBER.fullmatch(amount):
            return value.strip()
        if cell == amount and cell.endswith(suffix) and _NUMBER.fullmatch(cell[:-len(suffix)]):
            return cell[:-len(suffix)]
    if cell == amount or not is_measurement(value) and cell.casefold() == amount.casefold():
        return printed
    return None


def _clauses(text):
    return [part.strip() for part in _CLAUSE.split(normalize(text)) if part.strip()]


def _labels(proof):
    return [item["text"] for axis in ("row_labels", "column_labels")
            for item in proof.get(axis, []) if item.get("text")]


def _spaced_token(text):
    return r"\s*".join(re.escape(ch) for ch in re.sub(r"\s+", "", normalize(text)))


def _unit_matches(text, unit):
    # Preserve case for scientific units while tolerating spacing and Unicode notation.
    token = _spaced_token(unit)
    return bool(token and re.search(r"(?<![a-zA-Z])" + token + r"(?![a-zA-Z])",
                                    normalize(text)))


def _label_occurs(label, text):
    def words(value):
        value = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", normalize(value))
        return " ".join(value.casefold().split())

    needle = words(label)
    if not needle:
        return False
    before = r"(?<![a-z0-9δ])" if needle[0].isascii() and needle[0].isalnum() else ""
    after = r"(?![a-z0-9])" if needle[-1].isascii() and needle[-1].isalnum() else ""
    return bool(re.search(before + re.escape(needle) + after, words(text)))


def _matching_labels(label, submitted):
    return _label_occurs(label, submitted) or _label_occurs(submitted, label)


def _measurement_clause(excerpt, value, group_label, unit):
    matches = [part for part in _clauses(excerpt) if quote_contains(value, part)
               and (not group_label or _label_occurs(group_label, part))]
    if len(matches) != 1:
        return None, "请提供能唯一绑定该组测量值的原文短语，或改用原表单元格。"
    clause = matches[0]
    remaining = clause
    if unit:
        pattern = r"(?<![\d.])(?P<value>" + _spaced_token(value) + r")(?![\d.])\s*" + _spaced_token(unit) + r"(?![a-zA-Z\d])"
        match = re.search(pattern, remaining)
        if not match:
            return None, "测量短语没有给出与该取值对应的单位。"
        remaining = remaining[:match.end("value")] + remaining[match.end():]
    if group_label:
        # A year or a site number in the source label is not another measurement.
        label = normalize(group_label).strip()
        before = r"(?<![a-z0-9])" if label[0].isascii() and label[0].isalnum() else ""
        after = r"(?![a-z0-9])" if label[-1].isascii() and label[-1].isalnum() else ""
        remaining = re.sub(before + _spaced_token(label) + after, " ", remaining, count=1, flags=re.IGNORECASE)
    if numbers(remaining) != numbers(value):
        return None, "请提供只含该组测量值的原文短语，或改用原表单元格。"
    return clause, None


def measurement_issue(finding, proof, witness=None):
    """Return a reason to withhold a numeric claim, or None when its checks pass.

    Unambiguous single-value excerpts can stand alone. Multiple measurements
    need a narrow witness, even when their labels share a single clause.
    """
    value = finding["value"]
    if not is_measurement(value):
        return "量化证据需要可核对的原始数值。" if witness else None
    quote = proof["quote"]
    unit, group = finding.get("unit", "").strip(), finding.get("group", "").strip()
    if witness:
        witness = MeasurementWitness.model_validate(witness)
        excerpt = witness.excerpt
        if not quote_contains(excerpt, quote) or not quote_contains(value, excerpt):
            return "原文没有这条绑定片段，或该片段没有给出此数值。"
        if proof.get("table"):
            labels = _labels(proof)
            if group and (not _matching_labels(witness.group_label, group)
                          or not any(_label_occurs(witness.group_label, label) for label in labels)):
                return "单元格的原始行列标题与指定组别不匹配。"
            if not _matching_labels(witness.metric_label, finding["field"]) or not any(
                    _label_occurs(witness.metric_label, label) for label in labels):
                return "单元格的原始行列标题与指定指标不匹配。"
            if unit and not any(_unit_matches(text, unit) for text in [quote, *labels]):
                return "单元格或其原始行列标题没有对应单位。"
            return None
        if group and not _matching_labels(witness.group_label, group):
            return "测量短语与指定组别不匹配。"
        clause, issue = _measurement_clause(excerpt, value, witness.group_label, unit)
        if issue:
            return issue
        if group and _label_occurs(group, quote) and not _label_occurs(group, clause):
            return "测量短语没有包含原文中的完整指定组别。"
        sentences = re.split(r"[。！？?!]|\.(?=\s|$)", normalize(quote))
        if not _matching_labels(witness.metric_label, finding["field"]) or not any(
                _label_occurs(witness.metric_label, sentence) and quote_contains(clause, sentence) for sentence in sentences):
            return "测量短语所在原句没有核到指定指标。"
        return None

    if proof.get("table"):
        if unit and not any(_unit_matches(text, unit) for text in [quote, *_labels(proof)]):
            return "单元格或其原始行列标题没有对应单位。"
        return None
    if numbers(quote) != numbers(value):
        return "原文包含其他数值，请用 measurement 提供只绑定目标组、指标、数值和单位的原文短语。"
    if group and not any(_label_occurs(group, part) and quote_contains(value, part) for part in _clauses(quote)):
        return "指定组别与数值未在同一原文短语中绑定，请提供 measurement。"
    if unit and not any(_unit_matches(text, unit) for text in [quote, *_labels(proof)]):
        return "所给单位与原文数值旁的单位不一致。"
    return None
