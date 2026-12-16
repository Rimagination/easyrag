"""Version-independent plans for evidence-grounded review paragraphs."""

import json
from pathlib import Path
import re
from typing import Literal
from urllib.parse import urldefrag
from uuid import uuid4

from pydantic import BaseModel, Field

from .evidence_tables import read_table
from .measurements import MeasurementWitness, _label_occurs, _unit_matches, measurement_issue, normalize, numbers
from .review import InlineCitation, _plain, _proof, review_evidence
from .source_links import normalize_doi


_ID = r"^[a-z][a-z0-9_-]{0,47}$"
_SECTION_ID = r"^(?:introduction|theme-(?:[1-9]|1[0-5])|discussion|conclusions)$"
_MEASURE = re.compile(r"\{\{measure:([1-9][0-9]*)\}\}")
_RAW_MEASURE = re.compile(r"(?<![\d.])\d+\.\d+(?![\d.])|\d\s*(?:[%‰°℃]|mm|cm|km|kg|mg|g|m|ha|ml|mL)(?![A-Za-z0-9])")
_ADDED_UNIT = re.compile(r"^\s*(?:[%‰°℃]|mm|cm|km|kg|mg|g|m|ha|ml|mL)(?![A-Za-z0-9])")
_UNBOUNDED = re.compile(r"(?:全球所有|(?:所有|全部).{0,10}(?:研究对象|参与者|场地|样本|学校|地区)|普遍(?:提高|增加|降低|减少|改善)|"
                        r"\b(?:universally|every (?:site|participant|school)|all (?:sites|participants|schools))\b)", re.I)


class PlannedMeasurement(BaseModel):
    row: int = Field(ge=1, description="Verified evidence row whose group, value and unit will be inserted together")
    witness: MeasurementWitness | None = None


class PlannedClaim(BaseModel):
    claim_id: str = Field(pattern=_ID)
    purpose: str = Field(min_length=1, max_length=500)
    evidence_rows: list[int] = Field(min_length=1, max_length=20)
    measurements: list[PlannedMeasurement] = Field(default_factory=list, max_length=12)
    scope: Literal["reported", "included_studies", "hypothesis"] = "reported"
    scope_phrase: str = Field(default="", max_length=100, description="Exact wording that bounds a synthesis or hypothesis")
    depends_on: list[str] = Field(default_factory=list, max_length=20, description="Earlier claims whose modification can affect this claim")


class PlannedParagraph(BaseModel):
    paragraph_id: str = Field(pattern=_ID)
    purpose: str = Field(min_length=1, max_length=350)
    claims: list[PlannedClaim] = Field(min_length=1, max_length=20)


class PlannedSection(BaseModel):
    section_id: str = Field(pattern=_SECTION_ID)
    objective: str = Field(min_length=1, max_length=500)
    paragraphs: list[PlannedParagraph] = Field(min_length=1, max_length=30)


class ReviewPlan(BaseModel):
    sections: list[PlannedSection] = Field(min_length=4, max_length=18)
    abstract_dependencies: list[str] = Field(default_factory=list, max_length=60)


class ReviewPlans:
    def __init__(self, home, sources=()):
        self.home = home
        self.sources = sources
        self.directory = Path(home) / "evidence-tables" / "review-plans"

    def create(self, table_id, plan):
        table = read_table(self.home, table_id, self.sources)
        validate_plan(plan, table)
        plan_id = uuid4().hex
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / f"{plan_id}.json").open("x", encoding="utf-8") as stream:
            json.dump({"table_id": table_id, "plan": plan.model_dump()}, stream, ensure_ascii=False)
        return {"plan_id": plan_id, "table_id": table_id, "sections": outline(plan)}

    def open(self, plan_id, table_id=None):
        if not re.fullmatch(r"[0-9a-f]{32}", plan_id):
            raise ValueError("综述计划编号无效。")
        try:
            state = json.loads((self.directory / f"{plan_id}.json").read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise ValueError("找不到这份写作计划。") from error
        if table_id is not None and state["table_id"] != table_id:
            raise ValueError("写作计划和综述必须使用同一份证据表。")
        table = read_table(self.home, state["table_id"], self.sources)
        return ReviewPlan.model_validate(state["plan"]), table

    def read(self, plan_id, section_id=None, paragraph_id=None):
        plan, table = self.open(plan_id)
        result = {"plan_id": plan_id, "table_id": table["table_id"]}
        if section_id is None and paragraph_id is None:
            return {**result, "sections": outline(plan), "abstract_dependencies": plan.abstract_dependencies}
        for section in plan.sections:
            if section_id is not None and section.section_id != section_id:
                continue
            paragraphs = [item for item in section.paragraphs if paragraph_id is None or item.paragraph_id == paragraph_id]
            if paragraphs:
                rows = [row for paragraph in paragraphs for claim in paragraph.claims for row in claim.evidence_rows]
                return {**result, "section_id": section.section_id, "objective": section.objective,
                        "paragraphs": [item.model_dump(exclude_defaults=True) for item in paragraphs],
                        "evidence": _scoped_evidence(table, rows)}
        raise ValueError("写作计划没有指定的章节或段落。")


def outline(plan):
    return [{"section_id": section.section_id, "objective": section.objective,
             "paragraphs": [{"paragraph_id": item.paragraph_id, "purpose": item.purpose} for item in section.paragraphs]}
            for section in plan.sections]


def _scoped_evidence(table, row_numbers):
    rows = review_evidence(table, False, row_numbers)["findings"]
    quoted = {}
    for row in rows:
        proof = row.get("proof")
        if not proof or not proof.get("quote"):
            continue
        key = (proof.get("uri"), proof.get("evidence_id"), proof["quote"])
        original = quoted.setdefault(key, row["row_number"])
        if original != row["row_number"]:
            row["proof"] = {key: value for key, value in proof.items() if key != "quote"}
            row["proof"]["quote_row"] = original
    return rows


def _planned_claims(plan):
    return [(section.section_id, paragraph.paragraph_id, claim) for section in plan.sections
            for paragraph in section.paragraphs for claim in paragraph.claims]


def _unique(values, label):
    if len(values) != len(set(values)):
        raise ValueError(f"{label}必须唯一。")


def validate_plan(plan, table):
    sections = [section.section_id for section in plan.sections]
    _unique(sections, "章节编号")
    themes = [name for name in sections if name.startswith("theme-")]
    if sections != ["introduction", *(f"theme-{i}" for i in range(1, len(themes) + 1)), "discussion", "conclusions"]:
        raise ValueError("计划需包含引言、连续编号的主题、讨论和结论。")
    _unique([p.paragraph_id for section in plan.sections for p in section.paragraphs], "段落编号")
    claims = [claim for _, _, claim in _planned_claims(plan)]
    ids = [claim.claim_id for claim in claims]
    _unique(ids, "主张编号")
    earlier = set()
    if not set(plan.abstract_dependencies) <= set(ids):
        raise ValueError("摘要依赖必须指向计划中的主张。")
    for claim in claims:
        if not set(claim.depends_on) <= earlier:
            raise ValueError(f"主张 {claim.claim_id} 的依赖只能指向计划中较早的主张。")
        earlier.add(claim.claim_id)
        if claim.scope != "reported" and not _plain(claim.scope_phrase):
            raise ValueError(f"主张 {claim.claim_id} 需要明确的适用范围或推断限定语。")
        bindings = [item.row for item in claim.measurements]
        _unique(bindings, f"主张 {claim.claim_id} 的测量项")
        if not set(bindings) <= set(claim.evidence_rows):
            raise ValueError(f"主张 {claim.claim_id} 的测量项超出它自己的引文范围。")
        for number in claim.evidence_rows:
            _proof(table["findings"], number)
        for item in claim.measurements:
            row = table["findings"][item.row - 1]
            witness = item.witness or row["proof"].get("measurement")
            if witness is None:
                raise ValueError(f"第 {item.row} 行需要原文组值绑定片段或单元格标题。")
            if issue := measurement_issue(row, row["proof"], witness):
                raise ValueError(f"第 {item.row} 行的量化主张未通过核对。{issue}")


def draft_sections(draft):
    return {"introduction": draft.introduction,
            **{f"theme-{i}": section.paragraphs for i, section in enumerate(draft.sections, 1)},
            "discussion": draft.discussion, "conclusions": draft.conclusions}


def render_plan(plan, table, draft):
    """Realize protected group/value/unit phrases and derive references from the saved plan."""
    rendered = draft.model_copy(deep=True)
    sections = draft_sections(rendered)
    if list(sections) != [section.section_id for section in plan.sections]:
        raise ValueError("实际稿件的主题数与保存的写作计划不一致。")
    for section in plan.sections:
        paragraphs = sections[section.section_id]
        if [item.paragraph_id for item in paragraphs] != [item.paragraph_id for item in section.paragraphs]:
            raise ValueError(f"{section.section_id} 的段落编号或顺序与计划不一致。")
        for paragraph, target in zip(paragraphs, section.paragraphs, strict=True):
            _render_paragraph(paragraph, target, table["findings"])
    rendered.abstract = _render_abstract(plan, rendered.abstract, table["findings"])
    return rendered


def _render_paragraph(paragraph, target, findings):
    if paragraph.evidence_rows or paragraph.citations:
        raise ValueError(f"段落 {target.paragraph_id} 的引文由写作计划生成。")
    if [item.claim_id for item in paragraph.claims] != [item.claim_id for item in target.claims]:
        raise ValueError(f"段落 {target.paragraph_id} 的主张编号或顺序与计划不一致。")
    text = _plain(paragraph.text)
    parts, citations = [], []
    start = 0
    for author, claim in zip(paragraph.claims, target.claims, strict=True):
        span = _plain(author.span)
        position = text.find(span, start)
        if not span or position < 0 or text.count(span) != 1:
            raise ValueError(f"主张 {claim.claim_id} 的定位短语须在段落中唯一出现并按原顺序排列。")
        parts.append(_unbound_text(text[start:position], target.paragraph_id))
        realized = _realize_claim(span, claim, findings)
        parts.append(realized)
        citations.append(InlineCitation(after=realized[-500:], evidence_rows=claim.evidence_rows))
        start = position + len(span)
    parts.append(_unbound_text(text[start:], target.paragraph_id))
    paragraph.text = "".join(parts)
    paragraph.citations = citations


def _unbound_text(text, identifier):
    if _RAW_MEASURE.search(normalize(text)) or "{{measure:" in text:
        raise ValueError(f"{identifier} 有未绑定到证据行的量化表述。")
    return text


def _realize_claim(span, claim, findings):
    if claim.scope_phrase and _plain(claim.scope_phrase) not in span:
        raise ValueError(f"主张 {claim.claim_id} 缺少计划中的适用范围或推断限定语。")
    if _UNBOUNDED.search(span) and claim.scope != "hypothesis":
        raise ValueError(f"主张 {claim.claim_id} 超出本次原文或纳入研究的适用范围。")
    slots = list(_MEASURE.finditer(span))
    if [int(match[1]) for match in slots] != [item.row for item in claim.measurements]:
        raise ValueError(f"主张 {claim.claim_id} 的测量顺序或证据行与写前计划不一致。")
    plain = _unbound_text(_MEASURE.sub(" ", span), claim.claim_id)
    if slots and numbers(plain):
        raise ValueError(f"主张 {claim.claim_id} 的测量句应从证据行取得数值。")
    for slot, measurement in zip(slots, claim.measurements, strict=True):
        row = findings[measurement.row - 1]
        if _ADDED_UNIT.match(span[slot.end():]):
            raise ValueError(f"主张 {claim.claim_id} 的单位由证据行取得。")
        if row["group"] and _label_occurs(row["group"], plain):
            raise ValueError(f"主张 {claim.claim_id} 的测量组别由证据行取得。")
    return _MEASURE.sub(lambda match: _display_measurement(findings[int(match[1]) - 1]), span)


def _display_measurement(row):
    group, value, unit = row["group"], row["value"], row["unit"]
    if unit and not _unit_matches(value, unit):
        value += unit if unit in {"%", "‰", "℃"} else f" {unit}"
    separator = " " if group.isascii() and group else ""
    return f"{group}{separator}{value}"


def _render_abstract(plan, text, findings):
    if _UNBOUNDED.search(text):
        raise ValueError("摘要含有超出纳入研究范围的断言。")
    needed = set(plan.abstract_dependencies)
    allowed = set()
    for _, _, claim in reversed(_planned_claims(plan)):
        if claim.claim_id in needed:
            needed.update(claim.depends_on)
            allowed.update(m.row for m in claim.measurements)
    _unbound_text(_MEASURE.sub(" ", text), "摘要")
    for slot in _MEASURE.finditer(text):
        if int(slot[1]) not in allowed or _ADDED_UNIT.match(text[slot.end():]):
            raise ValueError("摘要的量化表述须使用所依赖主张的证据行与原始单位。")
    return _MEASURE.sub(lambda slot: _display_measurement(findings[int(slot[1]) - 1]), text)


def planned_impact(plan, rows=(), claims=(), *, include_direct=True):
    records = _planned_claims(plan)
    affected = set(claims)
    known = {claim.claim_id for _, _, claim in records}
    if not affected <= known:
        raise ValueError("影响检查中有写作计划未登记的主张。")
    row_set = set(rows)
    affected.update(claim.claim_id for _, _, claim in records if row_set.intersection(claim.evidence_rows))
    direct = set(affected)
    for _, _, claim in records:
        if affected.intersection(claim.depends_on):
            affected.add(claim.claim_id)
    paragraphs = {}
    for section_id, paragraph_id, claim in records:
        if claim.claim_id in affected and (include_direct or claim.claim_id not in direct):
            item = paragraphs.setdefault(paragraph_id, {"section_id": section_id, "paragraph_id": paragraph_id, "claims": []})
            item["claims"].append(claim.claim_id)
    return {"abstract": bool(affected.intersection(plan.abstract_dependencies)), "paragraphs": list(paragraphs.values())}


def changed_evidence_rows(old_table, updated_table):
    """Compare findings by study, metric and group regardless of their row order."""
    updated = {}
    for row in updated_table["findings"]:
        updated.setdefault(_finding_key(row), set()).add(_finding_version(row))
    return [number for number, row in enumerate(old_table["findings"], 1)
            if _finding_version(row) not in updated.get(_finding_key(row), ())]


def _finding_key(row):
    proof = row["proof"] or {}
    work = (normalize_doi(proof.get("doi")) or proof.get("document_id")
            or urldefrag(proof.get("uri") or "").url or row["study"])
    return work, _plain(row["field"]), _plain(row["group"])


def _finding_version(row):
    proof = row["proof"] or {}
    return (row["status"], row["value"], row["unit"], proof.get("file_sha256"), proof.get("physical_page"),
            proof.get("location"), proof.get("table"), proof.get("row"), proof.get("column"),
            _plain(proof.get("quote") or ""))
