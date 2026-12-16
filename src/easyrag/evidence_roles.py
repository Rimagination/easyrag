"""Use the purpose of a passage to prioritize evidence for a specific question."""

import re
from typing import Literal

EvidenceRole = Literal["prediction", "requirement", "observation"]

_PREDICTION = r"预计|预测|预估|估算|情景模拟|\b(?:forecast\w*|predict\w*|projected|projection\w*|modelled scenario)\b"
_REQUIREMENT = (r"批复.{0,12}(?:要求|规定)|验收标准|约束性指标|强制性要求|管理要求|防治要求|"
                r"重点做好以下工作|应落实以下要求|提出如下要求|具体要求如下|"
                r"应当|应(?:达到|满足|不低于|不超过|恢复|控制)|不得|必须|"
                r"\b(?:shall|required to|must|mandatory|approval conditions?)\b")
_OBSERVATION = (r"实测|现场测得|实际(?:测得|达到|监测|记录)|验收时|(?:监测|观测|调查|验收)(?:结果|数据|记录|值)|"
                r"\b(?:observed|measured|monitoring (?:results|data)|inspection (?:results|findings))\b")
_PATTERNS = {
    "prediction": re.compile(_PREDICTION, re.I),
    "requirement": re.compile(_REQUIREMENT, re.I),
    "observation": re.compile(_OBSERVATION, re.I),
}
_BLOCKED_SECTION = re.compile(
    r"摘要|执行摘要|内容提要|参考文献|引用文献|文献综述|\b(?:abstract|executive summary|bibliography|references)\b",
    re.I,
)
APPROVAL_SOURCE = re.compile(r"批复|审查意见|审批(?:意见|决定)|\b(?:approval decision|permit conditions)\b", re.I)
_METHOD_QUESTION = re.compile(
    r"如何(?:预测|估算|监测|测量)|(?:预测|估算|监测|观测|实测)(?:方法|方案|步骤|原理|模型|频率|仪器|布点)|"
    r"\b(?:forecasting|prediction|monitoring|measurement) (?:methods?|protocols?|models?)\b",
    re.I,
)
REPORT_HEADING = re.compile(
    r"^(?:第[一二三四五六七八九十百\d]+章\s*|\d+(?:\.\d+)*[.、\s]+)?"
    r"(?:环境影响预测(?:与评价)?|生态影响预测|预测(?:结果|分析)|(?:审批|批复)(?:意见|要求)|"
    r"(?:生态保护|环境管理|污染防治)要求|(?:竣工环保)?验收监测(?:结果|数据)|"
    r"(?:现场)?(?:监测|实测|观测|验收)结果|执行摘要|参考文献|"
    r"approval conditions|monitoring results|predicted impacts|executive summary|references)$",
    re.I,
)
DIRECTIVE_HEADING = re.compile(r"(?:^|[。；])\s*(重点做好以下工作|应落实以下要求|提出如下要求|具体要求如下)[：:]?\s*$")


def _roles(text):
    return {role for role, pattern in _PATTERNS.items() if pattern.search(text)}


def query_role(question: str) -> EvidenceRole | None:
    if _METHOD_QUESTION.search(question):
        return None
    roles = _roles(question)
    return next(iter(roles)) if len(roles) == 1 else None


def query_subject(question, role):
    return APPROVAL_SOURCE.sub(" ", _PATTERNS[role].sub(" ", question))


def passage_role(section_path, excerpt, labels=()) -> EvidenceRole | None:
    """Prefer the passage or its own column header over an enclosing chapter."""
    roles = _roles(" ".join([excerpt, *labels]))
    if roles:
        return next(iter(roles)) if len(roles) == 1 else None
    for heading in reversed(section_path):
        roles = _roles(heading)
        if roles:
            return next(iter(roles)) if len(roles) == 1 else None
    return None


def is_secondary(kind, section_path):
    return kind in {"heading", "metadata", "table_header"} or any(
        _BLOCKED_SECTION.search(heading) for heading in section_path
    )


def evidence_role(kind, section_path, excerpt, labels=()) -> EvidenceRole | None:
    if is_secondary(kind, section_path):
        return None
    return passage_role(section_path, excerpt, labels)
