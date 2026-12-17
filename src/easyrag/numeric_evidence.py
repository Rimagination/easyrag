"""Bounded numerical leads. Only the reopened PDF supplies answer text."""
from __future__ import annotations

from collections import defaultdict
import json
import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from . import conditions, evidence_batch as batch, research, retrieval
from .index import evidence_result


class StudyFocus(BaseModel):
    """Short requested field/group labels for one original study position."""

    model_config = ConfigDict(extra="forbid")
    study: int = Field(ge=1, le=6, strict=True)
    fields: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]] = Field(
        min_length=1, max_length=8)
    document_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")


_REQUEST = re.compile(
    r"[%‰±℃]|多少|比例|变化幅度|数量|数值|分别|几倍|均值|平均|标准差|置信区间|取值|人数|百分|"
    r"\b(?:how (?:many|much)|percent(?:age)?s?|means?|averages?|medians?|rates?|ratios?|"
    r"counts?|estimates?|intervals?|measurements?|values?|sample size|duration|range|SD|CI)\b", re.I)
_VALUE = re.compile(
    r"(?<![a-zA-Z0-9.])[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?:\s*(?:%|‰|°C|(?:mm|cm|km|kg|mg|ha|years?|days?|hours?|minutes?|sites?|samples?|species|ppm)\b"
    r"|倍|人|个|天|小时|米|例))?", re.I)
_ORDER = re.compile(r"respectively|corresponding(?:ly)?|in the same order|分别|依次|对应", re.I)
_DEPENDENT = re.compile(r"^(?:this|these|those|they|it|in contrast|whereas|respectively)\b|^(?:其中|上述|相比|而)", re.I)
_BOUNDARY = re.compile(r"(?<=[。！？；])|(?<=[.!?;])\s+")
_JUNK = re.compile(r"@|https?://|\bdoi\s*:|10\.\d{4,9}/|ISSN|通讯作者|收稿日期", re.I)


def requested(query):
    return bool(_REQUEST.search(query))


def _numbers(text):
    # A publication year alone is a poor reason to return a passage.
    return [m for m in _VALUE.finditer(text) if not re.fullmatch(r"(?:19|20)\d{2}", m[0])]


def _units(text):
    """Keep a comparison list together. A long table row gets overlapping local anchors."""
    for line in _BOUNDARY.split(batch._clean(text)):
        if len(line) < 12 or _JUNK.search(line):
            continue
        values = _numbers(line)
        if not values or not re.search(r"[a-zA-Z\u3400-\u9fff]", line):
            continue
        if len(line) <= 440:
            yield line
            continue
        end = 0
        for m in values:
            if m.start() >= end:
                start = max(0, min(m.start() - 150, len(line) - 440))
                yield line[start:start+440]
                end = start + 370


def _labels(text):
    # Preserve short codes and underscores that split N2/N32 or model names.
    return {token for token in re.findall(r"\b[a-zA-Z][a-zA-Z0-9_]{1,36}\b", text, re.ASCII)
            if token.isupper() or "_" in token or any(ch.isdigit() for ch in token)}


def _mentions(text, field):
    label = batch._clean(field)
    if not label:
        return False
    left = r"(?<![a-zA-Z0-9_])" if label[0].isascii() and label[0].isalnum() else ""
    right = r"(?![a-zA-Z0-9_])" if label[-1].isascii() and label[-1].isalnum() else ""
    return bool(re.search(left + re.escape(label) + right, text, re.I))


def leads(index, rankings, sources, query, fields, terms, document_id=None):
    """Score short original units before the ordinary document shortlist cut."""
    if not rankings:
        return []
    wanted = terms(query)
    cues = conditions.cues(query)
    codes = _labels(query)
    scores = defaultdict(float)
    hits = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            if not hit["page"] or not (hit["path"] or "").lower().endswith(".pdf"):
                continue
            if document_id and hit["document_id"] != document_id:
                continue
            scores[hit["id"]] += 1 / (1 + rank / 10)
            hits[hit["id"]] = hit
    selected = {}
    for eid, hit in hits.items():
        loc = json.loads(hit["location"])
        if retrieval._is_bibliography(loc["kind"], retrieval._location_path(loc)):
            continue
        for unit in _units(hit["quote"]):
            found = terms(unit)
            matching = sum(_mentions(unit, f) for f in fields)
            score = (scores[eid] + 2 * len(found & wanted) / max(1, len(wanted))
                     + 1.2 * matching + .5 * len(codes & _labels(unit))
                     + .35 * len(cues & conditions.cues(unit)))
            if not (matching or found & wanted or scores[eid] >= .5):
                continue
            key = hit["file_sha256"], hit["page"]
            if key not in selected or score > selected[key][0]:
                selected[key] = score, hit, unit
    if not selected:
        return []
    papers = []
    with index.connect() as db:
        for _, hit, unit in sorted(selected.values(), key=lambda x: -x[0])[:8]:
            row = db.execute(
                "SELECT e.*, d.title,d.path,d.file_sha256,d.uri,d.source,d.metadata "
                "FROM evidence e JOIN documents d ON d.id=e.document_id "
                "WHERE e.id=? AND d.id=? AND d.file_sha256=? AND e.page=?",
                (hit["id"], hit["document_id"], hit["file_sha256"], hit["page"])).fetchone()
            if row is None or sources and row["source"] not in sources:
                continue
            paper = dict(document_id=row["document_id"], title=row["title"],
                         evidence=[evidence_result(row)], _unit=unit)
            if research._has_pdf(paper):
                papers.append(paper)
    return papers


def excerpt(page, unit, fields):
    """Expand in place without replacing the seed or splicing separate passages."""
    text = batch._clean(page)
    pos = text.find(unit)
    if pos < 0 or text.find(unit, pos + 1) >= 0:
        return None
    end = pos + len(unit)
    nearby = text[max(0, pos-175):min(len(text), end+175)]
    ambiguous = (len(_numbers(nearby)) > 1 or _ORDER.search(nearby) or _DEPENDENT.search(unit)
                 or any(not _mentions(unit, field) for field in fields))
    width = 920 if ambiguous else max(340, len(unit) + 60)
    left = max(0, min(pos - (width - len(unit)) // 2, len(text) - width))
    right = min(len(text), left + width)
    # Trim only outside the full anchor. Never split a decimal at either edge.
    while left and left < pos and text[left-1] not in " 。；，！？":
        left += 1
    while right < len(text) and right > end and text[right] not in " 。；，！？":
        right -= 1
    for _ in range(24):
        if not left or text[left-1] not in "+−-.,0123456789" or text[left] not in ".,0123456789":
            break
        left -= 1
    else:
        return None
    for _ in range(24):
        if right == len(text) or text[right] not in ".,0123456789%‰" or text[right-1] not in ".,0123456789":
            break
        right += 1
    else:
        return None
    return ("…" if left else "") + text[left:right] + ("…" if right < len(text) else "")


def annotate(index, passage, fields):
    """Literal leads are not verified value-to-group assignments."""
    text = batch._clean(passage["text"]).strip("… ")
    values = _numbers(text)
    if not values:
        return
    if fields:
        matched = [i for i, f in enumerate(fields, 1) if _mentions(text, f)]
        if matched:
            passage["field_mentions"] = matched
    if _ORDER.search(text) or len(values) > 1:
        passage["check"] = "value_order" if _ORDER.search(text) else "multiple_values"
    # The originally retrieved chunk may be on a different page. Only attach
    # an ID if a single current chunk covers the actual returned excerpt.
    with index.connect() as db:
        rows = db.execute(
            "SELECT e.id, e.quote, e.location FROM evidence e JOIN documents d ON d.id=e.document_id "
            "WHERE d.source=? AND d.id=? AND d.file_sha256=? AND e.page=? ORDER BY e.ordinal LIMIT 80",
            (passage["source"], passage["document_id"], passage["file_sha256"], passage["physical_page"]))
        for eid, quote, location in rows:
            if text in batch._clean(quote):
                passage["evidence_id"] = eid
                loc = json.loads(location)
                section = retrieval._location_path(loc)
                if section:
                    passage["section_path"] = [str(s)[:96] for s in section[-3:]]
                break
