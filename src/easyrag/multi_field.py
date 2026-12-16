"""Complete missing study criteria within the original candidates before broadening the search."""

from collections import defaultdict
from dataclasses import dataclass
import json
import re
from typing import Annotated
import unicodedata

from pydantic import BaseModel, Field

from .index import CJK, evidence_result

_Term = Annotated[str, Field(min_length=2, max_length=100)]
_Aliases = Annotated[list[_Term], Field(min_length=1, max_length=18)]
_METHOD = re.compile(
    r"方法|研究对象|参与者|采样|调查|试验设计|实验设计|\b(?:methods?|sampling|experimental design|"
    r"study (?:site|area)|data collection|study design|participants)\b", re.I,
)
_PROCEDURE = re.compile(r"本研究|本试验|本实验|分组|采样|招募|布设|布置|设置|选取|"
                        r"\b(?:sampling|participants?|groups?|replicates?|we (?:established|defined|selected|sampled))\b", re.I)
_RESULTS = re.compile(r"结果|比较|\bresults?\b", re.I)
_BACKGROUND = re.compile(r"摘要|引言|绪论|研究进展|文献综述|\b(?:abstract|introduction|literature review)\b", re.I)
_OUTCOME = re.compile(
    r"差异显著|显著高于|显著低于|显著影响|显著增加|显著降低|\b(?:were|was) (?:higher|lower)|"
    r"\b(?:increased|decreased) by\b", re.I,
)
_CITES_OTHER_STUDY = re.compile(
    rf"(?:[{CJK}]{{2,6}}|\bet al\.)\s*\[\d+(?:[-,]\d+)*\]\s*(?:发现|指出|认为|通过|报道|表明)|"
    r"\b(?:according to|previous studies found)\b", re.I,
)
_OWN_STUDY = re.compile(r"本研究|本试验|本实验|\b(?:we found|our (?:study|results|experiment))\b", re.I)
_CJK_SPACE = re.compile(rf"(?<=[{CJK}])\s+(?=[{CJK}])")


class SearchField(BaseModel):
    query: str = Field(min_length=2, max_length=700, description="One criterion stated in the original question")
    translation: str = Field(default="", max_length=700, description="Optional faithful translation of this criterion")
    anchors: list[_Aliases] = Field(min_length=1, max_length=5, description="One group per required concept. Terms within a group are alternatives.")
    prefer_methods: bool = Field(default=False, description="Prioritize original methods or sampling design for this criterion")


def _normalized(text):
    value = unicodedata.normalize("NFKC", text).casefold().replace("\u00ad", "")
    value = re.sub(r"[-‐‑–—]", " ", value)
    return _CJK_SPACE.sub("", " ".join(value.split()))


def _pattern(terms):
    alternatives = []
    literals = []
    for term in terms:
        value = _normalized(term)
        if not value:
            raise ValueError("Field anchors must contain a searchable term")
        left = r"(?<![a-z0-9])" if value[0].isascii() and value[0].isalnum() else ""
        right = r"(?![a-z0-9])" if value[-1].isascii() and value[-1].isalnum() else ""
        alternatives.append(left + re.escape(value) + right)
        literals.append(value)
    pattern = re.compile("|".join(alternatives))
    return lambda text: any(term in text for term in literals) and pattern.search(text)


@dataclass(slots=True)
class _Witness:
    evidence_id: str
    groups: set[int]
    method: bool
    body: bool
    result_rank: int
    ordinal: int


def _collect_witnesses(rows, patterns, fields, pending, witnesses):
    def matched_rows():
        for row in rows:
            text = _normalized(row["quote"])
            matches = [(number, {i for i, group in enumerate(patterns[number]) if group(text)})
                       for number in pending]
            if any(groups for _, groups in matches):
                yield row, text, matches

    _record_witnesses(matched_rows(), patterns, fields, witnesses)


def _record_witnesses(matched_rows, patterns, fields, witnesses):
    from .retrieval import _is_bibliography, _location_path

    for row, text, matches in matched_rows:
        loc = json.loads(row["location"])
        path = [section for section in _location_path(loc) if section]
        if (loc["kind"] in {"heading", "metadata", "table_header"} or _is_bibliography(loc["kind"], path)
                or _CITES_OTHER_STUDY.search(text) and not _OWN_STUDY.search(text)):
            continue
        methods = any(_METHOD.search(section) for section in path)
        body = not any(_BACKGROUND.search(section) for section in path)
        outcome_section = any(_RESULTS.search(section) for section in path)
        results = 0 if not body else 2 if outcome_section else int(bool(_OUTCOME.search(text)))
        for number, matched in matches:
            if matched:
                method = (fields[number].prefer_methods and body and methods and len(matched) == len(patterns[number])
                          and bool(_PROCEDURE.search(text)))
                witnesses[number].append(_Witness(row["id"], matched, method, body, results, row["ordinal"]))


def _field_covered(witnesses, field):
    if field.prefer_methods:
        return any(witness.method for witness in witnesses)
    return len(set().union(*(witness.groups for witness in witnesses if witness.body))) == len(field.anchors)


def search_fields(index, query, profile, limit, sources, variants, per_doc, document_ids, table_query, role, fields):
    from .retrieval import _document_key, _language, search

    fields = [SearchField.model_validate(field) for field in fields]
    if not 2 <= len(fields) <= 4:
        raise ValueError("Provide two to four separate search fields")
    patterns = [[_pattern(group) for group in field.anchors] for field in fields]
    literals = [[{_normalized(alias) for alias in group} for group in field.anchors] for field in fields]
    filters = {"sources": sources, "document_ids": document_ids}
    primary = search(index, query, profile, 30, variants=variants, evidence_per_document=per_doc,
                     table_query=table_query, required_role=role, _keep_language_candidates=True,
                     _collect_within_paper=False, **filters)

    def query_field(field):
        alternatives = [field.query]
        if primary["profile"] == "hybrid" and field.translation and field.translation != field.query:
            alternatives.append(field.translation)
        field_profile = profile if primary["profile"] == "hybrid" else primary["profile"]
        return [
            search(index, question, field_profile, 30, evidence_per_document=2,
                   _collect_within_paper=False, **filters) for question in alternatives
        ]

    documents = {}
    ranks = defaultdict(dict)
    lead_ids = defaultdict(lambda: defaultdict(dict))
    witnesses_by_paper = {}
    coverage = {}
    seen_documents = set()
    local_follow_up = [0] * len(fields)
    library_follow_up = {}

    def register(number, runs):
        new_keys = []
        for run in runs:
            for rank, document in enumerate(run["documents"], 1):
                key = _document_key(document)
                seen_documents.add(document["document_id"])
                if key not in documents:
                    documents[key] = document
                    new_keys.append(key)
                ranks[key][number] = min(rank, ranks[key].get(number, rank))
                if document["document_id"] != documents[key]["document_id"]:
                    continue
                for order, span in enumerate(document["evidence"], 1):
                    leads = lead_ids[key][number]
                    match = (_language(run["query"]) == _language(document["title"]), -order)
                    eid = span["evidence_id"]
                    leads[eid] = max(match, leads.get(eid, (False, -99)))
        return new_keys

    def check_candidates(db, keys):
        snapshot = db.resident.get(db, sources) if db.resident else None
        for key in keys:
            document = documents[key]
            initial = [span["evidence_id"] for span in document["evidence"]]
            slots = ",".join("?" for _ in initial)
            rows = db.execute(f"""
                SELECT id,quote,location,ordinal FROM evidence WHERE id IN ({slots}) ORDER BY ordinal
            """, initial)
            witnesses = [[] for _ in fields]
            _collect_witnesses(rows, patterns, fields, range(len(fields)), witnesses)
            pending = [number for number, field in enumerate(fields) if not _field_covered(witnesses[number], field)]
            if pending:
                for number in pending:
                    local_follow_up[number] += 1
                paper = snapshot.paper(db, document["document_id"]) if snapshot else None
                if paper:
                    groups = [(number, i, aliases) for number in pending for i, aliases in enumerate(literals[number])]
                    _record_witnesses(paper.witnesses(groups, set(initial)), patterns, fields, witnesses)
                else:
                    rows = db.execute(f"""
                        SELECT id,quote,location,ordinal FROM evidence
                        WHERE document_id=? AND id NOT IN ({slots}) ORDER BY ordinal
                    """, (document["document_id"], *initial))
                    _collect_witnesses(rows, patterns, fields, pending, witnesses)
            witnesses_by_paper[key] = witnesses
            coverage[key] = [_field_covered(options, field) for options, field in zip(witnesses, fields, strict=True)]

    ranked = []
    with index.connect() as db:
        check_candidates(db, register(0, [primary]))
        initial_count = len(documents)
        # The requested limit is a cap. A small scope that already has support for
        # every returned study does not need another library search.
        target = min(limit, len(document_ids) or initial_count or 1)
        while sum(all(found) for found in coverage.values()) < target:
            if document_ids and seen_documents.issuperset(document_ids):
                break
            promising = sorted(coverage.values(), key=sum, reverse=True)[:target]
            remaining = [i for i in range(len(fields))
                         if i not in library_follow_up and (not promising or any(not hit[i] for hit in promising))]
            if not remaining:
                break
            number = min(remaining, key=lambda i: sum(found[i] for found in promising))
            runs = query_field(fields[number])
            library_follow_up[number] = runs
            check_candidates(db, register(number + 1, runs))

        for key, document in documents.items():
            candidates = witnesses_by_paper[key]
            fields_found = []
            chosen = []
            methods_count = 0
            for number, (field, options) in enumerate(zip(fields, candidates, strict=True)):
                leads = lead_ids[key][number+1]
                used = set()
                evidence_ids = []
                ordered = sorted(options, reverse=True, key=lambda witness: (
                    witness.method, len(witness.groups), int(witness.method) if field.prefer_methods else witness.result_rank,
                    leads.get(witness.evidence_id, (False, -99)), -witness.ordinal
                ))
                for witness in ordered:
                    if witness.groups <= used:
                        continue
                    evidence_ids.append(witness.evidence_id)
                    used.update(witness.groups)
                    methods_count += witness.method
                    if len(used) == len(field.anchors):
                        break
                if evidence_ids:
                    chosen.append(evidence_ids[0])
                fields_found.append({"field": number + 1, "matched_groups": len(used),
                                     "required_groups": len(field.anchors), "evidence_ids": evidence_ids})
            # Each criterion gets one contribution, even when both languages retrieved it.
            rank_score = sum((1 if number else 0.5) / (5 + rank) for number, rank in ranks[key].items())
            complete = sum(row["matched_groups"] == row["required_groups"] for row in fields_found)
            priority = complete, methods_count, rank_score
            if 0 in ranks[key]:
                original = document["evidence"][0]["evidence_id"]
                if any(any(witness.evidence_id == original for witness in options) for options in candidates):
                    chosen.insert(0, original)
            ranked.append((priority, document, fields_found, chosen))

        result = {**primary, "field_queries": [field.query for field in fields], "documents": [],
                  "field_follow_up": {"initial_candidates": initial_count,
                                      "local_by_field": local_follow_up,
                                      "library_fields": [number + 1 for number in library_follow_up]}}
        warnings = list(dict.fromkeys(run["warning"] for runs in [[primary], *library_follow_up.values()]
                                      for run in runs if run.get("warning")))
        if warnings:
            result["warning"] = " | ".join(warnings)
        for priority, document, fields_found, chosen in sorted(ranked, reverse=True, key=lambda item: item[0])[:limit]:
            original_ids = [span["evidence_id"] for span in document["evidence"]]
            evidence_ids = list(dict.fromkeys([*chosen, *original_ids]))
            slots = ",".join("?" for _ in evidence_ids)
            indexed = {row["id"]: evidence_result(row) for row in db.execute(f"""
                SELECT e.*, d.title, d.path, d.file_sha256, d.uri, d.source, d.metadata
                FROM evidence e JOIN documents d ON d.id=e.document_id WHERE e.id IN ({slots})
            """, evidence_ids)}
            seen_locations = set()
            distinct = []
            duplicates = []
            for eid in evidence_ids:
                span = indexed[eid]
                locator = span["locator"]
                location = locator.get("physical_page") or locator.get("location") or eid
                (duplicates if location in seen_locations else distinct).append(span)
                seen_locations.add(location)
            result["documents"].append({**document, "score": round(priority[-1], 6),
                                        "evidence": (distinct + duplicates)[:per_doc],
                                        "field_matches": fields_found})
    return result
