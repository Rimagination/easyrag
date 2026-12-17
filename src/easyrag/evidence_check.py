"""Keep a question's evidence requirements, verified findings, and reasons to stop."""

import json
import re
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import BaseModel, Field

from .evidence_state import coverage_state, current_proof
from .evidence_tables import Finding, verify_findings
from .evidence_roles import EvidenceRole, evidence_role, query_role
from .field_search import find_field
from .page_evidence import numeric_values
from .research import document_matches_doi
from .retrieval import DOI
from .source_links import normalize_doi, question_dois
from .workspace import Workspaces, quote_contains


EvidenceIntent = Literal["lookup", "comparison", "synthesis", "systematic"]
ExternalChoice = Literal["offer", "approved", "local_only"]


class EvidenceRequirement(BaseModel):
    key: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,31}$")
    description: str = Field(min_length=1, max_length=300, description="A requested result, group, or condition to verify")
    search_terms: str = Field(min_length=1, max_length=400, description="Targeted terms in the source language")
    alternative_terms: str = Field(default="", max_length=400, description="An independent way to find the same evidence")
    table_terms: str = Field(default="", max_length=500, description="Expected original row, column, or unit labels")
    source_labels: list[str] = Field(default_factory=list, max_length=6, description="Known labels that must appear in the source excerpt or cell headings")
    kind: Literal["number", "text"] = "text"
    evidence_role: EvidenceRole | None = Field(default=None, description="Use for predicted, required, or observed facts that must remain distinct")
    minimum_studies: int = Field(default=1, ge=1, le=10, description="Minimum needed for this specific claim, not a review-wide paper count")
    document_ids: list[str] = Field(default_factory=list, max_length=10, description="Known papers for this requirement within the original scope")


class EvidenceObservation(BaseModel):
    requirement: str = Field(min_length=1, max_length=32)
    finding: Finding
    relationship: Literal["supports", "contradicts", "inconclusive", "descriptive"] = "descriptive"
    study_key: str = Field(default="", max_length=150, description="Use the same key when reports are known to reuse a study or dataset")


def initial_variants(request, requirements):
    """Use up to four distinct search formulations without changing the original question."""
    terms = [*request["variants"], *(need.search_terms for need in requirements),
             *(need.alternative_terms for need in requirements)]
    used = {" ".join(request["query"].casefold().split()), ""}
    variants = []
    for term in terms:
        normalized = " ".join(term.casefold().split())
        if normalized in used:
            continue
        variants.append(term.strip())
        used.add(normalized)
        if len(variants) == 4:
            break
    return variants


class EvidenceCheck:
    def __init__(self, index, allowed_sources=()):
        self.index = index
        self.store = Workspaces(index)
        self.allowed_sources = set(allowed_sources)

    def begin(self, request, requirements, intent, eligibility, contrary_terms, local_budget, external):
        needs = {n.key: n.model_dump() for n in requirements}
        if len(needs) != len(requirements):
            raise ValueError("每项证据要求需要不同的编号。")
        fixed_documents = set(request["document_ids"])
        for need in requirements:
            if not need.description.strip() or not need.search_terms.strip():
                raise ValueError("请写出具体的证据要求和检索词。")
            if fixed_documents and not set(need.document_ids) <= fixed_documents:
                raise ValueError("证据要求指定的论文必须在原问题的范围内。")
            if need.evidence_role is None:
                needs[need.key]["evidence_role"] = query_role(need.description)
            for document in need.document_ids:
                if request["sources"] and self.index.document(document)["source"] not in request["sources"]:
                    raise ValueError("证据要求指定的论文超出原问题的资料范围。")
        fixed = bool(fixed_documents or (intent == "lookup" and DOI.search(request["query"])))
        if intent == "synthesis" and not fixed and not contrary_terms.strip():
            raise ValueError("开放式综合需要一条针对反例或适用边界的检索词。")
        state = {"request": request, "requirements": needs, "intent": intent, "eligibility": eligibility,
                 "contrary_terms": contrary_terms.strip(), "checks": [], "observations": [], "pending": [],
                 "local_budget": local_budget, "external": "local_only" if fixed or self.allowed_sources else external,
                 "fixed_papers": fixed, "external_finished": False, "external_probe_checked": False}
        check_id = uuid4().hex
        with self.store.connect() as db:
            db.execute("INSERT INTO evidence_checks VALUES (?, 1, ?)", (check_id, _dump(state)))
        return _report(check_id, state)

    def record(self, check_id, observations, reviewed_pages, external=None, external_finished=False,
               external_probe_checked=False):
        revision, state = self._load(check_id)
        if external is not None:
            if external != "local_only" and (state["fixed_papers"] or self.allowed_sources):
                raise ValueError("当前问题限定了可用资料，无法加入库外证据。")
            state["external"] = external
        if (external_finished or external_probe_checked) and state["external"] != "approved":
            raise ValueError("请先确认这次问题允许库外检索。")
        if external_finished:
            state["external_finished"] = True
        if external_probe_checked:
            state["external_probe_checked"] = True
        state["pending"] = [page for page in state["pending"] if _page_key(page) not in reviewed_pages]
        if not (observations or reviewed_pages or external is not None or external_finished or external_probe_checked):
            return _report(check_id, state)
        findings = [item.finding for item in observations]
        request = state["request"]
        requirements = state["requirements"]
        if any(item.requirement not in requirements for item in observations):
            raise ValueError("证据必须对应这次问题中已经登记的要求。")
        rows = verify_findings(self.index, findings, request["sources"], allow_public=state["external"] == "approved")
        additions = []
        dois = question_dois(request["query"])
        for entry, row in zip(observations, rows, strict=True):
            need = requirements[entry.requirement]
            proof = row["proof"] or {}
            documents = need["document_ids"] or request["document_ids"]
            if proof and documents and proof.get("document_id") not in documents:
                raise ValueError("原文证据超出该要求的论文范围。")
            if proof and state["fixed_papers"] and dois and not documents:
                paper = self.index.document(proof["document_id"])
                if not any(document_matches_doi(doi, paper["title"], paper["locator"], paper["metadata"])
                           for doi in dois):
                    raise ValueError("原文证据与原问题指定的 DOI 不匹配。")
            if row["status"] == "待核" or (need["kind"] == "number" and not numeric_values(row["value"])):
                additions.append({"requirement": entry.requirement, "accepted": False,
                                  "reason": row["note"] or "该要求需要原文支持的明确数值。"})
                continue
            excerpts = [proof["quote"]]
            if need["kind"] == "number" and not proof.get("table") and (witness := entry.finding.measurement):
                # A different group elsewhere in the paragraph cannot satisfy
                # the source labels of this measurement.
                excerpts = [witness.excerpt, witness.metric_label]
            excerpts.extend(label["text"] for axis in ("row_labels", "column_labels") for label in proof.get(axis, []))
            missing = [label for label in need["source_labels"] if not any(quote_contains(label, text) for text in excerpts)]
            if missing:
                additions.append({"requirement": entry.requirement, "accepted": False,
                                  "reason": "原文或表格表头未核到所需标签。", "missing_labels": missing})
                continue
            if wanted := need.get("evidence_role"):
                actual = _finding_role(row, proof, entry.finding.measurement)
                if actual != wanted:
                    additions.append({"requirement": entry.requirement, "accepted": False,
                                      "reason": "原文未核到该要求所需的预测、规定或实测证据。",
                                      "required_evidence_role": wanted, "matched_evidence_role": actual})
                    continue
                proof["evidence_role"] = actual
            observation = {"requirement": entry.requirement, "relationship": entry.relationship,
                           "study_key": entry.study_key.strip(), "row": row}
            try:
                position = state["observations"].index(observation) + 1
            except ValueError:
                state["observations"].append(observation)
                position = len(state["observations"])
            if proof.get("document_id") and (proof.get("physical_page") or proof.get("evidence_id")):
                matched = _page_key(proof)
                state["pending"] = [page for page in state["pending"] if _page_key(page) != matched]
            additions.append({"requirement": entry.requirement, "accepted": True, "value": row["value"],
                              "row_number": position,
                              "physical_page": proof.get("physical_page"), "location": proof.get("location")})
        self._save(check_id, revision, state)
        return {**_report(check_id, state), "submitted": additions}

    def follow_up(self, check_id, reviewed_pages=()):
        revision, state = self._load(check_id)
        report = _report(check_id, state)
        if report["next_step"] != "search_local":
            return report
        target = report["target"]
        need = state["requirements"].get(target["requirement"], {})
        request = dict(state["request"])
        request["table_query"] = need.get("table_terms") or request["table_query"]
        request["document_ids"] = need.get("document_ids") or request["document_ids"]
        seen = set(reviewed_pages)
        seen.update(_page_key(page) for check in state["checks"] if check["requirement"] == target["requirement"]
                    for page in check["pages"])
        seen.update(_page_key(record["row"]["proof"]) for record in state["observations"]
                    if not record.get("stale") and record["requirement"] == target["requirement"])
        result = find_field(self.index, request, target["query"], seen, tables=bool(request["table_query"]),
                            page_limit=1, prefer_numeric=need.get("kind") == "number", compact=True,
                            pin_query_doi=state["fixed_papers"], required_role=need.get("evidence_role"),
                            include_passages=True)
        pages = [_candidate(entry) for entry in result["pages"]]
        pages.extend(result.get("passages", []))
        # Keep a locator on disk. The agent requests the original page or cell only when it needs the content.
        state["checks"].append({**target, "status": result["status"], "pages": pages})
        state["pending"] = pages
        self._save(check_id, revision, state)
        return _report(check_id, state)

    def for_answer(self, check_id, question, sources):
        _, state = self._load(check_id)
        if state["request"]["query"].strip() != question.strip() or set(state["request"]["sources"]) != set(sources):
            raise ValueError("证据判断与当前问题或来源范围不一致。")
        return _report(check_id, state)

    def _load(self, check_id):
        revision, state = self.read_record(check_id)
        versions = {}
        for item in state["observations"]:
            proof = item["row"]["proof"]
            if not proof.get("document_id"):  # Public excerpts have no local file.
                continue
            if current_proof(self.index, proof, versions):
                item.pop("stale", None)
            else:
                item["stale"] = True
        return revision, state

    def read_record(self, check_id):
        """Read stored observations within scope. Callers must check versions before use."""
        with self.store.connect() as db:
            row = db.execute("SELECT revision, payload FROM evidence_checks WHERE id=?", (check_id,)).fetchone()
        if row is None:
            raise ValueError("当前资料库找不到这次证据判断。")
        return row["revision"], self._scoped_state(row["payload"])

    def records(self):
        """Stream historical checks without opening files for unrelated questions."""
        with self.store.connect() as db:
            for row in db.execute("SELECT id, payload FROM evidence_checks ORDER BY rowid DESC"):
                try:
                    state = self._scoped_state(row["payload"])
                except ValueError:
                    continue
                yield row["id"], state

    def _scoped_state(self, payload):
        state = json.loads(payload)
        sources = state["request"]["sources"]
        if self.allowed_sources and (not sources or not set(sources) <= self.allowed_sources
                                     or state["external"] == "approved"):
            raise ValueError("这次证据判断超出当前课题范围。")
        return state

    def _save(self, check_id, revision, state):
        with self.store.connect() as db:
            changed = db.execute("UPDATE evidence_checks SET revision=revision+1, payload=? WHERE id=? AND revision=?",
                                 (_dump(state), check_id, revision))
            if not changed.rowcount:
                raise ValueError("这次证据判断已有更新，请重读当前进度后再继续。")


def _dump(value):
    return json.dumps(value, ensure_ascii=False)


def _page_key(page):
    return page.get("document_id"), page.get("physical_page") or page.get("evidence_id")


def _finding_role(row, proof, witness):
    path = proof.get("section_path") or [proof.get("location", "")]
    labels = [label["text"] for axis in ("row_labels", "column_labels") for label in proof.get(axis, [])]
    excerpt = proof["quote"]
    sentences = re.split(r"[。！？!?]|\.(?=\s|$)", excerpt)
    needle = witness.excerpt if witness else row["value"]
    matched = [sentence for sentence in sentences if quote_contains(needle, sentence)]
    if not matched:
        matched = [excerpt]
    roles = {evidence_role(proof.get("kind"), path, sentence, labels) for sentence in matched}
    return next(iter(roles)) if len(roles) == 1 else None


def _candidate(entry):
    page = entry["page"]
    return {"document_id": page["document_id"], "physical_page": page["physical_page"],
            "title": page["title"], "evidence_state": "candidate", "evidence_id": entry["matched_evidence_id"]}


def study_count(records):
    clusters = []
    for item in records:
        proof = item["row"]["proof"]
        uri = urlsplit(proof.get("uri") or "")._replace(query="", fragment="").geturl()
        names = {f"{key}:{value}" for key, value in {
            "study": item["study_key"], "doi": normalize_doi(proof.get("doi")), "file": proof.get("file_sha256"),
            "document": proof.get("document_id"), "uri": uri,
        }.items() if value}
        merged = [existing for existing in clusters if existing & names]
        clusters = [existing for existing in clusters if existing not in merged]
        clusters.append(names.union(*merged))
    return len(clusters)


def _report(check_id, state):
    records = {}
    stale = 0
    stale_keys = set()
    for item in state["observations"]:
        if item.get("stale"):
            stale_keys.add(item["requirement"])
            stale += 1
            continue
        records.setdefault(item["requirement"], []).append(item)
    coverage, gaps, targets, alternatives = [], [], [], []
    for key, need in state["requirements"].items():
        found = records.get(key, [])
        studies = study_count(found)
        relationships = {item["relationship"] for item in found}
        decisive = study_count(item for item in found if item["relationship"] != "inconclusive")
        covered = decisive >= need["minimum_studies"]
        mixed = "supports" in relationships and "contradicts" in relationships
        coverage.append({"key": key, "description": need["description"], "studies": studies,
                         "minimum_studies": need["minimum_studies"], "observations": len(found),
                         "status": "mixed" if covered and mixed else "covered" if covered else "inconclusive" if studies else "missing",
                         "relationships": sorted(relationships)})
        coverage[-1]["evidence_state"] = coverage_state(decisive, mixed, key in stale_keys)
        if role := need.get("evidence_role"):
            coverage[-1]["required_evidence_role"] = role
        if not covered:
            gaps.append(need["description"])
            targets.append({"requirement": key, "query": need["search_terms"].strip()})
            if need["alternative_terms"].strip():
                alternatives.append({"requirement": key, "query": need["alternative_terms"].strip()})
    targets += alternatives
    tried = {(check["requirement"], check["query"].casefold()) for check in state["checks"]}
    probe = (state["intent"] == "synthesis" and not state["fixed_papers"] and not state["external_probe_checked"]
             and (None, state["contrary_terms"].casefold()) not in tried)
    if probe:
        targets.append({"requirement": None, "query": state["contrary_terms"]})
    next_target = next((target for target in targets if (target["requirement"], target["query"].casefold()) not in tried), None)
    outside_targets = [target for target in targets
                       if not state["requirements"].get(target["requirement"], {}).get("document_ids")]
    left = state["local_budget"] - len(state["checks"])
    if state["pending"]:
        action, reason = "review_original", "candidate_not_checked"
    elif next_target and left > 0:
        action, reason = "search_local", "required_evidence_missing" if gaps else "counterevidence_check_needed"
    elif not gaps and not probe:
        if state["intent"] == "systematic":
            action, reason = "report_partial", "systematic_search_protocol_required"
        else:
            action, reason = "answer", "requirements_met_with_disagreement" if any(row["status"] == "mixed" for row in coverage) else "requirements_met"
    else:
        reason = "local_budget_reached" if next_target else "targeted_local_queries_checked"
        if state["external_finished"]:
            action, reason = "report_partial", "external_search_finished_with_gaps"
        elif outside_targets and state["external"] == "approved":
            action = "search_external"
        elif outside_targets and state["external"] == "offer":
            action = "offer_external"
        else:
            action = "report_partial"
    external_target = outside_targets[0] if action in {"offer_external", "search_external"} else None
    return {"check_id": check_id, "query": state["request"]["query"], "scope": state["request"]["sources"],
            "eligibility": state["eligibility"], "coverage": coverage, "gaps": gaps, "stale_observations": stale,
            "counterevidence_check_pending": probe,
            "next_step": action, "reason": reason, "local_searches_remaining": left,
            "local_checks": [{k: v for k, v in check.items() if k != "pages"} for check in state["checks"]],
            "target": next_target if action == "search_local" else external_target, "pending_pages": state["pending"]}
