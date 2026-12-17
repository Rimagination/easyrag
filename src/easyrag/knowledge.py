"""Link local, source-checked observations across questions without copying their excerpts."""

from hashlib import sha256
from heapq import merge
from itertools import groupby
import json
from typing import Literal
from unicodedata import normalize
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .evidence_check import EvidenceCheck, study_count
from .evidence_tables import read_table, saved_table_ids
from .evidence_state import coverage_state, current_proof, work_id
from .index import source_state


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(min_length=1, max_length=300)
    predicate: str = Field(min_length=1, max_length=200, description="Include the direction of the claim")
    object: str = Field(min_length=1, max_length=300)
    conditions: str = Field(max_length=600, description="Population, comparator, dose, time and setting, or empty if unrestricted")

    @field_validator("*", mode="before")
    @classmethod
    def clean(cls, value):
        # Case and compatibility characters can distinguish scientific units.
        return " ".join(normalize("NFC", value).split()) if isinstance(value, str) else value

    @property
    def unit_id(self):
        return sha256(self.model_dump_json().encode()).hexdigest()


class KnowledgeLink(BaseModel):
    model_config = ConfigDict(extra="forbid")

    origin: Literal["check", "table"]
    origin_id: str = Field(pattern=r"^[0-9a-f]{32}$", description="check_id or table_id")
    row_number: int = Field(ge=1, description="Accepted observation number or one-based evidence table row")
    relationship: Literal["supports", "contradicts", "inconclusive", "descriptive"]
    rationale: str = Field(default="", max_length=600, description="Why this finding bears on this exact claim")


def _matches(terms, human, machine):
    fields = list(json.loads(human[0]["claim"]).values()) if human else []
    for row in machine:
        fields.extend(json.loads(row["claim"]).values())
        fields.append(row["excerpt"])
    text = normalize("NFC", " ".join(fields)).casefold()
    return all(term in text for term in terms)


def _evidence_key(row):
    proof = row["proof"]
    return (proof["file_sha256"], proof.get("physical_page"), proof.get("evidence_id"),
            proof.get("table"), proof.get("row"), proof.get("column"),
            row["field"], row["group"], row["value"], row["unit"])


class Knowledge:
    """One instance per tool call. Never cache file validity between requests."""

    def __init__(self, index, allowed_sources=()):
        self.checks = EvidenceCheck(index, allowed_sources)
        self.origins = {}
        self.versions = {}
        self.connected = set(index.searched_sources(allowed_sources))

    def _table(self, table_id):
        table = read_table(self.checks.index.home, table_id, self.checks.allowed_sources, historical=True)
        return table["question"], [{"row": row, "study_key": ""} for row in table["findings"]]

    def _origin(self, origin, origin_id):
        key = origin, origin_id
        if key not in self.origins:
            if origin == "table":
                self.origins[key] = self._table(origin_id)
            else:
                _, state = self.checks.read_record(origin_id)
                self.origins[key] = state["request"]["query"], state["observations"]
        return self.origins[key]

    def _local(self, row):
        proof = row.get("proof") or {}
        scope = self.checks.allowed_sources
        return (row["status"] == "已定位" and proof.get("document_id") and row["value"].strip()
                and (not scope or proof["source"] in scope))

    def _observation(self, link):
        question, items = self._origin(link["origin"], link["origin_id"])
        if not 1 <= link["row_number"] <= len(items):
            raise ValueError("找不到该证据行。")
        item = items[link["row_number"] - 1]
        if not self._local(item["row"]):
            raise ValueError("仅可关联当前范围内已定位的本地证据。")
        return question, item

    def _current(self, item):
        row = item["row"]
        proof = row["proof"]
        if not current_proof(self.checks.index, proof, self.versions, allow_synthetic=False):
            return False
        row["evidence_state"] = "verified"
        proof["work_id"] = work_id(proof["document_id"], proof["file_sha256"], proof.get("doi"))
        return True

    def _history(self):
        for check_id, state in self.checks.records():
            yield "check", check_id, state["request"]["query"], state["observations"]
        for table_id in saved_table_ids(self.checks.index.home):
            try:
                question, items = self._table(table_id)
            except (ValueError, OSError):
                continue
            yield "table", table_id, question, items

    def find_saved(self, query, sources, offset, limit):
        terms = normalize("NFC", query).casefold().split()
        matches = []
        for origin, origin_id, question, items in self._history():
            for number, item in enumerate(items, 1):
                row = item["row"]
                if not self._local(row) or (sources and row["proof"]["source"] not in sources):
                    continue
                text = " ".join([question, row["study"], row["group"], row["field"], row["value"],
                                 row["unit"], row["note"], row["proof"]["quote"]])
                text = normalize("NFC", text).casefold()
                if not all(term in text for term in terms) or not self._current(item):
                    continue
                if offset:
                    offset -= 1
                    continue
                if len(matches) == limit:
                    return {"matches": matches, "has_more": True}
                matches.append({"origin": origin, "origin_id": origin_id, "row_number": number,
                                "question": question, "finding": row})
        return {"matches": matches, "has_more": False}

    def save(self, claim, links, *, revise=False):
        unit_id = claim.unit_id
        entries = [link.model_dump() for link in links]
        keys = {(link.origin, link.origin_id, link.row_number) for link in links}
        if len(keys) != len(entries):
            raise ValueError("请为同一证据行仅提供一次判断。")
        for entry in entries:
            _, item = self._observation(entry)
            if not self._current(item):
                raise ValueError("该证据已变更、不可用或来自演示资料，请重新核对原件。")
        previous = self.search(unit_id=unit_id)["units"]
        with self.checks.store.connect() as db:
            for entry in entries:
                params = {**entry, "unit_id": unit_id, "claim": claim.model_dump_json()}
                db.execute("""
                    INSERT OR IGNORE INTO knowledge_links
                    VALUES (:unit_id, :claim, :origin, :origin_id, :row_number, :relationship, :rationale)
                """, params)
                where = """unit_id=:unit_id AND origin=:origin AND origin_id=:origin_id
                           AND row_number=:row_number AND (relationship<>:relationship OR rationale<>:rationale)"""
                if revise:
                    db.execute(f"UPDATE knowledge_links SET relationship=:relationship, rationale=:rationale WHERE {where}", params)
                elif db.execute(f"SELECT 1 FROM knowledge_links WHERE {where}", params).fetchone():
                    raise ValueError("该行已有不同判断。如需更正，请明确指定 revise。")
            changed = db.total_changes
        return {"changed_links": changed, "previous": previous[0] if previous else None,
                **self.search(unit_id=unit_id)["units"][0]}

    def _unit(self, records, sources, detail):
        evidence = {}
        observations = []
        stale = 0
        for record in records:
            try:
                question, item = self._observation(record)
            except (ValueError, OSError):
                # Missing origins and inaccessible projects must not reveal even a claim or its count.
                continue
            row = item["row"]
            if row["proof"]["source"] not in self.connected:
                continue
            if sources and row["proof"]["source"] not in sources:
                continue
            if not self._current(item):
                stale += 1
                continue
            observations.append(item)
            key = _evidence_key(row)
            finding = evidence.setdefault(key, {"finding": row, "links": []})
            finding["links"].append({"question": question, "study_key": item["study_key"],
                                     **{k: record[k] for k in KnowledgeLink.model_fields}})
        if not evidence and not stale:
            return None
        assessments = [{link["relationship"] for link in item["links"]} for item in evidence.values()]
        relations = set().union(*assessments)
        opposing = {"supports", "contradicts"}
        result = {"studies": study_count(observations), "findings": len(evidence), "stale_links": stale,
                  "relationships": sorted(relations), "mixed": opposing <= relations,
                  "same_finding_conflicts": sum(opposing <= labels for labels in assessments)}
        if detail:
            result["evidence"] = list(evidence.values())
        return result

    def search(self, query="", unit_id=None, sources=(), *, detail=False, offset=0, limit=10):
        from .knowledge_sync import candidates

        terms = normalize("NFC", query).casefold().split()
        sql = "SELECT * FROM knowledge_links"
        if unit_id:
            sql += " WHERE unit_id=?"
        sql += " ORDER BY unit_id, origin, origin_id, row_number"
        units = []
        scope = sources or self.checks.allowed_sources
        if self.checks.allowed_sources and not set(scope) <= self.checks.allowed_sources:
            raise ValueError("资料源超出当前课题范围。")
        versions = {}
        with self.checks.store.connect() as db:
            manual = db.execute(sql, (unit_id,) if unit_id else ())
            auto = candidates(self.checks.index, scope, unit_id)
            rows = merge(manual, auto, key=lambda r: r["unit_id"])
            for key, group in groupby(rows, key=lambda r: r["unit_id"]):
                linked, generated = [], []
                for record in group:
                    (linked if "origin" in record.keys() else generated).append(record)
                if terms and not _matches(terms, linked, generated):
                    continue
                unit = self._unit(linked, sources, detail)
                current = []
                for row in generated:
                    doc_id = row["document_id"]
                    if doc_id not in versions:
                        versions[doc_id] = source_state(row) == "same_version"
                    if versions[doc_id]:
                        current.append(row)
                if (unit is None and not current) or (terms and not _matches(terms, linked if unit else [], current)):
                    continue
                # Inaccessible human assessments must not contribute the displayed claim.
                claim = json.loads(linked[0]["claim"] if unit else current[0]["claim"])
                if unit is None:
                    unit = {"studies": 0, "findings": 0, "relationships": [], "mixed": False,
                            "same_finding_conflicts": 0, "stale_links": 0}
                unit["evidence_state"] = coverage_state(unit["findings"], unit["mixed"], unit["stale_links"])
                unit["candidate_count"] = len(current)
                unit["candidate_files"] = len({r["file_sha256"] for r in current})
                if detail:
                    unit.setdefault("evidence", [])
                    unit["candidates"] = [
                        {"claim": json.loads(r["claim"]), "status": "待复核", "evidence_state": "candidate",
                         **{k: r[k] for k in ("evidence_id", "document_id", "source", "title", "file_sha256",
                                             "physical_page", "location", "excerpt", "direction", "version")}}
                        for r in current]
                if offset:
                    offset -= 1
                    continue
                if limit is not None and len(units) == limit:
                    return {"units": units, "has_more": True}
                units.append({"unit_id": key, "claim": claim, **unit})
        return {"units": units, "has_more": False}

    def export(self, query, sources):
        units = [unit for unit in self.search(query, sources=sources, detail=True, limit=None)["units"]
                 if unit["evidence_state"] != "stale"]
        if not units:
            raise ValueError("当前范围没有匹配的知识元。")
        path = self.checks.index.home / f"knowledge-{uuid4().hex}.json"
        with path.open("x", encoding="utf-8") as stream:
            json.dump({"schema": "easyrag.knowledge.v1", "units": units}, stream, ensure_ascii=False, indent=2)
        return {"path": str(path), "units": len(units)}
