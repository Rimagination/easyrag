"""Save the evidence behind a chat synthesis for later views and exports."""

import json
from pathlib import Path
import re
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, HttpUrl

from .evidence_state import refresh_saved
from .index import Index
from .measurements import MeasurementWitness, measurement_issue, quote_contains
from .source_links import SourceLinks
from .spreadsheet import evidence_workbook
from .workspace import check_findings


class PassageReference(BaseModel):
    kind: Literal["quote"]
    evidence_id: str = Field(min_length=1, max_length=160)


class CellReference(BaseModel):
    kind: Literal["cell"]
    document_id: str = Field(min_length=1, max_length=160)
    page: int = Field(ge=1)
    table: int = Field(ge=1)
    row: int = Field(ge=1)
    column: int = Field(ge=1)


class PublicReference(BaseModel):
    kind: Literal["public"]
    title: str = Field(min_length=1, max_length=500)
    url: HttpUrl
    doi: str = Field(default="", max_length=200)
    locator: str = Field(min_length=1, max_length=200, description="Page, section, table or figure in the public source")
    quote: str = Field(min_length=1, max_length=1500, description="Short excerpt already checked against the public source")


Reference = Annotated[PassageReference | CellReference | PublicReference, Field(discriminator="kind")]


class Finding(BaseModel):
    field: str = Field(min_length=1, max_length=300)
    group: str = Field(default="", max_length=500, description="Study group, comparator and relevant conditions")
    value: str = Field(default="", max_length=700, description="Exact source value or short phrase")
    unit: str = Field(default="", max_length=100)
    note: str = Field(default="", max_length=1000)
    study: str = Field(default="", max_length=500, description="Study label for a finding with no source reference")
    reference: Reference | None = None
    measurement: MeasurementWitness | None = None


def verify_findings(index, findings, sources, *, allow_public=True):
    local = []
    for finding in findings:
        item = finding.model_dump(exclude={"study"})
        if isinstance(finding.reference, PublicReference):
            url = finding.reference.url
            if not allow_public or url.username is not None or url.password is not None:
                raise ValueError("此证据表无法写入该库外来源。")
            item["reference"] = None
        local.append(item)
    rows = check_findings(index, sources, {"summary": "", "findings": local}, max_findings=None)["findings"]
    for row, finding in zip(rows, findings, strict=True):
        ref = finding.reference
        if isinstance(ref, PublicReference):
            row["proof"] = {"source": "库外", "title": ref.title, "doi": ref.doi,
                            "uri": str(ref.url), "location": ref.locator, "quote": ref.quote}
            witness = finding.measurement
            if not quote_contains(finding.value, ref.quote):
                row["note"] = "所给出处的原文摘录未直接支持该取值。"
            elif issue := measurement_issue(finding.model_dump(), row["proof"], witness):
                row["note"] = issue
            else:
                if witness:
                    row["proof"]["measurement"] = witness.model_dump()
                row.update(value=finding.value, status="库外摘录")
        row["study"] = row["proof"]["title"] if row["proof"] else finding.study
    return rows


def save_table(index, question, findings, sources, *, allow_public=True, coverage=None):
    rows = verify_findings(index, findings, sources, allow_public=allow_public)
    table = {"table_id": uuid4().hex, "question": question, "sources": sources, "findings": rows}
    if coverage is not None:
        table["coverage"] = coverage
    directory = _directory(index.home)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{table['table_id']}.json").open("x", encoding="utf-8") as stream:
        json.dump(table, stream, ensure_ascii=False)
    return table


def saved_table_ids(home):
    for path in sorted(_directory(home).glob("*.json")):
        if re.fullmatch(r"[0-9a-f]{32}", path.stem):
            yield path.stem


def read_table(home, table_id, allowed_sources=(), *, historical=False):
    if not re.fullmatch(r"[0-9a-f]{32}", table_id):
        raise ValueError("证据表编号无效。")
    try:
        table = json.loads((_directory(home) / f"{table_id}.json").read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError("当前资料库找不到这张证据表。") from error
    if allowed_sources and (not table["sources"] or not set(table["sources"]) <= set(allowed_sources)
                            or any((row["proof"] or {}).get("source") == "库外" for row in table["findings"])):
        raise ValueError("证据表超出当前课题范围。")
    index = Index(home)
    if not historical and index.db_path.exists():
        refresh_saved(index, table)
    return table


def export_table(home, table, *, index=None, sources=()):
    checker = index or Index(home)
    if checker.db_path.exists():
        refresh_saved(checker, table)
    if table.get("evidence_state") == "stale":
        raise ValueError("证据表包含失效原件。请重新核查后导出。")
    headers = ["问题", "文档", "比较与条件", "指标", "原文值", "单位", "状态", "备注", "资料来源", "DOI",
               "PDF 物理页", "原文位置", "表", "行", "列", "原文摘录", "原文链接", "证据 ID", "文件 SHA-256", "文献 ID", "证据状态"]
    rows = [headers]
    links = SourceLinks(index, sources)
    for row in table["findings"]:
        proof = dict(row["proof"] or {})
        target = links.resolve(proof)
        proof["uri"] = target["uri"]
        if target["kind"] == "local" and target["physical_page"]:
            proof["physical_page"] = target["physical_page"]
        rows.append([table["question"], *[row[key] for key in ("study", "group", "field", "value", "unit", "status", "note")],
                     *[proof.get(key) for key in ("source", "doi", "physical_page", "location", "table", "row", "column",
                                                 "quote", "uri", "evidence_id", "file_sha256", "work_id")],
                     row.get("evidence_state", "candidate")])
    workbook = evidence_workbook(rows, source_column=headers.index("原文链接"))
    directory = _directory(home)
    path = directory / f"evidence-{table['table_id'][:8]}-{uuid4().hex[:8]}.xlsx"
    with path.open("xb") as stream:
        stream.write(workbook)
    return {"table_id": table["table_id"], "path": str(path.resolve()), "rows": len(rows) - 1}


def _directory(home):
    return Path(home) / "evidence-tables"
