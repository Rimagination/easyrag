"""Turn table evidence into a compact answer with one source per verified value."""

from pathlib import Path

from .page_focus import _normalize


def _markdown(text):
    return " ".join(str(text).split()).replace("|", "\\|").replace("[", "\\[").replace("]", "\\]")


def _coordinates(cell):
    return cell["physical_page"], cell["table"], cell["row"], cell["column"]


def add_verified(entry, citations, proof, path, status="located"):
    cell, page = proof["cell"], proof["physical_page"]
    citations.append({"number": len(citations) + 1, "document_id": proof["document_id"],
                      "file_sha256": proof["file_sha256"], "physical_page": page, "table": proof["table"],
                      "row": cell["row"], "column": cell["column"], "url": f"{Path(path).resolve().as_uri()}#page={page}"})
    header = proof.get("table_header_physical_page")
    if header and header != page:
        citations[-1].update(header_physical_page=header, header_url=f"{Path(path).resolve().as_uri()}#page={header}")
    entry.update(status=status, value=cell["text"], citation=len(citations),
                 row_label_path=cell["row_label_path"], column_label_path=cell["column_label_path"])


def table_answer(index, search):
    follow = search.get("evidence_follow_up") or {}
    documents = search["documents"]
    evidence = documents[0]["evidence"][0] if documents and documents[0]["evidence"] else {}
    raw = evidence.get("table_cells", ())
    tasks = follow.get("planned_cells") or evidence.get("table_coverage", {}).get("planned_cells") or []
    if raw and not tasks:
        # Older stored search results provided printed labels without a requested-slot list.
        tasks = [dict(entity=cell["row_label"], metric=cell["column_label"], status="located") for cell in raw]
    bound = {(cell.get("requested_entity", cell["row_label"]), cell.get("requested_metric", cell["column_label"])): cell
             for cell in raw}
    records = []
    citations = []
    document_id = evidence.get("document_id") or (documents[0]["document_id"] if documents else None)
    path = evidence.get("locator", {}).get("path")
    matched = []
    for task in tasks:
        entity, metric = task["entity"], task["metric"]
        cell = bound.get((entity, metric))
        if cell is None and task["status"] == "located":
            # Older stored spans do not identify the requested slot by name.
            candidates = [item for item in raw if "requested_entity" not in item
                          and metric in (item.get("metric"), item["column_label"])
                          and _normalize(entity).casefold() in _normalize(item["row_label"]).casefold()]
            if len(candidates) == 1:
                cell = candidates[0]
        matched.append(cell if task["status"] != "missing" else None)
    positions = [_coordinates(cell) for cell in matched if cell]
    proofs = index.read_cells(document_id, positions) if document_id and path else {}
    for task, cell in zip(tasks, matched):
        entry = {"entity": task["entity"], "metric": task["metric"], "status": "missing"}
        if cell:
            proof = proofs.get(_coordinates(cell))
            if proof and _same_cell(proof, cell):
                add_verified(entry, citations, proof, path, task["status"])
        records.append(entry)
    return format_answer(records, citations)


def format_answer(records, citations):
    """Keep host readings separate from values independently verified by the index."""
    markdown = []
    links = {}
    for row in records:
        label = f"{_markdown(row['entity'])} · {_markdown(row['metric'])}"
        if row.get("statistic"):
            label += " · " + _markdown(row["statistic"])
        if row["status"] == "missing":
            note = {"unclear": "读数不清", "not_visible": "截图未显示", "conflict": "证据冲突"}.get(
                row.get("review_reason"))
            status = f"待核（{note}）" if note else "缺失"
            markdown.append(f"- {label}：{status}")
        else:
            ref = citations[row["citation"] - 1]
            link = links.setdefault(ref["url"], f"easyrag-source-{len(links) + 1}")
            note = "（智能体读图）" if row["status"] == "agent_read" else ""
            if row["status"] == "source_placeholder":
                note = "（原表占位符，请核对表注，不能按零处理）"
            markdown.append(f"- {label}：{_markdown(row['value'])}{note} [{ref['number']}][{link}]")
            if ref.get("header_url"):
                heading = links.setdefault(ref["header_url"], f"easyrag-source-{len(links) + 1}")
                markdown[-1] += f" [表头第 {ref['header_physical_page']} 页][{heading}]"
    if links:
        markdown.extend(["", *(f"[{label}]: <{url}>" for url, label in links.items())])
    return {"records": records, "citations": citations,
            "complete": bool(records) and all(row["status"] in {"located", "source_not_reported"} for row in records),
            "answer_markdown": "\n".join(markdown) if markdown else "缺失：未能核实所问的行列。"}


def _same_cell(proof, cell):
    # A read-back confirms the value at its original coordinates. A printed
    # absence is a sourced finding, and remains distinct from a retrieval gap.
    issue = proof.get("verification", {})
    source_missing = cell.get("source_not_reported") and set(issue.get("issues", ())) <= {"source_placeholder"}
    return (proof.get("source_state") == "same_version" and proof.get("file_sha256") == cell.get("file_sha256")
            and proof.get("physical_page") == cell.get("physical_page")
            and (issue.get("status") == "located" or source_missing)
            and proof["cell"]["text"] == cell["text"] and proof["cell"]["bbox"] == cell["bbox"])
