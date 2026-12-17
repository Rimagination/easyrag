"""Shared evidence identities and read-time validation for saved research."""


def work_id(document_id, sha, doi):
    from .source_links import normalize_doi

    normalized = normalize_doi(doi)
    if normalized.startswith("10.") and "/" in normalized:
        return "doi:" + normalized
    return "sha256:" + sha if sha else "record:" + document_id


def cell_id(doc_id, sha, page, table, row, column):
    return f"cell:{doc_id}:{sha}:{page}:{table}:{row}:{column}"


def coverage_state(verified, mixed, stale):
    if verified:
        return "conflict" if mixed else "verified"
    return "stale" if stale else "candidate"


def current_proof(index, proof, versions, *, allow_synthetic=True):
    """A refresh may retain a document ID while changing the original bytes."""
    doc_id = proof.get("document_id")
    if not doc_id or not proof.get("source") or not proof.get("file_sha256"):
        return False
    if doc_id not in versions:
        try:
            paper = index.document(doc_id)
        except (OSError, ValueError):
            versions[doc_id] = None
        else:
            usable = paper["source_state"] == "same_version" and (
                allow_synthetic or not (paper.get("metadata") or {}).get("synthetic"))
            versions[doc_id] = paper if usable else None
    paper = versions[doc_id]
    if not paper or (paper["source"], paper["locator"]["file_sha256"]) != (proof["source"], proof["file_sha256"]):
        return False
    if uri := paper["locator"].get("uri"):
        if proof.get("physical_page") and uri.lower().endswith(".pdf"):
            uri += f"#page={proof['physical_page']}"
        proof["uri"] = uri
    return True


def refresh_saved(index, result, *, versions=None):
    """Recheck once per document, never write through to the historical record."""
    if versions is None:
        versions = {}
    stale = False
    for row in result.get("findings", []):
        proof = row.get("proof") or {}
        doc_id = proof.get("document_id")
        if not doc_id or not proof.get("file_sha256"):
            row.setdefault("evidence_state", "candidate")
            continue
        if not current_proof(index, proof, versions):
            stale = True
            row.update(status="失效", value="", proof=None, evidence_state="stale",
                       note="原件已变更或不可访问，请重新核查。")
            row.pop("reference", None)
            row["study"] = ""
            continue
        proof["work_id"] = work_id(doc_id, proof["file_sha256"], proof.get("doi"))
        row["evidence_state"] = {"已定位": "verified", "冲突": "conflict"}.get(row["status"], "candidate")
    if stale:
        result.pop("coverage", None)
        result["evidence_state"] = "stale"
        if "summary" in result:
            result["summary"] = "部分原件已失效，请重新核查后再引用。"
            result["answer_parts"] = [result["summary"]]
    return result
