"""Prepare local vectors on an approved connection or semantic retry."""

import json
import os
from pathlib import Path

from . import local_encoder, semantic

_LOCAL_TAGS = (
    ("easyrag-qwen3-embedding-06b-q8:latest", "qwen"),
    ("qwen3-embedding:0.6b", "qwen"),
    ("easyrag-octen-embedding-06b-q8-bench:latest", "octen"),
)


def _local_endpoints():
    if local_encoder.standard_models():
        # Existing indexes retain their backend. New ones use the verified Q8 file.
        return ()
    return dict.fromkeys(filter(None, [os.getenv("EASYRAG_MANAGED_OLLAMA_URL"), "http://127.0.0.1:11434"]))


def inspect_local_setup():
    """Read only known model locations and loopback catalogs. Never launch a service."""
    from http.client import HTTPException

    for endpoint in _local_endpoints():
        try:
            # _model_catalog can start a managed service. A guide may only inspect running ones.
            catalog = semantic._request(endpoint, "/api/tags")
            models = catalog.get("models") if isinstance(catalog, dict) else None
            if not isinstance(models, list):
                continue
            tags = [m.get("name") or m.get("model") for m in models if isinstance(m, dict)]
            for tag, _ in _LOCAL_TAGS:
                if tag in tags:
                    return {"state": "candidate", "model": tag, "backend": "ollama"}
        except (semantic.BackendUnavailable, OSError, ValueError, HTTPException):
            continue
    if not local_encoder.native_supported():
        return {"state": "not_found"}
    try:
        model, executable = local_encoder.native_assets()
        cached = local_encoder._model_is_cached(model)
        runtime = executable.is_file()
    except (OSError, ValueError, RuntimeError):
        return {"state": "unknown"}
    if cached and runtime:
        return {"state": "candidate", "model": local_encoder.MODEL, "backend": "gguf"}
    if local_encoder.standard_models():
        return {"state": "repair", "model_cached": cached, "runtime_found": runtime}
    return {"state": "partial" if cached or runtime else "not_found",
            "model_cached": cached, "runtime_found": runtime,
            "optional_bytes": (0 if cached else local_encoder.MODEL_SIZE)
                              + (0 if runtime else local_encoder.RUNTIME_SIZE)}


def prepare(index, allow_download=False, *, sources=(), document_ids=(), expected_download_bytes=None):
    """Reuse the indexed model first, including its backend and input format."""
    if not index.db_path.is_file():
        return {"status": "unavailable", "reason": "no_index"}
    scope, parameters = semantic.embedding_scope(sources, document_ids)
    filters = {"sources": sources, "document_ids": document_ids}
    with index.connect() as db:
        state = semantic.vector_state(db)
        join = "LEFT JOIN vectors v ON v.evidence_id = e.id" if state is not None else ""
        covered = "count(v.evidence_id)" if state is not None else "0"
        evidence, embedded_count = db.execute(f"""
            SELECT count(*), {covered} FROM evidence e JOIN documents d ON d.id=e.document_id
            {join} WHERE 1=1 {scope}
        """, parameters).fetchone()
    if not evidence:
        return {"status": "unavailable", "reason": "no_index"}

    if state is not None:
        try:
            if evidence == embedded_count:
                # The replay itself checks and uses this model. No rebuild is needed for this scope.
                return {"status": "ready", "model": state["path"]}
            with index.connect() as db:
                semantic.query_embedding(db, "EasyRAG")
            settings = json.loads(state["settings"]) if "settings" in state.keys() else {}
            if endpoint := settings.get("endpoint"):
                embedded = semantic.embed_ollama(index, state["path"], endpoint, settings.get("prompt", "plain"), 32,
                                                 **filters)
            elif executable := settings.get("llama_server"):
                embedded = semantic.embed_gguf(index, Path(state["path"]), Path(executable), **filters)
            else:
                embedded = semantic.embed(index, Path(state["path"]), state["device"], 16,
                                          settings.get("prompt", "plain"), **filters)
            return {"status": "ready", **embedded}
        except (OSError, ValueError, RuntimeError) as error:
            return {"status": "unavailable", "reason": "configured_model_unavailable", "error": str(error)}

    for endpoint in _local_endpoints():
        try:
            models = semantic._model_catalog(endpoint).get("models", [])
            tags = {item.get("name") or item.get("model") for item in models}
            for tag, prompt in _LOCAL_TAGS:
                if tag in tags:
                    return {"status": "ready", **semantic.embed_ollama(index, tag, endpoint, prompt, 32, **filters)}
        except (semantic.BackendUnavailable, OSError, ValueError):
            continue

    if not local_encoder.native_supported():
        return {"status": "unavailable", "reason": "no_compatible_model"}
    model, executable = local_encoder.native_assets()
    download_bytes = ((0 if local_encoder._model_is_cached(model) else local_encoder.MODEL_SIZE)
                      + (0 if executable.is_file() else local_encoder.RUNTIME_SIZE))
    if download_bytes and local_encoder.standard_models():
        return {"status": "unavailable", "reason": "repair_standard_components"}
    if download_bytes and (not allow_download or download_bytes != expected_download_bytes):
        return {"status": "download_required", "download_bytes": download_bytes,
                "model": local_encoder.MODEL, "evidence_to_index": evidence}
    if download_bytes:
        local_encoder.provision(model, executable)
    return {"status": "ready", **semantic.embed_gguf(index, model, executable, **filters)}
