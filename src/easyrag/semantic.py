"""Offline dense retrieval with local Sentence Transformers or Ollama."""

from __future__ import annotations

from array import array
from functools import lru_cache
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import subprocess
import socket
from threading import Lock
from time import monotonic, sleep
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .index import Index

SCIENTIFIC_RETRIEVAL = (
    "Given a scientific research question, retrieve passages from papers "
    "that provide the evidence required to answer the question."
)
PROMPTS = {
    "plain": ("", ""),
    "qwen": (f"Instruct: {SCIENTIFIC_RETRIEVAL}\nQuery: ", ""),
    "octen": (f"Instruct: {SCIENTIFIC_RETRIEVAL}\nQuery: ", "- "),
}
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS vector_model (id INTEGER PRIMARY KEY CHECK(id=1), "
    "path TEXT NOT NULL, fingerprint TEXT NOT NULL, device TEXT NOT NULL, settings TEXT NOT NULL DEFAULT '{}')",
    "CREATE TABLE IF NOT EXISTS vectors (evidence_id TEXT PRIMARY KEY "
    "REFERENCES evidence(id) ON DELETE CASCADE, embedding BLOB NOT NULL)",
)


class BackendUnavailable(RuntimeError):
    """The configured local inference backend cannot serve queries."""


_OLLAMA_START = Lock()


def _fingerprint(model_path: Path) -> str:
    if not model_path.is_dir():
        raise ValueError("Provide a local Sentence Transformers model directory")
    items = []
    for path in sorted(model_path.rglob("*")):
        if path.is_file() and ".cache" not in path.relative_to(model_path).parts:
            stat = path.stat()
            items.append((path.relative_to(model_path).as_posix(), stat.st_size, stat.st_mtime_ns))
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()


@lru_cache(maxsize=1)
def _model(path: str, signature: str, device: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError("Install the optional semantic dependencies for Sentence Transformers") from error
    model_config = Path(path) / "config.json"
    if model_config.is_file() and json.loads(model_config.read_text(encoding="utf-8")).get("model_type") == "qwen3_vl":
        raise ValueError("Qwen3-VL checkpoints require the model-specific vision embedding adapter")
    model = SentenceTransformer(path, local_files_only=True, trust_remote_code=False, device=device,
                                model_kwargs={"dtype": "auto"} if device == "cuda" else {})
    if device == "cuda" and os.environ.get("EASYRAG_ENCODER_FP16") == "1":
        model.half()
    model.max_seq_length = min(512, model.max_seq_length)
    return model


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _loopback(endpoint: str) -> str:
    target = urlsplit(endpoint)
    host = target.hostname
    try:
        local = host == "localhost" or (host is not None and ipaddress.ip_address(host).is_loopback)
    except ValueError:
        local = False
    if (not local or target.scheme != "http" or target.username or target.password
            or target.path not in {"", "/"} or target.query or target.fragment):
        raise ValueError("Ollama must be an HTTP loopback URL such as http://127.0.0.1:11434")
    return endpoint.rstrip("/")


def _request(endpoint: str, path: str, payload: dict | None = None, *, timeout=None) -> dict:
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(_loopback(endpoint) + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with opener.open(req, timeout=timeout or (120 if payload is not None else 3)) as response:
            return json.load(response)
    except (URLError, TimeoutError, ValueError) as error:
        raise BackendUnavailable(f"Ollama request failed at {endpoint}: {error}") from error


def _listening(endpoint):
    """Bound the Windows refused-connection delay for a managed local server."""
    url = urlsplit(_loopback(endpoint))
    try:
        with socket.create_connection((url.hostname, url.port or 80), timeout=.12):
            return True
    except OSError:
        return False


def _model_catalog(endpoint: str) -> dict:
    settings = os.getenv("EASYRAG_OLLAMA_MODELS")
    if not settings or os.getenv("EASYRAG_MANAGED_OLLAMA_URL") != endpoint:
        return _request(endpoint, "/api/tags")
    with _OLLAMA_START:
        if _listening(endpoint):
            return _request(endpoint, "/api/tags")
        try:
            root = Path(settings).expanduser().resolve(strict=True)
            env = dict(os.environ, OLLAMA_HOST=endpoint, OLLAMA_MODELS=str(root),
                       OLLAMA_NO_CLOUD="1", OLLAMA_NUM_PARALLEL="1")
            with (root / "easyrag-ollama.log").open("ab") as stream:
                process = subprocess.Popen(
                    ["ollama", "serve"], env=env, stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=stream,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    start_new_session=os.name != "nt",
                )
        except OSError as error:
            raise BackendUnavailable(f"Could not start the configured local Ollama: {error}") from error
        until = monotonic() + 12
        while monotonic() < until and process.poll() is None:
            if _listening(endpoint):
                try:
                    return _request(endpoint, "/api/tags")
                except BackendUnavailable:
                    pass
            sleep(.08)
        raise BackendUnavailable(f"Managed Ollama did not start. See {root / 'easyrag-ollama.log'}")


def _ollama_digest(endpoint: str, name: str) -> str:
    for model in _model_catalog(endpoint).get("models", []):
        if name in {model.get("name"), model.get("model")} and model.get("digest"):
            return model["digest"]
    raise ValueError(f"Model {name!r} is not installed on Ollama at {endpoint}")


def _encode_ollama(endpoint: str, model: str, texts: list[str]) -> list:
    result = _request(endpoint, "/api/embed", {
        "model": model, "input": texts, "keep_alive": "5m", "truncate": True,
        "options": {"num_ctx": 2048},
    })
    vectors = result.get("embeddings")
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise BackendUnavailable("Ollama returned an unexpected number of embeddings")
    return vectors


def _load_extension(db):
    try:
        import sqlite_vec
    except ImportError as error:
        raise RuntimeError("Install sqlite-vec before using hybrid search") from error
    db.enable_load_extension(True)
    try:
        sqlite_vec.load(db)
    finally:
        db.enable_load_extension(False)


def _blob(vector) -> bytes:
    if hasattr(vector, "astype"):
        return vector.astype("<f4").tobytes()
    nums = array("f", vector)
    if not nums or not all(math.isfinite(value) for value in nums):
        raise BackendUnavailable("Embedding model returned an empty or non-finite vector")
    import sys

    if sys.byteorder != "little":
        nums.byteswap()
    return nums.tobytes()


def embedding_scope(sources, document_ids):
    source_filter = f"AND d.source IN ({','.join('?' for _ in sources)})" if sources else ""
    document_filter = f"AND e.document_id IN ({','.join('?' for _ in document_ids)})" if document_ids else ""
    return f"{source_filter} {document_filter}", (*sources, *document_ids)


def _embed(index, identifier, fingerprint, device, settings, batch, encode, sources, document_ids) -> dict:
    if not 1 <= batch <= 128:
        raise ValueError("Embedding batch must be between 1 and 128")
    new_count = 0
    _, doc_prefix = PROMPTS[settings.get("prompt", "plain")]
    with index.connect(write=True) as db:
        for statement in _SCHEMA:
            db.execute(statement)
        if "settings" not in {row["name"] for row in db.execute("PRAGMA table_info(vector_model)")}:
            db.execute("ALTER TABLE vector_model ADD COLUMN settings TEXT NOT NULL DEFAULT '{}'")
        state = db.execute("SELECT * FROM vector_model WHERE id=1").fetchone()
        changed = state is not None and ((state["path"], state["fingerprint"]) != (identifier, fingerprint)
                                         or json.loads(state["settings"]) != settings)
        if changed and (sources or document_ids):
            raise BackendUnavailable("The indexed model changed during setup. Retry the semantic search.")
        if state is None or changed:
            db.execute("DELETE FROM vectors")
        if state is None or changed or state["device"] != device:
            db.execute("INSERT OR REPLACE INTO vector_model VALUES (1,?,?,?,?)",
                       (identifier, fingerprint, device, json.dumps(settings, sort_keys=True)))
        scope, parameters = embedding_scope(sources, document_ids)
        cursor = db.execute(f"""
            SELECT e.id, e.quote, d.title FROM evidence e JOIN documents d ON d.id=e.document_id
            LEFT JOIN vectors v ON v.evidence_id = e.id WHERE v.evidence_id IS NULL {scope} ORDER BY e.rowid
        """, parameters)
        while items := cursor.fetchmany(batch):
            texts = [f"{doc_prefix}{row['title']}\n{row['quote']}" for row in items]
            unique = list(dict.fromkeys(texts))
            features = {text: _blob(vector) for text, vector in zip(unique, encode(unique), strict=True)}
            db.executemany("INSERT INTO vectors(evidence_id,embedding) VALUES (?,?)",
                           [(row["id"], features[text]) for row, text in zip(items, texts, strict=True)])
            new_count += len(items)
        total = db.execute("SELECT count(*) FROM vectors").fetchone()[0]
    return {"model": identifier, "new_embeddings": new_count, "total_embeddings": total, "device": device}


def embed(index: Index, path: Path, device: str = "cpu", batch: int = 16,
          prompt: str = "plain", *, sources=(), document_ids=()) -> dict:
    path = path.resolve(strict=True)
    signature = _fingerprint(path)
    model = _model(str(path), signature, device)
    settings = {} if prompt == "plain" else {"prompt": prompt}
    return _embed(index, str(path), signature, device, settings, batch, lambda texts: model.encode(
        texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False,
    ), sources, document_ids)


def embed_ollama(index: Index, name: str, endpoint: str, prompt: str, batch: int,
                 *, sources=(), document_ids=()) -> dict:
    endpoint = _loopback(endpoint)
    fingerprint = _ollama_digest(endpoint, name)
    settings = {"endpoint": endpoint, "prompt": prompt}
    return _embed(index, name, fingerprint, "ollama", settings, batch,
                  lambda texts: _encode_ollama(endpoint, name, texts), sources, document_ids)


def embed_gguf(index: Index, path: Path, executable: Path, *, sources=(), document_ids=()) -> dict:
    from .local_encoder import encode, model_digest, standard_models, vulkan_executable

    signature = model_digest(path)
    settings = {"prompt": "qwen", "llama_server": str(executable)}
    device = "vulkan" if standard_models() and executable == vulkan_executable() else "cpu"
    return _embed(index, str(path), signature, device, settings, 16,
                  lambda texts: encode(executable, path, signature, texts), sources, document_ids)


def vector_state(db):
    ready = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='vector_model'").fetchone()
    return db.execute("SELECT * FROM vector_model WHERE id=1").fetchone() if ready else None


def query_embeddings(db, queries: list[str]) -> list[bytes]:
    state = vector_state(db)
    if state is None:
        raise ValueError("Hybrid search requires an embedded index. Run easyrag embed or embed-ollama.")
    try:
        return _encode_queries(state, queries)
    except BackendUnavailable:
        raise
    except (OSError, ValueError, RuntimeError) as error:
        raise BackendUnavailable(f"The configured embedding model is unavailable: {error}") from error


def _encode_queries(state, queries):
    settings = json.loads(state["settings"]) if "settings" in state.keys() else {}
    query_prefix, _ = PROMPTS[settings.get("prompt", "plain")]
    name, signature = state["path"], state["fingerprint"]
    texts = [query_prefix + query for query in queries]
    if endpoint := settings.get("endpoint"):
        if _ollama_digest(endpoint, name) != signature:
            raise ValueError("The Ollama model has changed. Rebuild the EasyRAG embeddings.")
        vectors = _encode_ollama(endpoint, name, texts)
    elif executable := settings.get("llama_server"):
        from .local_encoder import encode, model_digest

        path = Path(name)
        try:
            unchanged = model_digest(path) == signature
        except OSError as error:
            raise BackendUnavailable(f"The local GGUF is unavailable: {error}") from error
        if not unchanged:
            raise BackendUnavailable("The local GGUF has changed. Rebuild the EasyRAG embeddings.")
        vectors = encode(Path(executable), path, signature, texts)
    else:
        if _fingerprint(Path(name)) != signature:
            raise ValueError("The local model files have changed. Rebuild the EasyRAG embeddings.")
        model = _model(name, signature, state["device"])
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return [_blob(vector) for vector in vectors]


def query_embedding(db, query: str) -> bytes:
    return query_embeddings(db, [query])[0]


def vector_hits(db, query: str, budget: int | None, sources, document_ids=(), *, embedding=None):
    if embedding is None:
        embedding = query_embedding(db, query)
    if budget is not None and not document_ids and (resident := getattr(db, "resident", None)):
        if snapshot := resident.get(db, sources):
            hits = snapshot.vector_hits(db, embedding, budget)
            if hits is not None:
                return hits
    _load_extension(db)
    scope, parameters = embedding_scope(sources, document_ids)
    limit = "LIMIT ?" if budget is not None else ""
    return db.execute(f"""
        SELECT e.id, e.document_id, e.token_text, e.quote, e.location, e.page, e.ordinal,
               d.title, d.path, d.digest, d.file_sha256, d.metadata,
               vec_distance_cosine(v.embedding, ?) AS distance
        FROM vectors v JOIN evidence e ON e.id=v.evidence_id
        JOIN documents d ON d.id=e.document_id
        WHERE 1=1 {scope}
        ORDER BY distance, e.id {limit}
    """, (embedding, *parameters, *((budget,) if limit else ()))).fetchall()
