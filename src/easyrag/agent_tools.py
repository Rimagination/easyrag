"""Authenticated loopback hosting for independent agent sessions.

Only the host lives across questions. The caller owns the Index and the model
session. The host never stores credentials on disk.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import re
import secrets
import socket
import threading
import time

READ_TOOLS = frozenset({
    "easyrag_investigate", "easyrag_compare_evidence",
    "easyrag_outline", "easyrag_read_section", "easyrag_page_coverage",
    "easyrag_extract_evidence", "easyrag_search", "easyrag_document", "easyrag_read", "easyrag_read_page",
    "easyrag_render_page", "easyrag_read_cell", "easyrag_table_answer", "easyrag_cite",
})


class _LocalOnly:
    def __init__(self, app, port, token):
        self.app = app
        self.host = f"127.0.0.1:{port}".encode()
        self.authorization = b"Bearer " + token.encode("ascii")

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            if (headers.get(b"host") != self.host or b"origin" in headers
                    or not hmac.compare_digest(headers.get(b"authorization", b""), self.authorization)):
                await send({"type": "http.response.start", "status": 403, "headers": []})
                await send({"type": "http.response.body", "body": b""})
                return
        await self.app(scope, receive, send)


class AgentTools:
    """Local read tools for a series of fresh agents. Use with a context manager."""

    def __init__(self, index):
        from .server import create_server
        self._init("easyrag", create_server(index), READ_TOOLS)

    @classmethod
    def from_server(cls, name, server, allowed):
        """Attach a fresh read-only companion server owned by the same host."""
        obj = cls.__new__(cls)
        obj._init(name, server, allowed)
        return obj

    def _init(self, name, server, allowed):
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,50}", name) or not allowed:
            raise ValueError("A simple server name and a nonempty allowlist are required")
        self.name = name
        self._app = server
        self._allowed = sorted(set(allowed))
        if not self._allowed:
            raise ValueError("The tool allowlist is empty")
        self._key = "EASYRAG_AGENT_" + name.upper() + "_TOKEN"
        self._token = None
        self._used = False

    def __enter__(self):
        return self.start()

    def start(self, *, port=0, token=None):
        """Bind only to loopback. An explicit port always requires a shared secret."""
        import uvicorn
        if not 0 <= port <= 65535:
            raise ValueError("Invalid local port")
        if (port or token is not None) and not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", token or ""):
            raise ValueError("Set EASYRAG_RESIDENT_TOKEN to a random URL-safe token of 32–256 characters")

        if self._used:
            raise RuntimeError("Create a fresh tool host for each batch")
        self._used = True
        tools = asyncio.run(self._app.list_tools())
        for tool in tools:
            if tool.name not in self._allowed:
                self._app.remove_tool(tool.name)
            elif not tool.annotations or not tool.annotations.readOnlyHint:
                raise ValueError(f"Tool is not read-only: {tool.name}")
        if not set(self._allowed).issubset({tool.name for tool in tools}):
            raise ValueError("One or more requested tools are unavailable")
        self._app.settings.stateless_http = True
        self._app.settings.json_response = True
        self._token = token or secrets.token_urlsafe(32)
        self._socket = socket.socket()
        try:
            self._socket.bind(("127.0.0.1", port))
            port = self._socket.getsockname()[1]
            self._url = f"http://127.0.0.1:{port}/mcp"
            app = _LocalOnly(self._app.streamable_http_app(), port, self._token)
            config = uvicorn.Config(app, log_config=None, access_log=False, ws="none", lifespan="on",
                                    timeout_graceful_shutdown=3)
            self._server = uvicorn.Server(config)
            self._thread = threading.Thread(target=self._server.run, kwargs={"sockets": [self._socket]},
                                            daemon=True, name=f"easyrag-{self.name}")
            self._thread.start()
            stop = time.monotonic() + 10
            while not self._server.started:
                if not self._thread.is_alive() or time.monotonic() > stop:
                    raise RuntimeError("Local agent tool host did not start")
                time.sleep(.01)
            return self
        except BaseException:
            self.close()
            raise

    def configure(self, command, env):
        """Update caller-owned argv and child environment. No key in argv or on disk."""
        if not self._token or not self._thread.is_alive():
            raise RuntimeError("The tool host is not running")
        spec = ("{url=" + json.dumps(self._url) + ",bearer_token_env_var=" + json.dumps(self._key)
                + ",startup_timeout_sec=45,tool_timeout_sec=95,required=true,enabled_tools="
                + json.dumps(self._allowed) + "}")
        command.extend(["-c", f"mcp_servers.{self.name}={spec}"])
        env[self._key] = self._token

    def close(self):
        self._token = None
        if hasattr(self, "_server"):
            self._server.should_exit = True
        if hasattr(self, "_thread") and self._thread.is_alive():
            self._thread.join(5)
        if hasattr(self, "_socket"):
            self._socket.close()
        if hasattr(self, "_thread") and self._thread.is_alive():
            raise RuntimeError("Local tool host did not stop")

    def __exit__(self, *exc):
        self.close()


def _preload_embedding(state):
    """Warm only the configured managed endpoint, using no user content."""
    import os
    from . import semantic

    settings = json.loads(state["settings"]) if "settings" in state.keys() else {}
    endpoint = settings.get("endpoint")
    if (endpoint and endpoint == os.getenv("EASYRAG_MANAGED_OLLAMA_URL")
            and os.getenv("EASYRAG_OLLAMA_MODELS")):
        if semantic._ollama_digest(endpoint, state["path"]) != state["fingerprint"]:
            raise ValueError("The configured embedding model has changed")
        semantic._encode_ollama(endpoint, state["path"], ["warmup"])


def prepare_resident(index, sources=()):
    """Load the existing vectors and ranker, without indexing or reading any PDFs."""
    from concurrent.futures import ThreadPoolExecutor

    from . import research, semantic
    from .fast_index import load_numpy

    with index.connect() as db:
        state = semantic.vector_state(db)
        if state is None:
            raise ValueError("An existing vector index is required")
    with ThreadPoolExecutor(max_workers=3) as pool:
        embedding = pool.submit(_preload_embedding, state)
        load_numpy()
        vectors = pool.submit(index.warm_search, sources)
        ranker = pool.submit(research.start_reranker)
        ready = vectors.result()
        ranker.result()
        embedding.result()
    return bool(ready)


def start_resident(index, sources=()):
    """Start preparing alongside MCP imports. Call result() before relying on readiness."""
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="easyrag-startup")
    future = pool.submit(prepare_resident, index, tuple(sources))
    pool.shutdown(wait=False)
    return future


def serve_resident(index, port):
    """Run a read-only MCP endpoint until the owning user stops this process."""
    import os
    import sys

    token = os.environ.pop("EASYRAG_RESIDENT_TOKEN", "")
    sources = json.loads(os.getenv("EASYRAG_WORKSPACE_SOURCES", "[]"))
    if not isinstance(sources, list) or not all(isinstance(s, str) and s for s in sources):
        raise ValueError("Expected a list of source names")
    if not 0 <= port <= 65535 or not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", token):
        raise ValueError("Set a valid port and EASYRAG_RESIDENT_TOKEN")
    startup = start_resident(index, sources)
    host = None
    try:
        host = AgentTools(index)
        host.start(port=port, token=token)
        loaded = startup.result()
        print(f"EasyRAG read-only MCP {host._url} (vectors in memory: {loaded})",
              file=sys.stderr, flush=True)
        host._thread.join()
    except KeyboardInterrupt:
        pass
    finally:
        if host:
            host.close()
        if not startup.done():
            from concurrent.futures import wait
            wait([startup])
        if index.resident is not None:
            index.resident.close()
