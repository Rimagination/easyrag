"""Short-lived, in-process tool hosting for batches of independent Codex invocations.

Only the host lives across questions. The caller owns the Index and the model
session. No configuration files, persistent HTTP endpoints or tokens are created.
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
    "easyrag_search", "easyrag_document", "easyrag_read", "easyrag_read_page",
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
        import uvicorn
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
        self._token = secrets.token_urlsafe(32)
        self._socket = socket.socket()
        try:
            self._socket.bind(("127.0.0.1", 0))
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
