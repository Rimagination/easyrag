import http.client
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock

from easyrag.agent_batch import AgentBatch
from easyrag.agent_tools import AgentTools, READ_TOOLS


class ToolHostTests(unittest.TestCase):
    def test_protected_loopback_and_cleanup(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        host = AgentTools(Mock(home=home))
        env, args = {}, []
        with host:
            host.configure(args, env)
            self.assertEqual(set(host._allowed), READ_TOOLS)
            token, = env.values()
            self.assertNotIn(token, str(args))
            address = host._socket.getsockname()
            self.assertEqual(address[0], "127.0.0.1")
            for headers in ({}, {"Authorization": "Bearer wrong"},
                            {"Origin": "http://localhost", "Authorization": "Bearer " + token}):
                conn = http.client.HTTPConnection(*address, timeout=3)
                try:
                    conn.request("GET", "/mcp", headers=headers)
                    self.assertEqual(conn.getresponse().status, 403)
                finally:
                    conn.close()
        self.assertFalse(host._thread.is_alive())
        self.assertIsNone(host._token)
        with self.assertRaises(RuntimeError):
            host.configure([], {})

    def test_unknown_or_writable_tools_are_rejected_before_binding(self):
        from mcp.server.fastmcp import FastMCP
        for name in ("unknown", "write"):
            app = FastMCP("example")

            @app.tool()
            def write() -> bool:
                return True

            with self.assertRaises(ValueError):
                with AgentTools.from_server("example", app, [name]):
                    self.fail("Unverified tools must never be served")


class AgentBatchTests(unittest.TestCase):
    def setUp(self):
        host = SimpleNamespace(name="example", _allowed=["read"])
        self.batch = AgentBatch([host], cwd=Path.cwd(), model="selected")
        self.batch._process = Mock()
        self.batch._process.poll.return_value = None
        self.batch.close = Mock()
        self.start = dict(thread=dict(ephemeral=True, turns=[], id="A"), model="selected",
                          approvalPolicy="never", sandbox={"type": "readOnly"}, cwd=str(Path.cwd()))
        self.allowed = dict(data=[dict(name="example", tools={"read": {}})])

    def test_rejects_history_extra_tools_wrong_model_and_reuse(self):
        for change in (dict(thread=dict(ephemeral=True, turns=["other"], id="a")),
                       dict(sandbox=dict(type="readOnly", networkAccess=True)), dict(model="fallback")):
            self.batch._request = Mock(return_value={**self.start, **change})
            with self.assertRaises(RuntimeError):
                self.batch._new_thread()
        self.batch._request = Mock(side_effect=[self.start, dict(data=[dict(name="other", tools={"x": {}})]),
                                                self.start])
        with self.assertRaisesRegex(RuntimeError, "Unexpected tools"):
            self.batch._new_thread()
        with self.assertRaisesRegex(RuntimeError, "reused"):
            self.batch._new_thread()

    def test_different_ids_ignore_stale_events_and_release_each_subscription(self):
        def request(method, params, observe=None):
            if method == "thread/start":
                self.assertTrue(params["ephemeral"])
                return self.start
            if method == "mcpServerStatus/list":
                return self.allowed
            if method == "thread/unsubscribe":
                released.append(params["threadId"])
                return {"status": "unsubscribed"}
            self.assertEqual(method, "turn/start")
            tid = params["threadId"]
            turn = dict(id=tid + "-turn", status="completed")
            for name, data in [
                ("turn/started", {"turn": turn}),
                ("thread/tokenUsage/updated", dict(turnId=turn["id"], tokenUsage=dict(total=dict(totalTokens=5)))),
                ("item/completed", dict(item=dict(type="agentMessage", text=tid))),
                ("turn/completed", {"turn": turn}),
            ]:
                observe(dict(method=name, params=dict(threadId=tid, **data)))
            observe(dict(method="item/completed", params=dict(threadId="other", item=dict(type="agentMessage", text="old"))))
            return {"turn": turn}

        released = []
        self.batch._request = request
        for tid in ("A", "B"):
            self.start["thread"]["id"] = tid
            result = self.batch.ask("same question")
            self.assertEqual(result["answer"], tid)
            self.assertEqual(result["usage"]["totalTokens"], 5)
            self.assertGreaterEqual(result["seconds"], result["startup"] + result["shutdown"])
        self.assertEqual(released, ["A", "B"])

    def test_timeout_closes_batch(self):
        self.batch._request = Mock(side_effect=TimeoutError)
        with self.assertRaises(TimeoutError):
            self.batch.ask("test")
        self.batch.close.assert_called_once()
