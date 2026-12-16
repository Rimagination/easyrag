"""Reuse the local Codex process, never a research conversation or an answer."""
from __future__ import annotations

import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import tomllib
from threading import Lock, Thread
from time import perf_counter

from .agent_tools import AgentTools


class AgentBatch:
    """Serial batch with one ephemeral read-only Codex thread per question.

    Enter after the local tool hosts and exit before closing those hosts.
    The caller explicitly selects a working directory and answer model.
    """

    def __init__(self, hosts: list[AgentTools], *, cwd, model, effort="medium", executable="codex",
                 timeout=240, stderr=None):
        self.hosts = tuple(hosts)
        if not self.hosts or len({h.name for h in hosts}) != len(self.hosts):
            raise ValueError("Select one or more distinct tool hosts")
        self.cwd = Path(cwd).resolve(strict=True)
        self.model = model
        self.effort = effort
        self.timeout = timeout
        self.executable = str(executable)
        self.stderr = stderr
        self._seq = 0
        self._threads = set()
        self._messages = Queue()
        self._lock = Lock()
        self._process = None

    def __enter__(self):
        if self._process is not None:
            raise RuntimeError("A batch cannot be reused after close")
        env = os.environ.copy()
        cmd = [self.executable, "app-server", "--stdio",
               "-c", 'web_search="disabled"', "-c", 'sandbox_mode="read-only"', "-c", 'approval_policy="never"']
        # app-server merges MCP tables with the user's configuration. Disable
        # other providers for this child only, then check the actual tool set.
        config = Path(env.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml"
        if config.is_file():
            servers = tomllib.loads(config.read_text(encoding="utf-8-sig")).get("mcp_servers", {})
            for name in servers:
                if name not in {h.name for h in self.hosts}:
                    if not name.replace("-", "_").isidentifier():
                        raise ValueError("Unsupported MCP server name")
                    cmd.extend(["-c", f"mcp_servers.{name}.enabled=false"])
        for host in self.hosts:
            host.configure(cmd, env)
        for feature in ("plugins", "apps", "hooks", "multi_agent", "memories", "shell_tool"):
            cmd.extend(["--disable", feature])
        self._process = subprocess.Popen(
            cmd, cwd=self.cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._reader = Thread(target=self._read, daemon=True, name="easyrag-agent-events")
        self._reader.start()
        try:
            self._deadline = perf_counter() + min(60, self.timeout)
            self._request("initialize", {"clientInfo": {"name": "easyrag", "title": "EasyRAG", "version": "1"}})
            self._send({"method": "initialized", "params": {}})
            return self
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            for line in self._process.stdout:
                self._messages.put(json.loads(line))
        finally:
            self._messages.put(None)

    def _send(self, message):
        self._process.stdin.write((json.dumps(message, ensure_ascii=False) + "\n").encode("utf8"))
        self._process.stdin.flush()

    def _receive(self):
        try:
            item = self._messages.get(timeout=max(0, self._deadline - perf_counter()))
        except Empty:
            raise TimeoutError("The Codex process did not finish in time") from None
        if item is None:
            raise RuntimeError("The Codex process closed before its reply")
        if "id" in item and "method" in item:
            self._send({"id": item["id"], "error": {"code": -32601, "message": "No interactive actions"}})
            raise RuntimeError("Unexpected interactive request")
        return item

    def _request(self, method, params, observe=None):
        self._seq += 1
        self._send({"id": self._seq, "method": method, "params": params})
        while True:
            msg = self._receive()
            if msg.get("id") == self._seq:
                if "error" in msg:
                    raise RuntimeError(f"{method} failed: {msg['error'].get('message')}")
                return msg["result"]
            if observe:
                observe(msg)

    def _new_thread(self):
        result = self._request("thread/start", dict(cwd=str(self.cwd), model=self.model,
                               sandbox="read-only", approvalPolicy="never", ephemeral=True,
                               config={"model_reasoning_effort": self.effort}))
        thread = result["thread"]
        if (not thread["ephemeral"] or thread["turns"] or result["model"] != self.model
                or result["approvalPolicy"] != "never" or result["sandbox"]["type"] != "readOnly"
                or result["sandbox"].get("networkAccess") or Path(result["cwd"]).resolve() != self.cwd):
            raise RuntimeError("Unexpected model, history or permissions in the new thread")
        tid = thread["id"]
        if tid in self._threads:
            raise RuntimeError("Codex reused a previous thread")
        self._threads.add(tid)
        tools = self._request("mcpServerStatus/list", {"threadId": tid})
        expected = {h.name: set(h._allowed) for h in self.hosts}
        actual = {s["name"]: set(s["tools"]) for s in tools["data"] if s.get("tools")}
        if actual != expected or tools.get("nextCursor"):
            raise RuntimeError(f"Unexpected tools in the new thread: {sorted(actual)}")
        return tid

    def ask(self, prompt, *, on_event=None):
        """Submit a single question and unsubscribe. The batch owns final teardown."""
        with self._lock:
            if self._process is None or self._process.poll() is not None:
                raise RuntimeError("Start the batch before asking a question")
            try:
                return self._ask(prompt, on_event)
            except BaseException:
                # Never carry an uncertain or timed-out session into another question.
                self.close()
                raise

    def _ask(self, prompt, on_event):
        start = perf_counter()
        self._deadline = start + self.timeout
        tid = self._new_thread()
        thread_ready = perf_counter() - start
        events = []

        def observe(msg):
            params = msg.get("params", {})
            if params.get("threadId") != tid:
                return
            if msg["method"] in {"turn/started", "turn/completed", "thread/tokenUsage/updated",
                                 "item/started", "item/completed", "thread/closed"}:
                events.append((perf_counter() - start, msg))
                if on_event:
                    on_event(*events[-1])
        turn = self._request("turn/start", {"threadId": tid, "model": self.model, "effort": self.effort,
                             "input": [{"type": "text", "text": prompt, "text_elements": []}]}, observe)["turn"]
        while not any(m["method"] == "turn/completed" for _, m in events):
            observe(self._receive())
        end, complete = next((t, m["params"]["turn"]) for t, m in events if m["method"] == "turn/completed")
        if complete["id"] != turn["id"] or complete["status"] != "completed":
            raise RuntimeError("Codex did not complete this turn")
        result = self._request("thread/unsubscribe", {"threadId": tid}, observe)
        if result["status"] not in {"unsubscribed", "notLoaded"}:
            raise RuntimeError("Could not release the agent thread")
        # The server can keep an unsubscribed thread idle for a grace period.
        # Never resume it. Closing this dedicated child releases all resources.
        elapsed = perf_counter() - start
        started = next(t for t, m in events if m["method"] == "turn/started")
        usage = next((m["params"]["tokenUsage"]["total"] for _, m in reversed(events)
                      if m["method"] == "thread/tokenUsage/updated" and m["params"]["turnId"] == turn["id"]), None)
        answers = [m["params"]["item"] for _, m in events if m["method"] == "item/completed"
                   and m["params"]["item"]["type"] == "agentMessage"]
        answer = next((i["text"] for i in reversed(answers) if i.get("phase") != "commentary"), None)
        if not usage or answer is None:
            raise RuntimeError("Incomplete Codex response or missing token usage")
        return dict(thread=tid, turn=turn["id"], answer=answer, usage=usage, seconds=elapsed,
                    startup=started, shutdown=elapsed-end, thread_ready=thread_ready,
                    release=result["status"])

    def close(self):
        p = self._process
        if p is None:
            return
        try:
            p.stdin.close()
        except BrokenPipeError:
            pass
        try:
            p.wait(timeout=6)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=6)
        self._reader.join(2)
        p.stdout.close()

    def __exit__(self, *exc):
        self.close()
