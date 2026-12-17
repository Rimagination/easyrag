"""Session-local scheduling for on-demand OCR. Only crop inference runs off-thread."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
from threading import Lock, Timer, current_thread
from time import monotonic
from uuid import uuid4


class PaddleProcess:
    """A serial, private GPU worker with bounded load, inference and idle time."""

    def __init__(self, idle=90):
        self.idle = idle
        self._lock = Lock()
        self._child = self._timer = self._identity = None
        self._closed = False

    def _stop(self):
        child, self._child = self._child, None
        if self._timer:
            self._timer.cancel()
            self._timer = None
        if child:
            if child.poll() is None:
                child.kill()
            child.wait()
            child.stdin.close()
            child.stdout.close()

    def close(self):
        with self._lock:
            self._closed = True
            self._stop()

    def _expire(self, child):
        with self._lock:
            if self._child is child and self._timer is current_thread():
                self._stop()

    def run(self, config, tmp, images):
        from . import page_assist
        from .paddle_table import ENGINE, _model_stamp

        for i, png in enumerate(images):
            (tmp / f"{i}.png").write_bytes(png)
        request = dict(model=config["model"], libraries=config.get("libraries"), count=len(images))
        (tmp / "request.json").write_text(json.dumps(request), encoding="utf8")
        identity = config["python"], request["libraries"], _model_stamp(config)
        with self._lock:
            if self._closed:
                raise ValueError("Table worker closed")
            if self._timer:
                self._timer.cancel()
                self._timer = None
            child = self._child
            reused = child is not None and child.poll() is None and identity == self._identity
            if not reused:
                self._stop()
                env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                           USE_HUB_KERNELS="0", HF_HUB_DISABLE_PROGRESS_BARS="1")
                env.pop("PYTHONPATH", None)
                if gpu := os.getenv("EASYRAG_PADDLE_GPU"):
                    env["CUDA_VISIBLE_DEVICES"] = gpu
                cmd = [config["python"], "-B", "-I", "-X", "utf8", str(Path(page_assist.__file__).resolve()),
                       ENGINE, "serve"]
                self._child = child = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    # Serve receives absolute task directories. A persistent worker must
                    # not hold the first job's directory open on Windows.
                    cwd=Path(config["python"]).resolve().parent, env=env,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self._identity = identity
        timeout = Timer(120+210*len(images), child.kill)
        timeout.daemon = True
        timeout.start()
        try:
            child.stdin.write((json.dumps(str(tmp.resolve()))+"\n").encode("ascii"))
            child.stdin.flush()
            reply = child.stdout.readline(2048)
            if not reply:
                raise ValueError("Local PaddleOCR-VL stopped or timed out")
            response = json.loads(reply)
            if not response.get("ok"):
                raise ValueError("Local PaddleOCR-VL failed: " + response.get("error", "")[:180])
            return [{**json.loads((tmp / f"{i}.json").read_bytes()), "worker_reused": reused}
                    for i in range(len(images))]
        except Exception:
            with self._lock:
                self._stop()
            raise
        finally:
            timeout.cancel()
            with self._lock:
                if self._child is child:
                    self._timer = Timer(self.idle, self._expire, (child,))
                    self._timer.daemon = True
                    self._timer.start()


@dataclass
class _Ticket:
    key: tuple
    request: tuple
    future: Future
    finish: Callable
    pending: dict
    created: float


class TableJobs:
    """Different questions may share one inference but never share the verified answer."""

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="easyrag-table")
        self._worker = PaddleProcess()
        self._tickets = {}
        self._lock = Lock()

    def close(self):
        with self._lock:
            self._tickets.clear()
            self._executor.shutdown(wait=False, cancel_futures=True)
        self._worker.close()
        # The child has stopped. Let an in-flight cache rename or temporary
        # file cleanup finish before the caller releases its workspace.
        self._executor.shutdown(wait=True)

    def submit(self, key, request, work, finish, pending):
        with self._lock:
            now = monotonic()
            for token, ticket in list(self._tickets.items()):
                if ticket.future.done() and (now-ticket.created > 900 or len(self._tickets) >= 32):
                    self._tickets.pop(token)
            active = {t.key: t.future for t in self._tickets.values() if not t.future.done()}
            for token, ticket in self._tickets.items():
                if ticket.key == key and ticket.request == request and not ticket.future.done():
                    return self._progress(token, ticket)
            if len(self._tickets) >= 32 or (key not in active and len(active) >= 6):
                raise ValueError("Table queue full. Finish a pending lookup first.")
            future = active.get(key) or self._executor.submit(work, self._worker.run)
            token = uuid4().hex
            t = self._tickets[token] = _Ticket(key, request, future, finish, pending, now)
            return self._progress(token, t)

    @staticmethod
    def _progress(token, ticket):
        report = {**ticket.pending["table_reader"], "job_id": token, "status": "pending",
                  "stage": "queued" if not ticket.future.running() and not ticket.future.done() else "reading",
                  "elapsed_seconds": round(monotonic()-ticket.created, 2)}
        return {**ticket.pending, "table_reader": report,
                "handoff": dict(next_step="wait_for_table", tool="easyrag_table_result", job_id=token)}

    async def result(self, token, seconds, check_document):
        with self._lock:
            t = self._tickets.get(token)
        if not t or (t.future.done() and monotonic()-t.created > 900):
            raise ValueError("Unknown or expired table job. Repeat the lookup in this session.")
        if seconds and not t.future.done():
            # Cancelling a waiter must not cancel shared GPU work or block other MCP calls.
            signal = asyncio.wrap_future(t.future)
            # finish() maps a failed inference back to the native handoff, even
            # if this particular wait timed out before the failure arrived.
            signal.add_done_callback(lambda f: None if f.cancelled() else f.exception())
            await asyncio.wait([signal], timeout=seconds)
        check_document(t.pending["table_reader"]["document_id"])
        if not t.future.done():
            progress = self._progress(token, t)
            report = progress["table_reader"]
            return {"handoff": progress["handoff"], "table_reader": {
                k: report[k] for k in ("job_id", "status", "stage", "elapsed_seconds", "physical_pages")}}
        return t.finish(t.future)
