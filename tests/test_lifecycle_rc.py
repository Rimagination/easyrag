"""Only use generated fixtures, isolated configs, and our own reader subprocess."""
from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from easyrag import lifecycle, overlay
from easyrag.index import Index, digest_file
from easyrag.onboarding import example_pdf
from easyrag.table_index import build_table_index, table_index_path
from easyrag.writing import change_preference, preferences, Preference
from easyrag.workspace import Workspaces


class LifecycleTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = self.root / "试用 库"
        env = patch.dict(os.environ, EASYRAG_HOME=str(self.home),
                         LOCALAPPDATA=str(self.root / "appdata"),
                         EASYRAG_TABLE_INDEX_HOME=str(self.root / "tables"),
                         EASYRAG_CONFIG_HOME=str(self.root / "settings"),
                         EASYRAG_READER_LEGACY_WORKSPACE="0", PYTHONUTF8="1")
        env.start()
        self.addCleanup(env.stop)
        self.pdf = self.root / "样例 文献.pdf"
        self.pdf.write_bytes(example_pdf(1))
        self.index = Index(self.home)
        self.index.add_source("field", "file", str(self.pdf))
        self.index.refresh("field")
        with self.index.connect() as db:
            self.doc_id = db.execute("SELECT id FROM documents").fetchone()[0]
        self.row = {
            "field": "recall", "value": "37%", "status": "已定位",
            "proof": {"title": "Linden study", "source": "field", "document_id": self.doc_id,
                      "physical_page": 2, "uri": self.pdf.as_uri(),
                      "quote": "The delayed recall score in the Linden study was 37 percent (37%).",
                      "file_sha256": digest_file(self.pdf)}}
        self.mark = overlay.bind(self.index, [self.row])
        self.entry = Path(overlay.chat_path(self.mark))
        overlay.reader_url(self.mark)

    def test_snapshot_clear_restore(self):
        history = Workspaces(self.index)
        project = history.create("试用课题", ["field"])
        question = history.begin(project, "实验问题")
        history.finish(question, {"summary": "模拟", "findings": []})
        history.save_note(question, "重要笔记")
        change_preference("journal", Preference(category="structure", rule="独立摘要"))
        build_table_index(self.index)
        table_path = table_index_path(self.home)
        self.assertTrue(table_path.is_file())
        other = overlay.bind(Index(self.root / "another"), [self.row])
        draft = self.home / "evidence-tables" / ("review-" + "a"*32) / "1" / "review.md"
        draft.parent.mkdir(parents=True)
        draft.write_bytes(b"review body")
        models = self.home / "model.gguf"
        models.write_bytes(b"shared model")
        preserved = self.home / "examples" / "example-01.pdf"
        preserved.parent.mkdir()
        preserved.write_bytes(b"private original")
        folder = self.root / "snapshot"
        viewer = Path(os.environ["LOCALAPPDATA"]) / "EasyRAG/workspace-startup"
        viewer.mkdir(parents=True)
        (viewer / "viewer.json").write_text(json.dumps({"environment": {"EASYRAG_HOME": str(self.home)}}))
        (viewer / "workspace_startup.pyw").touch()
        (viewer / "viewer.log").write_bytes(b"test log")
        lifecycle.snapshot(self.home, folder, clear=True, history=True, preferences=True, logs=True)
        self.assertFalse((viewer / "viewer.log").exists())
        self.assertEqual((folder / "viewer.log").read_bytes(), b"test log")
        self.assertFalse(table_path.exists())
        self.assertFalse(draft.exists())
        self.assertEqual(Path(json.loads((folder / "snapshot.json").read_text("utf-8"))["home"]), self.index.home)
        self.assertFalse(self.entry.exists())
        self.assertFalse(self.index.db_path.exists())
        self.assertEqual(preferences(), {})
        self.assertEqual(self.pdf.read_bytes(), example_pdf(1))
        self.assertEqual(preserved.read_bytes(), b"private original")
        self.assertEqual(models.read_bytes(), b"shared model")
        self.assertEqual(Path(overlay.load(other)["home"]), (self.root / "another").resolve())
        self.assertNotIn(other, (folder / "snapshot.json").read_text("utf-8"))
        new_home = self.root / "新位置"
        lifecycle.restore(new_home, folder, preferences=True)
        self.assertEqual(Path(overlay.load(self.mark)["home"]), new_home.resolve())
        self.assertTrue(self.entry.is_file())
        self.assertEqual((new_home / draft.relative_to(self.home)).read_bytes(), b"review body")
        self.assertEqual(Index(new_home).status()["documents"], 1)
        self.assertTrue(table_index_path(new_home).exists())
        self.assertEqual(preferences()["journal"]["rule"], "独立摘要")
        self.assertEqual(Workspaces(Index(new_home)).project(project)["questions"][0]["note"], "重要笔记")

    def test_refuse_corrupt_or_foreign_files(self):
        folder = self.root / "snapshot"
        lifecycle.snapshot(self.home, folder)
        manifest = folder / "snapshot.json"
        state = json.loads(manifest.read_text("utf-8"))
        state["files"]["../unsafe"] = "x"
        manifest.write_text(json.dumps(state))
        new_home = self.root / "restore"
        with self.assertRaises(ValueError):
            lifecycle.restore(new_home, folder)
        self.assertFalse((new_home / "index.sqlite").exists())
        foreign = self.home / "research.sqlite"
        with closing(sqlite3.connect(foreign)) as db:
            db.execute("CREATE TABLE original(id INTEGER)")
        with self.assertRaises(ValueError):
            lifecycle.snapshot(self.home, self.root / "clear", clear=True, history=True)
        self.assertTrue(foreign.is_file())
        self.assertTrue(self.index.db_path.is_file())
        self.assertTrue(self.entry.is_file())

    def test_reader_capability_and_shutdown(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            port = occupied.getsockname()[1]
            cmd = [sys.executable, "-m", "easyrag.cli", "workspace", "--no-open", "--reader", "--port", str(port)]
            with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
                try:
                    port_file = self.home / "evidence-reader-port"
                    until = time.monotonic() + 15
                    while time.monotonic() < until and process.poll() is None and not port_file.is_file():
                        time.sleep(.05)
                    actual = int(port_file.read_text("ascii"))
                    self.assertNotEqual(port, actual)
                    self.assertTrue(lifecycle.running(self.home, "evidence-reader"))

                    def request(path, headers=None, method="GET"):
                        with closing(HTTPConnection("127.0.0.1", actual, timeout=6)) as conn:
                            conn.request(method, path, headers=headers or {})
                            reply = conn.getresponse()
                            return reply.status, dict(reply.getheaders()), reply.read()

                    base = f"/evidence/{self.mark}/0"
                    self.assertEqual(request("/api/projects")[0], 404)
                    self.assertEqual(request("/api/projects", method="POST")[0], 403)
                    self.assertEqual(request(base+"/pdf", {"Host": "invalid.example"})[0], 403)
                    self.assertEqual(request(base+"/page", {"Origin": "https://invalid.example"})[0], 403)
                    self.assertEqual(request(base+"/pdf", {"Origin": "null"})[0], 403)
                    self.assertEqual(request("/evidence/" + "e"*32)[0], 404)
                    self.assertEqual(request(base+"/pdf")[2], self.pdf.read_bytes())
                    status, headers, image = request(base+"/page", {"Origin": "null"})
                    self.assertEqual(status, 200, image[:80])
                    self.assertEqual(headers["Access-Control-Allow-Origin"], "null")
                    self.assertTrue(image.startswith(b"\x89PNG"))
                    self.assertTrue(json.loads(headers["X-Evidence"])["key"])
                    self.pdf.write_bytes(example_pdf(2))
                    self.assertEqual(request(base+"/page")[0], 409)
                    self.pdf.write_bytes(example_pdf(1))
                    self.index.remove_source("field")
                    self.assertEqual(request(base+"/pdf")[0], 404)
                    with self.assertRaises(ValueError):
                        lifecycle.snapshot(self.home, self.root / "blocked", clear=True)
                    lifecycle.stop(self.home)
                    self.assertEqual(process.wait(timeout=8), 0)
                finally:
                    if process.poll() is None:
                        process.terminate()
                self.assertFalse(port_file.exists())
                self.assertFalse(lifecycle.running(self.home, "evidence-reader"))
