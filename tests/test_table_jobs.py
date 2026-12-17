import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import MagicMock, patch

from easyrag import paddle_table as reader
from easyrag.table_jobs import PaddleProcess, TableJobs


class BackgroundTables(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.enterContext(patch.dict(os.environ, EASYRAG_CONFIG_HOME=temp.name, EASYRAG_AUX_HOME=temp.name))
        self.config = dict(engine=reader.ENGINE, python=sys.executable, model=temp.name, auto=True)
        (self.home/"table-reader.json").write_text(json.dumps(self.config))
        self.stamp = self.enterContext(patch.object(reader, "_model_stamp", return_value=["model"]))
        self.state = self.enterContext(patch("easyrag.index.source_state", return_value="same_version"))
        self.index = MagicMock(home=self.home)
        self.doc = dict(path="paper.pdf", file_sha256="sha", source="scope")
        db = self.index.connect.return_value.__enter__.return_value
        db.execute.return_value.fetchone.return_value = self.doc
        self.index.render_page.return_value = (dict(file_sha256="sha"), b"pixels")
        self.jobs = TableJobs()
        self.addCleanup(self.jobs.close)
        self.entered, self.release = Event(), Event()
        self.addCleanup(self.release.set)
        self.output = dict(otsl="<fcel>soil<fcel>13<nl>", tokens=6, seconds=1, transformers="local")

        def decode(config, tmp, images):
            self.entered.set()
            if not self.release.wait(5):
                raise AssertionError("The foreground blocked background OCR")
            return [self.output]*len(images)
        self.worker = self.enterContext(patch.object(self.jobs._worker, "run", side_effect=decode))

    def submit(self, name="a", pages=(1,)):
        report = dict(document_id="doc", physical_pages=list(pages))
        return reader._lookup(
            self.index, "doc", [(n, [0, 0, 10, 20]) for n in pages], self.config, "sha", ["scope"],
            self.jobs, (name,), {"table_reader": report},
            lambda parts: {"request": name, "parts": parts}, {"complete": False})

    async def get(self, pending, seconds=2):
        return await self.jobs.result(pending["handoff"]["job_id"], seconds, lambda d: self.assertEqual(d, "doc"))

    async def test_shared_inference_independent_answers_and_cancelled_waiter(self):
        first = self.submit()
        self.assertTrue(self.entered.wait(2))
        self.assertEqual(first["handoff"]["next_step"], "wait_for_table")
        self.assertEqual(first["handoff"], self.submit()["handoff"])
        other = self.submit("b")
        self.assertNotEqual(first["handoff"], other["handoff"])
        self.assertEqual((await self.get(first, 0))["table_reader"]["status"], "pending")
        waiter = asyncio.create_task(self.get(first))
        await asyncio.sleep(0)
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter
        self.release.set()
        self.assertEqual((await self.get(other))["request"], "b")
        self.assertEqual((await self.get(first))["request"], "a")
        self.assertTrue(self.submit()["parts"][0]["cached"])
        self.worker.assert_called_once()

    async def test_queued_overlap_and_cached_read_do_not_wait_for_busy_gpu(self):
        first = self.submit()
        self.assertTrue(self.entered.wait(2))
        both = self.submit("pages", (1, 2))
        self.assertEqual(both["table_reader"]["stage"], "queued")
        self.release.set()
        result = await self.get(both)
        self.assertEqual([p["cached"] for p in result["parts"]], [True, False])
        self.assertEqual([len(c.args[2]) for c in self.worker.call_args_list], [1, 1])
        self.release.clear()
        self.entered.clear()
        third = self.submit("third", (3,))
        self.assertTrue(self.entered.wait(2))
        self.assertTrue(self.submit()["parts"][0]["cached"])
        self.assertFalse((await self.get(first))["parts"][0]["cached"])
        self.release.set()
        self.assertEqual((await self.get(third))["request"], "third")

    async def test_changed_pdf_scope_and_model_invalidate_delivery(self):
        task = self.submit()
        self.release.set()
        await self.get(task)
        self.doc["source"] = "outside"
        with self.assertRaises(ValueError):
            await self.get(task)
        self.doc["source"] = "scope"
        self.state.return_value = "changed"
        with self.assertRaises(ValueError):
            await self.get(task)
        self.state.return_value = "same_version"
        self.stamp.return_value = ["updated"]
        self.assertEqual((await self.get(task))["table_reader"]["status"], "unavailable")
        with self.assertRaises(ValueError):
            await self.jobs.result("a"*32, 0, lambda _: None)

    async def test_failure_preserves_native_handoff_and_allows_retry(self):
        original = self.worker.side_effect
        self.worker.side_effect = ValueError("worker failed")
        failed = await self.get(self.submit())
        self.assertFalse(failed["complete"])
        self.assertEqual(failed["table_reader"]["reason"], "worker failed")
        self.worker.side_effect = original
        self.release.set()
        self.assertEqual((await self.get(self.submit()))["request"], "a")

    async def test_manual_crop_stays_unverified_and_queue_is_bounded(self):
        page = dict(document_id="doc", physical_page=3, file_sha256="sha")
        crop = reader.page_region(self.index, page, [0, 0, 10, 20], ["scope"], self.jobs)
        for n in range(4, 9):
            self.submit(str(n), (n,))
        with self.assertRaisesRegex(ValueError, "queue full"):
            self.submit("excess", (9,))
        self.release.set()
        self.assertEqual((await self.get(crop))["table_reader"]["status"], "unverified")

    def test_worker_reuse_idle_release_and_close(self):
        script = self.home/"worker.py"
        script.write_text(
            "import json,sys,pathlib\n"
            "for line in sys.stdin:\n"
            "    p = pathlib.Path(json.loads(line))\n"
            "    assert pathlib.Path.cwd() != p.parent\n"
            "    (p/'0.json').write_text('{}')\n"
            "    print(json.dumps(dict(ok=True)),flush=True)\n", encoding="utf8")
        with patch("easyrag.page_assist.__file__", str(script)):
            worker = PaddleProcess(idle=0.5)
            self.addCleanup(worker.close)
            tmp = self.home/"task"
            tmp.mkdir()
            self.assertFalse(worker.run(self.config, tmp, [b"image"])[0]["worker_reused"])
            child = worker._child
            self.assertTrue(worker.run(self.config, tmp, [b"image"])[0]["worker_reused"])
            self.assertIs(child, worker._child)
            worker._timer.join(4)
            self.assertIsNotNone(child.poll())
            self.assertFalse(worker.run(self.config, tmp, [b"image"])[0]["worker_reused"])
            child = worker._child
            worker.close()
            self.assertIsNotNone(child.poll())
