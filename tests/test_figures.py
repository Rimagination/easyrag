import asyncio
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mcp.shared.memory import create_connected_server_and_client_session
from PIL import Image

from easyrag.figures import _captions, find_figures
from easyrag.index import Index, encoded
from easyrag.onboarding import example_pdf
from easyrag.server import create_server


class FigureSearchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.index = Index(root / "data")
        self.papers = root / "papers"
        for name, label in [("papers", b"Orchard"), ("other", b"Private")]:
            folder = root / name
            folder.mkdir()
            fixture = example_pdf(2)
            original = b"Study protocol for Study Unit 02."
            new = b"Fig. 2. " + label + b" canopy richness"
            (folder / "study.pdf").write_bytes(fixture.replace(original, new.ljust(len(original))))
            self.index.add_source(name, "pdf_folder", str(folder))
            self.index.refresh(name, pdf_parser="pdfium")

    def test_figure_lines_inside_pdfium_chunks(self):
        captions = list(_captions("See Fig. 1 for data.\n图 ４-２ 物种丰富度\n表1 数据\n"
                                  "FIGURE S1\nSpecies richness.\nFig. 2. Panel A and B."))
        self.assertEqual(captions, ["图 4-2 物种丰富度", "FIGURE S1 Species richness.",
                                    "Fig. 2. Panel A and B."])

    def test_no_images_for_text_only_or_no_hits(self):
        with patch.object(self.index, "render_page", side_effect=AssertionError):
            found, sheet = find_figures(self.index, "物种丰富度", variants=["canopy richness"],
                                        sources=["papers"], preview=False)
            self.assertIsNone(sheet)
            hit, = found["candidates"]
            self.assertEqual(hit["status"], "index_only")
            self.assertEqual(hit["physical_page"], 1)
            self.assertIn("Orchard", hit["excerpt"])
            empty, sheet = find_figures(self.index, "Fictional", document_ids=[hit["document_id"]])
            self.assertEqual(empty["candidates"], [])
            self.assertIsNone(sheet)

    def test_split_label_stays_on_the_same_page(self):
        with self.index.connect(write=True) as db:
            doc = db.execute("SELECT id FROM documents WHERE source='papers'").fetchone()[0]
            db.execute("DELETE FROM evidence WHERE document_id=?", (doc,))
            for i, (page, text) in enumerate([(1, "Fig. 3 |"), (1, "Forest canopy variation"),
                                              (1, "Fig. 4."), (2, "Forest elevation range")]):
                row = db.execute("INSERT INTO evidence VALUES(?,?,?,?,?,?,?)",
                                 (str(i), doc, i, page, "{}", text, encoded(text)))
                db.execute("INSERT INTO evidence_fts(rowid,token_text) VALUES(?,?)",
                           (row.lastrowid, encoded(text)))
        result, _ = find_figures(self.index, "forest canopy", document_ids=[doc], preview=False)
        hit, = result["candidates"]
        self.assertEqual((hit["label_evidence_id"], hit["evidence_id"]), ("0", "1"))
        self.assertIn("Fig. 3 | Forest canopy", hit["excerpt"])
        result, _ = find_figures(self.index, "forest elevation", document_ids=[doc], preview=False)
        self.assertFalse(result["candidates"])

    def test_auto_only_renders_clear_leader(self):
        with patch.object(self.index, "render_page", wraps=self.index.render_page) as render:
            result, sheet = find_figures(self.index, "orchard canopy")
        self.assertEqual(render.call_count, 1)
        self.assertEqual([item["status"] for item in result["candidates"]], ["page_rendered", "index_only"])
        self.assertIsNotNone(sheet)

    def test_changed_file_cannot_receive_verified_preview(self):
        (self.papers / "study.pdf").write_bytes(example_pdf(1))
        result, image = find_figures(self.index, "orchard", sources=["papers"])
        self.assertIsNone(image)
        self.assertEqual(result["candidates"][0]["status"], "preview_unavailable")

    def test_two_pages_and_duplicate_files(self):
        (self.papers / "duplicate.pdf").write_bytes((self.papers / "study.pdf").read_bytes())
        self.index.refresh("papers", pdf_parser="pdfium")
        result, sheet = find_figures(self.index, "canopy richness", preview=True)
        self.assertEqual(len(result["candidates"]), 2)
        with Image.open(BytesIO(sheet)) as im:
            self.assertEqual(im.size, (640, 446))

    def test_mcp_scoped_text_and_image(self):
        async def run():
            with patch.dict(os.environ, EASYRAG_WORKSPACE_SOURCES='["papers"]'):
                server = create_server(self.index)
                async with create_connected_server_and_client_session(server._mcp_server) as client:
                    call = "easyrag_find_figures"
                    args = {"query": "canopy richness"}
                    res = await client.call_tool(call, args)
                    self.assertFalse(res.isError)
                    self.assertEqual([c.type for c in res.content], ["text", "image"])
                    hit, = json.loads(res.content[0].text)["candidates"]
                    self.assertEqual(hit["status"], "page_rendered")
                    self.assertIn("Orchard", hit["excerpt"])
                    ref = self.index.read(hit["evidence_id"])
                    self.assertEqual(ref["source"], "papers")
                    text = await client.call_tool(call, dict(args, preview=False))
                    self.assertEqual([c.type for c in text.content], ["text"])
                    denied = await client.call_tool(call, dict(args, sources=["other"]))
                    self.assertTrue(denied.isError)

        asyncio.run(run())
