"""Continuity across the CLI, onboarding, MCP, saved research and refresh."""
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from easyrag.cli import make_parser
from easyrag.evidence_tables import export_table, read_table
from easyrag.index import Index
from easyrag.onboarding import connect_sources, example_pdf
from easyrag.server import create_server
from easyrag.semantic import _embed
from easyrag.workspace import Workspaces


class Continuity(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "papers"
        self.folder.mkdir()
        self.pdf = self.folder / "study.pdf"
        old = b"Study protocol for Study Unit 02."
        self.pdf.write_bytes(example_pdf(2).replace(old, b"Fig. 2. Orchard canopy richness".ljust(len(old))))
        self.index = Index(self.root / "library")
        self.index.add_source("papers", "folder", str(self.folder))
        self.index.refresh("papers", pdf_parser="pdfium")
        self.start()

    def start(self):
        with patch.dict(os.environ, EASYRAG_WORKSPACE_SOURCES=json.dumps(["papers"])):
            self.server = create_server(Index(self.index.home))

    def call(self, name, **args):
        return asyncio.run(self.server.call_tool("easyrag_" + name, args))[1]

    def hit(self):
        result = self.call("search", profile="balanced", query="Orchard", compact=True, open_page="best")
        self.assertEqual(result["searched_sources"], ["papers"])
        return result["documents"][0]

    def test_existing_policy_and_legacy_digests(self):
        eid = self.hit()["evidence_id"]
        args = make_parser().parse_args(["refresh", "papers"])
        with self.index.connect(write=True) as db:
            db.execute("UPDATE sources SET summary=NULL")
        with patch("easyrag.index.parse_pdf_fallback", side_effect=AssertionError), patch(
                "easyrag.index.parse_file", side_effect=AssertionError):
            with patch("easyrag.table_index.build_table_index", side_effect=AssertionError):
                report = self.index.refresh("papers", pdf_parser=args.pdf_parser)
            self.assertEqual((report["pdf_parser"], report["unchanged"]), ("pdfium", 1))
            self.assertEqual(connect_sources(self.index, [self.folder])["sources"][0]["indexed"], 0)
            self.assertEqual(self.index.refresh("papers", limit=1)["indexed"], 0)
        self.assertEqual(self.index.read(eid)["source_state"], "same_version")
        self.assertEqual(self.index.refresh("papers", pdf_parser="layout")["indexed"], 1)
        self.assertEqual(self.index.read(eid)["locator"]["physical_page"], 1)
        self.assertEqual(self.index.cite([eid])["missing_evidence_ids"], [])
        with patch("easyrag.index.parse_file", side_effect=AssertionError):
            self.assertEqual(connect_sources(self.index, [self.folder])["sources"][0]["unchanged"], 1)
        self.index.remove_source("papers")
        self.assertEqual(self.index.cite([eid])["missing_evidence_ids"], [eid])

    def test_mixed_legacy_library_preserves_every_vector_and_parser(self):
        other = self.folder / "another.pdf"
        other.write_bytes(example_pdf(5))
        self.index.refresh("papers", pdf_parser="layout", limit=1)
        with self.index.connect(write=True) as db:
            db.execute("UPDATE sources SET summary=NULL")
        _embed(self.index, "fixture", "fixture", "cpu", {}, 4, lambda texts: [[1, 0] for _ in texts], (), ())

        def snapshot():
            with self.index.connect() as db:
                return [tuple(row) for row in db.execute(
                    "SELECT evidence_id,embedding FROM vectors ORDER BY evidence_id")]

        before = snapshot()
        self.assertTrue(before)
        with patch("easyrag.index.parse_pdf_fallback", side_effect=AssertionError), patch(
                "easyrag.index.parse_file", side_effect=AssertionError):
            for _ in range(2):
                report = self.index.refresh("papers")
                self.assertEqual((report["indexed"], report["unchanged"]), (0, 2))
        self.assertEqual(snapshot(), before)

    def test_missing_layout_never_silently_downgrades(self):
        eid = self.hit()["evidence_id"]
        with self.index.connect(write=True) as db:
            db.execute("UPDATE documents SET digest='old-layout-digest'")
            db.execute("UPDATE evidence SET location=json_set(location,'$.parser','docling')")
        with patch("easyrag.index.parse_file", side_effect=AssertionError):
            report = self.index.refresh("papers")
        self.assertEqual((report["error_count"], report["indexed"]), (1, 0))
        self.assertIn("Docling", report["errors"][0]["error"])
        self.assertEqual(self.index.read(eid)["locator"]["parser"], "docling")

    def test_unavailable_source_and_unavailable_file(self):
        hit = self.hit()
        disconnected = self.folder.rename(self.root / "offline")
        with self.assertRaises((ValueError, OSError)):
            self.index.refresh("papers")
        status = self.call("status", check_files=True)["sources"][0]
        self.assertEqual((status["documents"], status["file_check"]["unavailable"]), (1, 1))
        eid = hit["evidence_id"]
        self.assertEqual(self.index.cite([eid])["stale_evidence_ids"], [eid])
        disconnected.rename(self.folder)
        self.assertEqual(self.index.cite([eid])["stale_evidence_ids"], [])

    def test_move_duplicate_and_reuse_original_path(self):
        original = self.hit()
        self.assertEqual(original["evidence_state"], "candidate")
        folder = self.folder / "sub"
        folder.mkdir()
        target = self.pdf.rename(folder / "renamed.pdf")
        with patch("easyrag.index.parse_pdf_fallback", side_effect=AssertionError):
            self.assertEqual(self.index.refresh("papers")["moved"], 1)
            self.assertEqual(self.index.refresh("papers")["unchanged"], 1)
        eid = original["evidence_id"]
        self.assertEqual(self.index.read(eid)["locator"]["path"], str(target.resolve()))
        self.pdf.write_bytes(target.read_bytes())
        self.index.refresh("papers")
        with self.index.connect() as db:
            ids = [r[0] for r in db.execute("SELECT id FROM evidence WHERE quote LIKE '%Orchard%'")]
        copies = self.index.cite(ids)["citations"]
        self.assertEqual(len({c["document_id"] for c in copies}), 2)
        self.assertEqual(len({c["work_id"] for c in copies}), 1)
        self.pdf.write_bytes(example_pdf(4))
        self.index.refresh("papers")
        self.assertEqual(self.index.read(eid)["source_state"], "same_version")
        self.assertEqual(self.index.status()["documents"], 2)

    def test_find_figure_save_restart_replace_and_disconnect(self):
        hit = self.hit()
        result = asyncio.run(self.server.call_tool("easyrag_find_figures",
                                                   {"query": "Orchard canopy", "preview": False}))
        figure = json.loads(result[0].text)["candidates"][0]
        self.assertEqual(figure["evidence_id"], hit["evidence_id"])
        eid = figure["evidence_id"]
        table = self.call("save_evidence_table", question="Which canopy?", sources=["papers"],
                          findings=[{"field": "canopy", "value": "canopy richness",
                                     "reference": {"kind": "quote", "evidence_id": eid}}])
        table_id = table["table_id"]
        row = table["findings"][0]
        self.assertEqual(row["evidence_state"], "verified")
        self.assertEqual(row["proof"]["work_id"], hit["work_id"])
        saved = self.call("save_knowledge",
                          claim={"subject": "Orchard", "predicate": "has", "object": "canopy richness",
                                 "conditions": "Study area"},
                          links=[{"origin": "table", "origin_id": table_id, "row_number": 1,
                                  "relationship": "supports"}])
        store = Workspaces(self.index)
        pid = store.make_preview("Which canopy?", dict(table, summary="Orchard", answer_parts=["Orchard"]))
        self.pdf = self.pdf.rename(self.folder / "updated.pdf")
        self.index.refresh("papers")
        self.start()
        self.assertIn("updated.pdf", read_table(self.index.home, table_id)["findings"][0]["proof"]["uri"])
        unit = self.call("search_knowledge", unit_id=saved["unit_id"])["units"][0]
        self.assertEqual((unit["studies"], unit["evidence_state"]), (1, "verified"))
        self.assertIn("updated.pdf", unit["evidence"][0]["finding"]["proof"]["uri"])
        self.pdf.write_bytes(example_pdf(3))
        self.assertEqual(self.index.read(eid)["evidence_state"], "stale")
        self.assertEqual(self.call("status", check_files=True)["sources"][0]["file_check"]["changed_or_touched"], 1)
        self.assertNotIn("Orchard", json.dumps(store.preview(pid)["outcome"]))
        with self.assertRaises(ValueError):
            export_table(self.index.home, table, index=self.index)
        self.index.refresh("papers")
        self.assertEqual(self.index.cite([eid])["missing_evidence_ids"], [eid])
        self.assertEqual(read_table(self.index.home, table_id)["findings"][0]["evidence_state"], "stale")
        unit = self.call("search_knowledge", unit_id=saved["unit_id"])["units"][0]
        self.assertEqual((unit["studies"], unit["evidence_state"]), (0, "stale"))
        self.index.remove_source("papers")
        self.assertNotIn("Orchard", json.dumps(self.call("search_knowledge", unit_id=saved["unit_id"])))
