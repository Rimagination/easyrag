"""Library authorization, original PDF identity and within-paper refocusing."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from easyrag.index import Index
from easyrag.onboarding import example_pdf, preview_source
from easyrag.report_pages import supplement
from easyrag.server import create_server
from easyrag.sources import records_for


class LibraryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, EASYRAG_WORKSPACE_SOURCES="[]",
                                     EASYRAG_TABLE_INDEX_HOME=str(self.root / "tables")))
        self.index = Index(self.root / "index")
        self.server = create_server(self.index)

    async def call(self, name, **args):
        return (await self.server.call_tool("easyrag_" + name, args))[1]

    async def connect(self, preview):
        for _ in range(30):
            r = await self.call("connect_source", preview_id=preview["preview_id"], confirmed=True)
            if r["status"] != "indexing":
                return r
        self.fail("timeout")

    async def test_preview_on_coarse_volume_detects_same_stamp_without_indexing(self):
        folder = self.root / "selected"
        folder.mkdir()
        pdf = folder / "notes.pdf"
        pdf.write_bytes(example_pdf(1))
        with patch("easyrag.onboarding.needs_content_check", return_value=True):
            preview = await self.call("preview_source", kind="folder", path=str(folder))
            stamp = pdf.stat()
            pdf.write_bytes(pdf.read_bytes().replace(b"37%", b"38%"))
            os.utime(pdf, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            self.assertEqual((pdf.stat().st_size, pdf.stat().st_mtime_ns), (stamp.st_size, stamp.st_mtime_ns))
            self.assertEqual((await self.connect(preview))["status"], "preview_changed")
        self.assertFalse(self.index.db_path.exists())

    async def test_endnote_companion_and_replay(self):
        p = self.root / "试验.enl"
        p.touch()
        database = p.with_suffix(".Data") / "sdb/sdb.eni"
        database.parent.mkdir(parents=True)
        pdf = database.parent.parent / "PDF/11/paper.pdf"
        pdf.parent.mkdir(parents=True)
        pdf.write_bytes(example_pdf(1))
        with closing(sqlite3.connect(database)) as db:
            db.executescript("""CREATE TABLE refs(id, title, author, year, electronic_resource_number,
                                abstract, notes, trash_state);
                INSERT INTO refs VALUES(1,'Linden study','A','2024','10.1234/test','summary','review',0);
                INSERT INTO refs VALUES(2,'deleted','','','','','',1);
                CREATE TABLE file_res(refs_id,file_path);
                INSERT INTO file_res VALUES(1,'11/paper.pdf');""")
        empty = await self.call("search", query="Linden study delayed recall", profile="balanced")
        args = dict(kind="library", path=str(p), replay_id=empty["onboarding"]["replay_id"])
        first = await self.call("preview_source", **args)
        self.assertEqual((first["kind"], first["files"], first["pdfs"]), ("endnote", 1, 1))
        self.assertFalse(self.index.db_path.is_file())
        with closing(sqlite3.connect(database)) as db:
            db.executescript("UPDATE refs SET notes='updated note' WHERE id=1")
        self.assertEqual((await self.connect(first))["status"], "preview_changed")
        before = [hashlib.sha256(x.read_bytes()).digest() for x in (p, database, pdf)]
        result = await self.connect(await self.call("preview_source", **args))
        self.assertEqual(result["status"], "ready")
        evidence = result["search"]["documents"][0]["evidence"]
        self.assertEqual(evidence[0]["metadata"]["DOI"], "10.1234/test")
        self.assertIn(2, [x["locator"]["physical_page"] for x in evidence])
        self.assertEqual(before, [hashlib.sha256(x.read_bytes()).digest() for x in (p, database, pdf)])

    async def test_mendeley_scope_and_pdf_only(self):
        p = self.root / "Desktop.sqlite"
        folder = self.root / "userfiles"
        folder.mkdir()
        pdf = folder / "local copy.pdf"
        pdf.write_bytes(example_pdf(1))
        outside = self.root / "private.pdf"
        outside.write_bytes(example_pdf(2))
        with closing(sqlite3.connect(p)) as db:
            db.executescript("""CREATE TABLE Documents(id,title,inTrash,abstract,note);
                INSERT INTO Documents VALUES(1,'field','false','summary','<p>notes</p>'),(2,'delete','true','','');
                CREATE TABLE Files(hash,localUrl);
                CREATE TABLE DocumentFiles(documentId,hash);
                INSERT INTO DocumentFiles VALUES(1,1),(1,2),(1,3);
                CREATE TABLE DocumentContributors(documentId,firstNames,lastName,contribution);
                INSERT INTO DocumentContributors VALUES(1,'A','B','author');""")
            db.executemany("INSERT INTO Files VALUES(?,?)", enumerate([pdf.as_uri(), outside.as_uri(),
                            "file://host/share/other.pdf"], 1))
            db.commit()
        preview = await self.call("preview_source", kind="library", path=str(p))
        self.assertEqual((preview["pdfs"], preview["without_pdf"]), (0, 1))
        actual = await self.call("preview_source", kind="mendeley", path=str(p), linked_base=str(folder))
        self.assertEqual((actual["pdfs"], actual["files"]), (1, 1))
        self.assertEqual((await self.connect(actual))["status"], "ready")
        record, = records_for("mendeley", p, str(folder))
        self.assertEqual(record.path, pdf)
        self.assertEqual(record.metadata["authors"], ["A B"])
        self.assertIn("notes", [b.text for b in record.blocks])
        files = await self.call("preview_source", kind="mendeley", path=str(folder))
        self.assertEqual((files["kind"], files["pdfs"]), ("mendeley_files", 1))
        self.assertEqual((await self.connect(files))["status"], "ready")
        self.assertEqual(len(list(records_for("mendeley_files", folder))), 1)
        encrypted = self.root / "unreadable.sqlite"
        encrypted.write_bytes(b"unknown format")
        with self.assertRaisesRegex(ValueError, "RIS"):
            preview_source(self.index, "library", str(encrypted))
        p.with_name(p.name + "-wal").write_bytes(b"pending")
        with self.assertRaisesRegex(ValueError, "日志"):
            preview_source(self.index, "library", str(p))

    async def test_notes_preview_does_not_expand_a_pdf_folder(self):
        vault = self.root / "vault"
        (vault / ".obsidian").mkdir(parents=True)
        (vault / ".obsidian/config.md").write_text("excluded", "utf8")
        (vault / "note.md").write_text("field note", "utf8")
        (vault / "local.pdf").write_bytes(example_pdf(1))
        scope = await self.call("preview_source", kind="library", path=str(vault))
        self.assertEqual((scope["kind"], scope["files"]), ("obsidian", 2))
        pdfs = await self.call("preview_source", kind="folder", path=str(vault))
        self.assertEqual((pdfs["kind"], pdfs["files"]), ("pdf_folder", 1))
        self.assertEqual((await self.connect(scope))["status"], "ready")

    async def test_citavi_and_exports(self):
        p = self.root / "Project.ctv6"
        pdf = self.root / "Citavi Attachments" / "field.pdf"
        pdf.parent.mkdir()
        pdf.write_bytes(example_pdf(1))
        with closing(sqlite3.connect(p)) as db:
            db.executescript("""CREATE TABLE Reference(ID BLOB, Title, DOI, Abstract);
                INSERT INTO Reference VALUES(x'ff','paper','10.1234/test','summary');
                CREATE TABLE Location(ReferenceID, Address);
                CREATE TABLE KnowledgeItem(ReferenceID,Text,CoreStatement);
                INSERT INTO KnowledgeItem VALUES(x'ff','Note', 'Core');""")
            db.execute("INSERT INTO Location VALUES(x'ff',?)", (json.dumps({"UriString": "field.pdf"}),))
            db.commit()
        scope = await self.call("preview_source", kind="library", path=str(p))
        self.assertEqual((scope["kind"], scope["pdfs"]), ("citavi", 1))
        self.assertEqual((await self.connect(scope))["status"], "ready")
        record, = records_for("citavi", p)
        self.assertEqual([b.text for b in record.blocks], ["summary", "Core", "Note"])
        ris = self.root / "library.ris"
        ris.write_text("TY  - JOUR\nTI  - Paper\nL1  - field.pdf\nER  -\n", "utf8")
        scope = await self.call("preview_source", kind="library", path=str(ris), linked_base=str(pdf.parent))
        self.assertEqual((scope["kind"], scope["pdfs"]), ("references", 1))


class LocationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, EASYRAG_TABLE_INDEX_HOME=str(self.root / "tables")))
        self.path = self.root / "sample.pdf"
        self.path.write_bytes(example_pdf(1))
        self.index = Index(self.root / "data")
        self.index.add_source("sample", "file", str(self.path))
        self.index.refresh("sample", pdf_parser="pdfium")
        with self.index.connect() as db:
            self.did = db.execute("SELECT id FROM documents").fetchone()[0]
        self.first = self.index.read_page(self.did, 1)["evidence"][0]
        self.query = "Locate “The delayed recall score in the Linden study was […] percent”"

    def locate(self, query=None, **kwargs):
        doc = {"document_id": self.did, "evidence": [self.first, self.first]}
        result = {"profile": "balanced", "documents": [doc], **kwargs}
        supplement(self.index, result, query or self.query, [], None, 2)
        return doc["evidence"]

    def test_location_does_not_imply_sampling_depth(self):
        from easyrag.page_focus import requested_page, _method_witness
        request = requested_page("How many treatment plots below the walkway and what was the area of each?", [])
        self.assertEqual(set(request.slots), {"count", "dimensions"})
        row = {"location": '{"kind":"text"}', "page": 3, "quote":
               "Jones et al. (2017). Treatments were applied to 6 m² plots in each block, yielding 28 plots."}
        found, _ = _method_witness(row, request, lambda *_: .5, "en")
        self.assertEqual(found, {"dimensions": "6 m2", "count": "28 plots"})
        row["quote"] = "Treatments were applied to 6 m² plots. According to Lee et al., 2018, yielding 28 plots."
        self.assertIsNone(_method_witness(row, request, lambda *_: .5, "en"))
        self.assertIn("depth", requested_page("How deep below the ground were sensors placed?", []).slots)

    def test_numeric_phrase_and_protected_search(self):
        self.assertEqual(self.locate()[0]["locator"]["physical_page"], 2)
        self.assertEqual(self.locate("How much delayed recall was recorded at Linden study?")[0]["locator"]["physical_page"], 2)
        self.assertEqual(self.locate(requested_evidence_role="prediction")[0], self.first)
        self.assertEqual(self.locate("references " + self.query)[0], self.first)
        self.path.write_bytes(example_pdf(2))
        self.assertEqual(self.locate()[0], self.first)

    def test_same_page_split_and_ambiguity(self):
        with self.index.connect(write=True) as db:
            db.execute("""INSERT INTO evidence(id,document_id,ordinal,page,location,quote,token_text)
                          SELECT ?,document_id,ordinal+1,page,location,quote,token_text FROM evidence
                          WHERE page=2 LIMIT 1""", ("a" * 32,))
            rows = db.execute("SELECT id FROM evidence WHERE page=2 ORDER BY ordinal").fetchall()
            self.assertGreaterEqual(len(rows), 2)
            db.execute("UPDATE evidence SET quote='The delayed recall score in the Linden' WHERE id=?", (rows[0][0],))
            db.execute("UPDATE evidence SET quote='study was 37 percent' WHERE id=?", (rows[1][0],))
        self.assertEqual([x["evidence_id"] for x in self.locate()], [rows[1][0], rows[0][0]])
        with self.index.connect(write=True) as db:
            db.execute("UPDATE evidence SET quote='The delayed recall score in the Linden study was 45 percent' WHERE page=1")
        self.assertEqual(self.locate()[0], self.first)
