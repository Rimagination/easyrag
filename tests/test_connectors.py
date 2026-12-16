from base64 import b64encode
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from pypdf import PdfWriter

from easyrag.index import Index, digest_file
from easyrag.onboarding import connect_sources, discover_sources, identify_source
from easyrag.retrieval import search
from easyrag.sources import attachment_under, local_path


class ConnectorTest(unittest.TestCase):
    def test_word_and_powerpoint_body_text_are_searchable(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            office = root / "office"
            office.mkdir()
            for filename, member, text in (
                ("report.docx", "word/document.xml", "Hydrological connectivity"),
                ("slides.pptx", "ppt/slides/slide1.xml", "Benthic invertebrates"),
            ):
                with ZipFile(office / filename, "w") as archive:
                    archive.writestr(member, f'<doc xmlns="urn:office"><p><r><t>{text}</t></r></p></doc>')
            index = Index(root / "index")
            self.assertEqual(connect_sources(index, [office])["error_count"], 0)
            for query in ("Hydrological connectivity", "Benthic invertebrates"):
                found = search(index, query)["documents"]
                self.assertTrue(found)
                self.assertIn(query, found[0]["evidence"][0]["quote"])

    def test_discovery_uses_existing_vault_and_database(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            vault = root / "Knowledge"
            (vault / ".obsidian").mkdir(parents=True)
            config = root / "config"
            (config / "obsidian").mkdir(parents=True)
            (config / "obsidian/obsidian.json").write_text(json.dumps({
                "vaults": {"one": {"path": str(vault)}, "missing": {"path": str(root / "unknown")}},
            }), encoding="utf-8")
            zotero = root / "Zotero/zotero.sqlite"
            zotero.parent.mkdir()
            db = sqlite3.connect(zotero)
            try:
                for table in ("items", "itemAttachments", "itemData"):
                    db.execute(f"CREATE TABLE {table}(id INTEGER)")
            finally:
                db.close()
            discovered = {(item.kind, item.path) for item in discover_sources(root, config)}
            self.assertEqual(discovered, {("obsidian", vault.resolve()), ("zotero", zotero.resolve())})

    @unittest.skipUnless(os.name == "nt", "Windows junctions")
    def test_zotero_discovery_uses_real_data_directory_only(self):
        import _winapi

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            data = root / "Zotero data"
            data.mkdir()
            database = data / "zotero.sqlite"
            with sqlite3.connect(database) as db:
                for table in ("items", "itemAttachments", "itemData"):
                    db.execute(f"CREATE TABLE {table}(id INTEGER)")
            db.close()
            alias = root / "Zotero"
            _winapi.CreateJunction(str(data), str(alias))
            config = root / "config"
            profile = config / "Zotero/Zotero/Profiles/user"
            profile.mkdir(parents=True)

            def configure(directory):
                (profile / "prefs.js").write_text(
                    f'user_pref("extensions.zotero.dataDir", {json.dumps(str(directory))});', "utf8")

            def found():
                return [(v.kind, v.path, v.linked_base) for v in discover_sources(root, config)]

            self.assertEqual(found(), [("zotero", database, None)])
            configure(data)
            self.assertEqual(found(), [("zotero", database, None)])
            with self.assertRaises(ValueError):
                local_path(alias / "zotero.sqlite")
            self.assertIsNone(attachment_under(root, "Zotero/zotero.sqlite"))

            custom = root / "custom"
            _winapi.CreateJunction(str(data), str(custom))
            configure(custom)
            self.assertEqual(discover_sources(root / "other", config)[0].path, database)
            for target in (r"\\?\UNC\server\share", r"\\server\share", r"\\?\Volume{123}\data",
                           "relative", str(root.anchor), str(alias), str(root / "missing")):
                with self.subTest(target=target), patch("os.readlink", return_value=target):
                    self.assertEqual(found(), [])

    def test_exports_and_folder_can_be_connected_together(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = root / "references"
            records.mkdir()
            paper = records / "related.pdf"
            self.write_pdf(paper)
            bib = records / "library.bib"
            bib.write_text(r"""@article{abc, title={Restoration trial}, year={2024},
                doi={10.1000/trial}, abstract={Intertidal restoration experiment.},
                file={Local copy:related.pdf:PDF} }""", encoding="utf-8")
            csl = records / "papers.json"
            csl.write_text(json.dumps([{"type": "article-journal", "id": "xyz", "title": "Wing morphology synthesis",
                                         "abstract": "A broad synthesis of flight."}]), encoding="utf-8")
            tagged = records / "export.txt"
            tagged.write_text("%0 Journal Article\n%T Sediment restoration data\n%D 2018\n", encoding="utf-16")
            nbib = records / "citation.nbib"
            nbib.write_text("PMID- 1234\nTI  - Heron colony observation\nLID - 10.1000/herons [doi]\n",
                            encoding="utf-8")
            graph = root / "graph"
            (graph / "logseq").mkdir(parents=True)
            (graph / "logseq/config.edn").write_text("{}", encoding="utf-8")
            (graph / "Study.org").write_text("* Transect methods\nAlpine microclimate sampling.", encoding="utf-8")
            idx = Index(root / "index")
            inputs = [bib, csl, tagged, nbib, graph]
            self.assertEqual(identify_source(graph).kind, "logseq")
            self.assertEqual(connect_sources(idx, inputs)["error_count"], 0)
            self.assertEqual(connect_sources(idx, inputs)["error_count"], 0)
            self.assertEqual(idx.status()["documents"], 5)
            result = search(idx, "Intertidal restoration trial")
            citation = result["documents"][0]["evidence"][0]["locator"]
            self.assertEqual(citation["file_sha256"], digest_file(paper))
            self.assertTrue(search(idx, "Alpine microclimate")["documents"])

    def test_archives_keep_source_provenance_and_original_pdf_bytes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "paper.pdf"
            self.write_pdf(pdf)
            contents = pdf.read_bytes()
            notion = root / "notion.zip"
            with ZipFile(notion, "w") as outer:
                nested = BytesIO()
                with ZipFile(nested, "w") as inner:
                    inner.writestr("Field notes/Notebook.md", "# Estuary notebook\nA record of salinity surveys.")
                    inner.writestr("Field notes/Attached paper.pdf", contents)
                outer.writestr("ExportBlock-test-Part-1.zip", nested.getvalue())
            jex = root / "joplin.jex"
            resource_key, note_key = "a" * 32, "b" * 32
            with tarfile.open(jex, "w") as archive:
                note = f"Isolation notebook\n\nPond habitat observations.\n\nid: {note_key}\ntype_: 1\n"
                for name, value in ((note_key + ".md", note.encode()), ("resources/" + resource_key + ".pdf", contents)):
                    member = tarfile.TarInfo(name)
                    member.size = len(value)
                    archive.addfile(member, BytesIO(value))
            enex = root / "evernote.enex"
            enex.write_text(f"""<en-export><note><title>Riparian monitoring</title>
                <content><![CDATA[<en-note><div>Samples of riparian grasses.</div></en-note>]]></content>
                <resource><mime>application/pdf</mime><data>{b64encode(contents).decode()}</data>
                <resource-attributes><file-name>Original.pdf</file-name></resource-attributes></resource>
                </note></en-export>""", encoding="utf-8")
            idx = Index(root / "index")
            files = [notion, jex, enex]
            initial = [digest_file(path) for path in files]
            result = connect_sources(idx, files)
            self.assertEqual(result["error_count"], 0, result)
            self.assertEqual([digest_file(path) for path in files], initial)
            with idx.connect() as db:
                pdfs = db.execute("SELECT file_sha256, metadata FROM documents WHERE path LIKE '%.pdf'").fetchall()
            self.assertEqual(len(pdfs), 3)
            for row in pdfs:
                self.assertEqual(row["file_sha256"], digest_file(pdf))
                self.assertIn(json.loads(row["metadata"])["archive_sha256"], initial)
            for query in ("salinity surveys", "Pond habitat observations", "riparian grasses"):
                self.assertTrue(search(idx, query)["documents"])
            with ZipFile(notion, "w") as attack:
                attack.writestr("../escape.md", "outside destination")
            self.assertEqual(connect_sources(idx, [notion])["error_count"], 1)
            self.assertTrue(search(idx, "salinity surveys")["documents"])
            self.assertEqual(list(root.rglob("escape.md")), [])

    def test_xml_exports_resolve_local_pdf_and_keep_citavi_notes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            paper = root / "EndNote.Data/PDF/123/related.pdf"
            paper.parent.mkdir(parents=True)
            self.write_pdf(paper)
            endnote = root / "EndNote.xml"
            endnote.write_text("""<xml><records><record><titles><title>Test scores</title></titles>
                <urls><pdf-urls><url>internal-pdf://123/related.pdf</url></pdf-urls></urls>
                </record></records></xml>""", encoding="utf-8")
            citavi = root / "Citavi.xml"
            address = json.dumps({"UriString": paper.relative_to(root).as_posix()})
            citavi.write_text(f"""<CitaviExchangeData><References><Reference id="r1">
                <Title>Memory tests</Title><Abstract>Recall in the study groups.</Abstract>
                </Reference></References><KnowledgeItems><KnowledgeItem><ReferenceID>r1</ReferenceID>
                <CoreStatement>Practice schedule</CoreStatement><Text>Repeat the memory test.</Text>
                </KnowledgeItem></KnowledgeItems><Locations><Location><ReferenceID>r1</ReferenceID>
                <Address>{address}</Address></Location></Locations></CitaviExchangeData>""", encoding="utf-8")
            idx = Index(root / "index")
            run = connect_sources(idx, [endnote, citavi])
            self.assertEqual(run["error_count"], 0, run)
            self.assertEqual(sum(s["pdf_files"] for s in idx.status()["sources"]), 2)
            found = search(idx, "Practice schedule")["documents"][0]["evidence"][0]
            self.assertEqual(found["locator"]["file_sha256"], digest_file(paper))

    @staticmethod
    def write_pdf(path):
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=300)
        writer.write(path)
