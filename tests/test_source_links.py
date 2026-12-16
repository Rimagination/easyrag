import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from easyrag.index import Index, digest_file
from easyrag.source_links import SourceLinks, open_exact_pdf


class SourceLinkTest(TestCase):
    def test_exact_archive_reopens_renamed_pdf_with_a_new_document_id(self):
        with TemporaryDirectory() as root:
            library = Path(root)
            index = Index(library / "index")
            old = library / "archived.pdf"
            moved = library / "different name.pdf"
            misleading = library / "same title.pdf"
            old.write_bytes(b"%PDF-1.4 saved edition")
            expected = digest_file(old)
            old.rename(moved)
            misleading.write_bytes(b"%PDF-1.4 another edition")
            with index.connect(write=True) as db:
                db.execute("INSERT INTO sources(name,kind,path) VALUES ('new','folder',?)", (root,))
                db.executemany("""INSERT INTO documents VALUES
                    (?, 'new', ?, ?, ?, NULL, 'fingerprint', ?, NULL, NULL, '{}', 30, '[]')""",
                    [("copy", "copy", "Different title", str(moved), expected),
                     ("other", "other", "Original title", str(misleading), digest_file(misleading))])
            proof = {"document_id": "removed", "source": "old source", "uri": old.as_uri(),
                     "title": "Original title", "physical_page": 29, "file_sha256": expected}
            with open_exact_pdf(index, proof) as (path, handle, stat):
                self.assertEqual(path, moved)
                self.assertEqual(handle.read(), b"%PDF-1.4 saved edition")
                self.assertEqual(stat.st_size, moved.stat().st_size)
            self.assertFalse(old.exists())
            moved.write_bytes(misleading.read_bytes())
            with self.assertRaisesRegex(ValueError, "内容与保存引用时不同"):
                with open_exact_pdf(index, proof):
                    self.fail("A stale index hash must not authorize a changed file")

    def test_online_citation_finds_indexed_pdf_and_uses_its_actual_page(self):
        with TemporaryDirectory() as root:
            index = Index(root)
            pdf = Path(root) / "原件 #2026.pdf"
            pdf.write_bytes(b"%PDF-1.4 local publisher version")
            quote = "Plant diversity changed between the treatments."
            with index.connect(write=True) as db:
                db.execute("INSERT INTO sources(name,kind,path) VALUES ('papers','folder',?)", (root,))
                db.execute("""INSERT INTO documents VALUES
                              ('doc','papers','key','Practice schedules',?,NULL,'digest',?,NULL,NULL,?,9,'[]')""",
                           (str(pdf), digest_file(pdf), json.dumps({"DOI": "10.1234/Example"})))
                db.execute("INSERT INTO evidence VALUES ('fragment','doc',1,8,'{}',?,'')", (quote,))
            proof = {"uri": "https://example.org/article.pdf#page=2", "doi": "10.1234/example", "quote": quote}
            links = SourceLinks(index)
            self.assertEqual(links.resolve(proof),
                             {"kind": "local", "physical_page": 8, "uri": pdf.as_uri() + "#page=8"})
            pdf.write_bytes(b"%PDF-1.4 different version")
            self.assertEqual(SourceLinks(index).resolve(proof),
                             {"kind": "local", "physical_page": None, "uri": pdf.as_uri()})
            pdf.unlink()
            self.assertEqual(SourceLinks(index).resolve(proof),
                             {"kind": "doi", "physical_page": None, "uri": "https://doi.org/10.1234/example"})
