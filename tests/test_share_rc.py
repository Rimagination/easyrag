import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from easyrag.index import Index, digest_file
from easyrag.manuscripts import Manuscripts
from easyrag.review import ReviewDraft


class ShareReviewTests(TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict("os.environ", EASYRAG_CONFIG_HOME=temp))
        self.home = Path(temp)
        self.repo = Manuscripts(self.home, index=Index(self.home))
        (self.home / "evidence-tables").mkdir()
        pdf = self.home / "private manuscript.pdf"
        pdf.write_bytes(b"%PDF-1.4 sample")
        self.table = {"table_id": "b" * 32, "sources": ["papers"], "findings": [
            {"status": "已定位", "field": "组别", "value": "甲班", "proof": {
                "title": "班级调查", "document_id": "private-doc-1", "source": "papers",
                "doi": "10.1234/test_1", "physical_page": page, "file_sha256": digest_file(pdf),
                "uri": f"{pdf.as_uri()}#page={page}"}} for page in (2, 4)]}
        self.table["findings"].append({
            "status": "库外摘录", "field": "地点", "value": "教室",
            "proof": {"title": "对照研究", "physical_page": 5, "quote": "internal excerpt",
                      "uri": "https://example.invalid/pdf?token=private", "document_id": "private-doc-2"}})
        p = {"text": "研究比较了两类组别。", "evidence_rows": [1, 2, 3]}
        self.draft = ReviewDraft(title="调查", abstract="比较结果。", scope="两篇文献。", keywords=["记忆"],
                                 introduction=[p], sections=[{"heading": "组别", "paragraphs": [p]}],
                                 discussion=[p], conclusions=[p],
                                 bibliography=[{"evidence_row": 3, "authors": "Wu", "year": 2025,
                                                "publication": "Learning"}])

    def save(self):
        table_path = self.home / "evidence-tables" / (self.table["table_id"] + ".json")
        table_path.write_text(json.dumps(self.table), encoding="utf-8")
        return self.repo.create(self.table, self.draft, "html")

    def test_share_only_includes_visible_article_and_doi(self):
        local = self.save()
        rid = local["review_id"]
        original = Path(local["files"]["html"])
        before = original.read_bytes()
        self.assertIn(b"data-evidence", before)
        self.assertEqual(local["audience"], "local")
        with patch("easyrag.overlay.bind", side_effect=AssertionError("unexpected reader write")), \
                patch("easyrag.overlay.load", side_effect=AssertionError("unexpected reader lookup")):
            html = self.repo.export(rid, "html", audience="share")
            pair = self.repo.export(rid, "both", audience="share")
            paths = [*html["files"].values(), *pair["files"].values()]
            checked = self.repo.check_share(rid, 1, paths)
        self.assertTrue(checked["passed"], checked)
        self.assertEqual(len(checked["files"]), 3)
        self.assertEqual(original.read_bytes(), before)
        self.assertEqual({p for d in {Path(p).parent for p in paths} for p in d.iterdir()},
                         {Path(p) for p in paths})
        for path in paths:
            if path.endswith(".docx"):
                with ZipFile(path) as doc:
                    text = "".join(doc.read(n).decode() for n in doc.namelist())
            else:
                text = Path(path).read_text("utf-8")
            self.assertIn("https://doi.org/10.1234/test_1", text)
            self.assertIn("Wu. 对照研究. Learning, 2025.", text)
            for private in ("file:", "private", "data-evidence", "internal excerpt",
                            "example.invalid", "X-Evidence", "<script", rid, self.table["table_id"]):
                self.assertNotIn(private, text)
        self.assertFalse(self.repo.check_share(rid, 1, [original])["passed"])

    def test_share_finalization_rejects_hidden_changes_and_unrelated_attachments(self):
        rid = self.save()["review_id"]
        files = self.repo.export(rid, "both", audience="share")["files"]
        renamed = self.home / "重命名.md"
        renamed.write_bytes(Path(files["markdown"]).read_bytes())
        self.assertTrue(self.repo.check_share(rid, 1, [renamed])["passed"])
        scoped = Manuscripts(self.home, sources=["papers"])
        with self.assertRaisesRegex(ValueError, "分享目录"):
            scoped.check_share(rid, 1, [renamed])
        with ZipFile(files["word"], "a") as doc:
            doc.writestr("docProps/core.xml", b"private")
        result = self.repo.check_share(rid, 1, list(files.values()))
        self.assertFalse(result["passed"])
        self.assertEqual(result["files"], [])
        self.assertTrue(result["checks"][files["markdown"]]["passed"])
        with self.assertRaisesRegex(ValueError, "Markdown"):
            self.repo.check_share(rid, 1, [self.home / "private manuscript.pdf"])

    def test_block_sharing_if_sensitive_text_pending_support_or_no_public_reference(self):
        for text in [r"在 C:\Users\name 目录", "路径 %2543%253A%252Fprivate", "/home/scientist",
                     r"\\fileserver\lab", "file:///paper", "http://127.0.0.1/evidence/id", "c"*32]:
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "本机路径"):
                self.draft.scope = text
                self.repo.export(self.save()["review_id"], "html", audience="share")
        self.draft.scope = "两篇论文。"
        self.draft.bibliography[0].doi = "10.1234/paper?token=private"
        with self.assertRaisesRegex(ValueError, "DOI 格式"):
            self.repo.export(self.save()["review_id"], "word", audience="share")
        self.draft.bibliography[0].doi = ""
        self.draft.bibliography[0].authors = " "
        with self.assertRaisesRegex(ValueError, "补齐"):
            self.repo.export(self.save()["review_id"], "word", audience="share")
        self.table["findings"][0]["proof"]["quote"] = "待查原文。"
        with self.assertRaisesRegex(ValueError, "待审主张"):
            self.repo.export(self.save()["review_id"], "markdown", audience="share")
        self.assertEqual(list(self.home.rglob("share-*")), [])
