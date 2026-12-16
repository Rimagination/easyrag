import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from easyrag.index import digest_file
from easyrag.index import Index
from easyrag import overlay
from easyrag.source_links import open_exact_pdf
from easyrag.manuscripts import Manuscripts, SectionEdit
from easyrag.review import ReviewDraft, review_evidence, review_html
from easyrag.review_check import check_article, check_delivery, check_file
from easyrag.writing import Preference, change_preference, preferences


class ReviewTest(TestCase):
    def setUp(self):
        config = TemporaryDirectory()
        self.addCleanup(config.cleanup)
        self.enterContext(patch.dict("os.environ", EASYRAG_CONFIG_HOME=config.name))
        self.table = {"table_id": "saved", "question": "回忆率与反应时有何变化？", "sources": ["papers"],
                      "findings": [self.row(4), self.row(6), self.row(9, "待核")]}
        self.paragraph = {"text": "间隔组回忆率较高。", "evidence_rows": [1, 2, 1]}
        self.draft = dict(title="练习安排与记忆", abstract="概括资料范围和结果。", keywords=["练习", "记忆"],
                          introduction=[self.paragraph], scope="两个班级的测验记录。",
                          sections=[{"heading": "回忆正确率", "paragraphs": [self.paragraph]}],
                          discussion=[self.paragraph], conclusions=[self.paragraph],
                          bibliography=[{"evidence_row": 1, "authors": "张三", "year": 2025,
                                         "publication": "学习研究"}])

    @staticmethod
    def row(page, status="已定位"):
        return dict(study="研究一", group="间隔组", field="回忆率", value="35.4", unit="%", status=status, note="",
                    proof=dict(title="练习与延迟测验", document_id="paper1", doi="10.1234/paper1",
                               physical_page=page, uri=f"file:///C:/article.pdf#page={page}", quote="回忆率为35.4%。"))

    def test_plan_reads_related_rows_and_both_formats_use_the_same_citations(self):
        outline = review_evidence(self.table, overview=True, row_numbers=None)["findings"]
        self.assertEqual([row["row_number"] for row in outline], [1, 2, 3])
        self.assertNotIn("proof", outline[0])
        detail = review_evidence(self.table, overview=False, row_numbers=[2, 2])["findings"]
        self.assertEqual(len(detail), 1)
        self.assertEqual(detail[0]["proof"]["physical_page"], 6)
        with TemporaryDirectory() as temporary:
            home = Path(temporary)
            (home / "evidence-tables").mkdir()
            pdf = home / "local article.pdf"
            pdf.write_bytes(b"%PDF-1.4 original PDF")
            sha = digest_file(pdf)
            for entry in self.table["findings"]:
                proof = entry["proof"]
                proof.update(file_sha256=sha, uri=f"{pdf.as_uri()}#page={proof['physical_page']}")
            exported = Manuscripts(home).create(self.table, ReviewDraft(**self.draft), "both")
            audit = json.loads(Path(exported["citation_audit"]).read_text(encoding="utf-8"))
            self.assertEqual(exported["references"], 1)
            self.assertEqual(exported["missing_bibliography"], [])
            self.assertEqual([item["reference"] for item in audit["paragraphs"][0]["evidence"]], [1, 1])
            self.assertEqual([item["location"] for item in audit["paragraphs"][0]["evidence"]],
                             ["PDF 第 4 页", "PDF 第 6 页"])
            markdown = Path(exported["files"]["markdown"]).read_text(encoding="utf-8")
            self.assertIn("### 回忆正确率", markdown)
            self.assertIn(r"间隔组回忆率较高\[1\]。", markdown)
            self.assertIn("## 参考文献\n\n" + r"\[1\] 张三.", markdown)
            for markup in ("<sup>", "<a ", "href=", "file:", "https://doi.org"):
                self.assertNotIn(markup, markdown)
            with ZipFile(exported["files"]["word"]) as word:
                body = ET.fromstring(word.read("word/document.xml"))
                self.assertIn("参考文献", [item.text for item in body.findall(".//{*}t")])
                self.assertEqual(len(body.findall(".//{*}hyperlink")), 7)
                rels = ET.fromstring(word.read("word/_rels/document.xml.rels"))
                self.assertEqual([rel.get("Target") for rel in rels if rel.get("TargetMode") == "External"],
                                 [pdf.as_uri() + "#page=4", pdf.as_uri() + "#page=6"])
                self.assertEqual(exported["format_checks"]["word"]["linked_pages"], 2)
                word_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
                superscripts = [run for run in body.findall(".//{*}r")
                                if run.find("{*}rPr/{*}vertAlign") is not None]
                self.assertEqual(len(superscripts), 4)
                for run in superscripts:
                    self.assertEqual(run.findtext("{*}t"), "[1]")
                    self.assertEqual(run.find("{*}rPr/{*}vertAlign").get(word_ns+"val"), "superscript")
                    self.assertEqual(run.find("{*}rPr/{*}color").get(word_ns+"val"), "000000")
                self.assertIn("间隔组回忆率较高\u2060", [run.findtext("{*}t") for run in body.findall(".//{*}r")])

    def test_each_occurrence_must_link_its_own_pages_even_if_cited_elsewhere(self):
        with TemporaryDirectory() as temporary:
            home = Path(temporary)
            pdf = home / "多页.pdf"
            pdf.write_bytes(b"%PDF-1.4 test")
            for row in self.table["findings"]:
                proof = row["proof"]
                proof.update(file_sha256=digest_file(pdf), uri=f"{pdf.as_uri()}#page={proof['physical_page']}")
            draft = ReviewDraft(**self.draft)
            exported = Manuscripts(home).create(self.table, draft, "html")
            audit = exported["citation_audit"]
            html = Path(exported["files"]["html"])
            original = html.read_text("utf-8")
            self.assertEqual(original.count('class="cite-pages"'), 4)
            self.assertEqual(original.count('>第 6 页</a>'), 4)
            paths = [html, html.with_name("review.md")]
            ok = check_delivery(paths, audit)
            self.assertFalse(ok["passed"])  # Untested numerical citations cannot be delivered.
            self.assertEqual(ok["support"]["numeric_claims"], 4)
            self.assertTrue(all(c["passed"] for c in ok["checks"].values()), ok)
            self.assertEqual(ok["checks"][str(html)]["linked_pages"], 2)
            for change in [original.replace('#page=6">第 6 页', '#page=4">第 4 页', 1),
                           original.replace('#page=6">第 6 页', '#page=5">第 6 页', 1),
                           original.replace('#page=4" aria', '#page=8" aria', 1),
                           original.replace("<article>", "<article><table><tr><td>[2]</td></tr></table>"),
                           original.replace("<article>", "<article><figure><figcaption>[1]</figcaption></figure>")]:
                html.write_text(change, encoding="utf-8")
                rejected = check_delivery(paths, audit)
                self.assertFalse(rejected["passed"])
                self.assertEqual(rejected["files"], [])
                self.assertFalse(rejected["checks"][str(html)]["passed"])
                self.assertTrue(rejected["checks"][str(paths[1])]["passed"])

    def test_durable_reader_bindings_keep_each_page_and_detect_substituted_pdf(self):
        with TemporaryDirectory() as directory:
            home = Path(directory)
            pdf = home / "article.pdf"
            pdf.write_bytes(b"%PDF-1.4 original PDF")
            index = Index(home)
            for row in self.table["findings"]:
                proof = row["proof"]
                proof.update(file_sha256=digest_file(pdf), uri=f"{pdf.as_uri()}#page={proof['physical_page']}")
            repo = Manuscripts(home, index=index)
            first = repo.create(self.table, ReviewDraft(**self.draft), "html")
            second = repo.create(self.table, ReviewDraft(**self.draft), "both")
            audit = json.loads(Path(first["citation_audit"]).read_text(encoding="utf-8"))
            token = audit["paragraphs"][0]["evidence"][0]["marker"]
            items = overlay.load(token)["items"]
            self.assertEqual([item["physical_page"] for item in items], [4, 6])
            files = [*first["files"].values(), *second["files"].values()]
            result = check_delivery(files, first["citation_audit"])
            self.assertFalse(result["passed"])
            self.assertTrue(result["support"]["pending"])
            self.assertTrue(all(c["passed"] for c in result["checks"].values()), result)
            self.assertTrue(all(r["marked_citations"] == 4 for r in result["checks"].values()))
            entry = overlay.reader_url(token)
            self.assertNotIn("127.0.0.1:", entry)
            md = Path(second["files"]["markdown"]).read_text("utf-8")
            self.assertNotIn("file:", md)
            self.assertIn(overlay.markdown_path(token), md)
            self.assertEqual(overlay.link_token(overlay.markdown_path(token)), token)
            with ZipFile(second["files"]["word"]) as doc:
                self.assertIn(entry.encode(), doc.read("word/_rels/document.xml.rels"))
            self.assertEqual(Path(overlay.chat_path(token)).as_uri(), entry)
            self.assertEqual(overlay.link_token(entry), token)
            self.assertIsNone(overlay.link_token(entry.replace("/citations/", "/other/")))
            self.assertEqual(overlay.link_token(f"http://127.0.0.1:8743/evidence/{token}"), token)
            durable = Path(overlay.chat_path(token))
            before = durable.read_bytes(), durable.stat().st_mtime_ns
            for port, instance in [(8743, "a"*32), (43109, "b"*32)]:
                overlay.publish_reader(port, instance)
                self.assertIn(str(port), durable.with_name("endpoint.js").read_text("utf-8"))
                self.assertEqual(overlay.reader_url(token), entry)
                self.assertEqual(before, (durable.read_bytes(), durable.stat().st_mtime_ns))
                checked = check_delivery(files, first["citation_audit"])
                self.assertTrue(all(c["passed"] for c in checked["checks"].values()))
            self.assertEqual(list(home.rglob("*.pdf")), [pdf])
            self.assertEqual(pdf.read_bytes(), b"%PDF-1.4 original PDF")
            html = Path(first["files"]["html"])
            html.write_text(html.read_text("utf-8").replace(token, "0" * 32, 1), encoding="utf-8")
            self.assertFalse(check_delivery(files, first["citation_audit"])["checks"][str(html)]["passed"])
            pdf.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "PDF 内容"):
                with open_exact_pdf(index, items[0]):
                    self.fail("accepted a different edition")

    def test_italic_species_and_literal_characters_are_distinct(self):
        with TemporaryDirectory() as directory:
            draft = ReviewDraft(**self.draft, italic_terms=["Esox lucius"])
            draft.bibliography[0].title = "Fish (* marker) and Esox lucius in a_b_c"
            draft.bibliography[0].publication = "Learning, 2025, 2(5), 10–19"
            result = Manuscripts(Path(directory)).create(self.table, draft, "html")
            html = Path(result["files"]["html"])
            self.assertIn("<i>Esox lucius</i>", html.read_text("utf-8"))
            md = html.with_name("review.md")
            text = md.read_text("utf-8")
            self.assertIn(r"Fish (\* marker) and *Esox lucius* in a\_b\_c", text)
            self.assertIn("Learning, 2025, 2(5): 10–19", text)
            audit = result["citation_audit"]
            for markup in ("_Esox lucius_", "**Esox lucius**", "Esox lucius"):
                md.write_text(text.replace("*Esox lucius*", markup), encoding="utf-8")
                self.assertTrue(check_file(md, audit)["passed"])
            for change in (text.replace(r"\* marker", "marker"), text.replace("lucius", "other"),
                           text.replace("paper1", "paper2"), text.replace("2025", "2026")):
                md.write_text(change, encoding="utf-8")
                self.assertFalse(check_file(md, audit)["passed"])

    def test_citations_follow_claims_and_multiple_references_share_one_group(self):
        other = self.row(8)
        other["proof"].update(document_id="paper2", doi="10.1234/paper2", uri="file:///C:/other.pdf#page=8")
        table = {**self.table, "findings": [*self.table["findings"], other]}
        content = {"text": "间隔组回忆率较高。反应时结果不一致。", "citations": [
            {"after": "反应时结果不一致。", "evidence_rows": [4, 1]},
            {"after": "间隔组回忆率较高。", "evidence_rows": [1]},
        ]}
        data = {**self.draft, "introduction": [content]}
        with TemporaryDirectory() as temporary:
            home = Path(temporary)
            (home / "evidence-tables").mkdir()
            exported = Manuscripts(home).create(table, ReviewDraft(**data))
            text = Path(exported["files"]["markdown"]).read_text(encoding="utf-8")
            self.assertIn(r"间隔组回忆率较高\[1\]。反应时结果不一致\[1,2\]。", text)
            audit = json.loads(Path(exported["citation_audit"]).read_text(encoding="utf-8"))
            self.assertEqual([item["evidence_row"] for item in audit["paragraphs"][0]["evidence"]], [1, 4, 1])
            self.assertEqual([item["uri"] for item in audit["references"]],
                             ["https://doi.org/10.1234/paper1", "https://doi.org/10.1234/paper2"])

    def test_pending_and_unknown_rows_cannot_become_manuscript_citations(self):
        with TemporaryDirectory() as temporary:
            for row in (3, 4, 0):
                draft = ReviewDraft(**{**self.draft, "conclusions": [{"text": "已证实。", "evidence_rows": [row]}]})
                with self.assertRaisesRegex(ValueError, f"第 {row} 行缺少已核对的出处"):
                    Manuscripts(temporary).create(self.table, draft, "both")
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_saved_revision_reads_one_section_and_renders_only_requested_formats(self):
        table_id = "a" * 32
        table = {**self.table, "table_id": table_id}
        table["findings"][0]["proof"]["quote"] = "引言的独立证据。"
        table["findings"][1]["proof"]["quote"] = "主题的独立证据。"
        draft = ReviewDraft(**{**self.draft, "abstract_evidence_rows": [1],
                               "introduction": [{"text": "引言保持原样。", "evidence_rows": [1]}],
                               "sections": [{"heading": "回忆正确率", "paragraphs": [
                                   {"text": "主题原稿。", "citations": [{"after": "主题原稿", "evidence_rows": [2]}]}]}]})
        with TemporaryDirectory() as temporary:
            home = Path(temporary)
            (home / "evidence-tables").mkdir()
            (home / "evidence-tables" / f"{table_id}.json").write_text(json.dumps(table), encoding="utf-8")
            manuscripts = Manuscripts(home)
            created = manuscripts.create(table, draft)
            self.assertEqual(set(created["files"]), {"markdown"})
            markdown_v1 = Path(created["files"]["markdown"])
            self.assertFalse((markdown_v1.parent / "review.docx").exists())
            self.assertFalse((markdown_v1.parent / "review.html").exists())
            review_id = created["review_id"]
            outline = manuscripts.read(review_id)
            self.assertIn({"section_id": "theme-1", "heading": "回忆正确率"}, outline["sections"])
            self.assertNotIn("evidence", outline)
            self.assertNotIn("主题原稿", json.dumps(outline, ensure_ascii=False))
            section = manuscripts.read(review_id, "theme-1")
            self.assertEqual([row["row_number"] for row in section["evidence"]], [2])
            self.assertEqual(section["evidence"][0]["proof"]["quote"], "主题的独立证据。")
            self.assertNotIn("引言", json.dumps(section, ensure_ascii=False))
            self.assertEqual([row["row_number"] for row in manuscripts.read(review_id, "abstract")["evidence"]], [1])
            with self.assertRaisesRegex(ValueError, "超出当前课题范围"):
                Manuscripts(home, sources=["different"]).read(review_id)

            edit = SectionEdit(paragraphs=[{"text": "主题修订稿。", "evidence_rows": [2]}])
            revised = manuscripts.update(review_id, "theme-1", section["revision"], edit)
            self.assertEqual(revised["revision"], 2)
            self.assertEqual(set(revised["files"]), {"markdown"})
            with self.assertRaisesRegex(ValueError, "稿件已有更新"):
                manuscripts.update(review_id, "theme-1", section["revision"], edit)
            self.assertEqual(manuscripts.read(review_id, "introduction", 1)["section"],
                             manuscripts.read(review_id, "introduction", 2)["section"])
            self.assertIn("主题原稿", markdown_v1.read_text(encoding="utf-8"))
            markdown_v2 = Path(revised["files"]["markdown"]).read_text(encoding="utf-8")
            self.assertIn("主题修订稿", markdown_v2)
            self.assertNotIn("主题原稿", markdown_v2)

            html = manuscripts.export(review_id, "html", 2)
            self.assertEqual(set(html["files"]), {"html"})
            self.assertFalse((Path(html["files"]["html"]).parent / "review.docx").exists())
            word = manuscripts.export(review_id, "word", 2)
            self.assertEqual(word["revision"], html["revision"])
            self.assertEqual(set(word["files"]), {"word"})
            html_text = Path(html["files"]["html"]).read_text(encoding="utf-8")
            self.assertIn('<html lang="zh-CN">', html_text)
            self.assertIn('主题修订稿<sup><a href="https://doi.org/10.1234/paper1">[1]</a></sup>。', html_text)
            with ZipFile(word["files"]["word"]) as docx:
                body = ET.fromstring(docx.read("word/document.xml"))
                self.assertIn("主题修订稿", "".join(item.text for item in body.findall(".//{*}t")))
                links = ET.fromstring(docx.read("word/_rels/document.xml.rels"))
                self.assertIn("https://doi.org/10.1234/paper1", [item.get("Target") for item in links])
            markdown_v1.write_text("外部编辑内容", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "已在外部修改"):
                manuscripts.export(review_id, "html", 1)

    def test_final_layout_table_first_use_and_caption(self):
        body = '<p>引言[1–7]。见表1。</p>'
        table = '<table><caption>表1 对照</caption><tr><td>[8]</td><td><sup>[11]</sup></td></tr></table>'
        rest = '<figcaption>图1 结果[8,9]</figcaption><p>综合[10,11]。</p>'
        refs = '<h2>参考文献</h2>' + ''.join(f'<p>[{n}] paper{n}</p>' for n in range(1, 12))
        bad = check_article((body+table+rest+refs).encode(), "html")
        self.assertFalse(bad["passed"])
        self.assertIn("应先出现 [9]", bad["errors"][0])
        good = check_article((body+rest+table+refs).encode(), "html")
        self.assertTrue(good["passed"], good)
        self.assertIn("图1", good["warnings"][0])

    def test_duplicate_missing_swapped_and_escaped_markers(self):
        text = "结果\\[1,2\\]。\n## 参考文献\n\\[1\\] A\n\\[2\\] B"
        refs = [{"number": 1, "display": "A"}, {"number": 2, "display": "B"}]
        self.assertTrue(check_article(text.encode(), "markdown", references=refs)["passed"])
        for original, change in [("1,2", "1,1"), ("1,2", "1,3"), ("1,2", "2,1"), ("1,2", "1"),
                                 ("1,2", "1] [2"), ("1,2", "2–1"), ("1,2", "1–999999"), ("A", "B"),
                                 ("结果", "<sup>"), ("2\\] B", "1\\] B")]:
            with self.subTest(change=change):
                result = check_article(text.replace(original, change).encode(), "markdown", references=refs)
                self.assertFalse(result["passed"])

    def test_user_rule_survives_library_change_and_failed_edit_is_atomic(self):
        with TemporaryDirectory() as directory:
            home = Path(directory)
            papers = home / "evidence-tables"
            papers.mkdir()
            self.table["table_id"] = "c" * 32
            (papers / (self.table["table_id"]+".json")).write_text(json.dumps(self.table), encoding="utf-8")
            created = Manuscripts(home).create(self.table, ReviewDraft(**self.draft))
            change_preference("wording", Preference(category="language", rule="禁用绝对化表述", avoid_literal="必然有效"))
            with patch.dict("os.environ", EASYRAG_HOME=str(home/"other")):
                self.assertIn("wording", preferences())
            with patch.dict("os.environ", EASYRAG_CONFIG_HOME=str(home/"someone-else")):
                self.assertEqual(preferences(), {})
            edit = SectionEdit(paragraphs=[{"text": "必然有效。", "evidence_rows": [1]}])
            rid = created["review_id"]
            with self.assertRaisesRegex(ValueError, "wording"):
                Manuscripts(home).update(rid, "discussion", 1, edit)
            self.assertEqual(Manuscripts(home).read(rid)["revision"], 1)
            change_preference("wording", Preference(category="language", rule="注意表述强度"))
            self.assertNotIn("avoid_literal", preferences()["wording"])
            change_preference("wording", None)
            self.assertEqual(preferences(), {})

    def test_no_handwritten_numbers_and_first_group_is_fully_linked(self):
        with TemporaryDirectory() as directory:
            home = Path(directory)
            manual = ReviewDraft(**{**self.draft, "abstract": "文末提前引用[1]。"})
            with self.assertRaisesRegex(ValueError, "手填编号"):
                Manuscripts(home).create(self.table, manual)
            others = [self.row(7), self.row(9)]
            for j, row in enumerate(others, 2):
                row["proof"].update(doi=f"10.1234/paper{j}", document_id=f"paper{j}")
            table = {**self.table, "findings": [*self.table["findings"], *others]}
            intro = [{"text": "来自三篇文献。", "evidence_rows": [1, 4, 5]}]
            draft = ReviewDraft(**{**self.draft, "introduction": intro})
            result = Manuscripts(home).create(table, draft, "html")
            self.assertTrue(result["format_checks"]["html"]["passed"])
            html = Path(result["files"]["html"])
            self.assertIn(r"\[1,2,3\]", (html.parent/"review.md").read_text("utf-8"))
            self.assertTrue(check_file(html, result["citation_audit"])["passed"])
            changed = html.read_text("utf-8").replace('paper2">2', 'paper1">2')
            self.assertFalse(check_article(changed.encode(), "html")["passed"])

    def test_html_style_uses_manuscript_language_instead_of_cited_titles(self):
        blocks = [
            ("Title", [("Memory retention after spaced practice", False, None)]),
            ("Normal", [("Recall accuracy and response time varied across study groups.", False, None)]),
            ("Bibliography", [("练习间隔与学习材料对词汇记忆和延迟测验成绩的影响", False, None)]),
        ]
        html = review_html(blocks)
        self.assertIn('<html lang="en">', html)
        self.assertIn('--body-font: Harding, Georgia, "Times New Roman", serif;', html)
