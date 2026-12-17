from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile

from easyrag.evidence_check import EvidenceCheck, EvidenceObservation, EvidenceRequirement, initial_variants
from easyrag.index import Index
from easyrag.retrieval import search
from easyrag.source_links import SourceLinks


class EvidenceCheckTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.index = Mock(home=Path(directory.name))
        self.index.document.side_effect = lambda doc: {
            "title": "Survey", "source": "library", "metadata": {}, "source_state": "same_version",
            "locator": {"file_sha256": "same-file" if doc in {"copy-one", "copy-two"} else doc}}
        self.index.read_cell.side_effect = self.read_cell
        self.index.read_cells.side_effect = lambda doc, coords: {c: self.read_cell(doc, *c) for c in coords}
        self.checks = EvidenceCheck(self.index)
        self.request = {"query": "How high is control cover?", "sources": ["library"],
                        "document_ids": [], "table_query": None, "limit": 8}
        self.need = EvidenceRequirement(key="cover", description="Control cover", search_terms="control cover",
                                        alternative_terms="baseline group coverage", kind="number",
                                        source_labels=["control"], table_terms="control cover percent")

    @staticmethod
    def read_cell(document, page, table, row, column):
        file_id = "same-file" if document in {"copy-one", "copy-two"} else document
        return {"file_sha256": file_id, "physical_page": page, "uri": f"file:///C:/{document}.pdf#page={page}",
                "cell": {"text": "35.4%", "bbox": [1, 2, 3, 4],
                         "row_label_path": [{"text": "control" if row == 2 else "after training"}]},
                "verification": {"status": "located"}}

    @staticmethod
    def finding(document="copy-one", *, requirement="cover", value="35.4%", row=2,
                relationship="descriptive", study_key=""):
        return EvidenceObservation(requirement=requirement, relationship=relationship, study_key=study_key,
                                   finding={"field": "cover", "group": "control", "value": value,
                                            "reference": {"kind": "cell", "document_id": document,
                                                          "page": 5, "table": 1, "row": row, "column": 2}})

    def begin(self, *, intent="comparison", needs=None, terms="", budget=2, external="offer", request=None):
        report = self.checks.begin(request or self.request, needs or [self.need], intent, ["field surveys"],
                                   terms, budget, external)
        return report["check_id"]

    def test_scope_labels_and_duplicate_studies_do_not_close_a_missing_field(self):
        need = self.need.model_copy(update={"minimum_studies": 2})
        check = self.begin(needs=[need])
        result = self.checks.record(check, [self.finding(row=1), self.finding(value="99%"),
                                            self.finding(), self.finding("copy-two")], set())
        self.assertEqual([row["accepted"] for row in result["submitted"]], [False, False, True, True])
        self.index.read_cells.assert_called_once_with("copy-one", [(5, 1, 1, 2), (5, 1, 2, 2), (5, 1, 2, 2)])
        self.assertEqual(result["submitted"][0]["missing_labels"], ["control"])
        self.assertEqual(result["coverage"][0]["studies"], 1)
        self.assertEqual(result["gaps"], ["Control cover"])
        self.assertEqual(result["next_step"], "search_local")
        result = EvidenceCheck(self.index).record(check, [self.finding("independent")], set())
        self.assertEqual(result["next_step"], "answer")
        with patch("easyrag.evidence_check.find_field") as search:
            self.assertEqual(self.checks.follow_up(check)["reason"], "requirements_met")
            search.assert_not_called()
        with self.assertRaisesRegex(ValueError, "问题或来源"):
            self.checks.for_answer(check, "Different question", ["library"])

    def test_one_follow_up_targets_the_missing_group_and_persists_the_budget(self):
        other = EvidenceRequirement(key="training", description="Coverage after training", search_terms="training coverage",
                                    document_ids=["copy-one"], kind="number")
        check = self.begin(needs=[self.need, other], budget=1)
        outcome = self.checks.record(check, [self.finding()], set())
        self.assertEqual(outcome["target"]["requirement"], "training")
        page = {"document_id": "copy-one", "physical_page": 7, "title": "Survey", "evidence": ["full text"]}
        with patch("easyrag.evidence_check.find_field", return_value={"status": "candidate_pages", "pages": [
                {"matched_evidence_id": "e7", "page": page}]}) as search:
            result = self.checks.follow_up(check, {("copy-one", 6)})
            self.assertEqual(result["next_step"], "review_original")
            self.assertEqual(result["pending_pages"], [{"document_id": "copy-one", "physical_page": 7,
                                                        "title": "Survey", "evidence_id": "e7", "evidence_state": "candidate"}])
            self.assertEqual(self.checks.follow_up(check)["next_step"], "review_original")
            search.assert_called_once()
            self.assertEqual(search.call_args.args[1]["document_ids"], ["copy-one"])
            self.assertEqual(search.call_args.args[1]["sources"], ["library"])
            self.assertEqual(search.call_args.args[2], "training coverage")
        result = self.checks.record(check, [], {("copy-one", 7)})
        self.assertEqual(result["next_step"], "report_partial")
        self.assertEqual(result["gaps"], ["Coverage after training"])
        declined = self.checks.record(check, [], set(), external="local_only")
        self.assertEqual(declined["next_step"], "report_partial")
        self.assertEqual(declined["local_searches_remaining"], 0)
        self.assertEqual(self.checks.record(self.begin(budget=0), [], set())["reason"], "local_budget_reached")

    def test_counterevidence_probe_runs_after_coverage_and_keeps_disagreement(self):
        check = self.begin(intent="synthesis", terms="field experiments with no increase in cover")
        initial = self.checks.record(check, [self.finding(relationship="supports")], set())
        self.assertEqual(initial["reason"], "counterevidence_check_needed")
        with patch("easyrag.evidence_check.find_field", return_value={"status": "no_candidate", "pages": []}):
            probed = self.checks.follow_up(check)
        self.assertEqual(probed["next_step"], "answer")
        self.assertFalse(probed["counterevidence_check_pending"])
        result = self.checks.record(check, [self.finding("independent", relationship="contradicts")], set())
        self.assertEqual(result["reason"], "requirements_met_with_disagreement")
        self.assertEqual(result["coverage"][0]["status"], "mixed")
        self.assertEqual(result["coverage"][0]["evidence_state"], "conflict")

    def test_outside_evidence_needs_consent_and_cannot_escape_a_project_or_paper(self):
        outside = EvidenceObservation(requirement="cover", finding={"field": "cover", "value": "35.4%",
            "reference": {"kind": "public", "title": "Other", "url": "https://example.org/study",
                          "locator": "Table 3", "quote": "control, 35.4%"}})
        check = self.begin(budget=0)
        self.assertEqual(self.checks.record(check, [], set())["next_step"], "offer_external")
        another = self.begin(budget=0)
        self.assertEqual(self.checks.record(another, [], set(), external="local_only")["next_step"], "report_partial")
        with self.assertRaises(ValueError):
            self.checks.record(check, [outside], set())
        accepted = self.checks.record(check, [outside], set(), external="approved", external_finished=True)
        self.assertEqual(accepted["next_step"], "answer")
        with self.assertRaisesRegex(ValueError, "课题范围"):
            EvidenceCheck(self.index, ["library"]).record(check, [], set())
        fixed = self.begin(request={**self.request, "document_ids": ["copy-one"]})
        with self.assertRaisesRegex(ValueError, "限定"):
            self.checks.record(fixed, [outside], set(), external="approved")
        with self.assertRaisesRegex(ValueError, "论文范围"):
            self.checks.record(fixed, [self.finding("other")], set())

    def test_systematic_protocol_cannot_close_on_a_verified_example(self):
        check = self.begin(intent="systematic")
        report = self.checks.record(check, [self.finding()], set())
        self.assertEqual(report["reason"], "systematic_search_protocol_required")

    def test_initial_variants_keep_original_question_and_prioritize_distinct_field_terms(self):
        extra = EvidenceRequirement(key="depth", description="Sample size", search_terms="study sample size",
                                    alternative_terms="depth from surface")
        request = {**self.request, "variants": [self.request["query"], " Control COVER ", "field survey"]}
        self.assertEqual(initial_variants(request, [self.need, extra]),
                         ["Control COVER", "field survey", "study sample size", "baseline group coverage"])
        self.assertEqual(request["query"], "How high is control cover?")

    def test_report_roles_keep_the_same_number_tied_to_its_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library = root / "reports"
            library.mkdir()
            (library / "环境报告.md").write_text(
                "# 环境报告\n## 环境影响预测\n\n项目覆盖率为 35%。\n\n"
                "## 摘要\n\n项目覆盖率实测为 35%。\n", encoding="utf-8")
            (library / "批复.md").write_text("# 批复要求\n\n项目覆盖率不得低于 35%。\n", encoding="utf-8")
            word = library / "验收.docx"
            with ZipFile(word, "w") as archive:
                archive.writestr("word/document.xml", """
                    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
                      <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>竣工环境保护验收</w:t></w:r></w:p>
                      <w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>现场记录</w:t></w:r></w:p>
                      <w:tbl><w:tr><w:trPr><w:tblHeader/></w:trPr>
                        <w:tc><w:p><w:r><w:t>指标</w:t></w:r></w:p></w:tc>
                        <w:tc><w:p><w:r><w:t>实测值（%）</w:t></w:r></w:p></w:tc>
                      </w:tr><w:tr>
                        <w:tc><w:p><w:r><w:t>项目覆盖率</w:t></w:r></w:p></w:tc>
                        <w:tc><w:p><w:r><w:t>35%</w:t></w:r></w:p></w:tc>
                      </w:tr></w:tbl>
                    </w:body></w:document>
                """)
            index = Index(root / "index")
            index.add_source("library", "folder", str(library))
            self.assertEqual(index.refresh("library")["indexed"], 3)
            queries = [
                ("环境报告预计项目覆盖率为多少？", "prediction", "环境报告.md"),
                ("批复要求项目覆盖率达到多少？", "requirement", "批复.md"),
                ("验收时项目覆盖率实测为多少？", "observation", "验收.docx"),
            ]
            hits = {}
            for query, role, expected in queries:
                result = search(index, query, "balanced", sources=["library"], evidence_per_document=1)
                span = result["documents"][0]["evidence"][0]
                self.assertEqual(result["requested_evidence_role"], role)
                self.assertEqual(span["evidence_role"], role)
                self.assertEqual(Path(span["locator"]["path"]).name, expected)
                hits[role] = span
            observed = hits["observation"]
            self.assertEqual(observed["section_path"], ["竣工环境保护验收", "现场记录"])
            self.assertEqual(observed["locator"]["location"], "Word table 1, row 2")
            self.assertEqual(observed["locator"]["column_labels"], ["指标", "实测值（%）"])
            method = search(index, "环境报告用什么预测方法估算覆盖率？", "balanced", sources=["library"])
            self.assertNotIn("requested_evidence_role", method)

            request = {**self.request, "query": queries[-1][0]}
            need = self.need.model_copy(update={"description": "项目覆盖率实测值", "search_terms": "项目覆盖率",
                                                "source_labels": [], "table_terms": ""})
            checks = EvidenceCheck(index)
            report = checks.begin(request, [need], "lookup", [], "", 2, "local_only")
            check_id = report["check_id"]

            def observation(role):
                return EvidenceObservation(requirement="cover", finding={"field": "覆盖率", "value": "35%",
                    "reference": {"kind": "quote", "evidence_id": hits[role]["evidence_id"]}})

            rejected = checks.record(check_id, [observation("prediction"), observation("requirement")], set())
            self.assertEqual([item["accepted"] for item in rejected["submitted"]], [False, False])
            self.assertEqual(rejected["next_step"], "search_local")
            follow_up = checks.follow_up(check_id)
            self.assertEqual(follow_up["pending_pages"][0]["evidence_id"], observed["evidence_id"])
            self.assertEqual(checks.record(check_id, [observation("observation")], set())["next_step"], "answer")
            proof = {"document_id": observed["document_id"], **observed["locator"]}
            self.assertEqual(SourceLinks(index).resolve(proof)["uri"], word.resolve().as_uri())

            # A saved index entry must not certify a Word document that has since changed.
            with word.open("ab") as stream:
                stream.write(b"changed")
            fresh = checks.begin(request, [need], "lookup", [], "", 0, "local_only")
            result = checks.record(fresh["check_id"], [observation("observation")], set())
            self.assertFalse(result["submitted"][0]["accepted"])
