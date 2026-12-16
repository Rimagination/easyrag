from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from easyrag.manuscripts import Manuscripts
from easyrag.review import Paragraph, ReviewDraft
from easyrag.review_plans import ReviewPlan, ReviewPlans


class PlannedReviewTest(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.table_id = "a" * 32
        original = "甲班的回忆率达到了 ６３．５０％，乙班为 ４８．２５％，丙班仅为 ３１．７５％。"
        groups = [("甲班", "63.50", "甲班的回忆率达到了 ６３．５０％"), ("乙班", "48.25", "乙班为 ４８．２５％"),
                  ("丙班对照", "31.75", "丙班仅为 ３１．７５％")]
        rows = [dict(field="延迟回忆率", group=group, value=value, unit="%", study="模拟实验", status="已定位", note="",
                     proof=dict(title="模拟实验", doi="10.1000/sample", quote=original, physical_page=8,
                                uri="https://example.org/article")) for group, value, _ in groups]
        rows.append(dict(field="反应时", group="丙班", value="偏低", unit="", study="对比班级", status="库外摘录", note="",
                         proof=dict(title="对比班级", doi="10.1000/other", quote="反应时偏低。",
                                    uri="https://example.org/other", location="结果")))
        self.table = {"table_id": self.table_id, "sources": [], "question": "两项研究报告了什么？", "findings": rows}
        folder = self.home / "evidence-tables"
        folder.mkdir()
        (folder / f"{self.table_id}.json").write_text(json.dumps(self.table, ensure_ascii=False), encoding="utf-8")
        self.measurements = [{"row": i, "witness": {"excerpt": witness, "group_label": group[:2], "metric_label": "回忆率"}}
                             for i, (group, _, witness) in enumerate(groups, 1)]
        sections = [
            self.section("introduction", self.planned("intro-p1", "intro-c1", [1])),
            self.section("theme-1", self.planned("cover-p1", "cover-c1", [1, 2, 3], measurements=self.measurements),
                         self.planned("cover-p2", "cover-c2", [4])),
            self.section("discussion", self.planned("discussion-p1", "discussion-c1", [4])),
            self.section("conclusions", self.planned("conclusion-p1", "conclusion-c1", [1],
                                                     depends_on=["cover-c1"], scope="included_studies",
                                                     scope_phrase="在这项研究中")),
        ]
        self.plan = ReviewPlan(sections=sections, abstract_dependencies=["conclusion-c1"])
        self.plans = ReviewPlans(self.home)
        self.plan_id = self.plans.create(self.table_id, self.plan)["plan_id"]
        self.manuscripts = Manuscripts(self.home)
        self.cover = "回忆率分别为{{measure:1}}、{{measure:2}}和{{measure:3}}。"
        self.draft = dict(title="练习与记忆", keywords=["练习"], abstract="概述范围和结果。", scope="组别对比。",
                          introduction=[self.paragraph("intro-p1", "intro-c1", "组间练习安排有差别。")],
                          sections=[dict(heading="延迟回忆率与反应时", paragraphs=[
                              self.paragraph("cover-p1", "cover-c1", self.cover),
                              self.paragraph("cover-p2", "cover-c2", "对比班级的反应时偏低。")])],
                          discussion=[self.paragraph("discussion-p1", "discussion-c1", "不同指标需分别解释。")],
                          conclusions=[self.paragraph("conclusion-p1", "conclusion-c1", "在这项研究中，延迟回忆率随练习条件而异。")])

    @staticmethod
    def planned(paragraph_id, claim_id, rows, **fields):
        return {"paragraph_id": paragraph_id, "purpose": paragraph_id,
                "claims": [{"claim_id": claim_id, "purpose": claim_id, "evidence_rows": rows, **fields}]}

    @staticmethod
    def section(section_id, *paragraphs):
        return {"section_id": section_id, "objective": section_id, "paragraphs": paragraphs}

    @staticmethod
    def paragraph(paragraph_id, claim_id, text):
        return {"paragraph_id": paragraph_id, "text": text, "claims": [{"claim_id": claim_id, "span": text}]}

    def test_saved_plan_renders_bound_values_and_tracks_paragraph_dependencies(self):
        before = self.plans.read(self.plan_id, paragraph_id="cover-p1")
        self.assertEqual([row["row_number"] for row in before["evidence"]], [1, 2, 3])
        self.assertEqual([p["paragraph_id"] for p in before["paragraphs"]], ["cover-p1"])
        self.assertEqual(sum("quote" in row["proof"] for row in before["evidence"]), 1)
        self.assertEqual(before["evidence"][2]["proof"]["quote_row"], 1)
        created = self.manuscripts.create(self.table, ReviewDraft.model_validate(self.draft), "html", self.plan_id)
        ident = created["review_id"]
        html = Path(created["files"]["html"]).read_text(encoding="utf-8")
        self.assertIn("甲班63.50%、乙班48.25%和丙班对照31.75%", html)
        self.assertNotIn("{{measure:", html)
        impact = self.manuscripts.impact(ident, [1])
        self.assertEqual([p["paragraph_id"] for p in impact["paragraphs"]], ["intro-p1", "cover-p1", "conclusion-p1"])
        self.assertTrue(impact["abstract"])
        revised_table = deepcopy(self.table)
        revised_table["table_id"] = "b" * 32
        revised_table["findings"][0]["unit"] = "cm"
        revised_table["findings"].reverse()
        updated_path = self.home / "evidence-tables" / f"{revised_table['table_id']}.json"
        updated_path.write_text(json.dumps(revised_table, ensure_ascii=False), encoding="utf-8")
        evidence_impact = self.manuscripts.impact(ident, updated_table_id=revised_table["table_id"])
        self.assertEqual(evidence_impact["changed_evidence_rows"], [1])
        self.assertEqual(evidence_impact["paragraphs"], impact["paragraphs"])

        scoped = self.manuscripts.read(ident, paragraph_id="cover-p1")
        self.assertEqual(len(scoped["section"]["paragraphs"]), 1)
        self.assertEqual([row["row_number"] for row in scoped["evidence"]], [1, 2, 3])
        edited_text = self.cover.replace("回忆率分别为", "原文报告的平均回忆率依次为")
        edited = Paragraph.model_validate(self.paragraph("cover-p1", "cover-c1", edited_text))
        changed = self.manuscripts.update_paragraph(ident, "cover-p1", 1, edited)
        self.assertEqual(changed["revision"], 2)
        self.assertEqual(changed["needs_review"], {"abstract": True, "paragraphs": ["conclusion-p1"]})
        current = self.manuscripts.read(ident, paragraph_id="cover-p2")
        prior = self.manuscripts.read(ident, paragraph_id="cover-p2", revision=1)
        self.assertEqual(current["section"], prior["section"])
        with self.assertRaisesRegex(ValueError, "已有更新"):
            self.manuscripts.update_paragraph(ident, "cover-p1", 1, edited)
        audit = json.loads(Path(changed["citation_audit"]).read_text(encoding="utf-8"))
        cover = next(item for item in audit["paragraphs"] if item["paragraph_id"] == "cover-p1")
        self.assertEqual(cover["claims"], [{"claim_id": "cover-c1", "evidence_rows": [1, 2, 3]}])

    def test_rejects_swaps_manual_units_and_unqualified_generalizations(self):
        for text, error in [(self.cover.replace("measure:1", "measure:3").replace("和{{measure:3}}", "和{{measure:1}}"),
                             "测量顺序"), (self.cover.replace("{{measure:1}}", "{{measure:1}} cm"), "单位"),
                            (self.cover.replace("{{measure:1}}", "31.75%"), "测量顺序")]:
            draft = ReviewDraft.model_validate(self.draft)
            draft.sections[0].paragraphs[0] = Paragraph.model_validate(self.paragraph("cover-p1", "cover-c1", text))
            with self.assertRaisesRegex(ValueError, error):
                self.manuscripts.create(self.table, draft, plan_id=self.plan_id)
        draft = ReviewDraft.model_validate(self.draft)
        draft.conclusions[0] = Paragraph.model_validate(self.paragraph("conclusion-p1", "conclusion-c1", "间隔练习普遍提高延迟回忆率。"))
        with self.assertRaisesRegex(ValueError, "适用范围"):
            self.manuscripts.create(self.table, draft, plan_id=self.plan_id)
        draft = ReviewDraft.model_validate(self.draft)
        draft.abstract = "间隔练习普遍提高延迟回忆率。"
        with self.assertRaisesRegex(ValueError, "摘要含有超出"):
            self.manuscripts.create(self.table, draft, plan_id=self.plan_id)
