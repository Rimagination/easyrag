import unittest
from unittest.mock import patch

from easyrag import support
from easyrag.review import Paragraph, ReviewDraft


def sample():
    evidence = dict(status="已定位", value="small barrier",
                    proof=dict(document_id="paper", physical_page=1, quote="A small barrier.",
                               file_sha256="a"*64, uri="file:///paper.pdf#page=1"))
    table = {"findings": [evidence]}
    par = Paragraph(text="水道表现为轻微阻隔。", evidence_rows=[1])
    draft = ReviewDraft(title="范围", abstract="部分水系的观测", keywords=["水系"],
                        introduction=[par], scope="本次纳入案例。",
                        sections=[{"heading": "河流", "paragraphs": [par.model_copy()]}],
                        discussion=[par.model_copy()], conclusions=[par.model_copy()])
    return table, draft


class SupportTests(unittest.TestCase):
    def test_sentence_retains_exclusion_negation_and_species(self):
        sentence = "In C. humeralis, there was no significant effect after excluding site GM."
        self.assertEqual(support.sentence("Earlier data. " + sentence + " More data.", "significant effect"), sentence)
        self.assertEqual(support.sentence("变异不显著，仅在去除小种群后成立。另一个结果。", "变异不显著"), "变异不显著，仅在去除小种群后成立。")
        self.assertFalse(support.sentence(sentence + " " + sentence, "significant effect"))
        self.assertFalse(support.sentence("Earlier result. We found that the habitat", "found that the habitat"))
        self.assertFalse(support.sentence("The results of sampling included 1 2 3 4 5 6 7 Figure 2.", "sampling included"))

    def test_reported_hypothesis_and_wrapped_negation(self):
        self.assertFalse(support._ADVICE.search("研究者提出，海拔可能改变阻隔作用。"))
        self.assertTrue(support._ADVICE.search("本文建议独立验证。"))
        raw = "These estimates demonstrated a lack of signifi\x02\r\ncant gene flow."
        self.assertTrue(support.issues("组间存在显著基因流。", raw, "association"))
        self.assertFalse(support.issues("组间未检出显著基因流。", raw, "association"))

    def test_inference_and_condition_checks(self):
        self.assertTrue(support.issues("组间有显著差异", "No significant difference was observed.", "association"))
        self.assertTrue(support.issues("变化不显著", "No significant change in the absence of group A.", "observation"))
        self.assertFalse(support.issues("剔除 A 后变化不显著", "No significant change in the absence of group A.", "observation"))
        self.assertTrue(support.issues("已经检出外源父本", "They were probably from outside.", "interpretation"))
        self.assertTrue(support.issues("个体已经抵达", "Virtual larvae arrived.", "model"))
        self.assertTrue(support.issues("恢复导致交流增加", "A correlation was observed.", "association"))

    def test_repeated_row_and_revisions_are_scoped_to_claims(self):
        table, draft = sample()
        before = dict(support.groups(draft, table))
        self.assertEqual(len(support.active(draft, table, {})[0]["pending"]), 5)
        def decision(key, text, anchor):
            return support.ClaimDecision(claim_id=key, original=before[key]["text"], narrow_to=text,
                scope="reported", matches=[dict(row=1, point=text, basis="association",
                reason="只报告两项已观察到的关联。", anchors=[anchor], required_terms=[anchor])])
        one = decision("introduction.1.1", "水道与较弱的交流相关", "minor barrier")
        two = decision("theme-1.1.1", "公路与较多交流相关", "highways")
        updated = support.edit_claims(draft, before, [one, two])
        with patch.object(support, "_paper") as load:
            load.return_value.resolve.side_effect = lambda s,n: dict(quote=s, physical_page=n if s=="minor barrier" else 14,
                                                                    uri="file:///paper.pdf")
            saved, failed = support.assess(None, before, updated, table, {}, [one, two], None)
            self.assertFalse(failed)
            report, rows = support.active(updated, table, saved)
            self.assertEqual(report["checked"], 2)
            self.assertEqual(rows[two.claim_id][1][0]["proof"]["physical_page"], 14)
            self.assertEqual(rows[one.claim_id][1][0]["proof"]["physical_page"], 1)
            self.assertEqual(table["findings"][0]["proof"]["physical_page"], 1)
            updated.introduction[0].text = "另一个观点。"
            self.assertIn(one.claim_id, support.active(updated, table, saved)[0]["pending"])
        with self.assertRaises(ValueError):
            support.edit_claims(draft, before, [one, one])

    def test_example_cannot_pass_as_result_or_hide_an_unsupported_sentence(self):
        table, draft = sample()
        before = dict(support.groups(draft, table))
        k="discussion.1.1"
        d = support.ClaimDecision(claim_id=k, original=before[k]["text"], scope="reported",
            matches=[dict(row=1, point=before[k]["text"], basis="example", required_terms=["barrier"], reason="只是一个例子的结果。")])
        with self.assertRaisesRegex(ValueError,"案例"):
            support.assess(None,before,draft,table,{},[d],None)
        d.scope="synthesis"
        with self.assertRaisesRegex(ValueError,"限定"):
            support.assess(None,before,draft,table,{},[d],None)
        d.narrow_to="水道表现为轻微阻隔。本次研究发现了一个没有任何引用的强效应。"
        with self.assertRaisesRegex(ValueError,"未分配"):
            support.assess(None,before,support.edit_claims(draft,before,[d]),table,{},[d],None)

    def test_concepts_are_checked_even_when_anchor_exists_in_the_right_paper(self):
        table, draft = sample()
        before = dict(support.groups(draft, table))
        key = "introduction.1.1"
        d = support.ClaimDecision(claim_id=key, original=before[key]["text"], scope="reported",
            matches=[dict(row=1, point=before[key]["text"], basis="association", reason="要核对水道的阻隔作用。",
                          required_terms=["waterways", "barrier"], anchors=["road barrier"])])
        with patch.object(support, "_paper") as load:
            paper = load.return_value
            paper.resolve.return_value = {"quote":"A road barrier was found."}
            paper.candidates.return_value = [{"page":6, "quote":"Waterways were a minor barrier."}]
            saved, failed = support.assess(None, before, draft, table, {}, [d], None)
            self.assertIsNone(saved)
            self.assertIn("waterways", failed[0]["issues"][0])
            self.assertEqual(paper.candidates.call_args.kwargs["required"], ["waterways"])
            self.assertEqual(failed[0]["follow_up"][0]["page"], 6)

    def test_related_passage_requires_review_and_definition(self):
        from types import SimpleNamespace
        paper = SimpleNamespace(chunks=[(2,"A sample was considered successful if confirmed or if still active."),
                                        (3,"Confirmed samples were considered successful.")])
        row = dict(field="outcome",value="Confirmed samples were considered successful",proof={"physical_page":3})
        opts = support.context_options(paper,row)
        self.assertEqual([v["page"] for v in opts],[2])
        for context_id in ["","unrelated",opts[0]["id"]]:
            self.assertTrue(support.verify_context(opts,context_id,[row["value"]],"记为成功")[1])
        self.assertFalse(support.verify_context(opts,opts[0]["id"],[opts[0]["text"]],"记为成功")[1])

    def test_measurements_are_pending_and_bind_original_group(self):
        table,draft=sample()
        item=table['findings'][0]
        item.update(value="2.5",field="mass",unit="kg")
        item["proof"].update(quote="Mean mass was 2.5 kg in group A.",measurement=dict(
            excerpt="2.5 kg in group A",group_label="group A",metric_label="mass"))
        self.assertEqual(support.active(draft,table,{})[0]["numeric_claims"],4)
        with patch.object(support,"Paper") as paper:
            paper.resolve.return_value={"physical_page":1,"quote":"Mean mass was 2.5 kg in group A."}
            self.assertIn("group A",support.measure(paper,item)[0]["quote"])
            for text in ["Mean mass was 2.5 kg in group B.","Mean mass was 12.5 kg in group A.",
                         "Mean mass was 2.5 g in group A."]:
                paper.resolve.return_value={"physical_page":1,"quote":text}
                with self.assertRaises(ValueError):
                    support.measure(paper,item)

    def test_bound_captions_resolve_placeholders_without_changing_claim(self):
        from types import SimpleNamespace
        match = SimpleNamespace(row=1,point="分别为{{measure:1}}和{{measure:2}}")
        one = dict(proof={},value="1.3",unit="cm",group="")
        two = dict(one,value="2.5")
        self.assertEqual(support._caption({1:one,2:two}, match), "分别为1.3 cm和2.5 cm")
        one["proof"] = dict(table="TABLE 2",column_labels=[{"text":"group A"}],row_labels=[{"text":"height"}])
        self.assertEqual(support._caption({1:one,2:two},match),"group A · height · 1.3 cm")
        self.assertIn("{{measure:",match.point)

    def test_table_requires_both_axes(self):
        row = dict(value="5",field="size",proof={"quote":"5","physical_page":2,"table":"Table 1",
                                                "bbox":[1,2,10,20]})
        with self.assertRaisesRegex(ValueError,"行名"):
            support.measure(None,row)

    def test_multi_level_table_citation_requires_ordered_labels(self):
        row = dict(value="7.5", field="AICc", group="西区 › 模型 › 2",
                   proof=dict(quote="7.5", table="Table 3", physical_page=2,
                              row_labels=[{"text": t} for t in ("西区", "West", "模型 Model", "2")]))
        with patch("easyrag.support_numbers._table", return_value=[{"quote": "7.5 | 西区 | West | 模型 Model | 2 | AICc"}]):
            self.assertTrue(support.measure(None, row))
            for group in ("西区 › 1", "西区 › AICc", "2 › 西区", "西区 › 2 › 2"):
                with self.assertRaises(ValueError):
                    support.measure(None, dict(row, group=group))

    def test_sentence_keeps_qualifiers_without_headings(self):
        for head in ["| EXAMPLE et al. 12345","4 | RESULTS","Group response"]:
            expected="Among individuals selected, 40 were excluded."
            self.assertEqual(support.sentence(head+"\r\n"+expected,"40 were excluded"),expected)

    def test_failed_proof_retrieves_more_but_never_approves(self):
        table,draft=sample()
        keys=dict(support.groups(draft,table))
        k="introduction.1.1"
        d=support.ClaimDecision(claim_id=k,original=keys[k]["text"],scope="reported",
            matches=[dict(row=1,point=keys[k]["text"],basis="association",required_terms=["barrier"],reason="本次证据尚未经过复读。")])
        with patch.object(support,"_paper") as load:
            load.return_value.resolve.return_value=None
            load.return_value.candidates.return_value=[{"page":14,"quote":"Another statement."}]
            state,issues=support.assess(None,keys,draft,table,{},[d],None)
        self.assertIsNone(state)
        self.assertEqual(issues[0]["follow_up"][0]["page"],14)

