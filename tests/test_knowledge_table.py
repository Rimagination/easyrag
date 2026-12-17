"""Test the evidence table before and after grounding against each source span."""

import os
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from easyrag.knowledge_model import Findings, LocalModel
from easyrag.knowledge_sync import _extract
from easyrag.knowledge_table import Table


def block(subject, ref, measures, *, conditions="", design="比较", span=1):
    return {"编号": span, "对象": subject, "参照": ref, "条件": conditions, "关系": design,
            "测量": [{"指标": metric, "结果": result, "数值": value}
                    for metric, result, value in measures]}


class EvidenceTableTest(TestCase):
    def setUp(self):
        with (patch.dict(os.environ, EASYRAG_EVIDENCE_TABLE="1"),
              patch("easyrag.knowledge_model.semantic._request",
                    return_value={"models": [{"name": "local", "digest": "digest"}]}),
              patch("easyrag.knowledge_model.local_encoder.native_assets",
                    return_value=(Path("missing.bin"), Path("missing.exe")))):
            self.model = LocalModel("http://127.0.0.1:11434", "local")
        self.assertEqual(self.model.version, "extract-v12:digest:terms")
        self.table = []
        self.model.table_sink = self.table.extend

    def extract(self, texts, *blocks):
        self.model._ask = Mock(side_effect=lambda prompt, data, schema:
                               Table.model_validate({"证据表": blocks}) if schema is Table else Findings(findings=[]))
        rows, _ = _extract(self.model, [{"id": str(i), "quote": text} for i, text in enumerate(texts)])
        self.assertIs(self.model._ask.call_args_list[0].args[2], Table)
        return [(i, c.subject, c.object, c.predicate, c.conditions, direction)
                for (i, _, _), (c, direction) in rows.items()]

    def test_shared_dimensions_and_ordinal_values(self):
        text = "与常规组相比，雨季施肥组的株高、根长和盖度分别提高了15%、22%和9%。"
        self.assertEqual(self.extract([text],
            block("施肥组", "常规组", [("株高、根长和盖度", "提高", "15%、22%和9%")], conditions="雨季"),
            block("施肥组", "常规组", [("根长", "提高", "15%")]),
            block("常规组", "施肥组", [("根长", "提高", "22%")])),
            [("0", "施肥组", m, "提高" + value, "相对常规组，雨季", "increase")
             for m, value in [("株高", "15%"), ("根长", "22%"), ("盖度", "9%")]])
        self.assertEqual([row.metric for row in self.table], ["株高", "根长", "盖度"])

    def test_no_control_for_observation_or_association(self):
        rows = self.extract(["雨季湖区水位为3.2m。降水量与径流量呈显著正相关。"],
            block("湖区", "", [("水位", "为", "3.2m")], conditions="雨季", design="观测"),
            block("降水量", "", [("径流量", "显著正相关", "")], span=2, design="关联"),
            block("降水量", "湖区", [("径流量", "增加", "")], span=2, design="关联"))
        self.assertEqual(rows, [("0", "湖区", "水位", "为3.2m", "雨季", "other"),
                                ("0", "降水量", "径流量", "显著正相关", "", "positive_association")])

    def test_aligned_series_skips_generation_and_preserves_ids_in_mixed_batch(self):
        text = "与CK相比，T1和T2的产量分别增加12%和17%；株高分别提高9%和5%。"
        rows = self.extract([text, "雨季湖区水位为3.2m。"],
                            block("湖区", "", [("水位", "为", "3.2m")], conditions="雨季", design="观测"))
        self.assertEqual(len(self.model._ask.call_args.args[1]), 1)
        self.assertEqual([row[:4] for row in rows], [
            ("0", "T1", "产量", "增加12%"), ("0", "T1", "株高", "提高9%"),
            ("0", "T2", "产量", "增加17%"), ("0", "T2", "株高", "提高5%"),
            ("1", "湖区", "水位", "为3.2m")])

    def test_shared_comparison_and_unreported_season(self):
        rows = self.extract(["施肥组和遮阴组的株高均显著高于对照组。"],
            block("施肥组和遮阴组", "对照组", [("株高", "显著高于", "")]),
            block("施肥组", "对照组", [("株高", "显著高于", "")], conditions="雨季"))
        self.assertEqual([row[1] for row in rows], ["施肥组", "遮阴组"])

    def test_anaphora_is_local_and_does_not_supply_numbers(self):
        a, b = "试验设置施肥组和遮阴组。", "前者的根长显著高于后者，但叶片数差异不显著。"
        row = block("前者", "后者", [("根长", "显著高于", ""), ("叶片数", "差异不显著", "")], span=2)
        self.assertEqual([r[-1] for r in self.extract([a + b], row)], ["increase", "null"])
        self.assertEqual(self.table[0].excerpt, a + b)
        self.assertFalse(self.extract([a, b], row))
        self.assertFalse(self.extract(["施肥组根长增加15%。该组株高提高。"],
                                      block("施肥组", "", [("株高", "提高", "15%")], span=2)))

    def test_unverified_findings_never_read_another_source(self):
        self.assertFalse(self.extract(["与对照组相比，草地根长提高。", "林地盖度显著升高。"],
            block("草地", "对照组", [("盖度", "显著升高", "")]),
            block("林地", "对照组", [("盖度", "显著升高", "")], span=2)))
        self.assertFalse(self.extract(["已有研究表明，草地根长显著增加。"],
            block("草地", "", [("根长", "显著增加", "")])))

    def test_only_missing_measured_span_gets_a_second_read(self):
        self.model._ask = Mock(side_effect=[
            Table.model_validate({"证据表": [
                block("草地", "", [("株高", "增加", "10%")], design="观测", span=2)]}),
            Findings(findings=[dict(passage=1, subject="林地", predicate="增加15%", object="根长",
                                     conditions="", direction="increase")])])
        rows, _ = _extract(self.model, [{"id": "x", "quote": "试验方法。草地株高增加10%。"},
                                        {"id": "y", "quote": "林地根长增加15%。"}])
        self.assertEqual(self.model._ask.call_args.args[1], [{"passage": 1, "text": "林地根长增加15%。"}])
        self.assertEqual([row.passage for row in self.table], [1, 2])
        self.assertEqual([key[0] for key in rows], ["x", "y"])

    def test_second_read_cannot_borrow_groups_or_seasons(self):
        invalid = [dict(passage=1, subject=subject, predicate="升高", object="水温",
                        conditions=conditions, direction="increase")
                   for subject, conditions in [("林地", ""), ("湖区", "旱季"), ("湖区", "与林地相比")]]
        self.model._ask = Mock(side_effect=[Table(证据表=[]), Findings(findings=invalid)])
        rows, _ = _extract(self.model, [{"id": "a", "quote": "湖区水温升高。"},
                                        {"id": "b", "quote": "旱季林地水温降低。"}])
        self.assertEqual(rows, {})

    def test_shared_condition_and_exception_are_not_interchangeable(self):
        rows = self.extract(["与对照区相比，无论灌溉与否，恢复区的氮、磷(滴灌区除外)、钾均显著降低。"],
            block("恢复区", "对照区", [(m, "显著降低", "") for m in ("氮", "磷", "钾")]))
        self.assertEqual([row[4] for row in rows], [
            "相对对照区，无论灌溉与否", "相对对照区，无论灌溉与否，滴灌区除外", "相对对照区，无论灌溉与否"])

    def test_decimal_series_uses_source_order_not_model_order(self):
        blocks = [block(x, "对照", [("相似性指数", "降低", "")]) for x in ("丙区", "甲区", "乙区")]
        text = "甲区、乙区和丙区与对照的相似性指数降低，分别为0.50、0.38和0.27。"
        rows = self.extract([text], *blocks)
        self.assertEqual([row[3] for row in rows], ["降低，为0.27", "降低，为0.50", "降低，为0.38"])
        self.assertTrue(all(row[3] == "降低" for row in self.extract([text], *blocks[:2])))

    def test_cited_series_is_excluded(self):
        item = block("林地", "", [("盖度", "降低", "")], design="观测")
        self.assertFalse(self.extract(["某某[11]等在山地研究中发现，林地盖度降低。"], item))
        self.assertFalse(self.extract(["林地盖度降低[23]；林地生物量增加[27]。"], item))
