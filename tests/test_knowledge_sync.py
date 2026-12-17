"""Automatic extraction never promotes model output into reviewed findings."""

import asyncio
from contextlib import nullcontext
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import Mock, patch

from mcp.server.fastmcp.exceptions import ToolError

from easyrag.index import Index
from easyrag.knowledge import Claim, Knowledge
from easyrag.knowledge_model import Decision, Extraction, Findings, LocalModel, _guard, relation_direction
from easyrag.knowledge_sync import _extract, disable, sync
from easyrag.knowledge_zh import Comparisons
from easyrag.semantic import BackendUnavailable
from easyrag.server import create_server


class Model:
    version = "test:v1"

    def __init__(self):
        self.calls = []
        self.decisions = []

    def extract(self, texts):
        self.calls.extend(texts)
        items = []
        for number, text in enumerate(texts, 1):
            if "empty" in text:
                continue
            if "error" in text:
                raise ValueError("invalid response")
            up = "increased" in text
            items.append(Extraction(passage=number, subject=text.split(" in ")[0],
                                    predicate="increases" if up else "decreases", object="richness",
                                    conditions="10 days" if "10 days" in text else "5 days",
                                    excerpt="fabricated" if "invalid" in text else text,
                                    direction="increase" if up else "decrease"))
        return items

    def equivalent(self, claim, options):
        self.decisions.append(options)
        return 1

    def vector(self, claim):
        return None


class ChineseComparisonsTest(TestCase):
    def test_preview_never_changes_default_extraction_version(self):
        with (patch("easyrag.knowledge_model.semantic._request",
                    return_value={"models": [{"name": "local", "digest": "digest"}]}),
              patch("easyrag.knowledge_model.local_encoder.native_assets",
                    return_value=(Path("missing.bin"), Path("missing.exe"))),
              patch.dict(os.environ)):
            os.environ.pop("EASYRAG_ZH_COMPARISONS", None)
            stable = LocalModel("http://127.0.0.1:11434", "local")
            os.environ["EASYRAG_ZH_COMPARISONS"] = "1"
            preview = LocalModel("http://127.0.0.1:11434", "local")
        self.assertEqual(stable.version, "extract-v5:digest:terms")
        self.assertEqual(preview.version, "extract-v9:digest:terms")
        for model, schema in ((stable, Findings), (preview, Comparisons)):
            model._ask = Mock(return_value=schema.model_validate(
                {"发现": []} if model.zh_comparisons else {"findings": []}))
            model.extract(["与对照相比，处理组的株高显著提高。"])
            self.assertIs(model._ask.call_args.args[2], schema)

    def extract(self, texts, *findings):
        model = object.__new__(LocalModel)
        model.zh_comparisons = True
        fields = ("编号", "研究对象", "对照对象", "单项指标", "结果", "条件")
        model._ask = Mock(return_value=Comparisons.model_validate(
            {"发现": [dict(zip(fields, (*row, ""))) for row in findings]}))
        rows, _ = _extract(model, [{"id": str(i), "quote": text} for i, text in enumerate(texts)])
        return [(c.subject, c.conditions, c.object, d, quote) for (_, _, quote), (c, d) in rows.items()]

    def test_arms_and_shared_significance(self):
        text = "与对照组相比，施肥组的株高和根长均显著提高。"
        rows = self.extract([text], (1, "施肥组", "", "株高和根长", "显著提高"),
                            (1, "对照组", "施肥组", "株高", "显著提高"),
                            (1, "施肥组", "空白组", "株高", "显著提高"))
        self.assertEqual(rows, [("施肥组", "相对对照组", m, "increase", text) for m in ("株高", "根长")])

    def test_ordered_changes_and_joint_null(self):
        text = "与对照相比，T1 和 T2 处理下的生物量分别提高了 15% 和 22%，均不显著。"
        rows = self.extract([text], (1, "T1", "对照", "生物量", "提高15%"),
                            (1, "T2", "对照", "生物量", "提高15%"))
        self.assertEqual(rows, [("T1", "相对对照", "生物量", "null", text)])
        self.assertFalse(self.extract(["T10 的生物量提高了15%。"], (1, "T1", "", "生物量", "提高15%")))

    def test_local_antecedents_and_result_numbers(self):
        a = "研究选取恢复湿地和天然湿地。"
        b = "前者的鸟类物种丰富度显著高于后者，但均匀度差异不显著。"
        good = (2, "恢复湿地", "天然湿地", "鸟类物种丰富度", "显著高于")
        bad = (2, "天然湿地", "恢复湿地", "均匀度", "差异不显著")
        self.assertEqual(self.extract([a + " " + b], good, bad),
                         [("恢复湿地", "相对天然湿地", "鸟类物种丰富度", "increase", a + " " + b)])
        self.assertFalse(self.extract(["实验组包括恢复湿地和天然湿地。", b], good))
        self.assertFalse(self.extract(["施肥处理组根长增加了15%。该组株高提高。"],
                                      (2, "施肥处理组", "", "株高", "提高15%")))
        self.assertFalse(self.extract(["设置施肥组和遮阴组。该组株高提高。"],
                                      (2, "施肥组", "", "株高", "提高")))

    def test_literal_pronouns_pdf_gaps_and_attribution(self):
        text = "试验设置施肥组和遮阴组。后者的叶 面 积显 著高于前者。"
        self.assertEqual(self.extract([text], (2, "后者", "前者", "叶面积", "显著高于")),
                         [("遮阴组", "相对施肥组", "叶面积", "increase", text)])
        self.assertFalse(self.extract(["张 等[ 2 8 】研 究 表 明，施肥组叶面积显著增加。"],
                                      (1, "施肥组", "", "叶面积", "显著增加")))

    def test_shared_arms_do_not_cross_with_metrics(self):
        text = "与常规组相比，遮阴组和施肥组的株高均显著提高。"
        rows = self.extract([text], (1, "遮阴组和施肥组", "常规组", "株高", "显著提高"))
        self.assertEqual([row[0] for row in rows], ["遮阴组", "施肥组"])
        text = "与常规组相比，遮阴组的株高和根长分别提高了15%和22%。"
        rows = self.extract([text], (1, "遮阴组", "常规组", "株高", "提高22%"),
                            (1, "遮阴组", "常规组", "根长", "提高22%"))
        self.assertEqual([row[2] for row in rows], ["根长"])

    def test_general_schema_retains_bounds_and_separates_shared_outcomes(self):
        local = object.__new__(LocalModel)
        local.zh_comparisons = True
        local._ask = Mock(return_value=Findings(findings=[
            dict(passage=1, subject="样地A", predicate="显著提高", object="株高和根长",
                 conditions="", direction="increase"),
            dict(passage=2, subject="样地B", predicate="显著降低", object="0.1mm颗粒含量",
                 conditions="", direction="decrease")]))
        rows, _ = _extract(local, [{"id": "a", "quote": "样地A的株高和根长均显著提高。样地B的<0.1mm颗粒含量显著降低。"}])
        self.assertEqual([c.object for c, _ in rows.values()], ["株高", "根长", "<0.1mm颗粒含量"])


class SyncTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.index = Index(self.root / "index")
        self.model = Model()
        self.folder = self.root / "papers"
        self.folder.mkdir()
        self.index.add_source("papers", "folder", str(self.folder))
        self.write("a", "Nitrogen in plots decreased richness after 5 days.")
        self.write("b", "N addition in plots lowered richness after 5 days.")
        self.index.refresh("papers")

    def write(self, name, text):
        (self.folder / f"{name}.md").write_text(text, encoding="utf8")

    def units(self, scope=()):
        return Knowledge(self.index, scope).search(detail=True)["units"]

    def test_refresh_merges_only_compatible_claims_and_cascades(self):
        result = sync(self.index, backend=self.model)
        self.assertEqual((result["extracted"], result["merged"]), (2, 1))
        unit, = self.units()
        self.assertEqual((unit["candidate_count"], unit["studies"], unit["findings"]), (2, 0, 0))
        self.assertEqual({c["status"] for c in unit["candidates"]}, {"待复核"})
        self.assertEqual(len(self.model.decisions), 1)
        self.assertEqual(sync(self.index, backend=self.model)["reused"], 2)
        self.write("a", "Nitrogen in plots increased richness after 5 days.")
        self.write("c", "N addition in plots lowered richness after 10 days.")
        self.assertEqual(self.units()[0]["candidate_count"], 1)
        with patch("easyrag.knowledge_sync.local_model", side_effect=lambda _: nullcontext(self.model)):
            update = self.index.refresh("papers")["knowledge"][0]
            self.assertEqual((update["processed"], update["reused"]), (2, 1))
            self.assertEqual(len(self.model.decisions), 1)
            self.assertEqual(len(self.units()), 3)
            (self.folder / "b.md").unlink()
            with patch("easyrag.knowledge_sync.local_model", side_effect=AssertionError):
                self.assertEqual(self.index.refresh("papers")["knowledge"][0]["processed"], 0)
            self.assertEqual(len(self.units()), 2)
        self.assertEqual(len(self.model.calls), 4)
        self.index.remove_source("papers")
        self.assertEqual(self.units(), [])

    def test_empty_passages_retries_cancellation_and_version_change(self):
        self.write("error", "error")
        self.write("empty", "empty")
        self.write("invalid", "invalid")
        self.index.refresh("papers")
        first = sync(self.index, backend=self.model, auto=False, cancelled=lambda: len(self.model.calls) >= 1)
        self.assertEqual(first["status"], "cancelled")
        sync(self.index, backend=self.model, auto=False)
        retry = sync(self.index, backend=self.model, auto=False)
        self.assertEqual((retry["failures"], retry["reused"]), (1, 4))
        self.assertEqual(len(self.units()), 1)
        self.assertNotIn("fabricated", str(self.units()))
        self.model.version = "test:v2"
        update = sync(self.index, backend=self.model, auto=False)
        self.assertEqual((update["rejected"], update["reused"]), (1, 0))
        self.assertNotIn("knowledge", self.index.refresh("papers"))

    def test_rule_upgrade_does_not_reprocess_existing_library_on_refresh(self):
        sync(self.index, backend=self.model)
        self.model.calls.clear()
        self.model.version = "test:v2"
        self.write("new", "Shade in plots increased richness after 5 days.")
        with patch("easyrag.knowledge_sync.local_model", return_value=nullcontext(self.model)):
            stats, = self.index.refresh("papers")["knowledge"]
        self.assertEqual((stats["processed"], stats["reused"]), (1, 2))
        self.assertEqual(self.model.calls, ["Shade in plots increased richness after 5 days."])
        with self.index.connect() as db:
            counts = dict(db.execute("SELECT version, count(*) FROM knowledge_processed GROUP BY version"))
        self.assertEqual(counts, {"test:v1": 2, "test:v2": 1})
        stats = sync(self.index, backend=self.model)
        self.assertEqual((stats["processed"], stats["reused"]), (2, 1))

    def test_value_preserves_units_sign_and_statistical_comparator(self):
        from easyrag.knowledge_sync import _numbers_supported
        claim = Claim(subject="Restoration", predicate="increased", object="height", conditions="by 5 cm")
        excerpt = "Height increased by 5 cm (P < 0.05), with a depth of 7 mm."
        self.assertTrue(_numbers_supported(claim, excerpt))
        for condition in ("by 5 mm", "by 5%", "P > 0.05", "by -5 cm", "by 50 cm"):
            self.assertFalse(_numbers_supported(claim.model_copy(update={"conditions": condition}), excerpt))
        self.assertTrue(_numbers_supported(claim.model_copy(update={"conditions": "P < 0.05"}), excerpt))
        self.assertFalse(_numbers_supported(claim.model_copy(update={"conditions": "5 mg/kg"}), "5 mg/L"))
        self.assertTrue(_numbers_supported(claim.model_copy(update={"conditions": "P <= 0.05"}), "P ≤ 0.05"))

    def test_direction_is_local_to_the_endpoint(self):
        from easyrag.knowledge_model import grounded_direction
        excerpt = "处理组的物种丰富度显著提高，而均匀度未见显著变化。"
        claim = Claim(subject="处理组", predicate="显著提高", object="物种丰富度", conditions="")
        self.assertEqual(grounded_direction(claim, "increase", excerpt), "increase")
        wrong = claim.model_copy(update={"object": "均匀度"})
        self.assertIsNone(grounded_direction(wrong, "increase", excerpt))
        self.assertEqual(grounded_direction(wrong.model_copy(update={"predicate": "未见显著变化"}),
                                            "decrease", excerpt), "null")
        self.assertIsNone(grounded_direction(claim, "increase", "预计物种丰富度可能提高。"))
        may = Claim(subject="A", predicate="increased", object="cover", conditions="in May")
        self.assertEqual(grounded_direction(may, "increase", "Cover increased in May."), "increase")
        self.assertIsNone(grounded_direction(may, "increase", "Cover may increase in June."))
        claim = Claim(subject="A", predicate="did not differ significantly", object="cover", conditions="vs B")
        self.assertEqual(grounded_direction(claim, "decrease", "Cover did not differ significantly."), "null")

    def test_attribution_without_a_reference_number(self):
        from easyrag.knowledge_sync import _reported_elsewhere
        for text in ("前人研究表明，湿度升高。", "Previous studies found a decrease.",
                     "刘等（2018）的研究表明，湿度降低。", "Jones et al. [10] reported higher growth.",
                     "Smith et al. (2020) reported a decrease."):
            self.assertTrue(_reported_elsewhere(text))
        self.assertFalse(_reported_elsewhere("Unlike previous studies, we found a decrease."))

    def test_no_invented_control_or_pooled_endpoints(self):
        local = object.__new__(LocalModel)
        item = dict(passage=1, subject="样地", predicate="无显著差异", object="盖度",
                    conditions="与对照相比", direction="null")
        local._ask = Mock(return_value=Findings(findings=[item]))
        for text in ("两片样地的盖度无显著差异。", "= 0.04) 与对照相比，样地盖度无显著差异。"):
            self.assertEqual(_extract(local, [{"id": "a", "quote": text}]), ({}, 1))
        text = "与对照相比，样地盖度无显著差异。"
        self.assertEqual(len(_extract(local, [{"id": "a", "quote": text}])[0]), 1)
        local._ask.return_value = Findings(findings=[dict(item, object="盖度和密度", conditions="")])
        text = "样地盖度和密度均无显著差异。"
        self.assertEqual(_extract(local, [{"id": "a", "quote": text}]), ({}, 1))

    def test_side_by_side_results_are_not_a_head_to_head_comparison(self):
        from easyrag.knowledge_sync import _unsupported_context
        claim = Claim(subject="林地", predicate="增加", object="树高", conditions="与草地相比")
        self.assertTrue(_unsupported_context(claim, "林地树高增加，草地生物量下降。"))
        self.assertFalse(_unsupported_context(claim, "与草地相比，林地树高增加。"))
        claim = Claim(subject="A", predicate="higher", object="cover", conditions="compared to baseline")
        self.assertTrue(_unsupported_context(claim, "Cover was higher in A than B."))
        self.assertFalse(_unsupported_context(claim, "Cover in A was higher than at baseline."))
        self.assertFalse(_unsupported_context(claim.model_copy(update={"conditions": "vs B"}),
                                              "Comparing A to B showed higher cover in A."))

    def test_trailing_nonsignificance_applies_to_the_list_not_the_next_result(self):
        local = object.__new__(LocalModel)
        item = dict(passage=1, subject="林地", predicate="增加", object="盖度", conditions="", direction="increase")
        local._ask = Mock(return_value=Findings(findings=[item, dict(item, object="株高")]))
        text = "林地盖度增加，密度降低，均不显著，但株高显著增加。"
        result, rejected = _extract(local, [{"id": "a", "quote": text}])
        self.assertEqual(rejected, 1)
        self.assertEqual([claim.object for claim, _ in result.values()], ["株高"])
        local._ask.return_value = Findings(findings=[dict(item, object="cover", subject="A", predicate="increased")])
        text = "In A, cover increased and yield declined, both were non-significant."
        self.assertEqual(_extract(local, [{"id": "a", "quote": text}]), ({}, 1))

    def test_cross_source_refresh_preserves_project_isolation(self):
        path = self.root / "other.md"
        path.write_text("empty", encoding="utf8")
        self.index.add_source("other", "file", str(path))
        self.index.refresh("other")
        sync(self.index, backend=self.model)
        path.write_text("Secret treatment in plots decreased richness after 5 days.", encoding="utf8")
        with patch("easyrag.knowledge_sync.local_model", return_value=nullcontext(self.model)):
            self.index.refresh("other")
        self.assertEqual(self.units()[0]["candidate_count"], 3)
        self.assertNotIn("Secret", str(self.units(["papers"])))
        self.assertNotIn("Nitrogen", str(self.units(["other"])))
        self.assertFalse(Knowledge(self.index, ["papers"]).search("Secret")["units"])
        disable(self.index, ["papers"])
        self.assertNotIn("knowledge", self.index.refresh("papers"))

    def test_mcp_background_task_and_reviewed_evidence_remain_separate(self):
        with patch.dict(os.environ, EASYRAG_WORKSPACE_SOURCES='["papers"]'):
            server = create_server(self.index)

        def call(tool, **params):
            return asyncio.run(server.call_tool("easyrag_" + tool, params))[1]

        with self.assertRaises(ToolError):
            call("sync_knowledge", sources=["outside"])
        with patch("easyrag.knowledge_sync.local_model", return_value=nullcontext(self.model)):
            token = call("sync_knowledge")["job_id"]
            until = monotonic() + 10
            while monotonic() < until:
                report = call("knowledge_progress", job_id=token)
                if report["status"] == "done":
                    break
                sleep(0.05)
            self.assertEqual(report["status"], "done")
        overview, = call("search_knowledge")["units"]
        detail, = call("search_knowledge", unit_id=overview["unit_id"])["units"]
        evidence = detail["candidates"][0]
        self.assertIn(evidence["excerpt"], self.index.read(evidence["evidence_id"])["quote"])
        table = call("save_evidence_table", question="What changed?", findings=[{
            "field": "richness", "value": evidence["excerpt"],
            "reference": {"kind": "quote", "evidence_id": evidence["evidence_id"]}}])
        saved = call("save_knowledge", claim=detail["claim"], links=[
            {"origin": "table", "origin_id": table["table_id"], "row_number": 1, "relationship": "supports"}])
        self.assertEqual((saved["studies"], saved["candidate_count"]), (1, 2))
        self.assertEqual(call("sync_knowledge", mode="disable")["status"], "disabled")

    def test_local_models_only(self):
        with self.assertRaises(ValueError):
            LocalModel("https://example.org", "local")
        with patch("easyrag.semantic._request", side_effect=[
                {"models": [{"name": "alias", "digest": "abcd"}]}, {"remote_host": "example.org"}]):
            with self.assertRaises(ValueError):
                LocalModel("http://127.0.0.1:11434", "alias")

    def test_related_endpoints_are_not_equivalent(self):
        local = object.__new__(LocalModel)
        from easyrag.knowledge_model import Agreement
        local._ask = Mock(return_value=Agreement(
            same_exposure=True, same_outcome=False, same_comparison=True,
            same_conditions=True, same_direction_and_strength=True))
        left = Claim(subject="Treatment", predicate="increases", object="total potassium", conditions="")
        self.assertEqual(local.equivalent(left, [left.model_copy(update={"object": "available potassium"})]), 0)

    def test_numbered_sentences_preserve_the_original_quote(self):
        local = object.__new__(LocalModel)
        response = {"passage": 2, "subject": "阵列", "object": "风速",
                    "predicate": "降低", "conditions": "下降 52.54%", "direction": "positive_association"}
        local._ask = Mock(return_value=Findings(findings=[response]))
        result, rejected = _extract(local, [{"id": "a", "quote": "实验设计。阵列降低风速,降幅为 52. 54%。"}])
        self.assertEqual(rejected, 0)
        self.assertEqual(next(iter(result))[2], "阵列降低风速,降幅为 52. 54%。")
        self.assertEqual(next(iter(result.values()))[1], "decrease")
        local._ask.return_value = Findings(findings=[dict(response, passage=3)])
        with self.assertRaises(ValueError):
            local.extract(["实验设计。阵列降低风速。"])
        local._ask.return_value = Findings(findings=[dict(response, conditions="下降 89%")])
        self.assertEqual(_extract(local, [{"id": "b", "quote": "实验设计。风速降幅为 52%。"}]), ({}, 1))

    def test_co_reported_endpoints_do_not_merge(self):
        (self.folder / "b.md").unlink()
        self.index.refresh("papers")
        original = self.model.extract

        def outcomes(texts):
            one, = original(texts)
            return [one, one.model_copy(update={"object": "biomass"})]

        self.model.extract = outcomes
        report = sync(self.index, backend=self.model)
        self.assertEqual((report["extracted"], report["merged"]), (2, 0))
        self.assertEqual(len(self.units()), 2)

    def test_negative_statements_and_comparisons(self):
        left = Claim(subject="组间", predicate="无显著差异", object="土壤水分", conditions="")
        right = Claim(subject="between groups", predicate="no significant difference", object="soil water", conditions="")
        self.assertEqual(_guard(left, "null"), _guard(right, "null"))
        self.assertEqual(relation_direction(left, "increase"), "null")
        self.assertEqual(relation_direction(left.model_copy(update={"predicate": "显著差异"}), "null"), "other")
        self.assertEqual(relation_direction(right.model_copy(update={"predicate": "higher than"}), "null"), "increase")

    def test_limited_output_splits_once_and_preserves_original_passage_numbers(self):
        from easyrag.knowledge_model import _OutputLimit
        local = object.__new__(LocalModel)
        result = Findings(findings=[{"passage": 1, "subject": "处理组", "predicate": "提高",
                                     "object": "产量", "conditions": "", "direction": "increase"}])
        local._ask = Mock(side_effect=[_OutputLimit(), Findings(findings=[]), result])
        texts = ["研究方法。", "处理组提高产量。"]
        found = local.extract(texts)
        self.assertEqual([(f.passage, f.excerpt) for f in found], [(2, texts[1])])
        local._ask = Mock(side_effect=[_OutputLimit(), result, _OutputLimit()])
        with self.assertRaises(_OutputLimit):
            local.extract(texts * 2)
        self.assertEqual(local._ask.call_count, 3)

    def test_reported_results_and_direction_in_long_passages(self):
        from easyrag.knowledge_sync import _reported_elsewhere
        self.assertTrue(_reported_elsewhere("对某电站的研究发现，日均温下降[10]。"))
        self.assertTrue(_reported_elsewhere("张某等[12]研究发现，风速下降。"))
        self.assertTrue(_reported_elsewhere("Previous studies reported a decline [7–10]."))
        self.assertFalse(_reported_elsewhere("本研究发现，结果与另一地区一致[10]。"))
        self.assertFalse(_reported_elsewhere("该组出现差异[7]。"))
        item = Claim(subject="A", predicate="was not significantly different from", object="B", conditions="")
        self.assertEqual(relation_direction(item, "other"), "null")
        self.assertEqual(relation_direction(item.model_copy(update={"predicate": "differed significantly"}),
                                            "positive_association"), "other")
        self.assertEqual(relation_direction(item.model_copy(update={"predicate": "显著减弱"}),
                                            "negative_association"), "decrease")

    def test_low_commit_stops_a_cold_load_and_leaves_the_batch_retryable(self):
        local = object.__new__(LocalModel)
        local.name, local.endpoint, local.version = "local", "http://127.0.0.1:1234", "v1"
        local.requests = local.restarts = 0
        local.model_bytes = 3200 * 1024 ** 2
        local.restart = Mock(return_value=local)
        with patch("easyrag.knowledge_model._low_commit", return_value=True) as check, \
                patch("easyrag.knowledge_model.monotonic", side_effect=[0, 16]), \
                patch("easyrag.semantic._request") as request:
            with self.assertRaisesRegex(RuntimeError, "可提交内存不足"):
                local._ask("test", {}, Decision)
            check.assert_called_once_with(local.model_bytes)
            request.assert_not_called()
        local.requests = 1
        ok = {"done": True, "message": {"content": '{"equivalent": 0}'}}
        with patch("easyrag.knowledge_model._low_commit", side_effect=[True, False]), \
                patch("easyrag.semantic._request", return_value=ok):
            self.assertEqual(local._ask("test", {}, Decision).equivalent, 0)
            local.restart.assert_called_once()

    @patch("easyrag.knowledge_model._low_commit", return_value=False)
    def test_only_private_runner_restarts_on_a_backend_failure(self, _):
        local = object.__new__(LocalModel)
        local.name, local.endpoint, local.version = "local", "http://127.0.0.1:1234", "v1"
        local.requests = local.restarts = 0
        local.restart = None
        ok = {"done": True, "message": {"content": '{"equivalent": 0}'}}
        with patch("easyrag.semantic._request", side_effect=BackendUnavailable("busy")) as request:
            with self.assertRaises(BackendUnavailable):
                local._ask("test", {}, Decision)
            self.assertEqual(request.call_count, 1)
        local.restart = Mock(return_value=local)
        with patch("easyrag.semantic._request", side_effect=[BackendUnavailable("busy"), ok]):
            self.assertEqual(local._ask("test", {}, Decision).equivalent, 0)
            self.assertEqual(local.restarts, 1)
        local.requests = 48
        with patch("easyrag.semantic._request", return_value=ok):
            local._ask("test", {}, Decision)
            self.assertEqual(local.restarts, 2)
