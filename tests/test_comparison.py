import asyncio
import json
import os
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from easyrag import comparison, workspace_agent, evidence_state


def paper(d, page):
    return dict(title=d, document_id=d, evidence=[dict(source="s", quote="plot data",
                locator=dict(physical_page=page, file_sha256=d))])


class ComparisonTest(unittest.TestCase):
    def test_three_pdfs_in_question_order_with_targeted_retry(self):
        """Public offline example. A fourth paper shares the same measurement."""
        from hashlib import sha256
        from easyrag.index import Index
        from easyrag.onboarding import example_pdf

        with TemporaryDirectory() as tmp, patch.object(comparison.research, "rerank_scores", side_effect=OSError):
            folder = Path(tmp) / "papers"
            folder.mkdir()
            hashes = {}
            for n in (2, 3, 4, 20):
                pdf = example_pdf(n)
                (folder / f"paper{n}.pdf").write_bytes(pdf)
                hashes[n] = sha256(pdf).hexdigest()
            index = Index(Path(tmp) / "index")
            index.add_source("studies", "folder", str(folder))
            index.refresh("studies", pdf_parser="pdfium")
            order = [4, 2, 3]
            studies = [f"Study Unit {n:02d}" for n in order]
            for retry in ([], [2]):
                result = comparison.compare_evidence(index, "study duration in minutes", studies,
                                                     ["studies"], retry_studies=retry)
                passages = result["passages"]
                self.assertFalse(result["missing_studies"])
                self.assertEqual({p["study"] for p in passages}, set(retry or [1, 2, 3]))
                for position in retry or [1, 2, 3]:
                    n = order[position - 1]
                    selected = [p for p in passages if p["study"] == position]
                    self.assertEqual({p["file_sha256"] for p in selected}, {hashes[n]})
                    self.assertTrue(any(p["physical_page"] == 2 and f"{n + 12} minutes" in p["text"]
                                        for p in selected))

    def test_complete_study_label_precedes_shared_outcome_in_other_paper(self):
        first, second = paper("other", 1), paper("target", 2)
        first["evidence"][0]["quote"] = "Study 20 found a stronger effect."
        second["evidence"][0]["quote"] = "Study 2 reports the study duration."
        ordered = comparison._prefer_named([first, second], "Study 2")
        self.assertEqual(ordered, [second])
        self.assertEqual(comparison._prefer_named([second, first], "Study 20"), [first])
        first["title"] = "Study 2 follow-up"
        self.assertEqual(comparison._prefer_named([second, first], "Study 2"), [first])
        self.assertEqual(comparison._prefer_named([second, first], "Short summary"), [second, first])

    def test_range_question_prioritizes_measured_intervals(self):
        a = paper("a", 1)
        rows = [(1, "Walkway height measured in 2020-2021."), (2, "Walkway elevated (8–14 m).")]
        with patch.object(comparison.investigation, "_navigate", return_value=rows):
            choices = comparison._choices(None, [a], "upper end of the range", "walkway height")
            self.assertEqual(next(choices)[1], 2)
        self.assertNotIn("metric:range", comparison._terms("2020-2021."))
        self.assertNotIn("metric:range", comparison._terms("2020-2021 and 2023."))
        self.assertIn("metric:range", comparison._terms("树高12.2 至 16.5 米"))

    def test_lexical_only_keeps_second_study_when_shared_metric_is_absent(self):
        from easyrag.index import Index
        from easyrag.onboarding import example_pdf

        with TemporaryDirectory() as tmp, patch.object(comparison.research, "rerank_scores", side_effect=OSError):
            folder = Path(tmp) / "papers"
            folder.mkdir()
            for n in (1, 2):
                (folder / f"research{n}.pdf").write_bytes(example_pdf(n))
            index = Index(Path(tmp) / "index")
            index.add_source("studies", "folder", str(folder))
            index.refresh("studies", pdf_parser="pdfium")
            result = comparison.compare_evidence(index, "delayed recall score",
                                                   ["Linden", "Study Unit 02"], ["studies"])
            self.assertTrue(any(p["study"] == 2 and "14 minutes" in p["text"] for p in result["passages"]))
            self.assertFalse(any(p["study"] == 2 and "37%" in p["text"] for p in result["passages"]))

    def test_retry_has_original_positions_and_preserves_source_scope(self):
        with patch.object(comparison, "_ranked", return_value=([], None)) as lookup:
            result = comparison.compare_evidence(None, "mass", ["a", "b", "c"], ["allowed"],
                                                  retry_studies=[3, 3])
            lookup.assert_called_once_with(None, ["allowed"], "c mass", True)
            self.assertEqual(result["missing_studies"], [3])
            self.assertEqual(result["studies"], [{"study": 3, "passage_numbers": []}])
            with self.assertRaises(ValueError):
                comparison.compare_evidence(None, "mass", ["a", "b"], retry_studies=[0, 3])

    def test_retry_discards_wrong_version_and_returns_only_fresh_original(self):
        ref = paper("a", 1)
        def open_page(index, candidate):
            n = candidate["evidence"][0]["locator"]["physical_page"]
            return dict(document_id="a", file_sha256="replaced" if n==1 else "a", physical_page=n,
                        status="opened", source_state="same_version", text="verified source page")
        with patch.object(comparison, "_ranked", return_value=([ref], None)), patch.object(
                comparison.investigation, "_navigate", return_value=[(1, "old 42%"), (2, "old 98%")]), patch.object(
                comparison.research, "open_lookup_page", side_effect=open_page):
            result = comparison.compare_evidence(None, "sample", ["a", "b"], retry_studies=[2])
        self.assertEqual([(p["study"], p["text"]) for p in result["passages"]], [(2, "verified source page")])
        self.assertEqual(len(result["unavailable"]), 1)

    def test_measure_on_following_page_beats_title_repetition(self):
        a = paper("a", 1)
        a["title"] = "Coastal monitoring after restoration"
        rows = [(1, a["title"]), (2, "Mean annual temperature 17.4 °C."), (3, "Coastal monitoring.")]
        with patch.object(comparison.investigation, "_navigate", return_value=rows):
            choices = comparison._choices(None, [a], "年均气温多少摄氏度", a["title"])
            self.assertEqual(next(choices)[1], 2)

    def test_navigation_joins_separated_label_but_never_quotes_index(self):
        a = paper("a", 1)
        rows = [(1, "Population: 22% after treatment."), (2, "The response was 59%"),
                (2, "of incident radiation"), (3, "A different result, 10%.")]
        with patch.object(comparison.investigation, "_navigate", return_value=rows):
            choices = comparison._choices(None, [a], "百分数", "辐射")
            self.assertEqual(next(choices)[1], 2)
        self.assertEqual(comparison._passage("original", "59%", "percent", "radiation", a), "original")

    def test_distinctive_title_skips_extra_inference(self):
        a, b = paper("a", 1), paper("b", 1)
        a["title"] = "Coastal birds and seasonal flooding near protected wetlands"
        b["title"] = "Coastal birds"
        with patch.object(comparison.retrieval, "search", return_value={}), patch.object(
                comparison.batch, "_candidates", return_value=[b, a]), patch.object(
                comparison.research, "rerank_scores", side_effect=AssertionError):
            hits, warning = comparison._ranked(None, ["s"], a["title"], True)
        self.assertEqual(hits, [a])
        self.assertIsNone(warning)

    def test_window_includes_boundary_allowance(self):
        source = "rain " + "a" * 971 + " 381.275 mm " + "x " * 120
        text = comparison._window(source, source[:350], "rain")
        self.assertLessEqual(len(text), 980)
        if "381" in text:
            self.assertIn("381.275", text)
        with patch.object(comparison.batch, "_excerpt", return_value=source):
            self.assertEqual(comparison._window(source, "", ""), "rain " + "a" * 971 + "…")

    def test_mcp_obeys_workspace_sources(self):
        from mcp.server.fastmcp.exceptions import ToolError
        from easyrag.index import Index
        from easyrag.server import create_server
        from easyrag.agent_tools import READ_TOOLS

        name = "easyrag_compare_evidence"
        self.assertIn(name, READ_TOOLS)
        with TemporaryDirectory() as tmp, patch.dict(os.environ, EASYRAG_WORKSPACE_SOURCES='["allowed"]'):
            server = create_server(Index(Path(tmp)))
            with self.assertRaises(ToolError):
                asyncio.run(server.call_tool(name, dict(question="rain", sources=["excluded"])))
            with patch.object(comparison, "_ranked", return_value=([], None)) as rank:
                _, result = asyncio.run(server.call_tool(name, dict(question="rain", studies=["x", "y"])))
                self.assertEqual(result["missing_studies"], [1, 2])
                self.assertTrue(all(call.args[1] == ["allowed"] for call in rank.call_args_list))

    def test_balanced_budget_skips_changed_original(self):
        queries = []

        def rank(index, sources, query, split):
            self.assertEqual(sources, ["s"])
            queries.append(query)
            return [paper(query[0], n) for n in range(1, 10)], None

        def read(index, ref):
            n = ref["evidence"][0]["locator"]["physical_page"]
            d = ref["document_id"]
            return dict(document_id=d, file_sha256="changed" if n == 1 else d, status="opened",
                        source_state="same_version", physical_page=n, text="fresh " * 350)

        with patch.object(comparison, "_ranked", rank), patch.object(comparison.investigation, "_navigate",
                return_value=[(1, "old"), (3, "rain 12 mm")]), patch.object(
                comparison.research, "open_lookup_page", side_effect=read) as opened:
            result = comparison.compare_evidence(None, "rain ①A；②B；③C", sources=["s"])
        self.assertEqual(queries, ["A rain", "B rain", "C rain"])
        self.assertEqual([s["study"] for s in result["passages"]], [1, 2, 3, 1, 2, 3])
        self.assertEqual(len(result["unavailable"]), 3)
        self.assertLessEqual(opened.call_count, 12)
        for hit in result["passages"]:
            self.assertLessEqual(len(hit["text"]), 980)
            self.assertIn("fresh", hit["text"])
            self.assertNotEqual(hit["physical_page"], 1)
            self.assertEqual(hit["evidence_state"], "candidate")

    def test_empty_and_too_many(self):
        with patch.object(comparison, "_ranked", return_value=([], None)):
            self.assertEqual(comparison.compare_evidence(None, "指标", ["甲", "乙"])["missing_studies"], [1, 2])
        with self.assertRaises(ValueError):
            comparison.compare_evidence(None, "指标", ["文献"] * 7)

    def test_unavailable_ranker_preserves_candidates_with_warning(self):
        with patch.object(comparison.retrieval, "search", return_value={}), patch.object(
                comparison.batch, "_candidates", return_value=[paper("a", 1)]), patch.object(
                comparison.research, "rerank_scores", side_effect=OSError):
            papers, warning = comparison._ranked(None, ["s"], "study", False)
        self.assertEqual(papers[0]["document_id"], "a")
        self.assertIn("unavailable", warning)


def event(**payload):
    return json.dumps(dict(type="item.completed", item=dict(type="mcp_tool_call", server="easyrag",
        tool="easyrag_search", status="completed", result={"structured_content": payload})))


def finding(label, value=""):
    return dict(field=label, group="sample", unit="mm", status="已定位" if value else "待核",
                value=value, proof={"document_id": "d", "file_sha256": "s", "source": "library"})


class RecoveryTest(unittest.TestCase):
    def test_workspace_reopens_pdf_after_retry(self):
        from easyrag.index import Index
        from easyrag.onboarding import example_pdf

        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "papers"
            folder.mkdir()
            original = folder / "linden.pdf"
            original.write_bytes(example_pdf(1))
            index = Index(Path(tmp) / "index")
            index.add_source("papers", "folder", str(folder))
            index.refresh("papers", pdf_parser="pdfium")
            with index.connect() as db:
                eid = db.execute("SELECT id FROM evidence WHERE page=2").fetchone()[0]
            witness = dict(excerpt="The delayed recall score in the Linden study was 37 percent",
                           metric_label="score", group_label="Linden")
            first = dict(field="score", group="Linden", value="37", unit="percent", note="",
                         measurement=witness, reference=dict(kind="quote", evidence_id=eid))
            gap = dict(first, field="age", value="", measurement=None, reference=None)
            project = dict(name="test", scope=["papers"], questions=[])

            def run(cmd, **kwargs):
                output = Path(cmd[cmd.index("-o") + 1])
                if process.call_count == 1:
                    rows = [first, gap]
                else:
                    self.assertNotIn('\"score\"', (output.parent / "AGENTS.md").read_text("utf8"))
                    original.write_bytes(example_pdf(2))
                    rows = [gap]
                output.write_text(json.dumps(dict(summary="37 [[1]]", findings=rows)), "utf8")
                return CompletedProcess(cmd, 0, event(documents=[{}]), "")

            with patch.object(workspace_agent.subprocess, "run", side_effect=run) as process:
                outcome = workspace_agent.ask(index, project, "score and age", codex="codex")
            self.assertEqual(outcome["attempts"][0]["located"], 1)
            self.assertEqual(outcome["findings"][0]["value"], "")
            self.assertNotIn("37", outcome["summary"])

    def test_states(self):
        for line, expected in [("", "no_lookup"), (event(documents=[]), "no_hit"),
                 (event(original_page={"status": "unavailable"}), "unavailable"),
                 (event(documents=[{}]), "lookup")]:
            self.assertEqual(workspace_agent._lookup_state(line), expected)

    def test_no_identifier_is_a_gap_not_an_exception(self):
        from easyrag.workspace import check_findings
        item = dict(field="height", group="plot", value="30", unit="cm", note="",
                    reference=dict(kind="quote", evidence_id=None))
        outcome = check_findings(None, [], dict(summary="", findings=[item]))
        self.assertEqual(outcome["findings"][0]["value"], "")
        self.assertIn("缺少引文编号", outcome["findings"][0]["note"])

    def test_prose_after_number_does_not_relax_numeric_boundaries(self):
        from easyrag.measurements import quote_contains
        self.assertTrue(quote_contains("The result was 37", "Day 7\nThe result was 37."))
        for token, quote in [("37", "-37"), ("37", "1.37"), ("37", "137"), ("37", "37.2")]:
            self.assertFalse(quote_contains(token, quote))

    def run_recovery(self, later):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "out.json"
            def call(command, **kwargs):
                if process.call_count == 1:
                    rows = [finding("confirmed", "17"), finding("missing")]
                else:
                    prompt = (root / "AGENTS.md").read_text("utf8")
                    self.assertIn("missing", prompt)
                    self.assertNotIn("confirmed", prompt)
                    if later is None:
                        raise TimeoutExpired(command, 1)
                    rows = later
                output.write_text(json.dumps(dict(summary="invented 888", findings=rows)), "utf8")
                return CompletedProcess(command, 0, event(documents=[{}]), "")
            with patch.object(workspace_agent.subprocess, "run", side_effect=call) as process:
                return workspace_agent._run_question(["codex"], root, {}, output, lambda x: x)

    def test_retry_keeps_verified_and_never_reuses_old_summary(self):
        out = self.run_recovery([finding("missing", "35"), finding("stray", "1")])
        self.assertEqual([r["value"] for r in out["findings"]], ["17", "35"])
        self.assertNotIn("888", out["summary"])
        self.assertEqual(out["attempts"][0]["status"], "partial")

    def test_timeout_keeps_first(self):
        out = self.run_recovery(None)
        self.assertEqual(out["findings"][0]["value"], "17")
        self.assertEqual(out["attempts"][1]["status"], "timeout")

    def test_conflict_survives_refresh(self):
        out = self.run_recovery([finding("confirmed", "18")])
        with patch.object(evidence_state, "current_proof", return_value=True):
            evidence_state.refresh_saved(None, out)
        self.assertEqual([r["value"] for r in out["findings"] if r["evidence_state"] == "conflict"],
                         ["17", "18"])
