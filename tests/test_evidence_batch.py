import asyncio
from contextlib import contextmanager
import os
import unittest
from unittest.mock import Mock, patch

from mcp.server.fastmcp.exceptions import ToolError

from easyrag import evidence_batch as batch
from easyrag.server import create_server


def paper(doc="d", page=2):
    return {"document_id": doc, "title": "Study", "evidence": [
        {"source": "public", "quote": "old 90% value", "locator": {
            "physical_page": page, "path": "paper.pdf", "file_sha256": "abc"}}]}


def page(text):
    return {"status": "opened", "physical_page": 2, "file_sha256": "abc", "text": text}


class EvidenceBatchTests(unittest.TestCase):
    def test_field_coverage_is_literal_and_keeps_each_location(self):
        parts = [{"document_id": "a", "file_sha256": "sha", "page": 3,
                  "text": "对照组 10%，处理组 20%。", "same_page_context": "在夏季进行。",
                  "adjacent_context": [{"page": 4, "text": "冬季的记录。"}]}]
        review = batch._review_context("处理与对照", ["10%", "冬季", "春季"], parts, {})
        self.assertEqual([f["status"] for f in review["field_coverage"]],
                         ["literal_match_only", "literal_match_only", "not_found"])
        self.assertEqual(review["field_coverage"][1]["locations"], [{"document_id": "a", "page": 4}])
        self.assertNotIn("comparison_candidates", review)

    def test_comparison_is_a_review_candidate_not_verified_fact(self):
        parts = [{"document_id": "a", "file_sha256": "sha", "page": 3,
                  "text": "与对照组相比，处理组土壤碳显著提高。"}]
        result = batch._review_context("比较土壤碳", [], parts, {})
        self.assertEqual(result["comparison_candidates"][0]["status"], "requires_pairing_review")
        self.assertNotIn("value", result["comparison_candidates"][0])

    def test_cross_page_candidate_requires_adjacent_same_version_and_incomplete_sentence(self):
        part = {"document_id": "a", "file_sha256": "sha", "page": 3,
                "text": "测量结果", "adjacent_context": [{"page": 4, "text": "实验组较对照组显著提高。"}]}
        pages = {("a", "sha"): ("src", {3: "在所有测量项目中，发现土壤含水量的"})}
        result = batch._review_context("土壤含水量", [], [part], pages)
        self.assertEqual(result["possible_continuations"][0]["pages"], [3, 4])
        self.assertEqual(result["possible_continuations"][0]["status"], "possible_continuation_review_layout")
        pages[("a", "sha")][1][3] += "。"
        self.assertNotIn("possible_continuations", batch._review_context("土壤含水量", [], [part], pages))
        self.assertNotIn("possible_continuations", batch._review_context("土壤含水量", [], [part], {}))

    def test_page_end_requires_both_unfinished_text_and_question_relevance(self):
        text = "前文。稀释曲线随测序数量增加趋于平坦，说明本"
        self.assertTrue(batch._relevant_page_end("稀释曲线和测序数量有什么结论", text))
        self.assertFalse(batch._relevant_page_end("稀释曲线和测序数量有什么结论", text + "。"))
        self.assertFalse(batch._relevant_page_end("土壤温度和植物生长", text))

    def test_automatic_retry_keeps_missing_identifier_and_original_conditions(self):
        question = "请问 Armstrong 2016 夏季对照组叶片生长是多少"
        item = {"handoff": {"missing_anchors": ["Armstrong", "2016"]}}
        hint = batch._automatic_retry(question, item)
        for term in ("Armstrong", "2016", "夏季", "对照组", "叶片生长"):
            self.assertIn(term, hint)
        self.assertNotIn("请问", hint)
        self.assertEqual(batch._automatic_retry(question, {"handoff": {}}), "")

    def test_adjacent_context_requires_same_version_and_page(self):
        before = {"status": "opened", "physical_page": 1, "file_sha256": "abc", "text": "prior page"}
        changed = {"status": "opened", "physical_page": 3, "file_sha256": "changed", "text": "wrong version"}
        with patch.object(batch.research, "open_lookup_page", side_effect=[before, changed]):
            context = batch._adjacent_context(Mock(), paper(), "trees", {})
        self.assertEqual(context, [{"page": 1, "text": "prior page"}])

    def test_automatic_retry_runs_once_and_keeps_source_scope(self):
        from contextlib import nullcontext
        index = Mock(connect=lambda: nullcontext(None))
        question = "请问 ABC 对照组树木覆盖率是多少"
        def search(index, query, **kwargs):
            self.assertEqual(kwargs["sources"], ["public"])
            return {"documents": [paper()]}
        with patch.object(batch.semantic, "vector_state", return_value=("qwen",)), \
                patch.object(batch.retrieval, "_embed_questions", return_value=[b"v"]) as embed, \
                patch.object(batch.retrieval, "search", side_effect=search) as lookup, \
                patch.object(batch.research, "start_reranker"), \
                patch.object(batch.research, "rerank_scores", return_value=[.8]), \
                patch.object(batch.research, "open_lookup_page", return_value=page("trees 7%")):
            result = batch.extract_evidence(index, [question], sources=["public"])
        self.assertEqual(lookup.call_count, 2)
        self.assertEqual(embed.call_count, 2)
        self.assertIn("ABC", lookup.call_args_list[1].args[1])
        self.assertEqual(result["items"][0]["retry"], "no_improvement")

    def test_handoff_distinguishes_access_and_unsupported_from_no_hits(self):
        empty = {"passages": []}
        self.assertEqual(batch.fallback.route(empty)["status"], "NOT_FOUND")
        self.assertEqual(batch.fallback.route(empty, has_hits=True)["action"], "search_native_locations")
        stale = {**empty, "unavailable_pages": 1}
        self.assertEqual(batch.fallback.route(stale)["action"], "check_source_access_and_version")
        model = Mock()
        result = batch.fallback.draft(model, "trees", ["height"], {**empty, "handoff": batch.fallback.route(empty)})
        self.assertEqual(result[0]["status"], "NOT_FOUND")
        model._ask.assert_not_called()

    def test_handoff_conflicts_take_priority_over_other_gaps(self):
        item = {"passages": [{"text": "trees 5%", "check_tables": True}]}
        self.assertEqual(batch.fallback.route(item)["action"], "check_headers_and_notes")
        item["unconfirmed_conditions"] = ["dry"]
        self.assertEqual(batch.fallback.route(item)["action"], "trace_missing_conditions")
        item["separate_conditions"] = True
        self.assertEqual(batch.fallback.route(item)["action"], "separate_groups_and_periods")
        for change in ({"possible_value_conflict": True},
                       {"passages": [{"table_prose_conflicts": ["conflict"]}]}):
            hint = batch.fallback.route({**item, **change})
            self.assertEqual(hint["status"], "CONFLICT")
            self.assertNotIn("passages", hint)

    def test_local_draft_rejects_duplicate_or_invalid_citations(self):
        model = Mock()
        fact = batch.fallback.Fact
        model._ask.return_value = batch.fallback.Draft(facts=[
            fact(slot=i, value="7%", source=j, quote="cover: 7%")
            for i, j in [(1, 1), (2, 0), (3, 1), (3, 1), (4, 1)]])
        item = {"passages": [{"text": "cover: 7%"}], "next": "review"}
        item["handoff"] = batch.fallback.route(item)
        self.assertNotEqual(item["handoff"]["status"], "VERIFIED")
        fields = batch.fallback.draft(model, "trees", ["cover", "x", "y", "height", "z"], item)
        self.assertEqual([x["status"] for x in fields],
                         ["VERIFIED", "PARTIAL", "AMBIGUOUS", "AMBIGUOUS", "PARTIAL"])
        self.assertEqual(fields[0]["scope"], "literal_pair")
        for i in (1, 2, 4):
            self.assertNotIn("value", fields[i])
        for text in ("old cover: 7%", "cover: 7% to 10%", "cover: 7% ± 2%", "cover: 8%"):
            item["passages"][0]["text"] = text
            result = batch.fallback.draft(model, "trees", ["cover"], item)
            self.assertNotEqual(result[0]["status"], "VERIFIED")

    def test_backend_failure_does_not_stall_following_questions(self):
        model = Mock()
        model._ask.side_effect = [ValueError("malformed"), batch.fallback.Draft(facts=[]),
                                  RuntimeError("memory")]
        item = {"passages": [{"text": "cover: 7%"}], "next": "review"}
        item["handoff"] = batch.fallback.route(item)
        empty = {"passages": [], "handoff": {"status": "NOT_FOUND"}}
        rows = batch.fallback.draft_batch(model, ["trees"] * 5, [["cover"]] * 5, [item] * 4 + [empty])
        self.assertEqual(model._ask.call_count, 3)
        self.assertEqual([r[0]["status"] for r in rows],
                         ["PARTIAL", "PARTIAL", "UNSUPPORTED", "UNSUPPORTED", "NOT_FOUND"])
        self.assertEqual(rows[2][0]["reason"], "local_model_unavailable")
        self.assertEqual(item["passages"][0]["text"], "cover: 7%")
        with self.assertRaises(ValueError):
            batch.fallback.draft_batch(model, ["trees"], [], [item])

    def test_independent_retry_does_not_drop_conflicting_sources(self):
        item = {"passages": [{"text": "Related study on tree cover", "title": "Wetlands"}],
                "position": 2, "next": "review"}
        question = "调查 FVC 变化"
        item["handoff"] = batch.fallback.route(item, question=question)
        self.assertEqual(item["handoff"]["missing_anchors"], ["FVC"])
        model = Mock()
        self.assertNotIn("value", batch.fallback.draft(model, question, ["FVC"], item)[0])
        model._ask.assert_not_called()
        packet = batch.fallback.agent_packet(item)
        self.assertEqual((packet["position"], packet["omitted_passages"], packet["passages"]), (2, 1, []))
        self.assertEqual(len(item["passages"]), 1)
        item["possible_value_conflict"] = True
        item["handoff"] = batch.fallback.route(item, question=question)
        self.assertIs(batch.fallback.agent_packet(item), item)
        del item["possible_value_conflict"]
        item["passages"][0]["same_page_context"] = "FVC 12%"
        self.assertNotIn("missing_anchors", batch.fallback.route(item, question=question))

    def test_mcp_compact_is_optional_and_preserves_position(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from easyrag.index import Index
        item = {"passages": [{"text": "weak"}], "position": 4,
                "handoff": {"action": "retry_independent_search"}}
        with TemporaryDirectory() as tmp, patch.object(batch.BatchJobs, "run", return_value={"items": [item]}):
            server = create_server(Index(Path(tmp)))
            for compact in (True, False):
                args = {"queries": ["trees"], "compact": compact}
                _, response = asyncio.run(server.call_tool("easyrag_extract_evidence", args))
                result = response["items"][0]
                self.assertEqual(result["position"], 4)
                self.assertEqual(bool(result["passages"]), not compact)

    def test_numeric_boundaries_and_unit(self):
        for s in ["18%", "0.8%", "8.5%", "−8%", "-8%", "8 kg"]:
            self.assertFalse(batch._contains(s, "8%"))
        self.assertTrue(batch._contains("UP,8%", "8%"))
        self.assertFalse(batch._contains("seedling", "seed"))
        self.assertTrue(batch._contains("height 8 cm", "8 cm"))

    def test_original_window(self):
        t = "intro " * 220 + "oak cover declined by 18% compared with the controls. " + "more " * 200
        value = batch._excerpt(t, "oak cover declined by 90%", "oak cover", ["18%"])
        self.assertIn("18%", value)
        self.assertNotIn("90%", value)
        self.assertLess(len(value), 750)

    def test_unavailable_and_duplicate_pdf(self):
        with patch.object(batch.research, "rerank_scores", return_value=[.8, .7]), \
                patch.object(batch.research, "open_lookup_page", side_effect=[
                    {"status": "source_changed"}, page("ash trees, 7%")]) as opened:
            result = {"documents": [paper(), paper("duplicate")]}
            out = batch._select(None, "trees", ["8%"], result, 2, {})
            self.assertEqual(opened.call_count, 2)
            self.assertEqual(out["next"], "refine")
            self.assertEqual(out["passages"][0]["missing"], ["8%"])
            self.assertEqual(out["unavailable_pages"], 1)

    def test_matching_markers_stop_after_one_original(self):
        with patch.object(batch.research, "rerank_scores", return_value=[.8, .7]), \
                patch.object(batch.research, "open_lookup_page", return_value=page("ash trees, 7%")) as opened:
            result = {"documents": [paper(), paper("other", 3)]}
            out = batch._select(None, "trees", ["ash", "7%"], result, 2, {})
            self.assertEqual(opened.call_count, 1)
            self.assertEqual(out["next"], "review")
            self.assertNotIn("90%", str(out))

    def test_batch_deduplicates_and_keeps_scope(self):
        @contextmanager
        def connect():
            yield None
        index = Mock(connect=connect)
        with patch.object(batch.semantic, "vector_state", return_value=("qwen",)), \
                patch.object(batch.retrieval, "_embed_questions", return_value=[b"v", b"w"]) as embed, \
                patch.object(batch.retrieval, "search", return_value={"documents": [paper()]}) as search, \
                patch.object(batch.research, "start_reranker"), \
                patch.object(batch.research, "rerank_scores", return_value=[.8]) as rank, \
                patch.object(batch.research, "open_lookup_page", return_value=page("trees 7%")) as opened:
            out = batch.extract_evidence(index, ["ash", " ash ", "trees"], sources=["public"])
            embed.assert_called_once_with(index, ("qwen",), ["ash", "trees"])
            self.assertEqual(search.call_count, 2)
            self.assertEqual(rank.call_count, 2)
            self.assertEqual(opened.call_count, 1)
            self.assertEqual(len(out["items"]), 3)
            self.assertTrue(all("action" in it["handoff"] for it in out["items"]))
            for call in search.call_args_list:
                self.assertEqual(call.kwargs["sources"], ["public"])
                self.assertEqual(call.kwargs["profile"], "hybrid")

    def test_retry_only_gaps_and_keep_original_constraints(self):
        from contextlib import nullcontext
        index = Mock(connect=lambda: nullcontext(None))
        published = []
        def search(index, query, **kwargs):
            self.assertEqual(kwargs["sources"], ["public"])
            return {"documents": [paper()] if query == "trees" else []}

        with patch.object(batch.semantic, "vector_state", return_value=("qwen",)), \
                patch.object(batch.retrieval, "_embed_questions", return_value=[b"v"]) as embed, \
                patch.object(batch.retrieval, "search", side_effect=search) as lookup, \
                patch.object(batch.research, "start_reranker"), \
                patch.object(batch.research, "rerank_scores", return_value=[.8]), \
                patch.object(batch.research, "open_lookup_page", return_value=page("trees 7%")):
            result = batch.extract_evidence(
                index, ["林木", "林木", "林木", "trees", "unused"],
                required=[["trees"], ["birds"], ["trees"], [], []],
                retry_queries=["trees", "trees", "", "waste", " Unused "],
                sources=["public"], publish=lambda pos, item: published.append(pos))
            self.assertEqual(lookup.call_count, 3)
            self.assertEqual(embed.call_count, 1)
            self.assertEqual(sorted(published), list(range(5)))
            rows = result["items"]
            self.assertEqual(rows[0]["retry"], "review")
            self.assertEqual(rows[1]["retry"], "no_improvement")
            self.assertEqual(rows[1]["passages"], [])
            for row in rows[2:]:
                self.assertNotIn("retry", row)

    def test_retry_shared_embedding_and_offline_recovery(self):
        from contextlib import nullcontext
        index = Mock(connect=lambda: nullcontext(None))
        with patch.object(batch.semantic, "vector_state", return_value=("qwen",)), \
                patch.object(batch.retrieval, "_embed_questions") as embed, \
                patch.object(batch.retrieval, "search", return_value={"documents": []}) as lookup, \
                patch.object(batch.research, "start_reranker"):
            for failure in (True, False):
                embed.side_effect = [[b"a", b"b"], batch.semantic.BackendUnavailable() if failure else [b"c"]]
                result = batch.extract_evidence(index, ["oak", "ash"], retry_queries=["trees", " trees "])
                self.assertEqual(embed.call_args.args[-1], ["trees"])
                self.assertEqual(lookup.call_count, 2 if failure else 3)
                lookup.reset_mock()
                for row in result["items"]:
                    self.assertEqual(row["retry"], "unavailable" if failure else "no_improvement")
                    self.assertEqual(row["handoff"]["status"], "NOT_FOUND")

    def test_retry_header_match_is_a_locator_only(self):
        question = "调查 ABC 的树木覆盖率"
        content = "ABC archive (private contact)" + " intro" * 190 + " The trees had 7% cover on this site."
        with patch.object(batch.research, "rerank_scores", return_value=[.8]), \
                patch.object(batch.research, "open_lookup_page", return_value=page(content)):
            out = batch._select(None, question, ["7%"], {"documents": [paper()]}, 1, {},
                                search_terms="trees cover")
        part = out["passages"][0]
        self.assertEqual(part["header_matches"], ["ABC"])
        self.assertNotIn("private", str(part))
        self.assertNotIn("ABC", part["text"])
        self.assertEqual(batch.fallback.route(out, question=question)["status"], "PARTIAL")
        self.assertFalse(batch.fallback.matching_anchors(["ABC"], "ABC1"))
        self.assertFalse(batch.fallback.matching_anchors(["2040"], "12040"))

    def test_retry_uses_same_original_page_without_joining_quotes(self):
        terms = {"seedling", "oak", "cover"}
        header = dict(page=4, document_id="a", file_sha256="sha", path="doc.pdf",
                      token_text="seedling oak", quote="Seedling oak")
        value = {**header, "token_text": "cover", "quote": "Cover was 8%."}
        result = batch._retry_pages(terms, [header, value])
        self.assertEqual(result[("sha", 4)][1]["quote"], "Cover was 8%.")
        for changed in ({"page": 5}, {"file_sha256": "new"}, {"document_id": "b"}):
            self.assertEqual(batch._retry_pages(terms, [header, {**value, **changed}]), {})
        refs = {**value, "quote": "Studies doi:10.1234/abc and doi:10.2345/xyz"}
        self.assertEqual(batch._retry_pages(terms, [header, refs]), {})
        self.assertFalse(batch.fallback.reference_excerpt("10.1234/abc and 10.2345/xyz gave 7%"))

    def test_retry_never_dismisses_conflicts_or_disconnected_sources(self):
        first = {"handoff": {"action": "retry_alternate_terms"}}
        conflict = {"handoff": {"status": "CONFLICT", "action": "compare_both_sources_and_units"}}
        self.assertFalse(batch._needs_retry(conflict))
        self.assertFalse(batch._needs_retry({**first, "unavailable_pages": 1}))
        self.assertEqual(batch._after_retry(first, conflict)["retry"], "conflict")
        for bad in ([], ["x", "y"], ["x" * 601], ["???"]):
            with self.assertRaises(ValueError):
                batch.extract_evidence(None, ["oak"], retry_queries=bad)

    def test_related_phase_requires_fresh_same_source_and_version(self):
        import sqlite3
        from contextlib import nullcontext
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("create table documents (id, source, file_sha256)")
        db.execute("insert into documents values ('d','public','abc')")
        db.execute("create table evidence (document_id, page, ordinal, quote)")
        db.execute("insert into evidence values ('d',1,1,'Construction period soil erosion 90%')")
        db.execute("insert into evidence values ('d',3,2,'AS and MS soil erosion increased 12%')")
        index = Mock(connect=lambda: nullcontext(db))
        other, labels, _ = batch._related(index, paper(), "AS MS soil erosion", {"construction"}, {})
        self.assertEqual(labels, {"construction"})
        self.assertEqual(other["evidence"][0]["locator"]["physical_page"], 1)
        result = {"documents": [paper()]}
        first = page("During the operating period soil erosion increased by 7%.")
        second = dict(page("Construction period soil erosion increased by 9%."), physical_page=1)
        with patch.object(batch.research, "rerank_scores", return_value=[.8]), \
                patch.object(batch.research, "open_lookup_page", side_effect=[first, second]):
            out = batch._select(index, "soil erosion", [], result, 2, {})
        self.assertTrue(out["separate_conditions"])
        self.assertEqual([p["conditions"] for p in out["passages"]], [["operation"], ["construction"]])
        self.assertNotIn("90%", str(out))
        with patch.object(batch.research, "rerank_scores", return_value=[.8]), \
                patch.object(batch.research, "open_lookup_page", side_effect=[first, second]):
            out = batch._select(index, "construction soil erosion", [], result, 1, {})
        self.assertEqual([p["page"] for p in out["passages"]], [1])
        with patch.object(batch.research, "rerank_scores", return_value=[.8]), \
                patch.object(batch.research, "open_lookup_page", side_effect=[first, {"status": "source_changed"}]):
            out = batch._select(index, "construction soil erosion", [], result, 2, {})
        self.assertEqual(out["next"], "refine")
        self.assertTrue(out["passages"][0]["other_condition"])
        self.assertNotIn("90%", str(out))
        db.execute("insert into evidence values ('d',4,3,?)", ("AS MS productivity 12% " * 30,))
        db.execute("insert into evidence values ('d',5,5,'AS was 4% cooler than MS, explaining productivity.')")
        db.execute("insert into evidence values ('d',6,4,'AS increased by 30% in productivity vs MS.')")
        other, _, _ = batch._related(index, paper(), "AS MS productivity", set(), {})
        self.assertEqual(other["evidence"][0]["locator"]["physical_page"], 6)
        db.commit()
        for field in ("source", "file_sha256"):
            with db:
                db.execute(f"update documents set {field}='other'")
                self.assertIsNone(batch._related(index, paper(), "soil erosion", {"construction"}, {}))
                db.rollback()

    def test_numerical_seeds_scoped_bounded_and_deduplicated(self):
        from contextlib import nullcontext
        db = Mock()
        index = Mock(connect=lambda: nullcontext(db))
        seed = {"id": "k", "document_id": "doc", "quote": "forest growth summer increased by 42%",
                "token_text": "forest growth summer", "file_sha256": "abc", "path": "x.pdf"}
        seeds = [dict(seed, page=i) for i in [None, 1, 1, 2, 3, 4]]
        db.execute.return_value.fetchone.return_value = {**seed, "source": "other", "title": "Trees"}
        q = "forest growth summer"
        self.assertEqual([], batch._numerical_hits(index, q, seeds, ("public",)))
        db.execute.reset_mock()
        with patch.object(batch, "evidence_result", return_value=paper()["evidence"][0]):
            docs = batch._numerical_hits(index, q, seeds, ("other",))
        self.assertEqual(len(docs), 3)
        self.assertEqual([arg.args[1][-1] for arg in db.execute.call_args_list], [1, 2, 3])
        self.assertEqual(docs[0]["_coverage"], 1)
        self.assertFalse(batch._numerical_hits(index, "forest", seeds, ()))

    def test_group_identifiers_are_not_case_insensitive_words(self):
        codes = batch.conditions.group_codes("spring change in AS vs MS")
        self.assertTrue(batch.conditions.has_groups("MS was 10% below AS", codes))
        self.assertFalse(batch.conditions.has_groups("as observed in MS", codes))
        self.assertFalse(batch.conditions.group_codes("MS alone"))
        self.assertEqual(batch.conditions.cues("建设前后"), {"before", "after"})
        self.assertEqual(batch.conditions.cues("白天温度"), {"day"})

    def test_condition_scope_and_period(self):
        def tagged(text, sha="a", title="report_2023_02"):
            return {"text": text, "file_sha256": sha, "title": title}
        def analyze(query, *parts):
            item = {"passages": list(parts), "next": "review"}
            batch.conditions.annotate(item, query)
            return item
        out = analyze("夏季", tagged("春季升高5%，夏季降低4%。"))
        self.assertTrue(out["separate_conditions"])
        self.assertEqual(out["next"], "review")
        self.assertNotIn("separate_conditions",
                         analyze("rain", tagged("wet season 5%"), tagged("dry season 6%", "b")))
        out = analyze("运行期", tagged("施工期增加3%"))
        self.assertEqual(out["unconfirmed_conditions"], ["operation"])
        self.assertEqual(out["next"], "refine")
        self.assertEqual(batch.conditions.cues("post-construction"), {"after"})
        query = "2023年2月本月发电量"
        p = tagged("本月总发电量为10万千瓦时，累计发电量为30万千瓦时")
        out = analyze(query, p, tagged("本月总发电量为11万千瓦时"))
        self.assertTrue(out["possible_value_conflict"])
        for other in [tagged("累计总发电量为11万千瓦时"), tagged("本月总发电量为11亿千瓦时"),
                      tagged("本月总发电量为10.0万千瓦时"), tagged("本月总发电量为11万千瓦时", "b")]:
            self.assertNotIn("possible_value_conflict", analyze(query, p, other))
        out = analyze(query, tagged("本月发电量为10万千瓦时", title="report_2023_12"))
        self.assertTrue(out["passages"][0]["period_mismatch"])
        self.assertEqual(out["next"], "refine")

    def test_scope_guard(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from easyrag.index import Index
        with TemporaryDirectory() as tmp, patch.dict(os.environ, EASYRAG_WORKSPACE_SOURCES='["public"]'):
            server = create_server(Index(Path(tmp)))
            with self.assertRaises(ToolError):
                asyncio.run(server.call_tool("easyrag_extract_evidence",
                                             {"queries": ["ash"], "sources": ["private"]}))

    def test_invalid_and_missing_input(self):
        for q, m in [([], None), ([""], None), (["x"], []), (["x"], [[""]]), (["x"] * 13, None)]:
            with self.assertRaises(ValueError):
                batch.extract_evidence(None, q, m)

    def test_slow_batch_resume_and_scope(self):
        from threading import Event
        from contextlib import nullcontext
        stop = Event()
        doc = Mock()
        doc.execute.return_value.fetchone.return_value = {"source": "x", "file_sha256": "abc"}
        idx = Mock(connect=lambda: nullcontext(doc))
        jobs = batch.BatchJobs(idx)
        self.addCleanup(jobs.close)
        self.addCleanup(stop.set)

        def delay(*args):
            stop.wait(3)
            return {"items": [{"passages": [{"document_id": "a", "file_sha256": "abc"}]}]}

        with patch.object(batch, "extract_evidence", side_effect=delay) as fn:
            pending = jobs.run(["x"], None, ["x"], 2, timeout=0)
            self.assertEqual(pending["status"], "pending")
            self.assertEqual(pending, jobs.run(["x"], None, ["x"], 2, timeout=0))
            with self.assertRaises(ValueError):
                jobs.run([], None, ["forbidden"], 2, pending["job_id"])
            stop.set()
            with patch.object(batch, "source_state", return_value="same_version"):
                res = jobs.run([], None, ["x"], 2, pending["job_id"])
            self.assertEqual(res["items"][0]["passages"], [{"document_id": "a"}])
            fn.assert_called_once()
            with self.assertRaises(ValueError):
                jobs.run([], None, ["x"], 2, pending["job_id"])

    def test_source_replaced_while_pending(self):
        from concurrent.futures import Future
        from contextlib import nullcontext
        db = Mock()
        db.execute.return_value.fetchone.return_value = {"source": "x", "file_sha256": "changed"}
        jobs = batch.BatchJobs(Mock(connect=lambda: nullcontext(db)))
        self.addCleanup(jobs.close)
        ready = Future()
        ready.set_result({"items": [{"passages": [{"document_id": "a", "file_sha256": "abc"}]}]})
        jobs.jobs["token"] = ((("x",), None, ("x",), 2), ready)
        with self.assertRaisesRegex(ValueError, "changed"):
            jobs.run([], None, ["x"], 2, "token")

    def test_mcp_bounds(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from easyrag.index import Index
        with TemporaryDirectory() as tmp:
            server = create_server(Index(Path(tmp)))
            with self.assertRaises(ToolError):
                asyncio.run(server.call_tool("easyrag_extract_evidence", {"queries": ["a"], "limit": 8}))

    def test_fast_stream_finishes_in_one_call(self):
        from contextlib import nullcontext
        from time import sleep
        jobs = batch.BatchJobs(Mock(connect=lambda: nullcontext(Mock())))
        self.addCleanup(jobs.close)

        def produce(*args, publish):
            items = [{"passages": [], "next": "refine"} for _ in range(3)]
            for pos in (1, 0, 2):
                if pos == 2:
                    sleep(.03)
                publish(pos, items[pos])
            return {"items": items}

        with patch.object(batch, "extract_evidence", side_effect=produce):
            out = jobs.run(["a", "b", "c"], None, [], 2, stream=True, timeout=1)
        self.assertEqual(out["status"], "complete")
        self.assertEqual([i["position"] for i in out["items"]], [2, 1, 3])
        self.assertFalse(jobs.jobs)

    def test_partial_batches_keep_position_and_do_not_replay(self):
        from threading import Event
        from contextlib import nullcontext
        jobs = batch.BatchJobs(Mock(connect=lambda: nullcontext(Mock())))
        finish = Event()
        self.addCleanup(jobs.close)
        self.addCleanup(finish.set)

        def produce(*args, publish):
            items = [{"passages": [], "next": "refine"} for _ in range(3)]
            publish(2, items[2])
            publish(0, items[0])
            finish.wait(3)
            publish(1, items[1])
            return {"items": items}

        with patch.object(batch, "extract_evidence", side_effect=produce) as fn:
            first = jobs.run(["x", "y", "z"], None, ["x"], 2, stream=True, timeout=1)
            self.assertEqual(first["status"], "partial")
            self.assertEqual([i["position"] for i in first["items"]], [3, 1])
            token = first["job_id"]
            with self.assertRaises(ValueError):
                jobs.run([], None, ["y"], 2, token)
            finish.set()
            final = jobs.run([], None, ["x"], 2, token)
            self.assertEqual(final["status"], "complete")
            self.assertEqual([i["position"] for i in final["items"]], [2])
            fn.assert_called_once()
            with self.assertRaises(ValueError):
                jobs.run([], None, ["x"], 2, token)

    def test_supplement_is_distinct_and_relevant(self):
        text = "Lake productivity increased by 34%. Tree density declined by 50%. Lake productivity fell by 3.2% during drought."
        extra = batch._supplement(text, "Lake productivity increased by 34%.", "lake productivity", [])
        self.assertEqual(extra, "Lake productivity fell by 3.2% during drought.")
        self.assertIsNone(batch._supplement(text, text, "lake productivity", []))

    def test_preload_requires_managed_endpoint_and_identical_digest(self):
        from easyrag.agent_tools import _preload_embedding
        state = {"path": "chosen", "fingerprint": "known", "settings": '{"endpoint":"http://127.0.0.1:11999"}'}
        with patch.dict(os.environ, {"EASYRAG_MANAGED_OLLAMA_URL": "http://127.0.0.1:11637",
                                     "EASYRAG_OLLAMA_MODELS": "local"}), \
                patch.object(batch.semantic, "_ollama_digest", return_value="wrong") as digest, \
                patch.object(batch.semantic, "_encode_ollama") as send:
            _preload_embedding(state)
            digest.assert_not_called()
            os.environ["EASYRAG_MANAGED_OLLAMA_URL"] = "http://127.0.0.1:11999"
            with self.assertRaises(ValueError):
                _preload_embedding(state)
            send.assert_not_called()
            digest.return_value = "known"
            _preload_embedding(state)
            send.assert_called_once_with("http://127.0.0.1:11999", "chosen", ["warmup"])

    def test_catalog_uses_existing_listener_and_validates_loopback(self):
        url = "http://127.0.0.1:11637"
        with patch.dict(os.environ, {"EASYRAG_MANAGED_OLLAMA_URL": url, "EASYRAG_OLLAMA_MODELS": "local"}), \
                patch.object(batch.semantic.socket, "create_connection") as connect, \
                patch.object(batch.semantic.subprocess, "Popen") as start, \
                patch.object(batch.semantic, "_request", return_value={"models": []}) as request:
            self.assertEqual(batch.semantic._model_catalog(url), {"models": []})
            request.assert_called_once_with(url, "/api/tags")
            start.assert_not_called()
            with self.assertRaises(ValueError):
                batch.semantic._listening("http://example.org")
            connect.assert_called_once()

    def test_resident_can_register_tools_while_loading(self):
        from threading import Event
        from easyrag import agent_tools
        ready, finish = Event(), Event()

        def load(index, sources):
            ready.set()
            finish.wait(3)
            return sources

        with patch.object(agent_tools, "prepare_resident", side_effect=load):
            future = agent_tools.start_resident(None, ["public"])
            try:
                self.assertTrue(ready.wait(1))
                self.assertFalse(future.done())
            finally:
                finish.set()
            self.assertEqual(future.result(timeout=2), ("public",))

    def test_resident_host_rejects_missing_credentials(self):
        from easyrag.agent_tools import AgentTools, READ_TOOLS
        self.assertIn("easyrag_extract_evidence", READ_TOOLS)
        for token in (None, "", "short", "?" * 32):
            with self.assertRaises(ValueError):
                AgentTools.from_server("test", Mock(), READ_TOOLS).start(port=8744, token=token)

    def test_resident_retries_after_low_memory(self):
        from easyrag.fast_index import ResidentIndex
        from contextlib import nullcontext
        cache = ResidentIndex(None)
        cache.generation = Mock(return_value=1)
        index = Mock(connect=lambda: nullcontext(Mock(generation=1)))
        cache._load = Mock(side_effect=[None, Mock(generation=1, sources=())])
        with patch("easyrag.fast_index.monotonic", return_value=5):
            self.assertFalse(cache.warm(index))
            self.assertFalse(cache.warm(index))
        with patch("easyrag.fast_index.monotonic", return_value=70):
            self.assertTrue(cache.warm(index))
            self.assertTrue(cache.warm(index))
        self.assertEqual(cache._load.call_count, 2)

    def test_last_items_do_not_force_an_empty_poll(self):
        # Both the two-query follow-up and the tail of a larger job can
        # finish publishing before the executor marks its future done.
        for total in (1, 2, 4, 5):
            group = batch._Delivery(total)
            for i in range(total):
                group.pending.append({"position": i + 1})
                if group.ready():
                    self.assertLess(i+1, total)
                    self.assertTrue(group.take())
            self.assertFalse(group.ready())
            self.assertTrue(group.take())
            self.assertEqual(group.remaining, 0)
