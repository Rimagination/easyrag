import asyncio
from contextlib import ExitStack
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from mcp.server.fastmcp.exceptions import ToolError
from pydantic import ValidationError

from easyrag import investigation as inv
from easyrag.agent_tools import READ_TOOLS
from easyrag.index import Index
from easyrag.server import create_server


def paper(page=1, doc="d", source="public"):
    return {"document_id": doc, "title": "Study", "evidence": [
        {"source": source, "quote": "indexed 99 cm", "locator": {
            "physical_page": page, "path": "paper.pdf", "file_sha256": doc * 64}}]}


HEIGHT = {"metric": "height", "group": "A", "unit": "cm"}


class InvestigationTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.index = MagicMock()
        self.index.document.side_effect = lambda doc: {
            "source_state": "same_version", "source": "public", "locator": {"file_sha256": doc * 64}}
        self.pages = {1: "A height was 12 cm."}
        self.hits = [paper()]
        self.visits = []
        self.nav = stack.enter_context(patch.object(inv, "_navigate", return_value=[]))
        stack.enter_context(patch.object(inv.semantic, "vector_state", return_value={"model": "existing"}))
        stack.enter_context(patch.object(inv.research, "rerank_scores", side_effect=lambda q, p: [1.] * len(p)))

        def search(index, sources, pool, queries, state, retry=False):
            for query in queries:
                yield query, {"profile": "hybrid", "documents": self.hits}

        self.search = stack.enter_context(patch.object(inv.batch, "search_round", side_effect=search))

        def opened(index, p):
            n = p["evidence"][0]["locator"]["physical_page"]
            self.visits.append((p["document_id"], n))
            if isinstance(self.pages.get(n), dict):
                return self.pages[n]
            if n not in self.pages:
                return {"status": "unavailable"}
            return {"status": "opened", "physical_page": n, "document_id": p["document_id"],
                    "source_state": "same_version", "file_sha256": p["document_id"] * 64,
                    "text": self.pages[n], "truncated": False}

        stack.enter_context(patch.object(inv.research, "open_lookup_page", side_effect=opened))

    def item(self, fields=None, **params):
        t = inv.ResearchTask(question=params.pop("question", "height"), fields=fields or [HEIGHT], **params)
        return inv.investigate(self.index, [t], ["public"])["items"][0]

    def test_coauthors_must_both_match_even_with_affiliations(self):
        self.pages[1] = "Study\nMin-Ho Yi1, J. Jones2 and Fei Tan3\nAbstract\nA height was 12 cm."
        for names in ["Fei Tan; Min-Ho Yi", "Min-Ho Yi and Fei Tan"]:
            self.assertEqual(self.item(author=names)["identity"]["state"], "front_page_match")
        self.assertEqual(self.item(author="Min-Ho Yi; Peter Ray")["identity"]["state"], "unresolved")

    def test_bibliography_sentences_cannot_displace_measurements(self):
        self.pages[1] = " ".join(f"Soil and water temperature range in soil. doi:10.1010/ref{n}."
                                 for n in range(6))
        self.pages[2] = "The range during the day was 3°C to 8°C."
        self.nav.return_value = list(self.pages.items())
        result = self.item(["day range"], question="soil and water temperature range")
        self.assertEqual({v["page"] for v in result["evidence"].values()}, {2})

    def test_untitled_abstract_uses_reopened_first_page_as_unconfirmed_lead(self):
        self.hits = [paper(4), paper(5)]
        self.pages = {1: "Mira Chen\nWetland biomass grew by 16%. Canopy cover fell by 8%.",
                      4: "Wetland biomass and canopy cover are discussed.",
                      5: "Wetland biomass and canopy cover vary."}
        self.nav.return_value = [(1, "Mira Chen\nWetland biomass grew by 99%."), (4, self.pages[4])]
        for n in (6, 7, 8):
            self.pages[n] = "Wetland biomass and canopy cover. No new estimates."
            self.nav.return_value.append((n, "Wetland biomass and canopy cover were 25% higher."))
        item = self.item(["biomass", "canopy cover"], question="Wetland abstract", author="Mira Chen")
        self.assertEqual(item["warnings"]["section_unconfirmed"], "abstract")
        self.assertEqual(self.visits.count(("d", 1)), 1)
        for field, value in zip(item["fields"], ["16%", "8%"]):
            lead = item["evidence"][field["refs"][0]]
            self.assertEqual(lead["page"], 1)
            self.assertIn(value, lead["quote"])
            self.assertEqual(field["state"], "candidate")

    def test_count_share_reopens_split_index_hits_without_binding_groups(self):
        self.pages[1] = ("Wetland synthesis by Mira Chen\nAbstract\nWetland synthesis included "
                         "85 surveys with low risk (40%) and high risk (60%).")
        self.pages[8] = ("Among 85 surveys, 34 had low risk (40%), 51 had high risk (60%).")
        self.nav.return_value = [(i, "Wetland synthesis. 70% of sites.") for i in range(2, 6)] + [
            (8, "Among 85 surveys, 34 had low risk"),
            (8, "(45%), 51 had high risk (55%).")]
        item = self.item(["低风险研究数量和占比", "高风险研究数量和占比"],
                         question="Number and percentage of surveys at low and high risk",
                         terms="wetland synthesis", author="Mira Chen")
        for field in item["fields"]:
            lead = item["evidence"][field["refs"][0]]
            self.assertEqual((lead["page"], lead["quote"]), (8, self.pages[8]))
            self.assertEqual(field["state"], "candidate")
            self.assertEqual(field["check_together"], ["group", "count", "percentage"])
            self.assertNotIn("value", field)
        self.assertLessEqual(len(self.visits), 4)

    def test_count_share_does_not_confirm_percentage_alone(self):
        self.pages[1] = "A coverage was 12%."
        target = dict(HEIGHT, metric="coverage", unit="%")
        item = self.item([target], question="Report the number and percentage for coverage")
        self.assertNotIn("value", item["fields"][0])
        self.assertEqual(item["recovery"]["fields"], [1])

    def test_share_ranking_respects_sentence_boundaries_and_ignores_years(self):
        self.assertEqual(inv._count_share_bonus("In 2022, 18.2% and 20%."), 0)
        self.assertEqual(inv._count_share_bonus("We sampled 50 sites. Growth reached 9%."), 0)
        self.assertGreater(inv._count_share_bonus("5 项（20%），20 项（80%）。"),
                           inv._count_share_bonus("25 项中占比分别为 20% 和 80%。"))

    def test_failed_page_in_initial_search_still_blocks_literal(self):
        self.hits.append(paper(5))
        item = self.item()
        self.assertIn("unavailable_pages", item["warnings"])
        self.assertNotIn("value", item["fields"][0])

    def test_unavailable_supplement_does_not_erase_existing_literal(self):
        self.nav.return_value = [(3, "A mass was 14 kg.")]
        item = self.item([HEIGHT, dict(HEIGHT, metric="mass", unit="kg")])
        self.assertEqual(item["fields"][0]["value"], "12")
        self.assertEqual(item["recovery"]["fields"], [2])
        self.assertEqual(item["warnings"]["unavailable_pages"], 1)

    def test_supplement_contradicting_first_field_reopens_both(self):
        self.pages[3] = "A mass was 14 kg. A height was 19 cm."
        self.nav.return_value = [(3, self.pages[3])]
        item = self.item([HEIGHT, dict(HEIGHT, metric="mass", unit="kg")])
        self.assertEqual(item["fields"][0]["state"], "conflict")
        self.assertNotIn("value", item["fields"][0])
        self.assertEqual(item["fields"][1]["value"], "14")

    def test_same_title_record_cannot_override_a_contradictory_pdf_doi(self):
        self.hits[0]["evidence"][0]["metadata"] = {"DOI": "10.1000/tree"}
        self.pages[1] = "Study\nDOI: 10.1000/other\nAbstract\nA height was 12 cm."
        item = self.item(title="Study", doi="10.1000/tree")
        self.assertEqual(item["identity"]["state"], "unresolved")
        self.assertFalse(item["evidence"])
        self.assertFalse(self.item(title="Study")["documents"])

    def test_intervening_plot_prompts_review_of_both_pages(self):
        self.pages[1] = "A height increased by 15% in 400 a b Group A Group B Figure 2. Growth."
        self.pages[2] = "the second year (P<0.05)."
        result = self.item(["height"])
        claim = next(p for p in result["evidence"].values() if p["page"] == 1)
        self.assertEqual(claim["check_pages"], [1, 2])
        self.assertEqual(result["evidence"][claim["possible_continuation"]]["page"], 2)

    def test_literal_stops_and_uses_original_not_index(self):
        item = self.item()
        field = item["fields"][0]
        self.assertEqual((field["state"], field["value"]), ("literal", "12"))
        self.assertEqual(item["evidence"][field["refs"][0]]["quote"], self.pages[1])
        self.nav.assert_not_called()
        self.assertFalse(item["checks"])

    def test_missing_field_triggers_one_scoped_pass_and_retains_other_value(self):
        self.nav.return_value = [(3, "A mass was 99 kg."), (8, "irrelevant")]
        self.pages[3] = "A mass was 22 kg."
        item = self.item([HEIGHT, dict(HEIGHT, metric="mass", unit="kg")])
        self.assertEqual([f["value"] for f in item["fields"]], ["12", "22"])
        self.assertEqual(item["checks"][0]["fields"], [2])
        self.assertEqual(self.visits, [("d", 1), ("d", 3)])

    def test_contradictions_keep_both_originals(self):
        self.hits.append(paper(4))
        self.pages[4] = "A height was 18 cm."
        item = self.item()
        self.assertEqual(item["fields"][0]["state"], "conflict")
        self.assertNotIn("value", item["fields"][0])
        self.assertEqual({e["page"] for e in item["evidence"].values()}, {1, 4})

    def test_different_roles_units_and_significance_do_not_bind(self):
        for text in ("B height was 12 cm.", "A height was 12 mm.", "B and A height was 12 cm.",
                     "A height was 12 cm and B height was 14 cm.", "A height was not 12 cm."):
            with self.subTest(text=text):
                self.pages[1] = text
                self.assertNotIn("value", self.item()["fields"][0])
        self.pages[1] = "A height was 12 cm. B had significant changes."
        row = self.item([dict(HEIGHT, comparator="B", significance=True)])["fields"][0]
        self.assertNotIn("value", row)
        self.assertIn("B", row["missing_together"])

    def test_same_query_separate_intents_one_read(self):
        tasks = [inv.ResearchTask(question=q, fields=[HEIGHT], terms="height") for q in ("summer", "winter")]
        self.pages[1] = "Summer A height was 12 cm."
        result = inv.investigate(self.index, tasks, ["public"])
        self.assertEqual(result["queries"], 1)
        self.assertEqual(self.visits, [("d", 1)])
        self.assertEqual(result["items"][0]["fields"][0]["value"], "12")
        self.assertEqual(result["items"][1]["fields"][0]["state"], "missing")

    def test_cross_page_is_reviewable_not_a_merged_claim(self):
        self.pages.update({1: "Differences in height were compared", 2: "between plots and the control."})
        item = self.item(["height", "height"])
        a, b = item["fields"]
        self.assertEqual(a["refs"], b["refs"])
        quote = item["evidence"][a["refs"][0]]
        self.assertEqual(item["evidence"][quote["possible_continuation"]]["page"], 2)
        self.assertEqual(len(item["evidence"]), 2)
        self.assertEqual(a["state"], "candidate")

    def test_late_abstract_does_not_use_contents_or_front_page_as_answer(self):
        self.pages = {1: "A THESIS ON WETLAND DIVERSITY", 2: "Table of contents\nAbstract .... ix",
                      9: "ix\nABSTRACT\nWetland diversity increased significantly in summer but not",
                      10: "in the dry season. Winter diversity fell by 12%.\nKeywords: wetland\nIntroduction"}
        self.nav.return_value = list(self.pages.items())
        item = self.item(["wetland diversity", "winter diversity"], question="wetland diversity abstract")
        evidence = item["evidence"]
        ref = evidence[item["fields"][0]["refs"][0]]
        self.assertEqual(ref["page"], 9)
        self.assertEqual(evidence[ref["possible_continuation"]]["page"], 10)
        self.assertEqual(evidence[item["fields"][1]["refs"][0]]["page"], 10)
        self.assertFalse(inv.research.abstract_heading("ABSTRACT............9"))
        self.assertTrue(inv.research.abstract_heading("论文\n摘 要：气候变化"))

    def test_versus_keeps_the_second_value_with_its_context(self):
        text = "Yield under shade was lower (1.4 vs. 2.1 kg per plot)."
        self.assertEqual(list(inv._sentences(text)), [(text, False)])

    def test_duplicate_record_cannot_split_a_two_page_chinese_abstract(self):
        duplicate = paper(6, doc="other")
        duplicate["evidence"][0]["locator"]["file_sha256"] = "d" * 64
        self.hits = [paper(5), duplicate]
        self.pages = {5: "摘要\n监测结果显示森林变化。", 6: "恢复期为3年。\n关键词：森林",
                      7: "ABSTRACT\nRecovery took three years."}
        self.nav.return_value = list(self.pages.items())
        item = self.item(["恢复期"], question="仅查中文摘要，森林恢复期是多久？")
        self.assertEqual(set(item["documents"]), {"d"})
        self.assertEqual({e["page"] for e in item["evidence"].values()}, {5, 6})
        self.assertIn(("d", 6), self.visits)
        self.assertNotIn(("other", 6), self.visits)

    def test_english_abstract_does_not_supply_a_chinese_abstract(self):
        self.pages = {1: "ABSTRACT\nRecovery took three years."}
        self.nav.return_value = list(self.pages.items())
        item = self.item(["恢复期"], question="仅查中文摘要，恢复期是多久？")
        self.assertFalse(item["evidence"])
        self.assertEqual(item["warnings"]["section_unconfirmed"], "abstract")

    def test_methods_reranking_uses_target_and_only_quotes_reopened_page(self):
        self.pages = {1: "Study design.", 2: "Methods\nRepeated surveys.", 3: "We used the Atlas package."}
        self.nav.return_value = list(self.pages.items())

        def rank(q, previews):
            return [float("Atlas" in text) for text in previews]

        with patch.object(inv.research, "rerank_scores", side_effect=rank) as rerank:
            item = self.item(["软件包"], question="方法部分使用了什么软件包？", terms="survey")
        self.assertEqual(rerank.call_args.args[0], "软件包")
        self.assertIn(self.pages[3], [v["quote"] for v in item["evidence"].values()])
        self.assertEqual(item["fields"][0]["state"], "candidate")

    def test_supplement_cannot_cross_version(self):
        self.pages.update({1: "Measured height at", 2: {"status": "opened", "physical_page": 2,
                           "file_sha256": "different", "source_state": "same_version", "document_id": "d"}})
        item = self.item()
        self.assertEqual({e["page"] for e in item["evidence"].values()}, {1})
        self.assertIn("unavailable_pages", item["warnings"])

    def test_changed_at_delivery_yields_no_quote(self):
        self.index.document.side_effect = ValueError("removed")
        item = self.item()
        self.assertFalse(item["evidence"])
        self.assertEqual(item["warnings"]["stale_sources"], 1)

    def test_wrong_title_ocr_and_out_of_scope(self):
        self.hits.insert(0, paper(doc="x", source="private"))
        self.assertNotIn("value", self.item(title="Another study")["fields"][0])
        self.assertEqual(self.visits, [("d", 1)])
        self.pages[1] = {"status": "requires_ocr"}
        item = self.item(terms="short")
        self.assertEqual(item["warnings"]["requires_ocr"][0]["page"], 1)
        self.assertFalse(item["evidence"])
        self.assertFalse(item["checks"])

    def test_missing_identifier_retries_in_scope_without_erasing_the_first_page(self):
        result = self.item(question="ABC 的高度是多少", terms="height")
        self.assertEqual(result["checks"][0]["action"], "alternate")
        self.assertEqual(self.search.call_args.args[1], ["public"])
        self.assertTrue(result["evidence"])
        self.assertNotIn("value", result["fields"][0])

    def test_qualifier_survives_and_does_not_become_a_single_value(self):
        self.pages[1] = "A height was 12 cm. However, these data were not retained."
        row = self.item()
        self.assertIn("However", next(iter(row["evidence"].values()))["quote"])
        self.assertNotIn("value", row["fields"][0])

    def test_bounded_requests_and_mcp_scope(self):
        self.assertIn("easyrag_investigate", READ_TOOLS)
        with self.assertRaises(ValidationError):
            inv.ResearchTask(question="height", fields=[])
        with self.assertRaises(ValueError):
            inv.investigate(self.index, [inv.ResearchTask(question="a", fields=["b"])] * 13)
        with TemporaryDirectory() as tmp, patch.dict(os.environ, EASYRAG_WORKSPACE_SOURCES='["public"]'):
            server = create_server(Index(Path(tmp)))
            args = {"tasks": [{"question": "height", "fields": ["height"]}], "sources": ["private"]}
            with self.assertRaises(ToolError):
                asyncio.run(server.call_tool("easyrag_investigate", args))

    def test_author_not_topic_controls_admission_and_recovery(self):
        wrong = paper(1, "w")
        self.hits = [wrong]
        self.pages[1] = "Other Author\nAbstract\nMira Chen surveyed height in another study."
        item = self.item(question="Mira Chen 等的树高", terms="height")
        self.assertEqual(item["identity"]["state"], "unresolved")
        self.assertFalse(item["evidence"])
        self.assertEqual(item["recovery"]["action"], "independent_lookup")
        self.assertEqual(item["recovery"]["search_keys"], ["Mira Chen"])

    def test_exact_front_matter_recovers_from_empty_semantic_result(self):
        self.hits = []
        self.pages[1] = "Mira Chen1, Ana Hall2\nAbstract\nA height was 12 cm."
        with patch.object(inv.paper_identity, "discover", return_value=[paper()]) as lookup:
            row = self.item(question="Mira Chen 等关于树高的结果", terms="height")
        self.assertEqual(lookup.call_args.args[-1], ["public"])
        self.assertEqual(row["identity"]["state"], "front_page_match")
        self.assertEqual(set(row["documents"]), {"d"})

    def test_author_duplicates_require_disambiguation(self):
        self.hits = [paper(), paper(doc="x")]
        self.pages[1] = "Mira Chen\nA height was 12 cm."
        row = self.item(question="Mira Chen 等的研究", terms="height")
        self.assertEqual(row["identity"]["state"], "ambiguous")
        self.assertNotIn("value", row["fields"][0])
        self.assertEqual(row["recovery"]["action"], "independent_lookup")

    def test_doi_and_year_override_misleading_metadata_or_citations(self):
        self.pages[1] = "Field study. Mira Chen 2023\nDOI: 10.1000/tree\nAbstract\nA height was 12 cm."
        task = dict(author="Mira Chen", year=2023, doi="https://doi.org/10.1000/tree")
        self.assertEqual(self.item(**task)["identity"]["state"], "front_page_match")
        self.assertFalse(self.item(**dict(task, year=2021))["evidence"])
        self.assertFalse(self.item(**dict(task, doi="10.1000/other"))["evidence"])
        self.hits[0]["evidence"][0]["metadata"] = {"DOI": "10.1000/not-tree"}
        self.assertFalse(self.item(**task)["evidence"])

    def test_native_title_and_byline_survive_translation(self):
        self.pages[1] = "湿地鸟类调查\n王小林1, 周一\n摘要\n夏季高度为12 cm。"
        item = self.item(["高度"], question="王小林等《湿地鸟类调查》中的高度", terms="bird height")
        self.assertEqual(item["identity"]["state"], "front_page_match")
        self.assertEqual(item["identity"]["requested"], {"author": "王小林", "title": "湿地鸟类调查"})
        self.assertNotIn("value", item["fields"][0])

    def test_lexical_fallback_preserves_scope_and_reports_backend_failure(self):
        self.search.side_effect = inv.semantic.BackendUnavailable("offline")
        with patch.object(inv.retrieval, "search", return_value={"documents": self.hits, "profile": "balanced"}) as lookup:
            data = inv.investigate(self.index, [inv.ResearchTask(question="height", fields=[HEIGHT])], ["public"])
        self.assertEqual(lookup.call_args.kwargs["sources"], ["public"])
        self.assertEqual(data["profile"], "balanced")
        self.assertTrue(data["warnings"])
        self.assertEqual(data["items"][0]["fields"][0]["value"], "12")

    def test_missing_ranker_keeps_independently_readable_pages(self):
        with patch.object(inv.research, "rerank_scores", side_effect=inv.semantic.BackendUnavailable("offline")):
            item = self.item()
        self.assertIn({"action": "reranker_unavailable"}, item["checks"])
        self.assertTrue(item["evidence"])

    def test_front_page_search_keeps_affiliation_digits_and_source_scope(self):
        import sqlite3
        from contextlib import closing
        from easyrag.paper_identity import Identity, _front_ids
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE documents(id TEXT, source TEXT, path TEXT);
                CREATE TABLE evidence(document_id TEXT, page INTEGER);
                CREATE VIRTUAL TABLE evidence_fts USING fts5(token_text);
                INSERT INTO documents VALUES ('a','public','a.pdf'),('b','private','b.pdf');
                INSERT INTO evidence VALUES ('a',1),('b',1),('a',9);
                INSERT INTO evidence_fts VALUES ('mira chen1'),('mira chen2'),('mei chen');
            """)
            where = " AND d.source IN (?)"
            self.assertEqual(_front_ids(db, Identity(author="Mira Chen"), where, ["public"]), ["a"])
            self.assertEqual(_front_ids(db, Identity(author="Mei Chen"), where, ["public"]), [])

    def test_distinct_methods_fields_keep_separate_original_windows(self):
        self.pages = {1: "Methods\n" + "We checked dates. " * 35 + "We used Atlas. " * 12 +
                      "We used the Pebble package. " * 30}
        self.nav.return_value = list(self.pages.items())

        def rank(q, previews):
            needle = "Pebble" if q == "软件包" else "dates"
            return [float(needle in text) for text in previews]

        with patch.object(inv.research, "rerank_scores", side_effect=rank):
            item = self.item(["日期", "软件包"], question="方法中使用的日期及软件包", terms="dates")
        self.assertTrue(any("Pebble" in item["evidence"][ref]["quote"] for ref in item["fields"][1]["refs"]))
        self.assertTrue(any(x["action"] == "recover_fields" for x in item["checks"]))
