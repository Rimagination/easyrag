"""Exercise the real MCP tools and local files across independent sessions."""

import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from mcp.server.fastmcp.exceptions import ToolError

from easyrag.index import Index
from easyrag.server import create_server


CLAIM = {"subject": "Nitrogen addition", "predicate": "reduces", "object": "plant richness",
         "conditions": "grassland vs untreated control"}


class KnowledgeTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.index = Index(self.root / "library")
        for source, value in [("alpha", "decreased"), ("beta", "increased")]:
            path = self.root / f"{source}.md"
            path.write_text(f"After nitrogen addition plant richness {value} relative to control.", encoding="utf8")
            self.index.add_source(source, "file", str(path))
            self.index.refresh(source)
        self.start()

    def start(self, *scope):
        with patch.dict(os.environ, EASYRAG_WORKSPACE_SOURCES=json.dumps(scope)):
            self.server = create_server(Index(self.index.home))

    def call(self, name, **args):
        return asyncio.run(self.server.call_tool("easyrag_" + name, args))[1]

    def finding(self, source):
        result = self.call("search", query="nitrogen", profile="balanced", sources=[source])
        passage = result["documents"][0]["evidence"][0]
        return {"field": "plant richness", "group": "nitrogen addition",
                "value": "decreased" if source == "alpha" else "increased",
                "reference": {"kind": "quote", "evidence_id": passage["evidence_id"]}}

    def table(self, source="alpha"):
        table = self.call("save_evidence_table", question="Direction?", sources=[source],
                          findings=[self.finding(source), {"field": "unknown"}])
        self.assertEqual(table["findings"][0]["status"], "已定位")
        return {"origin": "table", "origin_id": table["table_id"], "row_number": 1,
                "relationship": "supports" if source == "alpha" else "contradicts"}

    def test_across_questions_deduplicates_preserves_provenance_and_updates(self):
        check = self.call("begin_evidence_check", request={"query": "Effect of nitrogen?", "sources": ["alpha"]},
                          profile="balanced", requirements=[{"key": "effect", "description": "Effect",
                                                             "search_terms": "nitrogen"}])
        observation = {"requirement": "effect", "finding": self.finding("alpha")}
        result = self.call("record_evidence", check_id=check["check_id"], observations=[observation, observation])
        self.assertEqual([row["row_number"] for row in result["submitted"]], [1, 1])
        ref = {"origin": "check", "origin_id": check["check_id"], "row_number": 1, "relationship": "supports"}
        saved = self.call("save_knowledge", claim=CLAIM, links=[ref])
        self.assertEqual(saved["changed_links"], 1)
        self.start()
        historical = self.call("find_saved_evidence", query="effect decreased")["matches"]
        self.assertEqual([(m["origin"], m["origin_id"], m["row_number"]) for m in historical],
                         [("check", ref["origin_id"], 1)])
        again = self.call("save_knowledge", claim=dict(CLAIM, subject="  Nitrogen   addition "), links=[ref])
        self.assertEqual(again["changed_links"], 0)
        self.assertEqual(saved["unit_id"], again["unit_id"])
        update = self.call("save_knowledge", claim=CLAIM, links=[self.table(), self.table("beta")])
        self.assertEqual((update["studies"], update["findings"], update["mixed"]), (2, 2, True))
        self.assertEqual(update["previous"]["studies"], 1)
        self.assertFalse(update["previous"]["mixed"])
        self.assertEqual(update["same_finding_conflicts"], 0)
        overview = self.call("search_knowledge", query="richness NITROGEN")["units"]
        self.assertEqual(len(overview), 1)
        self.assertNotIn("evidence", overview[0])
        detail = self.call("search_knowledge", unit_id=saved["unit_id"])["units"][0]
        self.assertEqual(sorted(len(item["links"]) for item in detail["evidence"]), [1, 2])
        self.assertEqual({link["question"] for item in detail["evidence"] for link in item["links"]},
                         {"Effect of nitrogen?", "Direction?"})
        backup = self.call("export_knowledge", query="richness")
        self.assertEqual(backup["audience"], "local")
        data = json.loads(Path(backup["path"]).read_text("utf8"))
        self.assertEqual(data["units"], [detail])

    def test_two_opposite_readings_of_one_finding_are_not_two_studies(self):
        link, other = self.table(), self.table()
        result = self.call("save_knowledge", claim=CLAIM, links=[link, dict(other, relationship="contradicts")])
        self.assertTrue(result["mixed"])
        self.assertEqual(result["evidence_state"], "conflict")
        self.assertEqual((result["same_finding_conflicts"], result["findings"], result["studies"]), (1, 1, 1))
        corrected = self.call("save_knowledge", claim=CLAIM, links=[other], revise=True)
        self.assertTrue(corrected["previous"]["mixed"])
        self.assertFalse(corrected["mixed"])
        self.assertEqual(corrected["same_finding_conflicts"], 0)

    def test_discover_historical_rows_without_ids_and_exclude_unusable_sources(self):
        alpha, beta = self.table(), self.table("beta")
        outside = self.call("save_evidence_table", question="Direction?", sources=["alpha"], findings=[
            {"field": "plant richness", "value": "decreased", "reference": {
                "kind": "public", "title": "Other paper", "url": "https://example.org/study",
                "locator": "Table 1", "quote": "plant richness decreased"}}])
        with self.assertRaises(ToolError):
            self.call("save_knowledge", claim=CLAIM, links=[dict(alpha, origin_id=outside["table_id"])])
        first = self.call("find_saved_evidence", query="Direction", limit=1)
        self.assertTrue(first["has_more"])
        more = self.call("find_saved_evidence", query="Direction", limit=1, offset=1)
        self.assertFalse(more["has_more"])
        self.assertEqual({item["origin_id"] for item in first["matches"] + more["matches"]},
                         {alpha["origin_id"], beta["origin_id"]})
        self.start("alpha")
        matches = self.call("find_saved_evidence", query="plant nitrogen")["matches"]
        self.assertEqual([item["origin_id"] for item in matches], [alpha["origin_id"]])
        self.assertFalse(self.call("search_knowledge")["units"])
        self.index.remove_source("alpha")
        self.assertFalse(self.call("find_saved_evidence", query="nitrogen")["matches"])

    def test_scope_and_stale_data_are_never_counted_as_current(self):
        first, second = self.table(), self.table("beta")
        saved = self.call("save_knowledge", claim=CLAIM, links=[first, second])
        private = self.call("save_knowledge", claim=dict(CLAIM, conditions="private"), links=[second])
        self.assertEqual(self.call("search_knowledge", sources=["alpha"])["units"][0]["studies"], 1)
        self.start("alpha")
        with self.assertRaises(ToolError):
            self.call("save_knowledge", claim=CLAIM, links=[second])
        with self.assertRaises(ToolError):
            self.call("search_knowledge", sources=["beta"])
        self.assertFalse(self.call("search_knowledge", unit_id=private["unit_id"])["units"])
        export = Path(self.call("export_knowledge")["path"]).read_text("utf8")
        self.assertNotIn("increased", export)
        self.assertNotIn(private["unit_id"], export)
        (self.root / "alpha.md").write_text("New edition", encoding="utf8")
        for refreshed in (False, True):
            if refreshed:
                self.index.refresh("alpha")
            stale = self.call("search_knowledge", unit_id=saved["unit_id"])["units"][0]
            self.assertEqual((stale["stale_links"], stale["studies"], stale["evidence"]), (1, 0, []))
            self.assertFalse(stale["mixed"])
            self.assertEqual(stale["evidence_state"], "stale")
            with self.assertRaises(ToolError):
                self.call("save_knowledge", claim=CLAIM, links=[first])

    def test_atomic_save_separate_conditions_and_explicit_revision(self):
        link = self.table()
        with self.assertRaises(ToolError):
            self.call("save_knowledge", claim=CLAIM, links=[link, dict(link, row_number=2)])
        self.assertFalse(self.call("search_knowledge")["units"])
        first = self.call("save_knowledge", claim=CLAIM, links=[link])
        other = self.call("save_knowledge", claim=dict(CLAIM, conditions="dry grassland"), links=[link])
        self.assertNotEqual(first["unit_id"], other["unit_id"])
        self.assertTrue(self.call("search_knowledge", limit=1)["has_more"])
        self.assertFalse(self.call("search_knowledge", limit=1, offset=1)["has_more"])
        correction = dict(link, relationship="inconclusive", rationale="Different comparator")
        with self.assertRaises(ToolError):
            self.call("save_knowledge", claim=CLAIM, links=[self.table("beta"), correction])
        self.assertEqual(self.call("search_knowledge", unit_id=first["unit_id"])["units"][0]["studies"], 1)
        corrected = self.call("save_knowledge", claim=CLAIM, links=[correction], revise=True)
        self.assertEqual(corrected["relationships"], ["inconclusive"])
        self.assertEqual(self.call("search_knowledge", query="dry")["units"][0]["relationships"], ["supports"])
