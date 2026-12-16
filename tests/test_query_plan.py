"""Small offline tests. No external model, network, or user data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from easyrag.brief import excerpt, prepare
from easyrag.documents import Block
from easyrag.index import Index
from easyrag.query_plan import focus_for, weights
from easyrag.retrieval import search, search_interactive
from easyrag.semantic import _embed, _blob
from easyrag.sources import Record


class RetrievalPlanTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.index = Index(self.root / "db")
        self.addCleanup(lambda: self.index.resident and self.index.resident.close())
        (self.root / "notes").mkdir()
        self.index.add_source("mine", "folder", str(self.root / "notes"))

    def replace(self, *records):
        with patch("easyrag.index.records_for", return_value=list(records)):
            result = self.index.refresh("mine")
            self.assertFalse(result["errors"])

    @staticmethod
    def paper(key, title, *sentences):
        return Record(key, title, blocks=[Block(s, "text") for s in sentences])

    def test_translation_and_scope(self):
        self.replace(self.paper("a", "Birds and climate", "Wetland bird habitat monitoring."),
                     self.paper("b", "Population", "Population analysis."))
        q = "英文论文讨论湿地鸟类栖息地监测"
        result = search(self.index, q, "balanced", sources=["mine"])
        self.assertIn("habitat", result["expansion_terms"])
        self.assertEqual(result["documents"][0]["title"], "Birds and climate")
        self.assertFalse(search(self.index, q, "balanced", sources=["elsewhere"])["documents"])
        self.assertEqual(search(self.index, q, "balanced", variants=["fish"])["expansion_terms"], [])

    def test_brief_cannot_expand_the_project(self):
        self.replace(self.paper("a", "Rain", "annual rainfall"))
        with patch.dict("os.environ", EASYRAG_WORKSPACE_SOURCES='["other"]'):
            self.assertFalse(prepare(self.index, "rainfall")["documents"])
            with self.assertRaises(ValueError):
                prepare(self.index, "rainfall", sources=["mine"])

    def test_named_dataset_and_weights(self):
        self.replace(self.paper("a", "GeoPlotNet plots", "GeoPlotNet survey uses plots."),
                     self.paper("b", "全球环境与植被", "全球开放植被样地数据集的环境变量如何采集" * 6))
        result = search(self.index, "全球开放植被样地数据集 GeoPlotNet 的环境变量如何采集", "balanced")
        self.assertEqual(result["documents"][0]["title"], "GeoPlotNet plots")
        self.assertNotEqual(weights("英文论文", "soil", ()), weights("原表", "soil", ()))
        self.assertLess(weights("监测", "soil", (), strong_literal=True)[2], weights("监测", "soil", ())[2])
        self.assertEqual(weights("英文观测研究", "soil", (), strong_literal=True),
                         weights("英文研究", "soil", ()))
        self.assertEqual(focus_for("请在试验设计一节核对"), "methods")
        self.assertEqual(focus_for("原表中的均值"), "table")

    def test_refresh_reuses_by_exact_input_and_respects_model(self):
        self.replace(self.paper("one", "Same title", "A", "A", "B"))
        encoded = []

        def run(model):
            def encode(texts):
                encoded.extend(texts)
                return [[1, 0] if t.endswith("A") else [0, 1] for t in texts]

            encoded.clear()
            _embed(self.index, "model", model, "cpu", {}, 8, encode, (), ())
            return list(encoded)

        self.assertEqual(run("v1"), ["Same title\nA", "Same title\nB"])
        self.replace(self.paper("one", "Same title", "C", "B", "A"))
        self.assertEqual(run("v1"), ["Same title\nC"])
        with self.index.connect() as db:
            vectors = dict(db.execute("SELECT quote,embedding FROM evidence JOIN vectors ON evidence.id=evidence_id"))
        self.assertEqual(vectors["A"], _blob([1, 0]))
        self.assertEqual(vectors["B"], _blob([0, 1]))
        self.assertEqual(run("v1"), [])
        self.replace(self.paper("one", "Changed title", "C", "B", "A"))
        self.assertEqual(len(run("v1")), 3)
        self.assertEqual(len(run("v2")), 3)

    def test_generation_and_scope_bound_cache(self):
        self.replace(self.paper("a", "Lake", "water quality"), self.paper("b", "River", "river flow"))
        _embed(self.index, "model", "v1", "cpu", {}, 8, lambda texts: [[1, 0]]*len(texts), (), ())
        self.assertTrue(self.index.warm_search(["mine"]))

        def query(text, scope="mine"):
            return search_interactive(self.index, text, "auto", limit=1, sources=[scope])

        with patch("easyrag.semantic.query_embedding", return_value=_blob([1, 0])) as encode:
            first = query("water quality")
            first["documents"].clear()
            repeat = query("water quality")
            self.assertTrue(repeat["cached_ranking"])
            self.assertTrue(repeat["documents"])
            self.assertEqual(encode.call_count, 1)
            with patch("easyrag.retrieval._fts_hits", side_effect=AssertionError("redundant FTS")):
                self.assertNotIn("cached_ranking", query("quality water"))
            self.assertEqual(encode.call_count, 2)
            with self.index.connect(write=True) as db:
                db.execute("UPDATE documents SET title='Updated'")
            refreshed = query("water quality")
            self.assertNotIn("cached_ranking", refreshed)
            self.assertEqual(refreshed["documents"][0]["title"], "Updated")
            self.assertFalse(query("water quality", "other")["documents"])

    def test_verbatim_excerpt_and_table_integrity(self):
        text = "filler text\n"*360 + "The polar bear population declined by 16 percent.\n" + "after\n"*600
        page = {"status":"opened", "text":text, "physical_page":7, "focus":"best"}
        brief = excerpt(page, "polar bear population", ())
        self.assertIn("16 percent", brief["text"])
        self.assertTrue(brief["truncated"])
        self.assertEqual(brief["text"], text[brief["text_start"]:brief["text_end"]])
        self.assertEqual(excerpt(dict(page, focus="table"), "population", ())["text"], text)
