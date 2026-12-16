"""Search response and ranking regressions using temporary local documents."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mcp.server.fastmcp.exceptions import ToolError
from easyrag.index import Index
from easyrag import retrieval
from easyrag.server import _search_preview, create_server


class SearchEfficiencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        notes = root / "notes"
        notes.mkdir()
        (notes / "sample.md").write_text(
            "## Basin\n\nacoustic lagoon lagoon lagoon\n\n## Other\n\nacoustic", encoding="utf8")
        (notes / "acoustic.md").write_text(
            "In the field we recorded acoustic signals at regular intervals on rainy days.", encoding="utf8")
        cls.index = Index(root / "index")
        cls.index.add_source("papers", "folder", str(notes))
        cls.index.refresh("papers")
        hidden = root / "hidden.md"
        hidden.write_text("acoustic lagoon restrictedfile", encoding="utf8")
        cls.index.add_source("other", "file", str(hidden))
        cls.index.refresh("other")
        with patch.dict(os.environ, EASYRAG_WORKSPACE_SOURCES='["papers"]'):
            cls.server = create_server(cls.index)

    def call(self, query="acoustic lagoon", **options):
        content, data = asyncio.run(self.server.call_tool(
            "easyrag_search", {"query": query, "profile": "balanced", **options}))
        return json.loads(content[0].text), data

    def test_default_text_is_small_and_structured_evidence_remains_readable(self):
        short, full = self.call()
        self.assertLess(len(json.dumps(short)), len(json.dumps(full)))
        first, second = full["documents"]
        self.assertEqual([first["title"], second["title"]], ["sample", "acoustic"])
        self.assertEqual(len(first["evidence"]), 1)
        self.assertEqual(len(first["additional_evidence"]), 1)
        text, original = self.call(evidence_per_document=3)
        self.assertEqual(text, original)
        spans = original["documents"][0]["evidence"]
        self.assertEqual(first["evidence"][0], spans[0])
        more = first["additional_evidence"][0]
        self.assertEqual(more["evidence_id"], spans[1]["evidence_id"])
        self.assertEqual(more["physical_page"], spans[1]["locator"]["physical_page"])
        _, retrieved = asyncio.run(self.server.call_tool("easyrag_read", {"evidence_id": more["evidence_id"]}))
        self.assertIn(spans[1]["quote"], json.dumps(retrieved))
        self.assertEqual(short["documents"][0]["evidence_id"], first["evidence"][0]["evidence_id"])
        self.assertIn("lagoon", short["documents"][0]["preview"])
        self.assertEqual(short["semantic_retry"], full["semantic_retry"])
        self.assertEqual(full["semantic_retry"]["sources"], ["papers"])

    def test_explicit_detail_and_empty_results_remain_full(self):
        for opts in ({"evidence_per_document": 1}, {"table_query": "lagoon"}):
            text, data = self.call(**opts)
            self.assertTrue(data["documents"])
            self.assertEqual(text, data)
        text, data = self.call("restrictedfile")
        self.assertEqual(text, data)
        self.assertEqual(data["documents"], [])
        with self.assertRaises(ToolError):
            self.call(sources=["other"])

    def test_distinct_pages_and_synthetic_markers(self):
        hit = dict(evidence_id="abc", source="demo", metadata={"synthetic": True}, quote="a" * 350)
        evidence = [dict(hit, locator={"physical_page": p}) for p in (3, 3, 7, 9, 7)]
        docs = [{"title": "Fixture", "document_id": "book", "evidence": evidence}]
        item = _search_preview({"documents": docs})["documents"][0]
        self.assertEqual(item["physical_page"], 3)
        self.assertEqual(item["other_pages"], [7, 9])
        self.assertTrue(item["synthetic"])
        self.assertLess(len(item["preview"]), 200)
        self.assertEqual(len(evidence[0]["quote"]), 350)

    def test_metadata_is_not_passage_evidence(self):
        hit = {"metadata": {"author": "A. Smith"}, "quote": "Unrelated text", "locator": {}}
        doc = {"match_kind": "metadata", "has_local_file": False, "evidence": [hit]}
        item = _search_preview({"documents": [doc]})["documents"][0]
        self.assertNotIn("preview", item)
        self.assertEqual(item["metadata"], hit["metadata"])
        self.assertFalse(item["has_local_file"])
        self.assertEqual(item["match_kind"], "metadata")

    def test_global_cutoff_cannot_reverse_within_paper_order(self):
        # Simulate a long paper filling the global list just before the
        # weaker page of a second paper. Both pages are available locally.
        with self.index.connect() as db:
            hits = retrieval._evidence_hits(db, ["lagoon", "acoustic"], 8, ["papers"], [])
        other = next(r for r in hits if r["title"] == "acoustic")
        strong = next(r for r in hits if "lagoon" in r["quote"])
        with patch.object(retrieval, "_evidence_hits", return_value=[other] * 100 + [strong]):
            _, full = self.call("acoustic lagoon noise")
        doc = next(d for d in full["documents"] if d["title"] == "sample")
        self.assertIn("lagoon", doc["evidence"][0]["quote"])

    def test_bounded_body_weight_and_rare_label_support(self):
        def row(did, text, score=-1):
            return {"document_id": did, "token_text": text, "lexical": score}

        hits = [row("strong", "delta tide", -4), row("weak", "delta tide", -2)]
        weights = retrieval._body_scores(hits, "delta tide", ["delta", "tide"])
        self.assertGreater(weights["strong"], weights["weak"])
        self.assertFalse(retrieval._body_scores(hits, "delta", ["delta"]))
        others = [row(str(i), "tide") for i in range(15)]
        label = row("site", "mxyz")
        def score(rows):
            return retrieval._body_scores(rows, "MXYZ tide", ["mxyz", "tide"])
        self.assertNotIn("site", score([label] + others))
        self.assertGreater(score([label, label] + others)["site"], 0)
        self.assertNotIn("site", score([label, label, row("widespread", "mxyz")] + others))

    def test_bilingual_keyword_lookup_keeps_both_languages_and_scope(self):
        text, data = self.call("海湾声学调查", variants=["lagoon acoustic wave"])
        self.assertEqual(data["keyword_variants"], ["lagoon acoustic wave"])
        self.assertNotIn("semantic_variants", data)
        self.assertEqual(text["documents"][0]["title"], "sample")
        self.assertEqual(data["semantic_retry"]["query"], "海湾声学调查")
        self.assertEqual(data["semantic_retry"]["variants"], ["lagoon acoustic wave"])
        self.assertTrue(all(doc["evidence"][0]["source"] == "papers" for doc in data["documents"]))

    def test_translation_is_not_crowded_out_by_primary_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            notes = root / "notes"
            notes.mkdir()
            for i in range(4):
                (notes / f"coast{i}.md").write_text(f"海湾声学调查的设备记录 {i}", encoding="utf8")
            (notes / "survey.md").write_text("Hydrophone acoustic bay survey.", encoding="utf8")
            index = Index(root / "index")
            index.add_source("survey", "folder", str(notes))
            index.refresh("survey")
            result = retrieval.search(index, "海湾声学调查", "balanced", limit=2,
                                      variants=["Hydrophone acoustic bay survey"])
            self.assertTrue(result["documents"][0]["title"].startswith("coast"))
            self.assertEqual(result["documents"][1]["title"], "survey")

    def test_second_pass_with_document_id_preserves_all_passages(self):
        _, result = self.call()
        did = result["documents"][0]["document_id"]
        _, focused = self.call(document_ids=[did])
        self.assertEqual(len(focused["documents"]), 1)
        self.assertEqual(len(focused["documents"][0]["evidence"]), 2)
        self.assertNotIn("additional_evidence", focused["documents"][0])

    def test_verbatim_passage_matches_broken_edges_and_respects_source(self):
        query = "ield we recorded   acoustic signals at regular inter"
        with self.index.connect() as db:
            match = retrieval._literal_passages(db, query, ["papers"], [])
            self.assertEqual([hit["title"] for hit in match], ["acoustic"])
            self.assertFalse(retrieval._literal_passages(db, query, ["other"], []))
            self.assertFalse(retrieval._literal_passages(db, query, [], ["a" * 32]))
            self.assertFalse(retrieval._literal_passages(db, query + "rupt", ["papers"], []))
        _, data = self.call(query)
        self.assertEqual(data["documents"][0]["title"], "acoustic")

    def test_pdf_spacing_does_not_discard_a_chinese_query(self):
        self.assertEqual(retrieval._query_terms("海 湾 盐 度 调 查"), retrieval._query_terms("海湾盐度调查"))
        self.assertEqual(retrieval._query_terms("海"), [])
        self.assertEqual(retrieval._query_terms("the and of"), [])

    def test_nondefault_paths_skip_body_boost(self):
        _, full = self.call()
        did = full["documents"][0]["document_id"]
        with patch.object(retrieval, "_body_scores", side_effect=AssertionError("unexpected body boost")):
            self.call(document_ids=[did])
            self.call(variants=["coastal basin"])
            self.call(table_query="lagoon")
            self.call(query="10.8888/uniquearticle")


class OriginalPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cls.path = root / "lagoon.pdf"
        writer = PdfWriter()
        font = writer._add_object(DictionaryObject({
            NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica")}))
        for lines in (["Abstract", "Lagoon salinity was recorded. See Table 2."],
                      ["Methods", "Lagoon salinity was measured at 23 stations."],
                      ["Table 2 Salinity", "Lagoon salinity mean 13.5."],
                      ["Results", "Lagoon salinity was higher."]):
            page = writer.add_blank_page(width=440, height=320)
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 10 Tf 22 270 Td ({lines[0]}) Tj 0 -20 Td ({lines[1]}) Tj ET".encode())
            page[NameObject("/Contents")] = writer._add_object(stream)
        writer.write(cls.path)
        cls.index = Index(root / "index")
        cls.index.add_source("papers", "file", str(cls.path))
        cls.index.refresh("papers", pdf_parser="pdfium")
        with patch.dict(os.environ, EASYRAG_WORKSPACE_SOURCES='["papers"]'):
            cls.server = create_server(cls.index)

    def call(self, **params):
        with patch.dict(os.environ, EASYRAG_RERANK_MODEL="", EASYRAG_RERANK_GGUF=""):
            content, data = asyncio.run(self.server.call_tool(
                "easyrag_search", {"query": "lagoon salinity", **params}))
        self.assertEqual(json.loads(content[0].text).get("original_page"), data.get("original_page"))
        return data

    def test_opt_in_reads_fresh_physical_pages(self):
        import hashlib
        self.assertNotIn("original_page", self.call())
        for number, focus in enumerate(("abstract", "methods", "table"), 1):
            page = self.call(open_page=focus)["original_page"]
            self.assertEqual(page["status"], "opened")
            self.assertEqual(page["physical_page"], number)
            self.assertIn(focus.casefold(), page["text"].casefold())
            self.assertEqual(page["file_sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
            self.assertEqual(page["source_state"], "same_version")
            self.assertFalse(page["truncated"])

    def test_table_hints_do_not_parse_grids(self):
        with patch("easyrag.table_retrieval._original_tables", side_effect=AssertionError("unexpected parse")):
            page = self.call(open_page="abstract")["original_page"]
        self.assertTrue(any(hint["physical_page"] == 3 and hint["status"] == "caption_candidate"
                            for hint in page["referenced_tables"]))

    def test_neighbor_check_is_bounded_and_revalidates_the_original(self):
        page = self.call(open_page="methods", compact=True)["original_page"]
        self.assertEqual(page["checked_pages"], [1, 2, 3, 4])
        self.assertEqual(page["physical_page"], 2)
        self.assertIn("23 stations", page["text"])
        self.assertNotIn("13.5", page["text"])
        self.assertLessEqual(abs(page["index_page"] - page["physical_page"]), 2)

    def test_ordinary_question_returns_citable_passage_from_the_opened_page(self):
        response = asyncio.run(self.server.call_tool("easyrag_search", {
            "query": "Lagoon salinity methods", "profile": "balanced", "open_page": "auto", "compact": True}))
        page = response[1]["original_page"]
        self.assertEqual((page["focus"], page["physical_page"]), ("methods", 2))
        self.assertTrue(page["passages"])
        row = self.index.read(page["passages"][0]["evidence_id"], 0)
        self.assertEqual(row["locator"]["physical_page"], page["physical_page"])
        self.assertEqual(row["document_id"], page["document_id"])
        self.assertIn("23 stations", row["quote"])

    def test_compare_only_returns_passages_checked_on_their_own_page(self):
        args = {"request": {"query": "Lagoon salinity methods"}, "profile": "balanced",
                "requirements": [{"key": "sites", "description": "Study sites",
                                  "search_terms": "lagoon stations"}]}
        _, reply = asyncio.run(self.server.call_tool("easyrag_begin_evidence_check", args))
        doc = reply["initial_search"]["documents"][0]
        page = doc["original"]
        self.assertEqual(page["source_state"], "same_version")
        self.assertEqual(page["physical_page"], 2)
        target = page["passages"][0]
        row = self.index.read(target["evidence_id"], 0)
        self.assertEqual(row["document_id"], doc["document_id"])
        self.assertEqual(row["locator"]["physical_page"], target["physical_page"])
        self.assertEqual(row["quote"], target["quote"])
        original = self.path.read_bytes()
        try:
            self.path.write_bytes(original.replace(b"23 stations", b"98 stations"))
            _, changed = asyncio.run(self.server.call_tool("easyrag_begin_evidence_check", args))
            missing = changed["initial_search"]["documents"][0]["original"]
            self.assertEqual(missing["status"], "unavailable")
            self.assertNotIn("passages", missing)
        finally:
            self.path.write_bytes(original)

    def test_citation_anchors_accept_fullwidth_punctuation_but_reject_changed_values(self):
        from easyrag.brief import bind_passages
        paper = self.call()["documents"][0]
        page = self.call(open_page="methods")["original_page"]
        page["text"] = page["text"].replace("stations.", "stations．")
        bind_passages(self.index, paper, page, "stations", [], include_text=True)
        self.assertTrue(any("23 stations" in s["quote"] for s in page["passages"]))
        page["text"] = page["text"].replace("23 stations", "98 stations")
        bind_passages(self.index, paper, page, "stations", [], include_text=True)
        self.assertFalse(any("23 stations" in s["quote"] for s in page["passages"]))
        page["file_sha256"] = "0" * 64
        bind_passages(self.index, paper, page, "stations", [])
        self.assertEqual(page["passages"], [])

    def test_compact_page_rechecks_bytes_even_with_cached_text(self):
        from easyrag.fast_index import ResidentIndex
        resident = ResidentIndex(self.index.db_path)
        original = self.path.read_bytes()
        with patch.object(self.index, "resident", resident):
            try:
                brief = self.call(open_page="methods", compact=True)
                self.assertIn("evidence_id", brief["documents"][0])
                self.assertNotIn("evidence", brief["documents"][0])
                self.assertEqual(brief["original_page"]["status"], "opened")
                self.assertTrue(resident.page_text.items)
                self.path.write_bytes(original.replace(b"23 stations", b"98 stations"))
                self.assertEqual(self.call(open_page="methods", compact=True)["original_page"]["status"],
                                 "unavailable")
            finally:
                self.path.write_bytes(original)
                resident.close()

    def test_changed_and_missing_pdf_cannot_be_reported_as_opened(self):
        original = self.path.read_bytes()
        try:
            changed = original.replace(b"23 stations", b"98 stations")
            self.assertNotEqual(changed, original)
            self.path.write_bytes(changed)
            page = self.call(open_page="methods")["original_page"]
            self.assertEqual(page["status"], "unavailable")
            self.assertNotIn("text", page)
            self.path.unlink()
            self.assertEqual(self.call(open_page="best")["original_page"]["status"], "unavailable")
        finally:
            self.path.write_bytes(original)

    def test_scope_and_synthetic_cannot_read_original(self):
        from easyrag.research import open_lookup_page
        with self.assertRaises(ToolError):
            self.call(open_page="best", sources=["other"])
        paper = self.call()["documents"][0]
        paper["evidence"][0]["metadata"]["synthetic"] = True
        self.assertEqual(open_lookup_page(self.index, paper)["status"], "not_applicable")
        with self.assertRaises(ToolError):
            self.call(open_page="not-a-section")

    def test_reranker_preserves_candidates_and_ignores_invalid_scores(self):
        from easyrag.research import rerank_lookup
        for scores, applied in (([0.0, 1.0, 0.5], True), ([float("nan")] * 3, False), ([], False)):
            data = self.call(evidence_per_document=3)
            before = [s["evidence_id"] for s in data["documents"][0]["evidence"]]
            with patch.dict(os.environ, EASYRAG_RERANK_MODEL="configured"), patch(
                    "easyrag.research.rerank_scores", return_value=scores):
                rerank_lookup(data, "lagoon", [])
            after = [s["evidence_id"] for s in data["documents"][0]["evidence"]]
            self.assertEqual(data["rerank"]["status"], "applied" if applied else "unavailable")
            self.assertCountEqual(after, before)
            self.assertEqual(after[0], before[int(applied)])

    def test_unconfigured_reranker_never_loads_weights(self):
        from easyrag.research import rerank_lookup
        data = self.call()
        with patch.dict(os.environ, EASYRAG_RERANK_MODEL="", EASYRAG_RERANK_GGUF=""), patch(
                "easyrag.research.rerank_scores", side_effect=AssertionError("unexpected inference")):
            rerank_lookup(data, "lagoon", [])
        self.assertNotIn("rerank", data)


if __name__ == "__main__":
    unittest.main()
