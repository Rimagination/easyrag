"""Offline checks on generated originals, using the real index and MCP tools."""
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from easyrag import page_coverage, sections
from easyrag.index import Index
from easyrag.page_evidence import import_page_layers


def write_pdf(path, bookmarks=True, extra=False):
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({NameObject(k): NameObject(v) for k, v in (
        ("/Type", "/Font"), ("/Subtype", "/Type1"), ("/BaseFont", "/Helvetica"))})
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    stream = DecodedStreamObject()
    lines = ["1 Methods", "We visited the upland sites in June.", "1.1 Sampling design",
             "The north plots were selected at random.", "2 Results", "All sites were retained."]
    stream.set_data(("BT /F1 12 Tf 40 745 Td 19 TL " + " ".join(
        f"({s}) Tj T*" for s in lines) + " ET").encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    writer.add_blank_page(width=612, height=792)
    if bookmarks:
        parent = writer.add_outline_item("Methods", 0)
        writer.add_outline_item("Sampling design", 0, parent=parent)
        if extra:
            writer.add_outline_item("Field notes", 0, parent=parent)
        writer.add_outline_item("Results", 0)
        writer.add_outline_item("Appendix A", 1)
    writer.write(path)


class NavigationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "papers"
        self.path.mkdir()
        self.index = Index(Path(tmp.name) / "local")
        self.index.add_source("papers", "folder", str(self.path))

    def refresh(self):
        self.index.refresh("papers", pdf_parser="pdfium")
        with self.index.connect() as db:
            return db.execute("SELECT id FROM documents").fetchone()[0]

    def test_bookmarks_one_page_subsections_and_coordinates(self):
        pdf = self.path / "study.pdf"
        write_pdf(pdf)
        doc = self.refresh()
        tree = sections.outline(self.index, doc)
        root, methods, sampling, results, appendix = tree["nodes"]
        self.assertEqual(methods["parent_id"], root["section_id"])
        self.assertEqual(sampling["parent_id"], methods["section_id"])
        self.assertEqual(results["parent_id"], root["section_id"])
        self.assertEqual(sampling["origin"], "bookmark")
        self.assertEqual(appendix["origin"], "bookmark_page")
        self.assertEqual(appendix["first_page"], 2)
        self.assertEqual(tree["index_coverage"]["review_pages"], [2])
        self.assertEqual(sections.read_section(self.index, doc, appendix["section_id"])["review_pages"], [2])
        for children in (True, False):
            read = sections.read_section(self.index, doc, methods["section_id"], include_children=children)
            text = "".join(p["quote"] for p in read["passages"])
            self.assertEqual("at random" in text, children)
            if children:
                self.assertEqual(methods["subtree_chars"], len(text))
            self.assertIn("June", text)
            self.assertNotIn("Results", text)
            for p in read["passages"]:
                original = self.index.read(p["evidence_id"], 0)["quote"]
                self.assertEqual(original[p["char_start"]:p["char_end"]], p["quote"])
                self.assertEqual(p["physical_page"], 1)
                self.assertEqual(p["locator"]["status"], "unique_page_text")
                self.assertEqual(len(p["locator"]["text_bbox"]), 4)
        check = page_coverage.coverage(self.index, doc, limit=1)
        self.assertEqual(check["next_page"], 2)
        self.assertEqual(check["pages"][0]["status"], "text")
        last = page_coverage.coverage(self.index, doc, first_page=2)
        self.assertEqual(last["pages"][0]["status"], "no_text")
        self.assertIsNone(last["next_page"])
        pdf.write_bytes(b"different original")
        with self.assertRaises(ValueError):
            sections.read_section(self.index, doc, sampling["section_id"])

    def test_pdfium_without_bookmarks_and_missing_index_text(self):
        write_pdf(self.path / "study.pdf", bookmarks=False)
        doc = self.refresh()
        tree = sections.outline(self.index, doc)
        _, methods, sampling, results = tree["nodes"]
        self.assertEqual(sampling["origin"], "inferred")
        self.assertEqual(sampling["parent_id"], methods["section_id"])
        self.assertEqual(results["depth"], 1)
        with self.index.connect(write=True) as db:
            db.execute("DELETE FROM evidence WHERE document_id=?", (doc,))
        self.assertEqual(page_coverage.coverage(self.index, doc)["pages"][0]["status"], "index_gap")
        self.assertIn("no_headings_found", sections.outline(self.index, doc)["warnings"])

    def test_complete_tree_duplicate_titles_and_exact_continuations(self):
        path = self.path / "long.md"
        path.write_text("# 研究\n" + "".join(
            f"## 采样\n第{i}组\n" for i in range(120)) + "细节。" * 240, encoding="utf8")
        doc = self.refresh()
        first = sections.outline(self.index, doc, limit=100)
        last = sections.outline(self.index, doc, offset=first["next_offset"], revision=first["revision"])
        nodes = first["nodes"] + last["nodes"]
        self.assertEqual(len(nodes), 122)
        self.assertEqual(len({n["section_id"] for n in nodes}), 122)
        self.assertIsNone(last["next_offset"])
        self.assertEqual(nodes[-1]["parent_id"], nodes[1]["section_id"])
        sid = nodes[-1]["section_id"]
        self.assertEqual(sections.outline(self.index, self.refresh())["revision"], first["revision"])
        pos, chunks = 0, []
        while pos is not None:
            read = sections.read_section(self.index, doc, sid, offset=pos, max_chars=256)
            self.assertEqual(read["path"], ["研究", "采样"])
            text = "".join(p["quote"] for p in read["passages"])
            self.assertLessEqual(len(text), 256)
            self.assertTrue(text)
            chunks.append(text)
            pos = read["next_offset"]
        self.assertEqual("".join(chunks), "采样第119组\n" + "细节。" * 240)
        path.write_text("# 修改后的文档\n新段落", encoding="utf8")
        new_doc = self.refresh()
        with self.assertRaises(ValueError):
            sections.read_section(self.index, new_doc, sid)
        with self.assertRaises(ValueError):
            sections.outline(self.index, new_doc, revision=first["revision"])

    def test_unlocated_sibling_keeps_text_for_review(self):
        write_pdf(self.path / "study.pdf", extra=True)
        doc = self.refresh()
        tree = sections.outline(self.index, doc)
        _, methods, sampling, notes, results, _ = tree["nodes"]
        self.assertEqual(notes["parent_id"], methods["section_id"])
        self.assertEqual(sampling["end_boundary"], "page_only")
        for node in (sampling, notes):
            section = sections.read_section(self.index, doc, node["section_id"])
            self.assertEqual(section["review_pages"], [1])
            self.assertIn("at random", "".join(p["quote"] for p in section["passages"]))
            self.assertNotIn("Results", "".join(p["quote"] for p in section["passages"]))
            self.assertTrue(all(p["boundary_uncertain"] for p in section["passages"]))
        self.assertEqual(results["title"], "Results")

    def test_recovered_page_keeps_ocr_provenance_and_invalidates_revision(self):
        write_pdf(self.path / "study.pdf")
        doc = self.refresh()
        old = sections.outline(self.index, doc)
        path = self.path.parent / "page.json"
        page = dict(file_sha256=old["file_sha256"], physical_page=2, page_size=[612, 792],
                    status="text", blocks=[dict(kind="text", bbox=[40, 60, 400, 90],
                    text="The supplementary field record describes a second sampling interval.")])
        path.write_text(json.dumps(dict(schema="easyrag.page-evidence.v1", pages=[page])), encoding="utf8")
        import_page_layers(self.index, path)
        with self.assertRaises(ValueError):
            sections.read_section(self.index, doc, old["nodes"][-1]["section_id"])
        node = sections.outline(self.index, doc)["nodes"][-1]
        new = sections.read_section(self.index, doc, node["section_id"])
        loc = new["passages"][0]["locator"]
        self.assertEqual(loc["status"], "review_ocr")
        self.assertNotIn("text_bbox", loc)
        self.assertEqual(loc["block_bbox"], [40, 60, 400, 90])
        self.assertEqual(page_coverage.coverage(self.index, doc)["pages"][1]["status"], "recovered")

    def test_chinese_levels_and_page_signals(self):
        text = "第一章 研究概况\n第一节 样地选择\n2.1.1 样方面积\n第二章 结果\n32.1 kg per plot"
        doc = dict(id="d", title="样地", digest="x", source="test", file_sha256="y", pages=4, empty_pages="[]")
        entries = [(i, str(i), quote, dict(kind="text")) for i, quote in enumerate(
            [text, "页眉 2\n图注\n2", "页眉 3\n\ufffd\ufffd\ufffd\n3", "页眉 4\n4"], 1)]
        with patch.object(sections, "_bookmarks", return_value=({}, [])):
            tree = sections.Tree(doc, entries, {}, object())
        self.assertEqual([n.level for n in tree.nodes], [0, 1, 2, 3, 1])
        self.assertEqual([r["status"] for r in tree.pages[1:]], ["sparse", "suspect_encoding", "labels_only"])
        caption = (1, "x", "Figure 2. The estimated distribution across sites over a four year period.",
                   dict(kind="text", parser="pdfium"))
        self.assertEqual(page_coverage.page_report(doc, [caption], {})[0]["status"], "labels_only")

    def test_bookmarks_protect_parents_and_keep_table_contents(self):
        rows = [
            "Journal header\n1\n3 Methods\n3.1 Measurements\n3.1.1 Water\n1 Oxygen\n6 Salinity",
            "Methods\n2\nDiscussion\n3.1.2 Plants\nCounts in sample plots.\n3.2 Analysis\nLast paragraph.",
            "Journal header\n3\n4 Results\nCompletely separate results.",
        ]
        marks = {1: [(1, "3 Methods"), (2, "3.1 Measurements"), (3, "3.1.1 Water")],
                 2: [(3, "3.1.2 Plants"), (2, "3.2 Analysis")], 3: [(1, "4 Results")]}
        doc = dict(id="d", title="Article", digest="x", source="test", file_sha256="y", pages=3, empty_pages="[]")
        entries = [(i, str(i), text, dict(kind="text")) for i, text in enumerate(rows, 1)]
        with patch.object(sections, "_bookmarks", return_value=(marks, [])):
            tree = sections.Tree(doc, entries, {}, object())
        self.assertEqual([n.parent for n in tree.nodes], [None, 0, 1, 2, 2, 1, 0])
        self.assertEqual(tree.describe(1)["last_page"], 2)
        self.assertEqual(tree.describe(6)["first_page"], 3)
        chapter = tree.nodes[1]
        text = "".join(p.text[p.start:p.end] for p in tree.parts[chapter.first:chapter.stop])
        self.assertIn("6 Salinity", text)
        self.assertTrue(text.endswith("Last paragraph."))
        self.assertEqual("".join(p.text[p.start:p.end] for p in tree.parts), "".join(rows))

    def test_fill_missing_headings_without_adopting_a_bookmarked_child(self):
        text = ("1 Introduction\n1.1 Overview\n1.2 Added detail\n1.2.1 Extra evidence\n"
                "1.9 Wrong order\n1.3 Prior work\n2 Methods\n2.1 Sampling\n3 Results\n"
                "6 Salinity\n4.2 Wrong parent\n一、某科 Species\nReferences")
        marks = {1: [(1, "1 Introduction"), (2, "1.1 Overview"), (2, "1.3 Prior work"), (1, "3 Results")]}
        doc = dict(id="d", title="Article", digest="x", source="test", file_sha256="y", pages=1, empty_pages="[]")
        with patch.object(sections, "_bookmarks", return_value=(marks, [])):
            tree = sections.Tree(doc, [(1, "a", text, dict(kind="text"))], {}, object())
        self.assertEqual([n.title for n in tree.nodes if n.origin == "inferred"],
                         ["1.2 Added detail", "1.2.1 Extra evidence", "2 Methods", "2.1 Sampling", "References"])
        self.assertEqual(tree.path(4), ["1 Introduction", "1.2 Added detail", "1.2.1 Extra evidence"])
        self.assertEqual(tree.path(5), ["1 Introduction", "1.3 Prior work"])
        self.assertEqual(tree.path(7), ["2 Methods", "2.1 Sampling"])

    def test_printed_contents_offsets_wrapped_titles_running_lines_and_numbers(self):
        pages = [
            "Table of Contents\n1 Methods ..... 1\n1.1 Sampling\nprotocol ..... 1\n"
            "1.1.1 Leaf area ..... 2\n1.2 Statistics ..... 3\n2 Results ..... 4",
            "Field journal\n1 J. Smith\n1 Methods\n1.1 Sampling\nprotocol\nSite and design.",
            "Field journal\n2 J. Smith\n1.1.1 Leaf area\nWe took samples at 5 m and\n"
            "11.25 m along each transect. Samples were\nprocessed the same day.\n"
            "1.1.1.1 Instrument\nUse a scanner.",
            "Field journal\n3 J. Smith\n1.2 Statistics\nWe added\n1 unit to each measurement before modelling.",
            "Field journal\n4 J. Smith\n2 Results\nThe experiment was completed.",
        ]
        doc = dict(id="d", title="Article", digest="x", source="test", file_sha256="y", pages=5, empty_pages="[]")
        entries = [(i, str(i), text, dict(kind="text")) for i, text in enumerate(pages, 1)]
        with patch.object(sections, "_bookmarks", return_value=({}, [])):
            tree = sections.Tree(doc, entries, {}, object())
        self.assertEqual(tree.structure["page_offset"], 1)
        self.assertEqual(tree.structure["matched_entries"], 5)
        self.assertEqual([n.title for n in tree.nodes],
                         ["Article", "Table of Contents", "1 Methods", "1.1 Sampling protocol",
                          "1.1.1 Leaf area", "1.1.1.1 Instrument", "1.2 Statistics", "2 Results"])
        self.assertEqual(tree.path(5), [n.title for n in tree.nodes[2:6]])
        self.assertEqual(tree.describe(2)["last_page"], 4)
        self.assertEqual(tree.nodes[5].origin, "inferred")
        parts = tree.parts[tree.nodes[2].first:tree.nodes[2].stop]
        text = "".join(p.text[p.start:p.end] for p in parts)
        self.assertNotIn("J. Smith", text)
        self.assertNotIn("Field journal", text)
        self.assertNotIn("2 Results", text)
        self.assertIn("11.25 m", text)
        self.assertIn("1 unit", text)

    def test_no_toc_measurement_and_table_rows_do_not_start_sections(self):
        pages = ["1 Methods\nWe counted biomass per plot at\n11.25 m along each transect",
                 "1.1 Sites\nTable 1. Sites\n1 North\n2 Central\n3 South\n"
                 "1.25 Species A\n7.50 Species B\n1.25 Species C\n7.50 Species D",
                 "2 Results\nA total of 14 plants were counted."]
        doc = dict(id="d", title="Article", digest="x", source="test", file_sha256="y", pages=3, empty_pages="[]")
        entries = [(i, str(i), s, dict(kind="text")) for i, s in enumerate(pages, 1)]
        with patch.object(sections, "_bookmarks", return_value=({}, [])):
            tree = sections.Tree(doc, entries, {}, object())
        self.assertEqual(tree.structure["strategy"], "body")
        self.assertEqual([n.title for n in tree.nodes], ["Article", "1 Methods", "1.1 Sites", "2 Results"])
        self.assertEqual(tree.path(2), ["1 Methods", "1.1 Sites"])

    def test_incomplete_last_sentence_reads_same_original_without_crossing_sibling(self):
        write_pdf(self.path / "study.pdf", bookmarks=False)
        doc = self.refresh()
        with self.index.connect(write=True) as db:
            db.execute("UPDATE evidence SET quote=replace(quote, ' selected at random.', '') "
                       "WHERE document_id=?", (doc,))
        sid = sections.outline(self.index, doc)["nodes"][2]["section_id"]
        result = sections.read_section(self.index, doc, sid)
        self.assertIsNone(result["next_offset"])
        self.assertEqual(result["review_pages"], [1])
        self.assertNotIn("at random", result["passages"][-1]["quote"])
        self.assertEqual(result["end_check"]["status"], "original_continuation")
        self.assertEqual(result["end_check"]["quote"], "selected at random.")
        self.assertEqual(result["end_check"]["physical_page"], 1)

    def test_end_check_respects_budget_and_next_heading(self):
        from easyrag import printed_outline
        tail = "The plots were selected at random and"
        last = dict(quote=tail, kind="text", physical_page=1, evidence_id="a")
        with patch.object(printed_outline, "_native_text", return_value=tail + "\n11.25 m was sampled.\n2 Results"):
            check = printed_outline.check_end(None, last, 1, "2 Results", 12)
            self.assertLessEqual(len(check["quote"]), 12)
            self.assertNotIn("quote", printed_outline.check_end(None, last, 1, "2 Results", 0))
        with patch.object(printed_outline, "_native_text", return_value=tail + "\n2 Results\nOther data."):
            self.assertNotIn("quote", printed_outline.check_end(None, last, 1, "2 Results", 500))
        with patch.object(printed_outline, "_native_text", return_value=tail + ", more data.\n2 Results"):
            check = printed_outline.check_end(None, dict(last, quote=tail + ","), 1, "2 Results", 500)
            self.assertEqual(check["quote"], "more data.")
        formula = "Initial weight / final weight\n(3),"
        with patch.object(printed_outline, "_native_text", return_value=formula + "\n2 Results\nData."):
            self.assertIsNone(printed_outline.check_end(None, dict(last, quote=formula), 1, "2 Results", 500))
        with patch.object(printed_outline, "_native_text", side_effect=[tail, "continued here.\n2 Results"]):
            check = printed_outline.check_end(None, last, 2, "2 Results", 500)
            self.assertEqual((check["physical_page"], check["quote"]), (2, "continued here."))

    def body_tree(self, *pages):
        doc = dict(id="d", title="Test", digest="x", source="test", file_sha256="y",
                   pages=len(pages), empty_pages="[]")
        rows = [(i, str(i), text, dict(kind="text")) for i, text in enumerate(pages, 1)]
        with patch.object(sections, "_bookmarks", return_value=({}, [])):
            return sections.Tree(doc, rows, {}, object())

    def test_global_numbers_restore_range_through_list_and_footnote(self):
        pages = ["1 Introduction\n2 Methods\n2.1 Samples\nThe following were used:\n"
                 "1. Control group\n2. Another group\n3. Repeated group",
                 "2.2 Design\n2.2.1 Approach\nExposure varied from\n0.16. We\nsampled daily.\n"
                 "1 ABC= Number of days\n2.2.2 Follow up\nDone.\n3 Results\nReferences\n"
                 "321. https://doi.org/10.1016/example"]
        tree = self.body_tree(*pages)
        self.assertEqual([n.title for n in tree.nodes[1:]], [
            "1 Introduction", "2 Methods", "2.1 Samples", "2.2 Design",
            "2.2.1 Approach", "2.2.2 Follow up", "3 Results", "References"])
        self.assertEqual(tree.path(6), ["2 Methods", "2.2 Design", "2.2.2 Follow up"])
        self.assertEqual(tree.checks[2]["status"], "recovered")
        self.assertEqual(tree.checks[2]["numbered_descendants"], 4)
        node = tree.nodes[2]
        raw = "".join(p.text[p.start:p.end] for p in tree.parts[node.first:node.stop])
        self.assertEqual(raw, "".join(pages).split("\n", 1)[1].split("3 Results")[0])
        self.assertEqual("".join(p.text[p.start:p.end] for p in tree.parts), "".join(pages))

    def test_review_missing_child_or_number_after_real_sibling(self):
        tree = self.body_tree("1 Methods\n1.1 Study area\n1.3 Analysis\n2 Results\n1.4 Late entry\n3 Discussion")
        self.assertEqual(tree.checks[1]["status"], "review")
        self.assertEqual(tree.checks[1]["review_pages"], [1])
        self.assertEqual(tree.nodes[1].stop, tree.nodes[4].first)
        self.assertEqual(tree.nodes[5].parent, 0)
        self.assertEqual(tree.checks[5]["status"], "review")
        self.assertIn("check_section_numbering", tree.warnings)
        missing = self.body_tree("1 Methods\n1.1 First\n1.3 Third\n2 Results")
        self.assertEqual(missing.checks[1]["status"], "review")
        self.assertEqual(missing.nodes[1].children, 2)

    def test_font_layout_and_wrapped_title_on_real_pdf(self):
        writer = PdfWriter()
        page = writer.add_blank_page(width=612, height=792)
        fonts = DictionaryObject()
        for name, base in [("/F1", "/Helvetica"), ("/F2", "/Helvetica-Bold")]:
            fonts[NameObject(name)] = DictionaryObject({NameObject(k): NameObject(v) for k, v in (
                ("/Type", "/Font"), ("/Subtype", "/Type1"), ("/BaseFont", base))})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F2 15 Tf 40 745 Td 17 TL (1 Methods) Tj T* "
                        b"(1.1 How shade changes) Tj T* (under summer conditions) Tj T* "
                        b"/F1 10 Tf (the actual observations are described below) Tj T* "
                        b"(The list includes:) Tj 36 -18 Td (3. Temporary samples) Tj "
                        b"-36 -12 Td /F2 15 Tf (2 Results) Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
        writer.write(self.path / "layout.pdf")
        doc = self.refresh()
        result = sections.outline(self.index, doc)
        _, method, shade, findings = result["nodes"]
        self.assertEqual(shade["title"], "1.1 How shade changes under summer conditions")
        self.assertEqual(result["structure"]["joined_titles"], 1)
        self.assertEqual(result["structure"]["layout_pages"], 1)
        self.assertEqual(findings["depth"], 1)
        read = sections.read_section(self.index, doc, method["section_id"])
        self.assertIn("3. Temporary samples", "".join(p["quote"] for p in read["passages"]))
        self.assertEqual(read["section_check"]["numbered_descendants"], 1)
        direct = sections.read_section(self.index, doc, method["section_id"], include_children=False)
        self.assertIsNone(direct["section_check"])

    def test_automatic_range_repair_follows_offsets_with_no_splice(self):
        write_pdf(self.path / "sample.pdf", bookmarks=False)
        doc = self.refresh()
        long_text = "1 Methods\n1.1 First\n" + "Observation.\n"*30 + "3. Group\n1.2 Second\nRetained.\n"
        with self.index.connect(write=True) as db:
            db.execute("UPDATE evidence SET quote=? WHERE document_id=? AND page=1",
                       (long_text + "2 Results\nExcluded.", doc))
        sid = sections.outline(self.index, doc)["nodes"][1]["section_id"]
        found, offset = [], 0
        while offset is not None:
            result = sections.read_section(self.index, doc, sid, offset=offset, max_chars=256)
            self.assertEqual(result["section_check"]["status"], "recovered")
            quotes = "".join(p["quote"] for p in result["passages"])
            self.assertLessEqual(len(quotes), 256)
            found.append(quotes)
            offset = result["next_offset"]
        self.assertEqual("".join(found), long_text)

    def test_scoped_agents(self):
        from easyrag import agent_tools, workspace_agent
        from easyrag.server import create_server
        from mcp.server.fastmcp.exceptions import ToolError
        write_pdf(self.path / "study.pdf")
        doc = self.refresh()
        with patch.dict(os.environ, EASYRAG_WORKSPACE_SOURCES='["papers"]'):
            server = create_server(self.index)
        with patch.dict(os.environ, EASYRAG_WORKSPACE_SOURCES='["other"]'):
            restricted = create_server(self.index)
        args = dict(document_id=doc)
        for tool in ("easyrag_outline", "easyrag_page_coverage", "easyrag_read_section"):
            self.assertIn(tool, agent_tools.READ_TOOLS)
            self.assertIn(tool, workspace_agent.TOOLS)
            if tool == "easyrag_read_section":
                args.update(section_id=sid)
            _, output = asyncio.run(server.call_tool(tool, args))
            self.assertEqual(output["document_id"], doc)
            if tool == "easyrag_outline":
                sid = output["nodes"][1]["section_id"]
            with self.assertRaisesRegex(ToolError, "scope"):
                asyncio.run(restricted.call_tool(tool, args))
