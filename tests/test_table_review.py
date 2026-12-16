import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from pypdf import PdfWriter
from pydantic import ValidationError

from easyrag.index import Index
from easyrag.page_evidence import native_cells
from easyrag.table_answer import format_answer
from easyrag.table_axes import recover_axes, select_axes
from easyrag.table_review import TableReading, TableReviews, _risk


class PrintedAxesTests(unittest.TestCase):
    @staticmethod
    def grid(rows, **kwargs):
        boxes = [[[j*10, i*10, j*10+8, i*10+8] if text else None for j, text in enumerate(row)]
                 for i, row in enumerate(rows)]
        columns = [[dict(text=text, bbox=boxes[0][j])] for j, text in enumerate(rows[0])]
        paths = [[dict(text=row[0], bbox=boxes[i][0])] if row[0] else [] for i, row in enumerate(rows)]
        return recover_axes(dict(rows=rows, cell_boxes=boxes, header_rows=1, column_paths=columns,
                                 row_paths=paths, **kwargs))

    def test_repeated_panels_do_not_borrow_left_labels(self):
        headers = ["植物名称", "干季", "雨季"]
        body = ["黄花", "1", "2", "白花", "3", "4"]
        grid = self.grid([headers*2, body])
        self.assertEqual(list(native_cells(grid))[-1]["row_label_path"],
                         [{"text": "白花", "bbox": grid["cell_boxes"][1][3]}])
        q = "表1白花的干季和雨季分别是多少？"
        self.assertEqual(set(select_axes(grid, q)["positions"]), {(1, 4), (1, 5)})
        self.assertIsNone(select_axes(grid, q.replace("白花", "白花和紫花")))
        self.assertIsNone(select_axes(self.grid([headers*2, body, body]), q))
        self.assertNotIn("panel_width", self.grid([headers + ["类别", "干季", "雨季"], body]))

    def test_group_requires_complete_cycle_and_exact_model_and_metric(self):
        rows = [["分区", "模型 Model", "AICc", "ΔAICc", "Wi"],
                ["北部", "1", "10", "0", "0.4"], ["North", "2", "11", "1", "0.3"],
                ["南部", "1", "21", "1", "0.2"], ["South", "2", "20", "0", "0.7"]]
        grid = self.grid(rows)
        self.assertEqual([p["text"] for p in grid["row_paths"][4]], ["南部", "South", "模型 Model", "2"])
        q = "表3南部模型2的 AICc 和 Wi 分别是多少？"
        self.assertEqual(set(select_axes(grid, q)["positions"]), {(4, 2), (4, 4)})
        self.assertEqual(set(select_axes(grid, "表3模型2，南部下的 AICc 和 Wi 是多少？")["positions"]),
                         {(4, 2), (4, 4)})
        self.assertEqual(set(select_axes(grid, q.replace("AICc", "ΔAICc"))["positions"]), {(4, 3), (4, 4)})
        self.assertEqual(select_axes(grid, q.replace("南部", ""))["groups"], ["北部", "南部"])
        self.assertEqual(select_axes(grid, q.replace("模型2", "模型12"))["reason"], "unknown_model")
        self.assertIsNone(select_axes(grid, q.replace("Wi", "R2")))
        rows[4][1] = "3"
        self.assertNotIn("grouped_rows", self.grid(rows))

    def test_paired_statistics_need_unambiguous_printed_note(self):
        rows = [["变量", "短期", "长期"], [None, "0.1*", "-0.2"], ["rate", "(0.3)", "(-0.4)"],
                [None, "1.1", "3"], ["price", "(0.1)", "(0.2)"]]
        grid = self.grid(rows, wrapped_lines=True, caption="表5 回归系数")
        q = "表5 rate 在短期和长期两列的系数和括号内的标准误"
        note = ["注：括号内为 t 值，*表示显著。"]
        self.assertIsNone(select_axes(grid, q))
        self.assertIsNone(select_axes(grid, q, note+["注：括号内为标准误。"]))
        self.assertEqual(select_axes(grid, q, note)["reason"], "statistic_mismatch")
        self.assertEqual(set(select_axes(grid, q.replace("标准误", "t值"), note)["positions"]),
                         {(1, 1), (1, 2), (2, 1), (2, 2)})
        rows[2][2] = "0.4"
        self.assertNotIn("paired_rows", self.grid(rows, wrapped_lines=True))

    def test_depth_range_is_not_a_partial_numeric_match(self):
        grid = self.grid([["深度", "估计值", "p"], ["5–20 cm", "2", "0.2"], ["15–20 cm", "3", "0.4"]])
        self.assertEqual(select_axes(grid, "表1 5-20厘米的 p 值")["positions"], {(1, 2): ("5–20 cm", "p")})
        self.assertIsNone(select_axes(grid, "表1 5-20cm 和 20-25cm 的 p 值"))
        self.assertIsNone(select_axes(grid, "表1 5-20cm 的 PDF"))

    def test_two_tier_columns_need_the_parent_and_row_code(self):
        grid = self.grid([["A", "B", "C"], ["1.2", "2.3", "1.8"], ["3.4", "4.5", "3.6"]], segmented_rows=True)
        grid["row_paths"] = [[], [{"text": "Diversity"}, {"text": "Site-X"}],
                             [{"text": "Diversity"}, {"text": "Site-Y"}]]
        grid["column_paths"][1].insert(0, {"text": "林下"})
        self.assertEqual(select_axes(grid, "表2 Site-Y 在林下 B 点的 Diversity")["positions"],
                         {(2, 1): ("Diversity › Site-Y", "林下 › B")})
        self.assertFalse(select_axes(grid, "表2 Site-Y 在林外 B 点的 Diversity"))
        self.assertFalse(select_axes(grid, "表2 Site-Y 在林下 B 点的 Density"))


class TableReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "source.pdf"
        writer = PdfWriter()
        writer.add_blank_page(490, 710)
        writer.write(self.path)
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.index = Index(Path(tmp.name) / "index")
        self.reviews = TableReviews(self.index, ["papers"])
        self.doc = dict(pages=1, title="Source", file_sha256=self.digest, path=str(self.path), source="papers")
        db = patch.object(self.index, "connect").start()
        self.addCleanup(patch.stopall)
        db.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = self.doc
        self.cell = dict(requested_entity="Site B", requested_metric="Angle", text="15", column_label="Angle",
                         physical_page=1, table=1, row=3, column=2, file_sha256=self.digest, bbox=[140, 155, 164, 165],
                         row_label_path=[dict(text="Site B", bbox=[30, 155, 62, 165])],
                         column_label_path=[dict(text="Angle", bbox=[140, 125, 164, 137])])
        self.evidence = dict(locator={"path": str(self.path), "file_sha256": self.digest, "physical_page": 1},
                             table_cells=[self.cell], source="papers")
        self.search = dict(documents=[dict(document_id="d", evidence=[self.evidence])])
        self.answer = format_answer(
            [dict(entity="Site B", metric="Angle", status="located", value="15", citation=1),
             dict(entity="Site B", metric="Gap", status="missing")],
            [dict(number=1, physical_page=1, table=1, row=3, column=2, url=self.path.as_uri()+"#page=1")])

    def begin(self):
        return self.reviews.begin(self.search, self.answer)["handoff"]["review_id"]

    def observed(self):
        key = self.begin()
        meta, png = self.reviews.view(key, 2)
        self.assertEqual(meta["source"]["image_sha256"], hashlib.sha256(png).hexdigest())
        self.assertEqual(meta["source"]["bbox"], [0, 113, 490, 175])
        self.assertEqual([t["slot"] for t in meta["targets"]], [2])
        return key, TableReading(slot=2, view_id=meta["view_id"], verdict="read", row_labels=["Site B"],
                                 column_labels=["Gap"], value="8.5 m")

    def test_render_and_record_keeps_provenance(self):
        key, x = self.observed()
        out = self.reviews.record(key, [x])
        self.assertFalse(out["complete"])
        self.assertTrue(out["coverage_complete"])
        self.assertEqual(out["records"][0], self.answer["records"][0])
        self.assertEqual(out["records"][1]["status"], "agent_read")
        self.assertEqual(out["citations"][1]["file_sha256"], self.digest)
        self.assertEqual(out["citations"][1]["via"], "agent_visual")
        self.assertIn("智能体读图", out["answer_markdown"])
        self.assertEqual(self.reviews.record(key, []), out)
        with self.assertRaises(ValueError):
            self.reviews.record(key, [x])

    def test_prevent_overwrite_and_bad_axes(self):
        key, x = self.observed()
        for changes in [dict(slot=1), dict(row_labels=["Site A"]), dict(column_labels=["Slope"]),
                        dict(view_id="forged"), dict(value="—"), dict(value=None), dict(verdict="unclear")]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.reviews.record(key, [x.model_copy(update=changes)])
        with self.assertRaises(ValueError):
            self.reviews.record(key, [x, x])
        with self.assertRaises(ValidationError):
            TableReading(**x.model_dump(), physical_page=7)
        self.assertEqual(self.reviews.record(key, [])["pending_slots"], [2])

    def test_review_is_scoped_and_atomic(self):
        key, x = self.observed()
        other = self.begin()
        with self.assertRaises(ValueError):
            self.reviews.record(other, [x])
        self.doc["source"] = "private"
        with self.assertRaises(ValueError):
            self.reviews.view(key, 2)
        with self.assertRaises(ValueError):
            self.reviews.record(key, [x])

    def test_reject_modified_file(self):
        key, x = self.observed()
        self.path.write_bytes(b"modified")
        with self.assertRaises(ValueError):
            self.reviews.record(key, [x])
        with self.assertRaises(ValueError):
            self.reviews.view(key, 2)

    def test_conflict_remains_missing(self):
        key, x = self.observed()
        r = self.reviews.record(key, [TableReading(slot=2, view_id=x.view_id, verdict="conflict")])
        self.assertEqual(r["next_step"], "report_partial")
        self.assertFalse(r["coverage_complete"])
        self.assertEqual(r["records"][1]["status"], "missing")
        self.assertEqual(len(r["citations"]), 1)

    def test_expiry_and_no_implicit_render(self):
        with patch.object(self.index, "render_page") as render:
            key = self.begin()
            render.assert_not_called()
        with patch("easyrag.table_review.monotonic", return_value=10**15), self.assertRaises(ValueError):
            self.reviews.view(key, 2)

    def test_no_region_without_row_or_visual_capability(self):
        self.search["evidence_follow_up"] = {"stop_reason": "verified"}
        r = self.reviews.begin(self.search, self.answer, images=False)
        self.assertEqual(r["handoff"]["reason"], "readback_unverified")
        self.assertEqual(r["handoff"]["next_step"], "review_text")
        self.assertNotIn("review_id", r["handoff"])
        self.answer["records"][1]["entity"] = "not found"
        self.assertEqual(self.reviews.begin(self.search, self.answer)["handoff"]["next_step"], "review_text")
        self.evidence["table_cells"] = []
        self.assertEqual(self.reviews.begin(self.search, self.answer)["handoff"]["next_step"], "refine_search")
        self.search["ambiguous_tables"] = [{"title": "Other"}]
        self.assertEqual(self.reviews.begin(self.search, self.answer)["handoff"]["next_step"], "disambiguate_source")
        self.assertFalse(self.reviews.sessions)

    def test_row_label_merged_with_first_value_needs_visual_review(self):
        self.cell.update(text="Site B 15", bbox=[30, 155, 164, 165])
        self.cell["row_label_path"] = [dict(text="Site B 15", bbox=list(self.cell["bbox"]))]
        self.answer["records"][0]["value"] = self.cell["text"]
        self.answer["records"].pop()
        self.answer["complete"] = True
        checked = self.reviews.begin(self.search, self.answer)
        self.assertFalse(checked["complete"])
        self.assertEqual(checked["records"][0]["review_reason"], "row_label_is_value")
        self.assertEqual(checked["citations"], [])
        self.assertEqual(checked["handoff"]["next_step"], "review_regions")
        self.cell["row_label_path"][0]["bbox"] = [6, 155, 27, 165]
        self.assertIsNone(_risk(self.cell))

    def test_risks_and_clean_answers(self):
        self.answer["records"].pop()
        self.answer["complete"] = True
        self.assertEqual(self.reviews.begin(self.search, self.answer), self.answer)
        for text in ["15 ± 2", "15.0 ± 2.0", "15.0–18.0", "1.20"]:
            self.assertIsNone(_risk(dict(self.cell, text=text)))
        for text in ["(cid:2) 2.17", "0.14 0.12 0.18", "正向 正向"]:
            raw = deepcopy(self.cell)
            self.cell.update(text=text, bbox=[140, 155, 168, 190])
            r = self.reviews.begin(self.search, self.answer)
            self.assertFalse(r["complete"])
            self.assertEqual(r["handoff"]["next_step"], "review_regions")
            self.assertEqual(r["citations"], [])
            self.cell.update(raw)

    def test_literal_axis_matching_and_substrings(self):
        from easyrag.table_review import _matches_labels

        self.assertFalse(_matches_labels("对照", ["非对照"]))
        self.assertFalse(_matches_labels("Category I", ["Category III"]))
        self.assertFalse(_matches_labels("A › 1", ["A", "10"]))
        self.assertFalse(_matches_labels("A › 1", ["B", "1"]))
        self.assertTrue(_matches_labels("A › 间距", ["A", "间距（m）"]))
        self.assertTrue(_matches_labels("0~20", ["0–20"]))

    def test_shared_view_for_multiple_slots(self):
        self.answer["records"].append(dict(entity="Site B", metric="Area", status="missing"))
        result = self.reviews.begin(self.search, self.answer)
        h = result["handoff"]
        self.assertEqual(h["regions"][0]["slots"], [2, 3])
        key = h["review_id"]
        info, _ = self.reviews.view(key, 3)
        first = TableReading(slot=2, view_id=info["view_id"], verdict="read", row_labels=["Site B"],
                             column_labels=["Gap"], value="7")
        outcome = self.reviews.record(key, [first])
        self.assertEqual(outcome["pending_slots"], [3])
        self.assertEqual(outcome["next_step"], "review_regions")
        out = self.reviews.record(key, [first.model_copy(update={"slot": 3, "column_labels": ["Area"]})])
        self.assertTrue(out["coverage_complete"])
        self.assertEqual(len(out["citations"]), 3)

    def test_no_leaking_to_another_scope(self):
        reviews = TableReviews(self.index, ["different"])
        h = reviews.begin(self.search, self.answer)["handoff"]
        with self.assertRaises(ValueError):
            reviews.view(h["review_id"], 2)

    def test_mcp_scope_and_text_only(self):
        import asyncio
        import os
        from easyrag.server import create_server
        from mcp.shared.memory import create_connected_server_and_client_session

        async def run():
            with patch.dict(os.environ, EASYRAG_WORKSPACE_SOURCES='["papers"]'), \
                    patch.object(self.index, "document", return_value={"source": "papers"}), \
                    patch("easyrag.server.search_interactive", return_value={**self.search, "profile": "hybrid"}) as search, \
                    patch("easyrag.table_answer.table_answer", return_value=self.answer):
                server = create_server(self.index)
                async with create_connected_server_and_client_session(server._mcp_server) as client:
                    result = await client.call_tool("easyrag_table_answer", {
                        "query": "Table 3", "can_view_images": False, "document_ids": ["d"], "variants": ["表3"]})
                    self.assertFalse(result.isError)
                    self.assertEqual(result.structuredContent["handoff"]["next_step"], "review_text")
                    self.assertEqual(search.call_args.kwargs["document_ids"], ["d"])
                    self.assertEqual(search.call_args.kwargs["sources"], ["papers"])
                    self.assertEqual(search.call_args.kwargs["variants"], ["表3"])
                    self.assertFalse(any(c.type == "image" for c in result.content))
                    bad = await client.call_tool("easyrag_table_answer", {"query": "Table 3", "sources": ["private"]})
                    self.assertTrue(bad.isError)
                    search.assert_called_once()
        asyncio.run(run())
