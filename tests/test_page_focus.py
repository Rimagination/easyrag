import json
import sqlite3
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from easyrag.page_focus import _cells, _compound_aliases, _method_witness, _query_relevance, requested_page
from easyrag.pdf_tables import repair_table_paths, depth_row_keys
from easyrag.table_lookup import _imported_grid, focus_indexed_tables, match_grid
from easyrag.table_coverage import cover_grid, table_plan


class PageFocusTest(unittest.TestCase):
    def test_compressed_table_caption_keeps_the_printed_table_number(self):
        self.assertEqual(requested_page("Table2-2Alphadiversityindexes的原表里，Sobs 是多少？", []).table, "2-2")
        self.assertEqual(requested_page("Table 2-2a 的原表里，Sobs 是多少？", []).table, "2-2a")

    def test_natural_lookup_binds_a_category_and_a_value(self):
        request = requested_page("表3-2里，甲站和乙站分别是什么课程类型，延迟测验分数各是多少？", [])
        plan = table_plan(request)
        self.assertEqual(plan.entities, ("甲站", "乙站"))
        self.assertEqual(plan.metrics, ("课程类型", "延迟测验分数"))

    def test_wrapped_grid_does_not_verify_text_under_a_merged_header(self):
        request = requested_page("原表里，行「7」和「9」，列「复绿比例」各是什么值？", [])
        plan = table_plan(request)
        grid = self._grid([["序号", "绿化面积 复绿比例"], ["7", "8000 70% 工程"], ["9", "5%"]])
        grid["wrapped_lines"] = True
        self.assertIsNone(cover_grid(grid, plan, {}, _query_relevance(request)))

    def test_natural_treatment_lookup_excludes_treatment_names_from_rows(self):
        request = requested_page("原表2里，狗尾草和绵蓬在补播甲与补播乙处理的相对重要值各是多少？", [])
        plan = table_plan(request)
        self.assertEqual(plan.entities, ("狗尾草", "绵蓬"))
        self.assertEqual(plan.metrics, ("相对重要值 › 补播甲", "相对重要值 › 补播乙"))

    def test_exact_route_keeps_missing_slots_when_no_paper_is_found(self):
        request = requested_page("原表里，行「D2」，列「高度」和「间距」的值是多少？", [])
        result = {"documents": []}
        self.assertFalse(focus_indexed_tables(None, result, request, 1))
        self.assertEqual(result["evidence_follow_up"]["planned_cells"], [
            {"entity": "D2", "metric": "高度", "status": "missing"},
            {"entity": "D2", "metric": "间距", "status": "missing"},
        ])

    def test_nested_columns_require_both_levels_before_accepting_a_value(self):
        request = requested_page("原表里，行「pH」和「EC」，列「后测 › 酶 C:N」和「前测 › 酶 C:N」分别是多少？", [])
        grid = self._grid([["指标", "酶 C:N", "酶 C:P", "酶 C:N"],
                           ["pH", "1", "19", "3"], ["EC", "2", "24", "4"]])
        for index, label in enumerate(("后测", "后测", "前测"), 1):
            grid["column_paths"][index].insert(0, {"text": label})
        score = lambda *_: 0.0
        result = cover_grid(grid, table_plan(request), {}, score)
        self.assertTrue(result.complete)
        self.assertEqual({cell["text"] for cell in result.cells.values()}, {"1", "2", "3", "4"})
        grid["column_paths"][3][-1] = {"text": "酶 C:P"}
        result = cover_grid(grid, table_plan(request), {}, score)
        self.assertEqual(result.missing, [("pH", "前测 › 酶 C:N"), ("EC", "前测 › 酶 C:N")])

    def test_depth_label_centered_in_repeated_rows_applies_to_entire_group(self):
        grid = self._grid([["分层(cm)", "取样位置", "比值"],
                           [None, "前檐", "1"], ["0-10", "列间", "2"], [None, "后檐", "3"],
                           [None, "前檐", "4"], ["10-20", "列间", "5"], [None, "后檐", "6"]])
        grid["row_paths"] = [[] for _ in grid["rows"]]
        repaired = repair_table_paths(grid)
        self.assertEqual([[label["text"] for label in row] for row in repaired["row_paths"][1:]],
                         [["0-10", "前檐"], ["0-10", "列间"], ["0-10", "后檐"],
                          ["10-20", "前檐"], ["10-20", "列间"], ["10-20", "后檐"]])

    def test_table_plan_checks_every_site_and_metric_before_marking_complete(self):
        request = requested_page("相机参数表里 CA-X1 和 CB-X2 的镜头倾角、镜头间距分别是多少？", [])
        plan = table_plan(request)
        self.assertEqual(set(plan.metrics), {"pitch", "tilt"})
        self.assertEqual(plan.entities, ("CA-X1", "CB-X2"))
        grid = self._grid([["相机型号", "镜头 倾斜度/(°)", "镜头间距 /mm"],
                           ["CA-X1", "39", "5"], ["CB-X2", None, "5"]])
        gaps = cover_grid(grid, plan, {}, _query_relevance(request))
        self.assertFalse(gaps.complete)
        self.assertEqual(gaps.missing, [("CB-X2", "tilt")])
        grid["rows"][2][1] = "45"
        full = cover_grid(grid, plan, {}, _query_relevance(request))
        self.assertTrue(full.complete)
        self.assertGreater(full.score, gaps.score)
        self.assertEqual(full.cells[("CB-X2", "tilt")]["text"], "45")

    def test_table_with_matching_indicators_and_unrelated_sites_cannot_fill_the_plan(self):
        request = requested_page(
            "In the study of vocabulary diversity, what Shannon and Patrick richness indices does "
            "the diversity table give for groups Q1 and Q3?", [])
        plan = table_plan(request)
        self.assertEqual(set(plan.metrics), {"shannon", "richness"})
        wrong = self._grid([["index", "Q2", "Q4"], ["Shannon index", "1", "2"], ["Patrick richness", "3", "4"]])
        self.assertIsNone(cover_grid(wrong, plan, {}, _query_relevance(request)))

    def test_table_matches_explicit_months_within_a_single_position(self):
        request = requested_page("数据表里只看前测，3 月和 4 月的叶绿素 a、b 各是多少？", [])
        grid = self._grid([["指标", "时间", "前测", "后测"], ["叶绿素 a", "3 月", "1", "10"],
                           ["叶绿素 a", "4 月", "2", "11"], ["叶绿素 b", "3 月", "3", "12"],
                           ["叶绿素 b", "4 月", "4", "13"], ["叶绿素 b", "5 月", "5", "14"]])
        for i, row in enumerate(grid["rows"][1:], 1):
            grid["row_paths"][i].append({"text": row[1]})
        result = cover_grid(grid, table_plan(request), {}, _query_relevance(request))
        self.assertTrue(result.complete)
        self.assertEqual({cell["text"] for cell in result.cells.values()}, {"1", "2", "3", "4"})

    def test_table_reuses_centered_measure_label_only_within_its_depth_group(self):
        request = requested_page("原表里 0–5 cm 的对照 CK 与后测 Posttest，碳氮比和碳磷比各是多少？", [])
        grid = self._grid([["比值", "取样深度", "CK", "Posttest"], [None, "0~5", "1", "2"],
                           ["C:N", "5~10", "15", "16"], [None, "0~5", "3", "4"],
                           ["C:P", "5~10", "17", "18"]])
        for i in (1, 3):
            grid["row_paths"][i] = []
        grid = depth_row_keys(grid)
        result = cover_grid(grid, table_plan(request), {}, _query_relevance(request))
        self.assertTrue(result.complete)
        self.assertEqual({cell["text"] for cell in result.cells.values()}, {"1", "2", "3", "4"})

    def test_table_preserves_numeric_year_as_row_key_and_uses_age_as_a_filter(self):
        request = requested_page("词汇多样性原表里，学习年限为 2 年和 5 年的丰富度、香农指数分别是多少？", [])
        grid = self._grid([["学习年限", "词汇丰富度", "香农指数"], ["2", "11", "1.7"], ["5", "16", "2.3"]])
        grid["row_paths"] = [[], [], []]
        result = cover_grid(repair_table_paths(grid), table_plan(request), {}, _query_relevance(request))
        self.assertTrue(result.complete)
        self.assertEqual(set(result.cells), {("2", "richness"), ("2", "shannon"), ("5", "richness"), ("5", "shannon")})

    def test_literal_metrics_require_every_key_without_posthoc_metric_removal(self):
        request = requested_page("模型比较原表里 fit_a1 和 fit_a2 的 AIC 与 BIC 分别是多少？", [])
        grid = self._grid([["Model", "AIC", "BIC"], ["fit_a1", "7", "8"], ["fit_a2", "9", None]])
        plan = table_plan(request)
        self.assertEqual(plan.metrics, ("AIC", "BIC"))
        result = cover_grid(grid, plan, {}, _query_relevance(request))
        self.assertEqual(result.missing, [("fit_a2", "BIC")])

    def test_named_scope_is_checked_on_each_cell(self):
        request = requested_page("原表中只看东站，AL 和 BST 的回忆率与反应时分别是多少？", [])
        grid = self._grid([["组别", "回忆率", "反应时"], ["西站 AL", "15", "1.7"],
                           ["东站 AL", "16", "2.3"], ["东站 BST", "19", "2.5"]])
        result = cover_grid(grid, table_plan(request), {}, _query_relevance(request))
        self.assertTrue(result.complete)
        self.assertEqual({cell["text"] for cell in result.cells.values()}, {"16", "2.3", "19", "2.5"})

    def test_named_english_column_and_rows_can_be_verified_in_a_single_column_lookup(self):
        request = requested_page("种植方法表里，Winter wheat 和 Legume crops 各对应什么 Usage？",
                                 ["In the crop methods table, what is the Usage for Winter wheat and Legume crops?"])
        grid = self._grid([["Class", "Usage", "Notes"], ["Winter wheat", "winter crop", "plant in fall"],
                           ["Legume crops", "rotation crop", "mixed sowing"]])
        result = cover_grid(grid, table_plan(request), {}, _query_relevance(request))
        self.assertTrue(result.complete)
        self.assertEqual({cell["text"] for cell in result.cells.values()}, {"winter crop", "rotation crop"})

    def test_imported_table_preserves_text_measure_cells_and_original_coordinates(self):
        raw = []
        for row, texts in enumerate((('Site', 'Description', 'Relief amplitude (m)'),
                                     ('Site S1', 'Low relief', '17'), ('Site S2', 'High relief', '32'))):
            for col, text in enumerate(texts):
                raw.append({'text': text, 'column_header': row == 0, 'row_span': 1, 'col_span': 1,
                            'start_row_offset_idx': row, 'start_col_offset_idx': col,
                            'bbox': {'l': col * 10, 't': row * 10, 'r': col * 10 + 9, 'b': row * 10 + 8,
                                     'coord_origin': 'TOPLEFT'}})
        grid = _imported_grid({'page_size': [100, 100], 'table': raw}, 'Table 2 Site measurements')
        request = requested_page('In Table 2, what are the Description and Relief amplitude for S1 and S2?', [])
        outcome = cover_grid(grid, table_plan(request), {}, _query_relevance(request))
        self.assertTrue(outcome.complete)
        passage = outcome.cells['S2', 'description']
        self.assertEqual((passage['row'], passage['column'], passage['text'], passage['bbox']),
                         (3, 2, 'High relief', [10, 20, 19, 28]))

    def test_search_expands_only_after_leading_two_papers_are_incomplete(self):
        request = requested_page("相机参数表里 CA-X1 和 CB-X2 的镜头倾角、镜头间距分别是多少？", [])
        partial = self._grid([["相机", "倾角", "间距"], ["CA-X1", "39", "5"], ["CB-X2", "45", None]])
        whole = self._grid([["相机", "倾角", "间距"], ["CA-X1", "39", "5"], ["CB-X2", "45", "5"]])
        with sqlite3.connect(":memory:") as db:
            db.row_factory = sqlite3.Row
            db.execute("CREATE TABLE documents(id, path, digest, file_sha256, title, uri, source, metadata)")
            db.execute("CREATE TABLE evidence(id, document_id, page, quote, ordinal)")
            db.executemany("INSERT INTO documents VALUES(?, 'x.pdf', '', '', '', '', '', '')", [(j,) for j in (1,2,3)])
            db.executemany("INSERT INTO evidence VALUES(?, ?, 1, '', 1)", [(j,j) for j in (1,2,3)])
            index = SimpleNamespace(connect=lambda: db)
            span = {"evidence_id": 1, "kind": "table", "quote": "", "locator": {"physical_page": 1}}
            def documents():
                return {"documents": [{"document_id": j, "title": "", "evidence": [{**span, "evidence_id": j}]}
                                      for j in (1, 2, 3)]}
            for leading in (whole, partial):
                with patch("easyrag.table_lookup.indexed_grids", side_effect=lambda _, docs: {
                    doc["id"]: ({}, [(1, doc["id"], [leading if doc["id"] == 1 else whole])])
                    for doc in docs if doc["id"] != 2
                }) as scope, patch("easyrag.table_lookup.indexed_layouts", return_value={}), patch(
                    "easyrag.table_lookup.source_state", return_value="same_version"
                ), patch(
                    "easyrag.table_lookup.evidence_result", side_effect=lambda _: {**span}
                ), patch("easyrag.pdf_tables.recover_page_grids", return_value=[]), patch(
                    "easyrag.table_lookup._imported_tables", return_value={}
                ):
                    result = documents()
                    self.assertTrue(focus_indexed_tables(index, result, request, 1))
                    self.assertTrue(result["evidence_follow_up"]["complete"])
                    groups = [[doc["id"] for doc in call.args[1]] for call in scope.call_args_list]
                    self.assertEqual(groups, [[1, 2]] if leading is whole else [[1, 2], [3]])

    @staticmethod
    def _grid(rows):
        boxes = [[[0, 0, 1, 1]] * len(rows[0]) for _ in rows]
        return {"rows": rows, "cell_boxes": boxes, "header_rows": 1,
                "column_paths": [[{"text": name}] for name in rows[0]],
                "row_paths": [[]] + [[{"text": row[0]}] for row in rows[1:]]}

    def test_second_dataset_stays_required_when_other_dataset_has_an_acronym(self):
        request = requested_page("What years did the wind energy dataset and annual maximum EVI dataset cover in the table?",
                                 [])
        table = self._grid([["Data set", "Years"], ["Wind energy", "2010–2021"],
                            ["Land cover", "2008–2019"], ["Annual maximum EVI", "2007–2022"]])
        _, cells = match_grid(table, request, {}, _query_relevance(request))
        self.assertEqual({cell["text"] for cell in cells}, {"2010–2021", "2007–2022"})
        table["rows"][1][1] = None
        self.assertIsNone(match_grid(table, request, {}, _query_relevance(request)))

    def test_site_columns_bind_only_the_measure_requested_within_a_text_cell(self):
        request = requested_page("概况表中城北甲区和城南乙区的年均降水量分别是多少？", [])
        table = self._grid([["自然概况", "城北市甲区观测站", "城中站", "城南市乙区观测站"],
                            ["地理位置", "山麓", "城郊", "河边"],
                            ["气候特征", "年均降水量170 mm、年均温度6 °C", "年均降水量140 mm",
                             "年均降水量110 mm、年均温度7 °C"]])
        _, cells = match_grid(table, request, {}, _query_relevance(request))
        self.assertEqual({(c["column_label"], c["matched_values"]["precipitation"]) for c in cells},
                         {("城北市甲区观测站", "170 mm"), ("城南市乙区观测站", "110 mm")})

    def test_sample_summary_table_binds_both_groups(self):
        request = requested_page("按样本统计表，两类区域各自在1000 m距离带有几个样本？", [])
        self.assertEqual(request.kind, "table")
        labels = ["东部城区", "西部城区"]
        rows = [["区域类型", "样本位置", "样本数量 个"]]
        paths = [[]]
        for group in labels:
            for distance, value in (("500 m", "2"), ("1 000 m", "3")):
                rows.append([group, distance, value])
                paths.append([{"text": group}, {"text": distance}])
        grid = {"rows": rows, "cell_boxes": [[[0, 0, 1, 1]] * 3 for _ in rows], "row_paths": paths,
                "column_paths": [[{"text": text}] for text in rows[0]], "header_rows": 1}
        _, cells = match_grid(grid, request, {}, _query_relevance(request))
        self.assertEqual([(c["row_label"].split()[0], c["text"]) for c in cells],
                         [("东部城区", "3"), ("西部城区", "3")])

    def test_table_row_abbreviations_do_not_include_hyphenated_prose(self):
        rows = [{"quote": "time-limited sessions were chosen\nEP-A Early guided practice group"}]
        self.assertEqual(_compound_aliases(rows), {"ep-a": "Early guided practice group"})

    def test_methods_require_actual_parameters_even_for_flattened_pdf_text(self):
        request = requested_page("采样用了什么工具，取样多深？",
                                 ["What tool was used to collect samples and how deep were they?"])
        score = _query_relevance(request)
        row = {"page": 3, "location": json.dumps({"kind": "text", "section": "Introduction"}),
               "quote": "Samples were collected at the test site and monitored."}
        self.assertIsNone(_method_witness(row, request, score, "en"))
        row["quote"] = "Useashovelto\ndigapitandcollecticesamplesfromthe0–15cmlayerwithacorer."
        found, _ = _method_witness(row, request, score, "en")
        self.assertEqual(set(found), {"depth", "tool"})
        self.assertEqual(found["tool"], "corer")
        request = requested_page("采样用了哪三个深度？", [])
        self.assertIsNone(_method_witness(row, request, _query_relevance(request), "en"))
        row["quote"] = "Samples were taken at 0–15 cm, 15–30 cm, and 30–45 cm levels."
        self.assertIn("30–45 cm", _method_witness(row, request, _query_relevance(request), "en")[0]["depth"])

    def test_table_needs_values_for_both_named_rows_and_requested_columns(self):
        prompt = "What are the desk heights and device layouts of the early guided practice and late guided practice groups?"
        request = requested_page(prompt, [])
        aliases = {"ep-a": "Early guided practice group", "lp-b": "Late guided practice group"}
        rows = [["Group", "Desk height (cm)", "Device layout"], ["EP-A", "72", "3x2"], ["LP-B", "81", "4x2"]]
        table = {"rows": rows, "cell_boxes": [[[0, 0, 1, 1]] * 3 for _ in rows],
                 "row_paths": [[], [{"text": "EP-A"}], [{"text": "LP-B"}]], "header_rows": 1}
        score = _query_relevance(request)
        self.assertEqual([c["text"] for c in _cells(table, request, aliases, score)], ["72", "3x2", "81", "4x2"])
        rows[2][2] = None
        self.assertEqual(_cells(table, request, aliases, score), [])
