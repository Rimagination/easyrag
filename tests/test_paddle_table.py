import os
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock, patch

from easyrag import paddle_table as reader, support
from easyrag.page_evidence import native_cells
from easyrag.table_alignment import _align, _header_matches, _headers, load_grid, save_grid


class LocalTableTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        env = patch.dict(os.environ, EASYRAG_CONFIG_HOME=tmp.name, EASYRAG_AUX_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)

    def test_structured_otsl_with_spans_and_original_signs(self):
        result = reader.decode(r"<fcel>site<lcel><fcel>p<nl><ucel><xcel><fcel>$-2 \pm 1^{**}$<nl>")
        self.assertEqual(result["rows"], [["site", "", "p"], ["", "", "-2±1**"]])
        self.assertEqual(result["spans"], [dict(row=1, column=1, row_span=2, column_span=2)])
        for bad in ("", "<fcel>A<ecel>", "<fcel>A<nl>", "<lcel><ecel><nl>", "<ucel><ecel><nl>",
                    "<fcel>A<ecel><nl><ecel><nl>", "<fcel>A<lcel><nl><ucel><ecel><nl>",
                    "<fcel>A<fcel>B<nl><ucel><xcel><nl>", "<ecel>"*97+"<nl>", "prose<fcel>A<ecel><nl>"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                reader.decode(bad)

    def test_optional_config_and_native_gate(self):
        search = dict(documents=[{}])
        answer = dict(complete=False, records=[], citations=[])
        self.assertIsNone(reader.settings())
        self.assertIs(reader.supplement(None, search, answer, [], "auto"), answer)
        (self.home/"table-reader.json").write_text('{"engine":"paddleocr_vl","python":"relative"}')
        self.assertEqual(reader.supplement(None, search, answer, [], "auto")["table_reader"]["status"], "unavailable")
        with patch.object(reader, "settings", side_effect=AssertionError):
            for mode, extra in (("native", {}), ("auto", dict(complete=True)),
                                ("auto", dict(handoff={"next_step": "clarify_axes"})),
                                ("auto", dict(citations=[1])), ("auto", dict(handoff={"reason": "printed_placeholder"}))):
                current = {**answer, **extra}
                self.assertIs(reader.supplement(None, search, current, [], mode), current)

    @patch("easyrag.pdf_tables.merge_edges", side_effect=lambda edges, *args: edges)
    def test_inset_caption_and_bounds_stay_in_page_coordinates(self, _):
        page = MagicMock(width=600, height=810, bbox=(0, 0, 600, 810))
        page.horizontal_edges = [dict(x0=340, x1=520, width=180, top=y) for y in (435, 462, 580)]
        page.extract_text_lines.return_value = [dict(text="邻栏正文 表9 机制分析", top=420, bottom=430)]
        column = page.crop.return_value
        column.width, column.height, column.bbox = 186, 810, (337, 0, 523, 810)
        column.horizontal_edges = page.horizontal_edges
        column.extract_text_lines.return_value = [dict(text="表9 机制分析", top=420, bottom=430)]
        self.assertEqual(reader._region(page, "9"), ([338, 433, 522, 582], False))
        with self.assertRaises(ValueError):
            reader._region(page, "8")
        column.extract_text_lines.return_value.append(dict(text="表9 另一张表", top=650, bottom=660))
        with self.assertRaises(ValueError):
            reader._region(page, "9")

    @patch("easyrag.index.source_state", return_value="same_version")
    @patch.object(reader, "_run")
    def test_cache_never_substitutes_for_pdf_or_model_checks(self, worker, state):
        config = dict(python=sys.executable, model=str(self.home))
        (self.home/"config.json").write_text('{"model_type":"paddleocr_vl"}')
        for f in ("tokenizer.json", "preprocessor_config.json", "model.safetensors"):
            (self.home/f).touch()
        worker.return_value = [dict(otsl="<fcel>A<fcel>B<nl>", tokens=5, seconds=1, transformers="test")]
        index = MagicMock(home=self.home)
        db = index.connect.return_value.__enter__.return_value
        db.execute.return_value.fetchone.return_value = dict(file_sha256="sha", path="pdf")
        index.render_page.return_value = (dict(file_sha256="sha"), b"crop")
        regions = [(2, [1, 2, 3, 4])]
        def run():
            return reader.recognize(index, "doc", regions, config, "sha")[0]
        self.assertEqual(run()["status"], "unverified")
        self.assertTrue(run()["cached"])
        self.assertEqual(worker.call_count, 1)
        regions[0][1][0] = 0
        self.assertFalse(run()["cached"])
        (self.home/"model.safetensors").write_bytes(b"changed")
        self.assertFalse(run()["cached"])
        index.render_page.return_value = (dict(file_sha256="sha"), b"other")
        self.assertFalse(run()["cached"])
        state.return_value = "changed"
        with self.assertRaisesRegex(ValueError, "PDF changed during"):
            run()
        index.render_page.return_value = (dict(file_sha256="different"), b"crop")
        with self.assertRaisesRegex(ValueError, "PDF changed before"):
            run()
        with self.assertRaises(ValueError):
            reader.recognize(index, "doc", regions+[(4, [])], config, "sha")
        self.assertEqual(worker.call_count, 4)

    @staticmethod
    def part(page, shift=0):
        head = [["年份", "位置", "含水量(%)", "容重"]] if page == 1 else []
        rows = head + [["", "板下", "11", "12"], ["9", "板间", "13", "14"],
                       ["", "板下", "15", "16"], ["10", "板间", "17", "18"]]
        lines = [[dict(physical_page=page, text=t, bbox=[j*40+shift, y*12, j*40+shift+10, y*12+9])
                  for j, t in enumerate(row) if t] for y, row in enumerate(rows)]
        return dict(physical_page=page, rows=rows, spans=[], bbox=[0, 0, 180, 80]), lines

    def test_continuation_checks_labels_columns_and_page(self):
        first = _align(*self.part(1), None, "表 1")
        second = _align(*self.part(2), first, "表 1")
        cell = next(native_cells(second))
        self.assertEqual(cell["text"], "11")
        self.assertEqual([x["text"] for x in cell["row_label_path"]], ["9", "板下"])
        self.assertEqual(cell["column_label_path"][0]["physical_page"], 1)
        self.assertEqual(cell["row_label_path"][0]["physical_page"], 2)
        part, lines = self.part(2)
        part["rows"].append(["位置", "", "**", "**"])
        with_notes = _align(part, lines, first, "表 1")
        self.assertEqual(with_notes["row_paths"][-1], [])
        self.assertEqual(with_notes["rows"][-1], [None]*4)
        part["rows"][-1][-1] = "19"
        self.assertIsNone(_align(part, lines, first, "表 1"))
        self.assertIsNone(_align(*self.part(2, 7), first, "表 1"))
        self.assertIsNone(_align(*self.part(3), first, "表 1"))
        self.assertIsNone(_align(*self.part(2), first, "表 2"))
        self.assertIsNone(_align(*self.part(2), {**first, "cycle": ["X", "Y"]}, "表 1"))
        for i, j in [(0, 2), (1, 0)]:
            part, lines = self.part(2)
            part["rows"][i][j] = "999"
            grid = _align(part, lines, first, "表 1")
            self.assertFalse(grid and grid["rows"][0][2])
        self.assertFalse(_header_matches("AICc", "A"))
        self.assertTrue(_header_matches("含水量(%) Water", "含水量(%)"))

    def test_missing_and_paired_conditions_do_not_manufacture_cells(self):
        grid = _align(*self.part(1), None, "表 1")
        self.assertEqual(len(reader._select([grid], "表1中9年和10年板下的含水量和容重分别是多少？")), 4)
        for q in ("表1中30年板下的容重", "表1中9年板下和10年板间的容重", "表1中9年板下含水量和10年板下容重",
                  "表1中9年的含水量", "表1中9年板下的含水量和温度", "表1中9年板下的含水量是否显著？"):
            self.assertFalse(reader._select([grid], q), q)
        self.assertNotIn("rows", reader._preview(self.part(1)[0], grid))

    def test_split_headers_are_checked_at_their_own_column_position(self):
        def label(text, x, y):
            return dict(text=text, physical_page=1, bbox=[x-3, y, x+3, y+8])

        part = dict(rows=[["site", "wrong", "index (D)"]], spans=[])
        lines = [[label("other", 50, 1), label("index", 100, 1)], [label("(D)", 100, 11)]]
        self.assertEqual(_headers(part, 1, 1, lines, [0, 50, 100]), [[], [], [lines[0][1]]])
        lines[-1][0] = label("(D)", 50, 11)
        self.assertEqual(_headers(part, 1, 1, lines, [0, 50, 100]), [[], [], []])
        part = dict(rows=[["参数", "对照", "50%", ""], ["", "", "SA", "MA"]],
                    spans=[dict(row=1, column=3, column_span=2)])
        lines = [[label("对照", 40, 1), label("50%", 100, 1)], [label("SA", 80, 12), label("MA", 120, 12)]]
        columns = _headers(part, 2, 1, lines, [0, 40, 80, 120])
        self.assertEqual([x["text"] for x in columns[2]], ["50%", "SA"])
        self.assertFalse(columns[1])
        self.assertTrue(_header_matches("含量/ mg g-1", "含量/ mg·g-1"))
        self.assertFalse(_header_matches("含量/ mg g-2", "含量/ mg·g-1"))
        self.assertFalse(_header_matches("含量/ mgg-1", "含量/ mg·g-1"))

    def test_a_control_with_no_subgroup_does_not_shift_grouped_rows(self):
        part, lines = self.part(1)
        part["rows"].insert(1, ["CK", "", "5", "6"])
        lines.insert(1, [dict(text=t, bbox=[x, 10, x+8, 15], physical_page=1)
                         for t, x in zip(["CK", "5", "6"], [30, 80, 120])])
        grid = _align(part, lines, None, "表 1")
        self.assertEqual(grid["row_paths"][1], [])
        self.assertEqual(grid["row_paths"][2][0]["text"], "9")
        self.assertEqual(grid["rows"][2][2], "11")
        lines[1][-1]["text"] = "7"
        self.assertIsNone(_align(part, lines, None, "表 1"))

    def test_grid_replay_is_bound_to_exact_file_page_and_contents(self):
        grid = _align(*self.part(1), None, "表 1")
        table = save_grid(self.home, "sha", 1, grid)
        payload = dict(file_sha256="sha", physical_page=1)
        self.assertEqual(load_grid(self.home, payload, table), grid)
        for update in (dict(physical_page=2), dict(file_sha256="other")):
            with self.assertRaises(ValueError):
                load_grid(self.home, {**payload, **update}, table)
        (self.home/"bound"/f"{table}.json").write_text("[]")
        with self.assertRaises(ValueError):
            load_grid(self.home, payload, table)

    def test_only_verified_tables_can_link_a_header_page(self):
        proof = dict(physical_page=2, file_sha256="a", quote="11", document_id="d", table=4)
        item = dict(status="已定位", field="a", group="b", value="11", proof=proof)
        hits = [dict(physical_page=n, quote=q, boxes=[[1, 2, 3, 4]], uri="file") for n, q in [(2, "11"), (1, "a")]]
        with patch.object(support, "_paper"), patch.object(support, "numeric", return_value=True), \
             patch.object(support, "measure", return_value=hits):
            verified = support.answer_witnesses(None, "", [deepcopy(item)])[0]
            self.assertEqual(verified["proof"]["physical_page"], 2)
            self.assertEqual(verified["related_pages"][0]["proof"]["physical_page"], 1)
            proof.pop("table")
            self.assertIsNone(support.answer_witnesses(None, "", [deepcopy(item)])[0])
            proof["table"] = 4
            hits[-1]["boxes"] = []
            self.assertIsNone(support.answer_witnesses(None, "", [deepcopy(item)])[0])
