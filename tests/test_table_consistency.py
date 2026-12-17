import unittest
from unittest.mock import patch

from easyrag import table_consistency as tc


def grid():
    return {
        "table_label": "Table 3", "header_rows": 2,
        "rows": [["Stage", "Relative humidity", ""], ["", "Mean (%)", "SD (%)"],
                 ["Before construction", "61.1234", "3.2"], ["After construction", "65.1234", "2.4"]],
        "column_paths": [[], [{"text": "Relative humidity"}, {"text": "Mean (%)"}],
                         [{"text": "Relative humidity"}, {"text": "SD (%)"}]],
        "row_paths": [[], [], [{"text": "Before construction"}], [{"text": "After construction"}]]}


class TableConsistencyTests(unittest.TestCase):
    def test_conflict_preserves_both_locations_and_ignores_rounding(self):
        text = ("Before construction, mean relative humidity was 61.123%. "
                "Following construction, this value rose to 65.803%, an increase of 4.68%.")
        matches = tc.compare(grid(), "relative humidity", {12: text})
        self.assertEqual(len(matches), 1)
        result = matches[0]
        self.assertEqual((result["row"], result["column"], result["prose_page"]), (4, 2, 12))
        self.assertEqual((result["cell"], result["prose_value"]), ("65.1234", "65.803"))

    def test_unknown_groups_units_changes_and_uncertain_headers(self):
        for line in ("Relative humidity was 40%.",
                     "After construction relative humidity increased by 18%.",
                     "After construction relative humidity was 60 kg.",
                     "After construction relative humidity was 60%–65%.",
                     "After construction relative humidity was 65.12%.",
                     "Before and after construction relative humidity was 44%."):
            with self.subTest(line=line):
                self.assertEqual(tc.compare(grid(), "humidity", {1: line}), [])
        table = grid()
        table["column_paths"][2] = table["column_paths"][1]
        self.assertEqual(tc.compare(table, "humidity", {1: "After construction relative humidity was 64%."}), [])

    def test_chinese_group_specific_numeric_conflict(self):
        table = grid()
        table["row_paths"][3] = [{"text": "实验组"}]
        table["column_paths"][1] = [{"text": "相对湿度 (%)"}]
        result = tc.compare(table, "实验组相对湿度", {2: "实验组相对湿度为61.1%。对照组相对湿度为71.2%。"})
        self.assertEqual([m["prose_value"] for m in result], ["61.1"])

    def test_grouped_rows_keep_block_and_multi_level_headings(self):
        text = ("Table 2: Results\nRegion A Region B\nF1 EM F1 EM\nTrial-8B\n"
                "Method-X 60 50 40 30\nTrial-32B\nMethod-X 10 20 30 40\n")
        result = tc._grouped_rows(text, "Trial-8B Method-X EM")
        self.assertIn("F1 EM F1 EM", result["heading_lines"])
        self.assertEqual(result["rows"], [{"group": "Trial-8B", "row": "Method-X 60 50 40 30"}])
        self.assertIsNone(tc._grouped_rows(text, "Trial-9B Method-X"))
        self.assertFalse(tc._matches_group("G1 / summer", "In summer, G2 was 10%."))

    def test_note_distinguishes_rounded_precision_and_conflicting_value(self):
        note = "结算均价 含税度电收入 元/千瓦 时 0.85 0.88 -3.0 注：上表中，本期结算均价0.8501元/千瓦时。"
        self.assertEqual(tc._table_note(note, "结算均价")["status"], "rounding_consistent")
        self.assertEqual(tc._table_note(note.replace("0.8501", "0.8201"), "结算均价")["status"], "possible_conflict")
        self.assertIsNone(tc._table_note(note, "降水量"))
        self.assertIsNone(tc._table_note(note + note, "结算均价"))

    def test_do_not_join_another_document_or_edition(self):
        part = {"document_id": "one", "file_sha256": "x", "page": 2, "check_tables": True}
        for key in (("two", "x"), ("one", "y")):
            other = {"document_id": key[0], "file_sha256": key[1], "page": 3}
            originals = {("one", "x"): ("public", {2: "Table 3. Relative humidity."}),
                         key: ("public", {3: "After construction relative humidity was 75%."})}
            item = {"passages": [part, other]}
            with patch.object(tc, "_grids", return_value=[grid()]) as read:
                tc.annotate(None, item, "humidity", originals)
            self.assertNotIn("possible_value_conflict", item)
            read.assert_not_called()

    def test_failed_read_leaves_table_review_required(self):
        part = {"document_id": "one", "file_sha256": "x", "page": 2, "check_tables": True}
        originals = {("one", "x"): ("public", {2: "Table 3. After construction relative humidity was 75%."})}
        item = {"passages": [part]}
        with patch.object(tc, "_grids", side_effect=ValueError("changed")) as read:
            tc.annotate(None, item, "humidity", originals)
        read.assert_called_once()
        self.assertTrue(part["check_tables"])
        self.assertNotIn("possible_value_conflict", item)
