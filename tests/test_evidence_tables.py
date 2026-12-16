from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock
from xml.etree import ElementTree
from zipfile import ZipFile

from easyrag.evidence_tables import Finding, export_table, read_table, save_table, verify_findings
from easyrag.index import digest_file
from easyrag.workspace_http import _export


class EvidenceTableTest(TestCase):
    def test_prose_witness_preserves_mean_error_year_and_unit_exponent(self):
        index = Mock()
        excerpt = ("一班 47.25 ± 3.50 字·min-¹、二班 51.20 ± 6.10 字·min-¹、"
                   "三班 60.30 ± 5.20 字·min-¹")
        index.read.return_value = {"source": "papers", "document_id": "study", "title": "Typing study",
            "evidence_id": "page29", "source_state": "same_version",
            "locator": {"physical_page": 29, "file_sha256": "digest", "uri": "file:///C:/lesson.pdf#page=29"},
            "quote": "三班的打字速度分别为：" + excerpt + "。"}
        common = {"field": "课堂打字速度", "group": "二班", "value": "51.20 ± 6.10", "unit": "字·min⁻¹",
                  "reference": {"kind": "quote", "evidence_id": "page29"}}
        witness = {"excerpt": excerpt, "group_label": "二班", "metric_label": "打字速度"}
        rows = verify_findings(index, [
            Finding(**common, measurement=witness),
            Finding(**{**common, "value": "47.25 ± 3.50"}, measurement=witness),
            Finding(**{**common, "unit": "字·min⁻²"}, measurement=witness),
            Finding(**common, measurement={**witness, "metric_label": "阅读速度"}),
        ], ["papers"])
        self.assertEqual([row["status"] for row in rows], ["已定位", "待核", "待核", "待核"])

    def test_passage_binds_group_value_and_printed_unit(self):
        index = Mock()
        index.read.return_value = {"source": "papers", "document_id": "study", "title": "Recall study",
            "evidence_id": "page8", "source_state": "same_version",
            "locator": {"physical_page": 8, "file_sha256": "digest", "uri": "file:///C:/lesson.pdf#page=8"},
            "quote": "其中甲班的回忆率达到了 ６３．５０％，乙班为 ４８．２５％，丙班仅为 ３１．７５％。"}
        common = {"field": "延迟回忆率", "group": "丙班对照", "value": "31.75", "unit": "%",
                  "reference": {"kind": "quote", "evidence_id": "page8"}}
        witness = {"excerpt": "丙班仅为 ３１．７５％", "group_label": "丙班", "metric_label": "回忆率"}
        measurements = [Finding(**common, measurement=witness),
                        Finding(**{**common, "group": "甲班"}),
                        Finding(**{**common, "group": "甲班"}, measurement=witness),
                        Finding(**{**common, "unit": "cm"}, measurement=witness)]
        rows = verify_findings(index, measurements, ["papers"])
        self.assertEqual([row["status"] for row in rows], ["已定位", "待核", "待核", "待核"])
        self.assertEqual(rows[0]["proof"]["measurement"], witness)

    def test_export_reuses_saved_rows_and_preserves_raw_cells_and_links(self):
        with TemporaryDirectory() as directory:
            index = Mock(home=Path(directory))
            pdf = index.home / "field packet.pdf"
            pdf.write_bytes(b"%PDF-1.4 original PDF")
            uri = pdf.as_uri() + "#page=5"
            index.document.return_value = {"title": "Local study", "source": "fieldwork"}
            index.read_cell.return_value = {
                "file_sha256": digest_file(pdf), "physical_page": 5, "uri": uri,
                "table_label": "Table 2", "cell": {"text": "4.00±0.58b", "bbox": [1, 2, 3, 4]},
                "verification": {"status": "located"},
            }
            table = save_table(index, "对照组的反应时？", [
                Finding(field="反应时", group="对照", value="4.00±0.58b", reference={
                    "kind": "cell", "document_id": "one", "page": 5, "table": 1, "row": 3, "column": 2}),
                Finding(field="反应时", group="丙班", value="２１", reference={
                    "kind": "public", "title": "External study", "url": "https://example.org/paper#page=8",
                    "locator": "Table 3", "quote": "丙班 … 21 …"}),
                Finding(field="反应时间", group="对照", value="999", note="=3+3"),
            ], ["fieldwork"])
            table_id = table["table_id"]
            index.reset_mock()
            saved = read_table(index.home, table_id)
            result = export_table(index.home, saved)
            self.assertEqual(saved, table)
            self.assertEqual(result["rows"], 3)
            self.assertEqual([row["status"] for row in saved["findings"]], ["已定位", "库外摘录", "待核"])
            self.assertEqual(saved["findings"][2]["value"], "")
            index.read_cell.assert_not_called()
            index.read.assert_not_called()
            with ZipFile(result["path"]) as workbook:
                sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
                cells = {cell.attrib["r"]: cell for cell in sheet.findall(".//{*}c")}
                self.assertEqual(cells["E2"].findtext(".//{*}t"), "4.00±0.58b")
                self.assertEqual(cells["H4"].get("t"), "inlineStr")
                self.assertIsNone(cells["H4"].find("{*}f"))
                targets = ElementTree.fromstring(workbook.read("xl/worksheets/_rels/sheet1.xml.rels"))
                self.assertEqual([link.attrib["Target"] for link in targets],
                                 [uri, "https://example.org/paper#page=8"])
            with self.assertRaises(ValueError):
                read_table(index.home, table_id, ["fieldwork"])
            with self.assertRaises(ValueError):
                read_table(index.home, "../../data")

    def test_omitted_columns_cannot_join_fragments_into_a_value(self):
        with TemporaryDirectory() as directory:
            table = save_table(Mock(home=Path(directory)), "样本量？", [Finding(field="样本量", value="21", reference={
                "kind": "public", "title": "External study", "url": "https://example.org/paper",
                "locator": "Table 3", "quote": "2 … 1",
            })], [])
            self.assertEqual(table["findings"][0]["status"], "待核")

    def test_existing_workspace_export_remains_a_valid_excel_workbook(self):
        blob, kind = _export({"name": "项目", "questions": []}, "xlsx")
        self.assertIn("spreadsheetml", kind)
        with ZipFile(BytesIO(blob)) as workbook:
            sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
            self.assertEqual(sheet.findtext(".//{*}row/{*}c/{*}is/{*}t"), "问题")
