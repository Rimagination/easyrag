from io import BytesIO
import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from easyrag.documents import render_pdf_preview
from easyrag.index import Index
from easyrag.workspace import PREVIEW_AGE, Workspaces, _answer_parts
from easyrag import workspace_agent


class WorkspaceLookupTest(unittest.TestCase):
    def run_events(self, *events):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "answer.json"
            def run(command, **kwargs):
                self.assertLessEqual(kwargs["timeout"], 420)
                self.assertFalse(path.exists())
                index = process.call_count - 1
                path.write_text(json.dumps({"attempt": index + 1}), encoding="utf8")
                return CompletedProcess(command, 0, events[index], "")
            with patch.object(workspace_agent.subprocess, "run", side_effect=run) as process:
                return workspace_agent._run_question(["codex"], root, {}, path)

    def test_empty_run_gets_one_fresh_attempt_only(self):
        ok = json.dumps(dict(type="item.completed", item=dict(
            type="mcp_tool_call", server="easyrag", tool="easyrag_search", status="completed")))
        # At this clock value, adding 420 then subtracting the start rounds above 420.
        with patch.object(workspace_agent, "monotonic", return_value=95.003):
            self.assertEqual(self.run_events(ok), {"attempt": 1})
        self.assertEqual(self.run_events("", ok), {"attempt": 2})
        self.assertEqual(self.run_events(ok.replace('"completed"', '"failed"'), ok), {"attempt": 2})
        with self.assertRaisesRegex(RuntimeError, "未确认成功检索"):
            self.run_events("", "")

    def test_out_of_scope_call_is_never_retried(self):
        with self.assertRaisesRegex(RuntimeError, "以外的工具"):
            self.run_events(json.dumps(dict(type="item.completed", item=dict(
                type="mcp_tool_call", server="other", tool="easyrag_search", status="completed"))))


class WorkspaceCitationTest(unittest.TestCase):
    def test_cell_units_keep_sign_precision_and_original_quotation(self):
        from easyrag.measurements import cell_value, measurement_issue

        self.assertEqual(cell_value("57.20 %", "57.20", "%"), "57.20")
        self.assertEqual(cell_value("57.20％", "57.20%", "%"), "57.20")
        self.assertEqual(cell_value("57.20%", "57.20%", ""), "57.20%")
        self.assertEqual(cell_value("−2.5 mg", "-2.5", "mg"), "-2.5")
        for printed, amount, unit in [("57.20%", "57.2", "%"), ("−57.20%", "57.20", "%"),
                                      ("57.20%", "57.20", "‰"), ("4 mg", "4", "Mg"),
                                      ("4 mg", "4 Mg", ""), ("42", "4", "2")]:
            self.assertIsNone(cell_value(printed, amount, unit))
        self.assertTrue(measurement_issue(dict(value="12", unit="mg"), dict(quote="12", table=1)))
        self.assertIsNone(measurement_issue(dict(value="12", unit="mg"),
                                           dict(quote="12", table=1, column_labels=[dict(text="Mass (mg)")])))

    def test_citation_preview_does_not_create_a_project_until_archived(self):
        with TemporaryDirectory() as directory:
            store = Workspaces(Index(Path(directory)))
            project = store.create("试验课题", [])
            outcome = {"summary": "有原文", "findings": [], "scope": []}
            preview = store.make_preview("问题", outcome)
            self.assertEqual(store.project(project)["questions"], [])
            self.assertEqual(store.preview(preview)["outcome"], outcome)

            self.assertEqual(store.archive_preview(preview, name="试验课题"), project)
            self.assertEqual(store.archive_preview(preview, project_id=project), project)
            saved, = store.project(project)["questions"]
            self.assertEqual((saved["id"], saved["question"], saved["outcome"]), (preview, "问题", outcome))
            self.assertEqual(store.preview(preview)["project_id"], project)
            with self.assertRaises(ValueError):
                store.archive_preview(preview, name="另一课题")
            self.assertEqual(len(store.projects()), 1)

    def test_expired_citation_cannot_create_a_project(self):
        with TemporaryDirectory() as directory:
            store = Workspaces(Index(Path(directory)))
            preview = store.make_preview("问题", {"summary": "", "findings": []})
            with store.connect() as db:
                db.execute("UPDATE answer_previews SET created=created-? WHERE id=?", (PREVIEW_AGE + 1, preview))
            with self.assertRaises(KeyError):
                store.archive_preview(preview, name="试验课题")
            self.assertEqual(store.projects(), [])

    def test_inline_references_only_link_verified_pdf_evidence(self):
        proof = {"physical_page": 2, "file_sha256": "stored-digest"}
        findings = [{"status": "已定位", "proof": proof},
                    {"status": "待核", "proof": proof}]
        self.assertEqual(_answer_parts("结果甲[[1]]，结果乙[[2]]，结果丙[[3]]。", findings),
                         ["结果甲", 0, "，结果乙", "（待核）", "，结果丙", "（待核）", "。"])

    def test_preview_marks_pdf_coordinates_or_a_unique_original_passage(self):
        writer = PdfWriter()
        page = writer.add_blank_page(width=200, height=200)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                                    NameObject("/Subtype"): NameObject("/Type1"),
                                                    NameObject("/BaseFont"): NameObject("/Helvetica")}),
            }),
        })
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 9 Tf 20 120 Td (Test error was 32 percent.) Tj "
                        b"0 -40 Td (Repeated source sentence.) Tj 0 -20 Td (Repeated source sentence.) Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
        buffer = BytesIO()
        writer.write(buffer)
        pdf = buffer.getvalue()

        marked, top = render_pdf_preview(BytesIO(pdf), 1, 144, target={"bbox": [20, 70, 30, 80]})
        self.assertAlmostEqual(top, 0.35)
        with Image.open(BytesIO(marked)) as result:
            self.assertNotEqual(result.getpixel((39, 139)), (255, 255, 255))
        _, matched = render_pdf_preview(BytesIO(pdf), 1, 144,
                                        target={"quote": "Test er\nror was 32 percent.", "value": "32 percent"})
        self.assertTrue(0.35 < matched < 0.43)
        _, ambiguous = render_pdf_preview(BytesIO(pdf), 1, 144, target={"quote": "Repeated source sentence."})
        self.assertIsNone(ambiguous)
        for item, found in [
            ({"quote": "Test error was 32 percent.", "value": "32 percent"}, True),
            ({"quote": "Repeated source sentence."}, False),
            ({"table": "1", "bbox": [20, 70, 30, 80]}, True),
            ({"table": "1", "bbox": [20, 70, 500, 80]}, False),
        ]:
            layer = {"item": item}
            plain, _ = render_pdf_preview(BytesIO(pdf), 1, 144, layer=layer)
            self.assertEqual(plain, render_pdf_preview(BytesIO(pdf), 1, 144)[0])
            self.assertEqual(bool(layer["key"]), found)
            for x, y, w, h in layer["key"]:
                self.assertTrue(0 <= x < x+w <= 1 and 0 <= y < y+h <= 1)

        # Native table coordinates start at the top of the full sheet. The
        # reader sees the cropped sheet. Both must select the same printed row.
        import pypdfium2 as pdfium
        from easyrag.support_numbers import _check_box

        page.cropbox.lower_left = (10, 12)
        page.cropbox.upper_right = (190, 180)
        cropped = BytesIO()
        writer.write(cropped)
        box = [18, 68, 153, 83]
        with pdfium.PdfDocument(cropped.getvalue()) as doc:
            _check_box(doc[0], box, "Test error was 32 percent.", native=True)
            with self.assertRaises(ValueError):
                _check_box(doc[0], box, "Repeated source sentence.", native=True)
        layer = {"item": dict(native_table=True, table="1", focus_boxes=[box])}
        _, position = render_pdf_preview(BytesIO(cropped.getvalue()), 1, 144, layer=layer,
                                         target={"bbox": box}, native_table=True)
        self.assertAlmostEqual(position, (68 - 20) / 168)
        self.assertAlmostEqual(layer["key"][0][1], position, delta=.01)
