"""Excel workbook generation for evidence exports."""

from io import BytesIO
import re
from urllib.parse import urlsplit
from xml.etree.ElementTree import Element, SubElement, tostring
from zipfile import ZIP_DEFLATED, ZipFile


def evidence_workbook(rows, source_column=None):
    spreadsheet = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    relationships = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    packaging = "http://schemas.openxmlformats.org/package/2006/relationships"
    types = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    content = Element("Types", xmlns="http://schemas.openxmlformats.org/package/2006/content-types")
    SubElement(content, "Default", Extension="rels", ContentType="application/vnd.openxmlformats-package.relationships+xml")
    for part, kind in (("/xl/workbook.xml", "sheet.main"), ("/xl/worksheets/sheet1.xml", "worksheet")):
        SubElement(content, "Override", PartName=part, ContentType=f"{types}.{kind}+xml")
    root_rels = Element("Relationships", xmlns=packaging)
    SubElement(root_rels, "Relationship", Id="rId1", Type=relationships + "/officeDocument", Target="xl/workbook.xml")
    book = Element("workbook", {"xmlns": spreadsheet, "xmlns:r": relationships})
    SubElement(SubElement(book, "sheets"), "sheet", {"name": "证据表", "sheetId": "1", "r:id": "rId1"})
    book_rels = Element("Relationships", xmlns=packaging)
    SubElement(book_rels, "Relationship", Id="rId1", Type=relationships + "/worksheet", Target="worksheets/sheet1.xml")
    sheet = Element("worksheet", {"xmlns": spreadsheet, "xmlns:r": relationships})
    grid = SubElement(sheet, "sheetData")
    links = []
    for number, values in enumerate(rows, 1):
        row = SubElement(grid, "row", r=str(number))
        for column, value in enumerate(values):
            address = f"{chr(65 + column)}{number}"
            if isinstance(value, int):
                SubElement(SubElement(row, "c", r=address), "v").text = str(value)
            elif value is not None:
                cell = SubElement(row, "c", r=address, t="inlineStr")
                SubElement(SubElement(cell, "is"), "t", {"xml:space": "preserve"}).text = re.sub(
                    r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(value))
            if column == source_column and isinstance(value, str) and urlsplit(value).scheme in {"file", "https", "http"}:
                links.append((address, value))
    files = [("[Content_Types].xml", content), ("_rels/.rels", root_rels),
             ("xl/workbook.xml", book), ("xl/_rels/workbook.xml.rels", book_rels),
             ("xl/worksheets/sheet1.xml", sheet)]
    if links:
        hyperlinks = SubElement(sheet, "hyperlinks")
        sheet_rels = Element("Relationships", xmlns=packaging)
        for number, (address, target) in enumerate(links, 1):
            rel_id = f"rId{number}"
            SubElement(hyperlinks, "hyperlink", {"ref": address, "r:id": rel_id})
            SubElement(sheet_rels, "Relationship", Id=rel_id, Type=relationships + "/hyperlink",
                       Target=target, TargetMode="External")
        files.append(("xl/worksheets/_rels/sheet1.xml.rels", sheet_rels))
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for filename, item in files:
            archive.writestr(filename, tostring(item, encoding="utf-8", xml_declaration=True))
    return output.getvalue()
