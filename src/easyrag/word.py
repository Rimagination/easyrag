"""Write the native Word styles and citation runs used by the review export."""

from io import BytesIO
import re
from xml.etree.ElementTree import Element, SubElement, tostring
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .review import PageLinks, italic_pattern, styled_runs
from .overlay import reader_url


WORD = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE = "http://schemas.openxmlformats.org/package/2006/relationships"


def _w(parent, name, **attributes):
    return SubElement(parent, "w:" + name, {"w:" + key: str(value) for key, value in attributes.items()})


def _styles():
    styles = Element("w:styles", {"xmlns:w": WORD})
    for style_id, size, label in (("Normal", 24, "Normal"), ("Title", 36, "Title"),
                                  ("Heading1", 28, "heading 1"), ("Heading2", 25, "heading 2"),
                                  ("Bibliography", 24, "Bibliography")):
        style = _w(styles, "style", type="paragraph", styleId=style_id)
        _w(style, "name", val=label)
        if style_id != "Normal":
            _w(style, "basedOn", val="Normal")
            _w(style, "next", val="Normal")
        paragraph = _w(style, "pPr")
        if style_id in {"Title", "Heading1", "Heading2"}:
            _w(paragraph, "keepNext")
        _w(paragraph, "spacing", before=180 if style_id.startswith("Heading") else 0,
           after=120, line=270, lineRule="auto")
        if style_id == "Title":
            _w(paragraph, "jc", val="center")
        if style_id == "Bibliography":
            _w(paragraph, "ind", left=430, hanging=430)
        if style_id.startswith("Heading"):
            _w(paragraph, "outlineLvl", val=int(style_id[-1]) - 1)
        run = _w(style, "rPr")
        _w(run, "rFonts", ascii="Times New Roman", hAnsi="Times New Roman", eastAsia="SimSun")
        if style_id in {"Title", "Heading1", "Heading2"}:
            _w(run, "b")
        _w(run, "color", val="000000")
        _w(run, "sz", val=size)
        _w(run, "szCs", val=size)
    return styles


def review_document(blocks, italic_terms=()):
    pattern = italic_pattern(italic_terms)
    content = Element("Types", xmlns="http://schemas.openxmlformats.org/package/2006/content-types")
    SubElement(content, "Default", Extension="rels", ContentType="application/vnd.openxmlformats-package.relationships+xml")
    for name, part in (("document", "document.main"), ("styles", "styles")):
        SubElement(content, "Override", PartName=f"/word/{name}.xml",
                   ContentType=f"application/vnd.openxmlformats-officedocument.wordprocessingml.{part}+xml")
    package = Element("Relationships", xmlns=PACKAGE)
    SubElement(package, "Relationship", Id="rId1", Type=OFFICE + "/officeDocument", Target="word/document.xml")
    relationships = Element("Relationships", xmlns=PACKAGE)
    SubElement(relationships, "Relationship", Id="rId1", Type=OFFICE + "/styles", Target="styles.xml")
    document = Element("w:document", {"xmlns:w": WORD, "xmlns:r": OFFICE})
    body = _w(document, "body")
    links = {}
    pages = {}
    for style, spans in blocks:
        paragraph = _w(body, "p")
        _w(_w(paragraph, "pPr"), "pStyle", val=style)
        if style == "Bibliography":
            number = int(re.match(r"\[(\d+)\]", spans[0][0])[1])
            spans = [*spans, *((f"  第 {p} 页", False, url) for url, p in pages.get(number, {}).items())]
        for position, (text, superscript, uri) in enumerate(spans):
            if not text:
                continue
            if position + 1 < len(spans) and spans[position + 1][1]:
                text += "\u2060"
            parent = paragraph
            if isinstance(uri, PageLinks):
                if len(uri.pages) > 1:
                    pages.setdefault(uri.number, {}).update((url, p) for p, url in uri.pages)
                uri = reader_url(uri.marker["id"]) if uri.marker else uri.pages[0][1]
            if uri:
                if uri not in links:
                    links[uri] = f"rId{len(links) + 2}"
                    SubElement(relationships, "Relationship", Id=links[uri], Type=OFFICE + "/hyperlink",
                               Target=uri, TargetMode="External")
                parent = SubElement(paragraph, "w:hyperlink", {"r:id": links[uri]})
            for part, italic in styled_runs(text, None if superscript else pattern):
                run = _w(parent, "r")
                if superscript or uri or italic:
                    properties = _w(run, "rPr")
                    if italic:
                        _w(properties, "i")
                    if uri:
                        _w(properties, "color", val="000000")
                        _w(properties, "u", val="none")
                    if superscript:
                        _w(properties, "vertAlign", val="superscript")
                SubElement(run, "w:t", {"xml:space": "preserve"}).text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", part)
    page = _w(body, "sectPr")
    _w(page, "pgSz", w=11906, h=16838)
    _w(page, "pgMar", top=1440, right=1440, bottom=1440, left=1440, header=720, footer=720, gutter=0)
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name, element in (("[Content_Types].xml", content), ("_rels/.rels", package),
                              ("word/document.xml", document), ("word/_rels/document.xml.rels", relationships),
                              ("word/styles.xml", _styles())):
            # Fixed ZIP metadata keeps local timestamps out of share copies and allows exact checks.
            archive.writestr(ZipInfo(name), tostring(element, encoding="utf-8", xml_declaration=True),
                             compress_type=ZIP_DEFLATED)
    return output.getvalue()
