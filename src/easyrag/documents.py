"""Document extraction with source-native coordinates."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
import re
from threading import Lock
import unicodedata
from zipfile import ZipFile

from defusedxml import ElementTree as XML

from .evidence_roles import DIRECTIVE_HEADING, REPORT_HEADING

SUPPORTED = {".pdf", ".md", ".org", ".txt", ".html", ".htm", ".csv", ".tsv", ".rst", ".docx", ".pptx", ".xlsx"}
_PDFIUM_LOCK = Lock()
CAPTION = re.compile(r"^(?:figure|fig\.?|table|图|表)\s*[A-Za-z]?\s*\d+", re.I)
HEADING = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*[.\s、]*)?|第.{1,8}章\s*)"
    r"(?:methods?|materials\s+and\s+methods?|results?|discussion|conclusions?|"
    r"methodology|introduction|abstract|[^\s]{0,7}研究方法|材料与方法|研究区(?:概况)?|"
    r"结果(?:与分析)?|讨论|结论|摘要)(?=[\s:：.]|$)",
    re.I,
)


@dataclass(slots=True)
class Block:
    text: str
    kind: str = "text"
    page: int | None = None
    page_label: str | None = None
    section: str | None = None
    bbox: list[float] | None = None
    page_size: list[float] | None = None
    location: str | None = None
    uri: str | None = None
    parser: str | None = None
    table: list[dict] | None = None
    section_path: tuple[str, ...] = ()
    column_labels: tuple[str, ...] = ()


@dataclass(slots=True)
class Document:
    blocks: list[Block]
    pages: int = 0
    empty_pages: list[int] = field(default_factory=list)


def is_native_text_location(location):
    return bool(location and location.startswith(("Word body paragraph ", "Word table ", "line ", "lines ")))


class _HTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.ignored = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "template"}:
            self.ignored += 1
        if self.ignored:
            return
        if re.fullmatch("h[1-6]", tag):
            self.parts.append("\n" + "#" * int(tag[1]) + " ")
        elif tag in {"p", "li", "tr", "br", "section", "div"}:
            self.parts.append("\n")
        if tag in {"td", "th"}:
            self.parts.append("\t")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "template"}:
            self.ignored = max(0, self.ignored - 1)
        elif not self.ignored and re.fullmatch("h[1-6]", tag):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.ignored:
            self.parts.append(data)


def html_text(value: str) -> str:
    parser = _HTML()
    parser.feed(value)
    parser.close()
    return "".join(parser.parts).strip()


def split_text(value: str, limit: int = 980) -> list[str]:
    """Keep short source paragraphs together and bound individual evidence spans."""
    output = []
    for paragraph in re.split(r"\n\s*\n", value):
        remaining = paragraph.strip()
        while len(remaining) > limit:
            window = remaining[:limit]
            boundaries = [window.rfind(mark, limit // 2) for mark in ("。", "\n", ". ", "; ", "；", " ")]
            end = max(boundaries) + 1
            if end < limit // 2:
                end = limit
            output.append(remaining[:end].strip())
            remaining = remaining[end:].strip()
        if remaining:
            output.append(remaining)
    return output


def _push_heading(path, level, title):
    while path and path[-1][0] >= level:
        path.pop()
    path.append((level, title))
    return tuple(text for _, text in path)


def text_blocks(value: str, *, line_locations=False) -> list[Block]:
    blocks = []
    path = []
    section_path = ()
    buffer = []
    start = 1

    def flush():
        location = f"lines {start}–{start + len(buffer) - 1}" if line_locations else None
        blocks.extend(Block(text, section=section_path[-1] if section_path else None,
                            location=location, section_path=section_path)
                      for text in split_text("\n".join(buffer)))
        buffer.clear()

    fence = None
    for number, line in enumerate(value.splitlines(), 1):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        heading = re.match(r"^\s{0,3}(#{1,6})\s+(.+)", line) if fence is None else None
        if marker:
            delimiter, rest = marker.groups()
            if fence is None:
                fence = delimiter
            elif delimiter[0] == fence[0] and len(delimiter) >= len(fence) and not rest.strip():
                fence = None
        if heading:
            flush()
            title = re.sub(r"\s+#+\s*$", "", heading[2]).strip()
            section_path = _push_heading(path, len(heading[1]), title)
            blocks.append(Block(title, kind="heading", section=title, section_path=section_path,
                                location=f"line {number}" if line_locations else None))
        elif not line.strip() and line_locations and fence is None:
            flush()
        else:
            if not buffer:
                start = number
            buffer.append(line)
    flush()
    return blocks


def _pdf_labels(path: Path) -> dict[int, str]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        with path.open("rb") as stream:
            reader = PdfReader(stream, strict=False)
            if not reader.is_encrypted and "/PageLabels" in reader.root_object:
                return {i: label for i, label in enumerate(reader.page_labels, 1)}
    except (ValueError, OSError, KeyError, TypeError, PdfReadError):
        pass
    return {}


def parse_pdf(path: Path) -> Document:
    import pdfplumber

    labels = _pdf_labels(path)
    blocks = []
    empty = []
    section = None
    heading_stack = []
    section_path = ()
    with pdfplumber.open(path, unicode_norm="NFKC") as pdf:
        page_count = len(pdf.pages)
        if not page_count:
            raise ValueError("PDF has no readable pages")
        for page_number, page in enumerate(pdf.pages, 1):
            lines = page.extract_text_lines(layout=False, return_chars=False)
            paragraph = []
            paragraph_length = 0
            page_size = [float(page.width), float(page.height)]

            def flush():
                if not paragraph:
                    return
                quote = "\n".join(item["text"] for item in paragraph)
                box = [
                    min(item["x0"] for item in paragraph),
                    min(item["top"] for item in paragraph),
                    max(item["x1"] for item in paragraph),
                    max(item["bottom"] for item in paragraph),
                ]
                blocks.append(Block(quote, page=page_number, page_label=labels.get(page_number),
                                    section=section, bbox=box, page_size=page_size,
                                    section_path=section_path))
                paragraph.clear()

            for line in lines:
                value = line["text"].strip()
                if not value:
                    continue
                directive = DIRECTIVE_HEADING.search(value)
                heading = directive or len(value) < 85 and (HEADING.match(value) or REPORT_HEADING.match(value))
                caption = CAPTION.match(value)
                new_paragraph = (
                    paragraph_length + len(value) > 950
                    or bool(paragraph and line["top"] - paragraph[-1]["bottom"] > 15)
                )
                if heading or caption or new_paragraph:
                    flush()
                    paragraph_length = 0
                if heading:
                    section = directive[1] if directive else value
                    numbering = re.match(r"^(\d+(?:\.\d+)*)(?:[.、\s]|$)", value)
                    level = numbering[1].count(".") + 1 if numbering else 1
                    section_path = _push_heading(heading_stack, level, section)
                if heading or caption:
                    blocks.append(Block(value, "heading" if heading else "caption", page_number,
                                        labels.get(page_number), section,
                                        [line[k] for k in ("x0", "top", "x1", "bottom")], page_size,
                                        section_path=section_path))
                else:
                    paragraph.append(line)
                    paragraph_length += len(value) + 1
            flush()
            if not any(ch.isalnum() for line in lines for ch in line["text"]):
                empty.append(page_number)
            page.close()
    return Document(blocks, page_count, empty)


def parse_pdf_fallback(path: Path) -> Document:
    import pypdfium2

    labels = _pdf_labels(path)
    blocks = []
    empty = []
    with _PDFIUM_LOCK, pypdfium2.PdfDocument(path) as pdf:
        page_count = len(pdf)
        if not page_count:
            raise ValueError("PDF has no readable pages")
        for page_number, page in enumerate(pdf, 1):
            try:
                text_page = page.get_textpage()
                text = unicodedata.normalize("NFKC", text_page.get_text_bounded()).replace("\r\n", "\n")
                if not any(char.isalnum() for char in text):
                    empty.append(page_number)
                else:
                    blocks.extend(Block(chunk, page=page_number, page_label=labels.get(page_number),
                                        parser="pdfium") for chunk in split_text(text))
            finally:
                page.close()
    return Document(blocks, page_count, empty)


def render_pdf_page(stream, physical_page: int, dpi: int, bbox: list[float] | None = None) -> bytes:
    return render_pdf_preview(stream, physical_page, dpi, bbox)[0]


def _passage_key(text):
    return "".join(char for char in unicodedata.normalize("NFKC", text)
                   if not char.isspace() and char not in "\x00\u00ad\u200b\ufeff")


def _quote_rects(page, quote, value):
    from pypdfium2.raw import FPDFText_GetUnicode

    # PDF extraction can insert line breaks inside a word. Keep a character-index map
    # while comparing normalized source text, and require one occurrence of the passage.
    anchor = _passage_key(quote)
    if len(anchor) < 12 or sum(char.isalnum() for char in anchor) < 8:
        return []
    with closing(page.get_textpage()) as text_page:
        text, positions = [], []
        for index in range(text_page.count_chars()):
            native = FPDFText_GetUnicode(text_page, index)
            if not 0 < native <= 0x10ffff:
                continue
            normalized = _passage_key(chr(native))
            text.append(normalized)
            positions.extend([index] * len(normalized))
        source = "".join(text)
        offset = source.find(anchor)
        if offset < 0 or source.find(anchor, offset + 1) >= 0:
            return []
        length = len(anchor)
        literal = _passage_key(value)
        if literal:
            matches = list(re.finditer(r"(?<![\d.])" + re.escape(literal) + r"(?![\d.])", anchor))
            if len(matches) == 1:
                offset += matches[0].start()
                length = len(literal)
        start, end = positions[offset], positions[offset + length - 1]
        return [text_page.get_rect(i) for i in range(text_page.count_rects(start, end - start + 1))]


def table_box(page, box):
    """Convert native pdfplumber MediaBox coordinates to visible top-left coordinates."""
    if not box or page.get_rotation():
        return box
    left, _, _, top = page.get_bbox()
    media_top = page.get_mediabox()[3]
    x0, y0, x1, y1 = box
    return [x0 - left, y0 + top - media_top, x1 - left, y1 + top - media_top]


def table_pdf_rect(page, box):
    """PDFium text checks and highlights must use the same absolute PDF coordinates."""
    from .page_evidence import _validate_box

    visible = table_box(page, box)
    _validate_box(visible, list(page.get_size()))
    x0, y0, x1, y1 = visible
    left, _, _, top = page.get_bbox()
    if page.get_rotation():
        left, top = 0, page.get_height()
    return left + x0, top - y1, left + x1, top - y0


def _mark_preview(image, bitmap, page, width, height, target):
    from PIL import ImageDraw
    from pypdfium2 import PdfiumError

    from .page_evidence import _validate_box

    box = target.get("bbox")
    try:
        _validate_box(box, [width, height])
    except ValueError:
        box = None
    if box:
        left, top, right, bottom = box
        rects = [(left * image.width / width, top * image.height / height,
                  right * image.width / width, bottom * image.height / height)]
    elif target.get("quote"):
        try:
            coords = bitmap.get_posconv(page)
            rects = [(*coords.to_bitmap(left, high), *coords.to_bitmap(right, low))
                     for left, low, right, high in _quote_rects(page, target["quote"], target.get("value", ""))]
        except PdfiumError:
            return None
    else:
        return None
    draw = ImageDraw.Draw(image, "RGBA")
    topmost = None
    for x1, y1, x2, y2 in rects:
        left, right = max(0, min(x1, x2)), min(image.width - 1, max(x1, x2))
        top, bottom = max(0, min(y1, y2)), min(image.height - 1, max(y1, y2))
        if left >= right or top >= bottom:
            continue
        draw.rectangle((max(0, left - 4), max(0, top - 4), min(image.width - 1, right + 4),
                        min(image.height - 1, bottom + 4)), fill=(255, 211, 55, 82),
                       outline=(177, 94, 8, 240), width=3)
        topmost = top if topmost is None else min(topmost, top)
    return None if topmost is None else topmost / image.height


def render_pdf_preview(stream, physical_page, dpi, bbox=None, *, target=None, layer=None, native_table=False):
    import pypdfium2

    # PDFium calls must be serialized within the MCP process.
    with _PDFIUM_LOCK, pypdfium2.PdfDocument(stream) as document:
        page = document[physical_page - 1]
        width, height = page.get_size()
        if native_table:
            bbox = table_box(page, bbox)
            if target:
                target = {**target, "bbox": table_box(page, target.get("bbox"))}
        crop = (0, 0, 0, 0)
        if bbox is not None:
            from .page_evidence import _validate_box

            _validate_box(bbox, [width, height])
            left, top, right, bottom = bbox
            crop = (left, height - bottom, width - right, top)
            width, height = right - left, bottom - top
        scale = min(dpi / 72, 2200 / max(width, height))
        bitmap = page.render(scale=scale, crop=crop)
        try:
            if layer is not None:
                from .overlay import locate
                layer["key"], layer["context"] = locate(page, bitmap, layer["item"])
            output = BytesIO()
            highlight = None
            with bitmap.to_pil() as image:
                if target is None:
                    image.save(output, format="PNG")
                else:
                    with image.convert("RGB") as marked:
                        highlight = _mark_preview(marked, bitmap, page, width, height, target)
                        marked.save(output, format="PNG")
            return output.getvalue(), highlight
        finally:
            bitmap.close()


def page_tables(path: Path, page: int) -> list[dict]:
    import pdfplumber
    from .pdf_continuations import LOOKAROUND, tables_with_continuations

    pages = range(max(1, page - LOOKAROUND), page + LOOKAROUND + 1)
    with pdfplumber.open(path, pages=pages, unicode_norm="NFKC") as pdf:
        return tables_with_continuations(pdf.pages, page)


def _word_document(archive, body) -> Document:
    def value(node):
        return "".join(part.text or "" for part in node.iterfind(".//{*}t"))

    def attribute(node, name):
        return next((value for key, value in node.attrib.items() if key.rsplit("}", 1)[-1] == name), "")

    def property_value(node, path):
        item = node.find(path)
        return attribute(item, "val") if item is not None else ""

    styles = {}
    if "word/styles.xml" in archive.namelist():
        if archive.getinfo("word/styles.xml").file_size > 32 * 1024 * 1024:
            raise ValueError("Word styles are too large")
        for style in XML.fromstring(archive.read("word/styles.xml")).iterfind("./{*}style"):
            styles[attribute(style, "styleId")] = style

    def level(paragraph):
        outline = property_value(paragraph, "./{*}pPr/{*}outlineLvl")
        if outline.isdecimal():
            return int(outline) + 1 if int(outline) < 9 else 0
        style_id = property_value(paragraph, "./{*}pPr/{*}pStyle")
        seen = set()
        while style_id and style_id not in seen:
            seen.add(style_id)
            style = styles.get(style_id)
            if style is not None:
                outline = property_value(style, "./{*}pPr/{*}outlineLvl")
                if outline.isdecimal():
                    return int(outline) + 1 if int(outline) < 9 else 0
                name = property_value(style, "./{*}name")
            else:
                name = style_id
            if match := re.fullmatch(r"(?:heading|标题)\s*([1-9])", name, re.I):
                return int(match[1])
            style_id = property_value(style, "./{*}basedOn") if style is not None else ""
        return 0

    def items(node):
        for child in node:
            if child.tag.rsplit("}", 1)[-1] in {"p", "tbl"}:
                yield child
            else:
                yield from items(child)

    blocks, path = [], []
    paragraph_no = table_no = 0
    section_path = ()
    for item in items(body):
        if item.tag.rsplit("}", 1)[-1] == "p":
            paragraph_no += 1
            text = value(item).strip()
            if not text:
                continue
            heading_level = level(item)
            if heading_level:
                section_path = _push_heading(path, heading_level, text)
            location = f"Word body paragraph {paragraph_no}"
            blocks.extend(Block(span, "heading" if heading_level else "text",
                                section=section_path[-1] if section_path else None,
                                location=location, section_path=section_path)
                          for span in split_text(text))
        else:
            table_no += 1
            headers = ()
            for row_no, row in enumerate(item.iterfind("./{*}tr"), 1):
                cells = tuple(" ".join(value(p) for p in cell.iterfind(".//{*}p")).strip()
                              for cell in row.iterfind("./{*}tc"))
                header = row.find("./{*}trPr/{*}tblHeader")
                is_header = header is not None and attribute(header, "val") not in {"0", "false", "off"}
                if is_header:
                    headers += tuple(cell for cell in cells if cell)
                if any(cells):
                    blocks.append(Block(" | ".join(cells), "table_header" if is_header else "table_row",
                                        section=section_path[-1] if section_path else None,
                                        location=f"Word table {table_no}, row {row_no}",
                                        section_path=section_path, column_labels=() if is_header else headers))
    return Document(blocks)


def _office_document(path: Path) -> Document:
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        if path.suffix.lower() == ".docx":
            member_names = ["word/document.xml"]
        elif path.suffix.lower() == ".pptx":
            member_names = sorted(
                (name for name in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)),
                key=lambda name: int(re.search(r"(\d+)\.xml$", name)[1]),
            )
        else:
            member_names = sorted(
                (name for name in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)),
                key=lambda name: int(re.search(r"(\d+)\.xml$", name)[1]),
            )
        shared = []
        if path.suffix.lower() == ".xlsx" and "xl/sharedStrings.xml" in names:
            if archive.getinfo("xl/sharedStrings.xml").file_size > 32 * 1024 * 1024:
                raise ValueError("Excel shared strings are too large")
            shared = ["".join(element.itertext()) for element in XML.fromstring(archive.read("xl/sharedStrings.xml"))]
        blocks = []
        for name in member_names:
            if archive.getinfo(name).file_size > 32 * 1024 * 1024:
                raise ValueError(f"Office XML part is too large: {name}")
            element = XML.fromstring(archive.read(name))
            if path.suffix.lower() == ".docx":
                body = element.find("./{*}body")
                return _word_document(archive, body if body is not None else element)
            if path.suffix.lower() == ".xlsx":
                for row in element.findall(".//{*}row"):
                    items = []
                    for cell in row.findall("./{*}c"):
                        value = cell.findtext("{*}v", default="")
                        if cell.get("t") == "s" and value.isdigit() and int(value) < len(shared):
                            value = shared[int(value)]
                        if cell.get("t") == "inlineStr":
                            value = "".join(node.text or "" for node in cell.findall(".//{*}t"))
                        if value:
                            items.append(f'{cell.get("r", "")}: {value}')
                    if items:
                        blocks.append(Block("\t".join(items), kind="spreadsheet_row",
                                            location=f'{name} row {row.get("r", "")}'))
            else:
                text = "\n".join("".join(node.text or "" for node in part.findall(".//{*}t"))
                                 for part in element.findall(".//{*}p"))
                blocks.extend(Block(part, location=name) for part in split_text(text))
    return Document(blocks)


def parse_file(path: Path) -> Document:
    ext = path.suffix.lower()
    if ext == ".pdf":
        try:
            return parse_pdf(path)
        except Exception as primary:
            try:
                return parse_pdf_fallback(path)
            except Exception as fallback:
                raise RuntimeError(f"PDF parsers failed: {primary}; {fallback}") from fallback
    if ext in {".docx", ".xlsx", ".pptx"}:
        return _office_document(path)
    value = path.read_bytes()
    try:
        text = value.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = value.decode("gb18030")
    if ext in {".html", ".htm"}:
        text = html_text(text)
    if ext == ".org":
        text = re.sub(r"^(\*{1,6}) +", lambda match: "#" * len(match[1]) + " ", text, flags=re.M)
    return Document(text_blocks(text, line_locations=ext in {".md", ".org", ".txt", ".rst"}))
