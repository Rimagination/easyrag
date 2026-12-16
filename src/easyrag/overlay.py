"""Durable local evidence bindings. No PDF bytes or rendered page images are stored."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from uuid import uuid4

from .writing import preference_file

PORTS = (8743, 18743, 28743)
MARK = re.compile(r"/evidence/([0-9a-f]{32})(?:/(\d{1,4})/(page|pdf))?")
LINK = re.compile(r"http://127\.0\.0\.1:(\d+)/evidence/([0-9a-f]{32})")
ASSETS = Path(__file__).with_name("workspace_ui")
ENTRY = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
         '<meta name="referrer" content="no-referrer"><title>EasyRAG</title>'
         '<body><p>正在定位原文…</p><script src="open.js"></script></body></html>').encode()


def database():
    return preference_file().parent / "evidence.sqlite"


def bind(index, rows):
    """Deduplicate ordered evidence within a claim, retaining separate rows on the same page."""
    if index is None or not rows:
        return None
    items = []
    for row in rows:
        p = row.get("proof") or {}
        if not (row.get("status") == "已定位" and p.get("physical_page")
                and re.fullmatch(r"[0-9a-f]{64}", p.get("file_sha256") or "")):
            return None
        items.append({**{name: p.get(name) for name in (
            "document_id", "file_sha256", "uri", "source", "title", "physical_page", "quote", "bbox", "table")},
                      "value": row.get("value", ""), "field": row.get("field", "")})
        if p.get("native_table"):
            items[-1]["native_table"] = True
        if p.get("table") and p.get("row_labels"):
            axes = [label["text"] for label in p["row_labels"] if label.get("text")]
            heading = p["table"] if isinstance(p["table"], str) else ""
            value = (p.get("quote") or "").split(" | ", 1)[0]
            items[-1]["cell_hint"] = " · ".join(part for part in
                [heading, *axes, row.get("field"), value] if part)[:240]
        if p.get("focus_boxes"):
            items[-1].update(focus_boxes=p["focus_boxes"],table_note=p.get("table_note",""))
    data = json.dumps({"home": str(index.home), "items": items}, ensure_ascii=False, sort_keys=True)
    fingerprint = sha256(data.encode()).hexdigest()
    path = database()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS marks (id TEXT PRIMARY KEY, fingerprint TEXT UNIQUE, data TEXT)")
        db.execute("INSERT OR IGNORE INTO marks VALUES (?,?,?)", (uuid4().hex, fingerprint, data))
        return db.execute("SELECT id FROM marks WHERE fingerprint=?", (fingerprint,)).fetchone()[0]


def load(token):
    path = database()
    if path.is_file():
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute("SELECT data FROM marks WHERE id=?", (token,)).fetchone()
        if row:
            return json.loads(row[0])
    raise KeyError("找不到本机的证据标记。")


def _write_changed(path, data):
    if path.is_file() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
    tmp = Path(stream.name)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _entry_path(token):
    if not re.fullmatch(r"[0-9a-f]{32}", token):
        raise ValueError("引文标记编号无效。")
    return database().parent / "citations" / (token + ".html")


def publish_reader(port, instance):
    """Publish a single current address. Never put a server address in a citation."""
    directory = database().parent / "citations"
    _write_changed(directory / "open.js", (ASSETS / "open.js").read_bytes())
    config = json.dumps({"port": port, "instance": instance})
    _write_changed(directory / "endpoint.js", ("window.easyRagReader = " + config + ";\n").encode())
    _write_changed(database().with_name("reader-port"), str(port).encode("ascii"))


def matches_endpoint(port, instance):
    if not instance:
        return False
    try:
        config = json.dumps({"port": port, "instance": instance})
        return (database().parent / "citations/endpoint.js").read_text("utf-8") == "window.easyRagReader = " + config + ";\n"
    except OSError:
        return False


def reader_url(token):
    path = _entry_path(token)
    _write_changed(path.with_name("open.js"), (ASSETS / "open.js").read_bytes())
    _write_changed(path, ENTRY)
    return path.as_uri()


def chat_path(token):
    # Codex opens native absolute Markdown paths, including those containing spaces.
    return _entry_path(token).as_posix()


def markdown_path(token):
    # Renderers such as markdown-it reject file: schemes. An absolute URL path
    # resolves against a locally opened document, even on a different drive.
    return urlsplit(reader_url(token)).path


def link_token(url):
    """Allow legacy loopback links and the exact local file issued for this mark."""
    if match := LINK.fullmatch(url):
        return match[2]
    if match := re.search(r"/([0-9a-f]{32})\.html$", url):
        path = _entry_path(match[1])
        if (url in (path.as_uri(), urlsplit(path.as_uri()).path)
                and path.is_file() and path.stat().st_size == len(ENTRY) and path.read_bytes() == ENTRY):
            return match[1]
    return None


def _lines(rectangles, coords, width, height):
    """Coalesce glyph fragments only within a line, preserving separate columns."""
    lines = []
    for x, y, r, t in rectangles:
        x1, y1 = coords.to_bitmap(x, t)
        x2, y2 = coords.to_bitmap(r, y)
        x, r = sorted((x1, x2))
        y, t = sorted((y1, y2))
        if r <= x or t <= y:
            continue
        if lines:
            a, b, c, d = lines[-1]
            if abs(y + t - b - d) < max(4, (t - y) * .8) and x <= c + 18 and r >= a - 18:
                lines[-1] = min(a, x), min(b, y), max(c, r), max(d, t)
                continue
        lines.append((x, y, r, t))
    return [[round(v, 6) for v in (max(0, a-1)/width, max(0, b-2)/height,
                                   (min(width, c+1)-max(0, a-1))/width, (min(height, d+2)-max(0, b-2))/height)]
            for a, b, c, d in lines[:100] if c > 0 and d > 0 and a < width and b < height]


def locate(page, bitmap, item):
    from .documents import _passage_key, _quote_rects, table_pdf_rect
    from .page_evidence import _validate_box
    from pypdfium2 import PdfiumError

    w, h = page.get_size()
    coords = bitmap.get_posconv(page)

    def lines(rectangles):
        return _lines(rectangles, coords, bitmap.width, bitmap.height)

    if item.get("focus_boxes"):
        rectangles = []
        try:
            for box in item["focus_boxes"]:
                if item.get("native_table"):
                    rectangles.extend(lines([table_pdf_rect(page, box)]))
                    continue
                _validate_box(box,[w,h])
                a,b,c,d = box
                rectangles.extend(lines([(a,h-d,c,h-b)]))
            if item.get("table_note"):
                rectangles.extend(lines(_quote_rects(page,item["table_note"],"")))
        except (ValueError, PdfiumError):
            return [], []
        return rectangles,[]
    box = item.get("bbox")
    if box:
        try:
            if item.get("native_table"):
                return lines([table_pdf_rect(page, box)]), []
            _validate_box(box, [w, h])
        except ValueError:
            return [], []
        a, b, c, d = box
        return lines([(a, h-d, c, h-b)]), []
    quote = item.get("quote") or ""
    value = item.get("value") or ""
    if item.get("table") or not quote:
        return [], []
    try:
        focus = _quote_rects(page, quote, value)
        literal = _passage_key(value)
        if not focus and len(literal) >= 12 and literal in _passage_key(quote):
            focus = _quote_rects(page, value, "")
        if not focus:
            return [], []
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])|(?<=[。！？])", quote)
        sentence = next((s for s in sentences if literal and literal in _passage_key(s) and len(s) < 500), "")
        context = _quote_rects(page, sentence, "") if sentence else []
        return lines(focus), lines(context) if context and focus != context else []
    except PdfiumError:
        return [], []


def assets():
    css = (ASSETS / "evidence.css").read_text("utf-8")
    js = (ASSETS / "evidence.js").read_text("utf-8")
    endpoint = (database().parent / "citations/endpoint.js").resolve().as_uri()
    head = f'<meta name="easyrag-reader" content="{endpoint}"><style>{css}</style>'
    return head, f"<script>{js}</script>"


def standalone():
    return (b'<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            b'<meta name="viewport" content="width=device-width,initial-scale=1">'
            b'<title>EasyRAG</title><link rel="stylesheet" href="/evidence.css">'
            b'<body class="er-alone"><script src="/evidence.js"></script></body></html>')
