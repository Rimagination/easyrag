"""Versioned local index of PDF table grids, kept separate from the vector index."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import unicodedata
import zlib

from .index import source_state


_FORMAT = 3
_REPAIR_FORMAT = 32
_SEAM_HISTORY = 8
_REPAIR_SCHEMA = """
CREATE TABLE IF NOT EXISTS table_layouts (
    document_id TEXT NOT NULL, physical_page INTEGER NOT NULL, digest TEXT NOT NULL, sha256 TEXT NOT NULL,
    format INTEGER NOT NULL, evidence_id TEXT NOT NULL, grids BLOB NOT NULL,
    PRIMARY KEY(document_id, physical_page)
) WITHOUT ROWID;
"""
_FIGURE_CAPTION = re.compile(r"^\s*(?:图\s*\d|fig(?:ure)?\.?\s*\d)", re.I)
_TABLE_NUMBER = re.compile(r"(?<!\w)[−+\-]?\d+(?:\.\d+)?")
_PRESENCE_LINE = re.compile(r"^[^\W\d_].{2,95}?\s+[+✓√☑](?:\s+[+✓√☑])*\s*$")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS table_documents(
    document_id TEXT PRIMARY KEY, source TEXT NOT NULL, digest TEXT NOT NULL, sha256 TEXT NOT NULL,
    format INTEGER NOT NULL, planned_pages INTEGER NOT NULL, aliases TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS table_grids(
    document_id TEXT NOT NULL REFERENCES table_documents(document_id) ON DELETE CASCADE,
    physical_page INTEGER NOT NULL, evidence_id TEXT NOT NULL, grid BLOB NOT NULL,
    PRIMARY KEY(document_id, physical_page)
) WITHOUT ROWID;
"""


def table_index_path(home):
    if directory := os.getenv("EASYRAG_TABLE_INDEX_HOME"):
        key = hashlib.sha256(os.path.normcase(str(home.resolve())).encode("utf-8")).hexdigest()[:20]
        return Path(directory).expanduser().resolve() / f"{key}.sqlite3"
    return home / "table-index.sqlite3"


def _open(path, write=False):
    db = sqlite3.connect(path if write else path.as_uri() + "?mode=ro", uri=not write, timeout=30)
    db.row_factory = sqlite3.Row
    if write:
        db.execute("PRAGMA foreign_keys=ON")
    return db


def _plan(db, documents):
    from .page_focus import _compound_aliases
    from .pdf_tables import table_caption
    from .table_retrieval import _indexed_pages, _text_tables

    for doc in documents:
        grouped = _indexed_pages(db, [doc["id"]])
        parts = [row for rows in grouped.values() for row in rows]
        aliases = _compound_aliases(parts)
        pages = {}
        for (_, page), rows in grouped.items():
            caption = next((row["id"] for row in rows if any(
                table_caption(line) for line in row["quote"].splitlines()
            )), None)
            candidate = next((row["id"] for row in rows if json.loads(row["location"])["kind"] == "table"), None)
            if caption or candidate:
                pages[page] = candidate or caption
            elif not any(_FIGURE_CAPTION.match(line) for row in rows for line in row["quote"].splitlines()):
                for content, _, numeric_rows, _ in _text_tables(rows):
                    if numeric_rows >= 3:
                        pages[page] = content[0][1]
                        break
        yield doc, pages, aliases


def _extract(task):
    import pdfplumber
    from pdfplumber.utils.exceptions import PdfminerException
    from .pdf_tables import extract_page_tables

    doc, planned, aliases = task
    grids = []
    failed = 0
    if source_state(doc) != "same_version":
        return doc, planned, aliases, grids, 1
    try:
        if planned:
            with pdfplumber.open(doc["path"], pages=list(planned), unicode_norm="NFKC") as pdf:
                for page in pdf.pages:
                    try:
                        tables = extract_page_tables(page)
                    except (PdfminerException, ValueError, IndexError, TypeError, KeyError, RuntimeError):
                        failed += 1
                        continue
                    # Preserve native table numbers, including earlier empty or
                    # continued tables, for matching read_page and read_cell.
                    if any(table.get("header_rows") and not table.get("continued") for table in tables):
                        payload = zlib.compress(json.dumps(tables, ensure_ascii=False, separators=(",", ":")).encode())
                        grids.append((page.page_number, planned[page.page_number], payload, len(tables)))
                    page.close()
        if planned and source_state(doc) != "same_version":
            return doc, planned, aliases, [], 1
    except (PdfminerException, OSError, ValueError, RuntimeError):
        failed += 1
    return doc, planned, aliases, grids, failed


def build_table_index(index, sources=(), document_ids=(), workers=1, *, changed_ids=None):
    if not 1 <= workers <= 12:
        raise ValueError("Table indexing workers must be between 1 and 12")
    path = table_index_path(index.home)
    report = {"documents": 0, "reused": 0, "candidate_pages": 0, "table_pages": 0,
              "tables": 0, "errors": 0, "path": str(path)}
    query = """SELECT id,source,digest,file_sha256,path FROM documents
               WHERE file_sha256 IS NOT NULL AND lower(path) LIKE '%.pdf'"""
    args = []
    for column, values in (("source", sources), ("id", document_ids)):
        if values:
            query += f" AND {column} IN ({','.join('?' for _ in values)})"
            args.extend(values)
    if not index.db_path.is_file():
        return report
    with index.connect() as main:
        documents = [dict(row) for row in main.execute(query, args)]
        if not documents and not path.is_file():
            return report
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(_open(path, True)) as table_db:
            table_db.executescript(_SCHEMA)
            old = {row["document_id"]: (row["digest"], row["sha256"]) for row in table_db.execute(
                "SELECT document_id,digest,sha256 FROM table_documents WHERE format=?", (_FORMAT,)
            )}
            pending = []
            for doc in documents:
                if old.get(doc["id"]) == (doc["digest"], doc["file_sha256"]):
                    report["reused"] += 1
                elif changed_ids is None or doc["id"] in changed_ids:
                    pending.append(doc)
            if not document_ids:
                active = {doc["id"] for doc in documents}
                registered = table_db.execute("SELECT document_id,source FROM table_documents").fetchall()
                with table_db:
                    table_db.executemany("DELETE FROM table_documents WHERE document_id=?", (
                        (row["document_id"],) for row in registered
                        if row["document_id"] not in active and (not sources or row["source"] in sources)
                    ))
            tasks = list(_plan(main, pending))

            def write(results):
                for doc, pages, aliases, grids, errors in results:
                    with table_db:
                        table_db.execute("DELETE FROM table_documents WHERE document_id=?", (doc["id"],))
                        table_db.execute("INSERT INTO table_documents VALUES(?,?,?,?,?,?,?)",
                                         (doc["id"], doc["source"], doc["digest"], doc["file_sha256"],
                                          -_FORMAT if errors else _FORMAT, len(pages), json.dumps(aliases)))
                        table_db.executemany("INSERT INTO table_grids VALUES(?,?,?,?)",
                                              [(doc["id"], page, eid, data) for page, eid, data, _ in grids])
                    report["documents"] += 1
                    report["candidate_pages"] += len(pages)
                    report["table_pages"] += len(grids)
                    report["tables"] += sum(count for *_, count in grids)
                    report["errors"] += errors

            if workers > 1 and tasks:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(_extract, task) for task in tasks]
                    write(future.result() for future in as_completed(futures))
            else:
                write(map(_extract, tasks))
    return report


def indexed_grids(index, documents):
    """Return page grids only when the stored content identity still matches."""
    from .pdf_tables import repair_table_paths

    path = table_index_path(index.home)
    if not documents or not path.is_file():
        return {}
    by_id = {row["id"]: row for row in documents}
    slots = ",".join("?" for _ in by_id)
    indexed = {}
    with closing(_open(path)) as db:
        for row in db.execute(f"""
            SELECT d.document_id,d.digest,d.sha256,d.aliases,g.physical_page,g.evidence_id,g.grid
            FROM table_documents d LEFT JOIN table_grids g ON g.document_id=d.document_id
            WHERE d.document_id IN ({slots}) AND abs(d.format)=?
        """, (*by_id, _FORMAT)):
            doc = by_id[row["document_id"]]
            if (row["digest"], row["sha256"]) != (doc["digest"], doc["file_sha256"]):
                continue
            packet = indexed.setdefault(row["document_id"], (json.loads(row["aliases"]), []))
            if row["grid"] is not None:
                packet[1].append((row["physical_page"], row["evidence_id"],
                                  [repair_table_paths(grid) for grid in json.loads(zlib.decompress(row["grid"]))]))
    return indexed


def indexed_page_tables(index, document, page, *, exact=False):
    """Return a self-contained original page grid for direct cell readback."""
    from .pdf_tables import repair_table_paths

    path = table_index_path(index.home)
    if not path.is_file():
        return None
    try:
        with closing(_open(path)) as db:
            row = db.execute("""
                SELECT g.grid FROM table_grids g JOIN table_documents d ON d.document_id=g.document_id
                WHERE g.document_id=? AND g.physical_page=? AND d.digest=? AND d.sha256=? AND abs(d.format)=?
            """, (document["id"], page, document["digest"], document["file_sha256"], _FORMAT)).fetchone()
        if row:
            tables = json.loads(zlib.decompress(row["grid"]))
            if exact or tables and all(table.get("table_label") and not table.get("continued") for table in tables):
                return [repair_table_paths(grid) for grid in tables]
    except (OSError, sqlite3.Error, ValueError, zlib.error):
        return None
    return None


def indexed_layouts(index, documents):
    """Load source-versioned continuations and repaired column layouts."""
    path = table_index_path(index.home)
    if not documents or not path.is_file():
        return {}
    by_id = {doc["id"]: doc for doc in documents}
    slots = ",".join("?" for _ in by_id)
    layouts = {}
    try:
        with closing(_open(path)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='table_layouts'").fetchone():
                return {}
            for row in db.execute(f"SELECT * FROM table_layouts WHERE format=? AND document_id IN ({slots})",
                                  (_REPAIR_FORMAT, *by_id)):
                doc = by_id[row["document_id"]]
                if (row["digest"], row["sha256"]) == (doc["digest"], doc["file_sha256"]):
                    layouts.setdefault(row["document_id"], {})[row["physical_page"]] = (
                        row["evidence_id"], json.loads(zlib.decompress(row["grids"])))
    except (OSError, ValueError, sqlite3.Error, zlib.error):
        return {}
    return layouts


def _recover_layout(task):
    from .pdf_tables import recover_page_grids

    doc, page, evidence, primary, printed_continuation, seam = task
    grids = recover_page_grids(doc["path"], page, primary, continuation_hint=printed_continuation, seam_hint=seam)
    return doc, page, evidence, grids


def _possible_unmarked_continuations(path, by_page):
    """Select page breaks for geometric verification during indexing."""
    import pypdfium2

    from .pdf_tables import is_continuation, table_caption

    bottoms = {page: max(grid["bbox"][3] for grid in grids if grid.get("table_label") and grid.get("header_rows"))
               for page, (_, grids) in by_page.items()
               if any(grid.get("table_label") and grid.get("header_rows") for grid in grids)}
    if not bottoms:
        return
    try:
        with pypdfium2.PdfDocument(path) as pdf:
            for page, bottom in bottoms.items():
                if page >= len(pdf):
                    continue
                with closing(pdf[page - 1]) as prior, closing(pdf[page]) as current:
                    height = prior.get_height()
                    if bottom < .72 * height or abs(current.get_height() - height) > 3:
                        continue
                    with closing(current.get_textpage()) as text:
                        excerpt = unicodedata.normalize("NFKC", text.get_text_bounded(bottom=.6 * height))
                        early = [line.strip() for line in excerpt.splitlines() if line.strip()]
                        if _plot_axes(early) and _figure_without_table(text.get_text_range().splitlines()):
                            continue
                numeric_rows = 0
                for line in excerpt.splitlines():
                    if table_caption(line) and not is_continuation(line):
                        break
                    if len(line) <= 150 and len(_TABLE_NUMBER.findall(line)) >= 2:
                        numeric_rows += 1
                        if numeric_rows == 2:
                            yield page + 1
                            break
    except (OSError, pypdfium2.PdfiumError, ValueError):
        return


def _native_page_text(pdf, number):
    with closing(pdf[number - 1]) as page, closing(page.get_textpage()) as text:
        full = unicodedata.normalize("NFKC", text.get_text_range()).splitlines()
        early = unicodedata.normalize("NFKC", text.get_text_bounded(bottom=page.get_height() * .63)).splitlines()
    return [line.strip() for line in full if line.strip()], [line.strip() for line in early if line.strip()]


def _plot_axes(lines):
    ticks = sum(bool(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", line)) for line in lines[1:12])
    panels = sum(bool(re.match(r"^\([a-f]\)\s", line, re.I)) for line in lines)
    return ticks >= 6 and panels >= 2


def _figure_without_table(lines):
    from .pdf_tables import table_caption

    return any(_FIGURE_CAPTION.match(line) for line in lines) and not any(table_caption(line) for line in lines)


def _native_page_evidence(lines, early, previous):
    from .pdf_tables import is_continuation, table_caption

    prev = any(len(line) <= 220 and table_caption(line) for line in previous)
    marked = any(len(line) <= 220 and is_continuation(line) and table_caption(line) for line in lines)
    marker_without_number = any(re.fullmatch(r"(?:续\s*表|(?:table\s+)?continued)[ .]?", line, re.I)
                                for line in early[:12])
    if marker_without_number and prev:
        marked = True
    before_caption = []
    for line in early[:30]:
        if table_caption(line) and not is_continuation(line):
            break
        before_caption.append(line)
    numeric = sum(len(line) <= 155 and len(_TABLE_NUMBER.findall(line)) >= 3
                  and sum(char.isdecimal() for char in line) >= .3 * len(re.sub(r"\s+", "", line))
                  for line in before_caption)
    repeated = any(len(line) >= 16 and line in previous and not re.match(r"^(?:the|chapter|doi|\d+\s+of)\b", line, re.I)
                   for line in before_caption[:12])
    follows = prev and (numeric >= 2 or repeated and len(before_caption) >= 4)
    # A second unmarked continuation can follow a page carrying only tabular rows.
    chain = not prev and numeric >= 3 and sum(
        len(line) <= 155 and len(_TABLE_NUMBER.findall(line)) >= 4 for line in previous[-18:]) >= 3
    repeated_head = any(5 <= len(line.split()) <= 18 and len(line) >= 24 and line in previous[1:14]
                        for line in before_caption[1:10])
    terminal = prev and numeric == 1 and sum(len(_TABLE_NUMBER.findall(line)) >= 4 for line in previous[-6:]) >= 2
    # Wrapped numeric rows can be split into separate lines by the text layer.
    ordinal = re.compile(r"^[0-9]{1,4}\s+[A-Za-z][A-Za-z0-9-]{1,12}\b")
    numbered = any(ordinal.match(line) for line in before_caption[:6]) and any(
        len(_TABLE_NUMBER.findall(line)) >= 4 for line in before_caption[:14]) and sum(
        len(_TABLE_NUMBER.findall(line)) >= 4 for line in previous[-18:]) >= 2
    panel = re.compile(r"^([A-Za-z][A-Za-z -]{1,22})\s*(\d{1,3})\s+([A-Za-z]+)\b")
    groups = {(match[1].strip().casefold(), match[3].casefold(), int(match[2]))
              for line in previous[-20:] if (match := panel.match(line))}
    next_panel = False
    for line in before_caption[:6]:
        if match := panel.match(line):
            prefix = match[1].strip().casefold(), match[3].casefold()
            ordinal = int(match[2])
            if (*prefix, ordinal - 1) in groups and (prev or (*prefix, ordinal - 2) in groups):
                next_panel = True
                break
    prior_headers = [line for line in previous if re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+){1,5}", line)]
    prose = 3 <= len(before_caption) < len(early) and len(set(prior_headers)) < len(prior_headers)
    presence = sum(bool(_PRESENCE_LINE.fullmatch(line)) for line in before_caption[:14]) >= 4 and sum(
        bool(_PRESENCE_LINE.fullmatch(line)) for line in previous[-25:]) >= 4
    seam = follows or chain or repeated_head or terminal or numbered or next_panel or prose or presence
    if seam and not marked and _plot_axes(early) and _figure_without_table(lines):
        seam = False
    return marked, seam


def _page_wide_rules(page):
    from collections import defaultdict
    from pypdfium2 import raw

    width, height = page.get_size()
    lines = defaultdict(list)
    for obj in page.get_objects(filter=[raw.FPDF_PAGEOBJ_PATH], max_depth=5):
        left, bottom, right, top = obj.get_bounds()
        y = round(height - (top + bottom) / 2)
        if height * .08 <= y < height * .95 and top - bottom <= 2 and right - left >= width * .025 and left > 15:
            lines[y].append((left, right))
    for y, pieces in lines.items():
        spans = []
        for left, right in sorted(pieces):
            if spans and left <= spans[-1][1] + 4:
                spans[-1][1] = max(spans[-1][1], right)
            else:
                spans.append([left, right])
        for left, right in spans:
            if right - left >= width * .46:
                yield y, left, right


def _physical_table_seam(pdf, number, early, recent):
    """Identify a headerless ruled fragment even when it contains no numbers."""
    from .pdf_tables import table_caption

    nearby_caption = any(table_caption(line) for lines in recent[-3:] for line in lines)
    if len(early) < 3 or any(table_caption(line) for line in early[:2]) or _plot_axes(early):
        return False
    if not nearby_caption:
        width, height = pdf.get_page_size(number - 1)
        if width <= height or not any(table_caption(line) for lines in recent[:-3] for line in lines):
            return False
    with closing(pdf[number - 2]) as previous, closing(pdf[number - 1]) as page:
        height = page.get_height()
        if abs(height - previous.get_height()) > 2 or abs(page.get_width() - previous.get_width()) > 3:
            return False
        old = [line for line in _page_wide_rules(previous) if line[0] >= height * .79]
        new = sorted(_page_wide_rules(page))
        if not new or new[0][0] > height * .24:
            return False
        if nearby_caption:
            with closing(previous.get_textpage()) as text:
                footer = unicodedata.normalize("NFKC", text.get_text_bounded(top=height*.36)).splitlines()
            final = [line.strip() for line in footer if line.strip()][-4:]
            if any(table_caption(line) for line in final) and all(len(_TABLE_NUMBER.findall(line)) < 3 for line in final):
                y, left, right = new[0]
                if any(other > y+14 and abs(a-left) <= 3 and abs(b-right) <= 3 for other,a,b in new):
                    return True
        if not old:
            return False
        return any(
            y <= height * .24 and any(abs(a - left) <= 22 and abs((b - a) - (right - left)) <= 4 for _, a, b in old)
            and any(start >= y + 14 and abs(a - left) <= 3 and abs(b - right) <= 3 for start, a, b in new)
            for y, left, right in new
        )


def native_page_recovery_hints(path, number):
    """Screen original PDF pages cheaply before invoking the geometric parser."""
    import pypdfium2

    if number < 2:
        return False, False
    try:
        with pypdfium2.PdfDocument(path) as pdf:
            previous, _ = _native_page_text(pdf, number - 1)
            full, early = _native_page_text(pdf, number)
            marked, seam = _native_page_evidence(full, early, previous)
            recent = [previous]
            if number > 2 and not seam and not marked:
                width, height = pdf.get_page_size(number - 1)
                radius = _SEAM_HISTORY if width > height else 3
                recent[:0] = [_native_page_text(pdf, n)[0] for n in range(max(1, number - radius), number - 1)]
            return marked, seam or not marked and _physical_table_seam(pdf, number, early, recent)
    except (OSError, pypdfium2.PdfiumError, ValueError, IndexError):
        return False, False


def _native_continuation_pages(path):
    """Find both printed and unmarked continuation candidates without an existing table grid."""
    import pypdfium2

    try:
        with pypdfium2.PdfDocument(path) as pdf:
            previous = []
            recent = []
            for number in range(1, len(pdf) + 1):
                full, early = _native_page_text(pdf, number)
                if previous:
                    marked, seam = _native_page_evidence(full, early, previous)
                    seam = seam or not marked and _physical_table_seam(pdf, number, early, recent)
                    if marked or seam:
                        yield number, marked, seam
                previous = full
                recent = [*recent[-(_SEAM_HISTORY - 1):], full]
    except (OSError, pypdfium2.PdfiumError, ValueError):
        return


def build_table_layouts(index, sources=(), workers=1):
    """Precompute continued tables and other alternate layouts from the existing index."""
    from .pdf_tables import can_recover_page, is_continuation, table_caption, table_key

    if not 1 <= workers <= 12:
        raise ValueError("Table layout workers must be between 1 and 12")
    path = table_index_path(index.home)
    if not path.is_file():
        build_table_index(index, sources, workers=workers)
    if not path.is_file():
        return {"pages": 0, "reused": 0, "recovered": 0, "path": str(path)}
    tasks = []
    reused = 0
    with index.connect() as db, closing(_open(path, True)) as saved:
        saved.executescript(_REPAIR_SCHEMA)
        selector = f" AND source IN ({','.join('?' for _ in sources)})" if sources else ""
        docs = list(db.execute(f"""
            SELECT id,path,digest,file_sha256 FROM documents
            WHERE file_sha256 IS NOT NULL AND lower(path) LIKE '%.pdf' {selector}
        """, tuple(sources)))
        primary = indexed_grids(index, docs)
        cached = indexed_layouts(index, docs)
        for doc in docs:
            by_page = {page: (eid, grids) for page, eid, grids in primary.get(doc["id"], ({}, []))[1]}
            candidates = {page: eid for page, (eid, grids) in by_page.items() if can_recover_page(grids)}
            printed = set()
            for item in db.execute("""
                SELECT id,page,quote FROM evidence WHERE document_id=? AND page>1
                  AND (quote LIKE '%表%' OR quote LIKE '%tab%') ORDER BY page,ordinal
            """, (doc["id"],)):
                captions = [(line, match) for line in item["quote"].splitlines() if (match := table_caption(line))]
                missing_appendix = item["page"] in by_page and not any(
                    grid.get("table_key") for grid in by_page[item["page"]][1]
                ) and any(re.fullmatch(r"appendix-\d+-[1-9]\d*", table_key(match)) for _, match in captions)
                if missing_appendix or any(is_continuation(line) for line, _ in captions):
                    candidates.setdefault(item["page"], item["id"])
                    printed.add(item["page"])
                elif captions and item["page"] not in by_page:
                    candidates.setdefault(item["page"], item["id"])
            saved_pages = cached.get(doc["id"], {})
            seams = set()
            available = source_state(doc) == "same_version"
            if available:
                for page, native_marked, native_seam in _native_continuation_pages(doc["path"]):
                    if native_marked:
                        printed.add(page)
                    if native_seam:
                        seams.add(page)
                seams.update(_possible_unmarked_continuations(doc["path"], by_page))
                for page in printed | seams:
                    if page not in candidates and page not in saved_pages:
                        item = db.execute("""SELECT id FROM evidence WHERE document_id=? AND page=?
                                             ORDER BY ordinal LIMIT 1""", (doc["id"], page)).fetchone()
                        if item:
                            candidates[page] = item["id"]
            new = [(page, eid) for page, eid in candidates.items() if page not in saved_pages]
            reused += len(candidates) - len(new)
            if new and available:
                tasks.extend((dict(doc), page, eid, by_page.get(page, (None, []))[1], page in printed, page in seams)
                             for page, eid in new)

        def write(results):
            count = 0
            for doc, page, eid, grids in results:
                payload = zlib.compress(json.dumps(grids, ensure_ascii=False, separators=(",", ":")).encode())
                with saved:
                    saved.execute("INSERT OR REPLACE INTO table_layouts VALUES(?,?,?,?,?,?,?)",
                                  (doc["id"], page, doc["digest"], doc["file_sha256"], _REPAIR_FORMAT, eid, payload))
                count += bool(grids)
            return count

        if workers > 1 and tasks:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                jobs = [pool.submit(_recover_layout, task) for task in tasks]
                recovered = write(job.result() for job in as_completed(jobs))
        else:
            recovered = write(map(_recover_layout, tasks))
    return {"pages": len(tasks), "reused": reused, "recovered": recovered, "path": str(path)}


def remove_table_source(index, source):
    path = table_index_path(index.home)
    if path.is_file():
        with closing(_open(path, True)) as db, db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='table_layouts'").fetchone():
                db.execute("DELETE FROM table_layouts WHERE document_id IN (SELECT document_id FROM table_documents WHERE source=?)", (source,))
            db.execute("DELETE FROM table_documents WHERE source=?", (source,))
