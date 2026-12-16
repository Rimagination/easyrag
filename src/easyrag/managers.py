"""Offline readers for locally selected, unencrypted reference libraries."""
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from .documents import Block, html_text, text_blocks
from .references import _pdf
from .sources import Record, attachment_under, folder_records, local_path, reference_records

CITAVI = {".ctv", ".ctv5", ".ctv6", ".ctv7"}
EXPORT = "无法识别此库或数据库已加密。请从原软件导出 RIS、EndNote XML 或 BibTeX 并选择 PDF 目录。"


def _database(path):
    if path.suffix.lower() == ".enl":
        companion = attachment_under(path.parent, path.stem + ".Data/sdb/sdb.eni")
        if companion and companion.is_file():
            return companion
    return local_path(path)


def is_sqlite(path):
    with path.open("rb") as stream:
        return stream.read(16) == b"SQLite format 3\0"


def _connect(path):
    # immutable readers must never silently ignore an uncommitted sidecar.
    for suffix in ("-wal", "-journal"):
        try:
            info = path.with_name(path.name + suffix).lstat()
        except FileNotFoundError:
            continue
        if info.st_size:
            raise ValueError("检测到未合并的数据库日志。请关闭文献管理器后重试，或使用导出文件。")
    db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    db.row_factory = sqlite3.Row
    return db


def _tables(db):
    return {r[0].casefold() for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def detect(tables):
    names = {name.casefold() for name in tables}
    if {"documents", "documentfiles", "files"} <= names:
        return "mendeley"
    if {"reference", "location"} <= names:
        return "citavi"
    if {"refs", "enl_refs"} & names:
        return "endnote"
    return None


def _reference_table(kind, tables):
    return {"endnote": "refs" if "refs" in tables else "enl_refs",
            "mendeley": "Documents", "citavi": "Reference"}[kind]


def _has_reference_columns(columns):
    return "title" in columns and bool(columns.intersection({"id", "refs_id"}))


def identify(path, *, optional=False, check_columns=False):
    file = _database(path)
    if is_sqlite(file):
        try:
            with closing(_connect(file)) as db:
                tables = _tables(db)
                if kind := detect(tables):
                    if check_columns:
                        table = _reference_table(kind, tables)
                        columns = {r[1].casefold() for r in db.execute(f"PRAGMA table_info([{table}])")}
                        if not _has_reference_columns(columns):
                            raise ValueError(EXPORT)
                    return kind
        except sqlite3.DatabaseError as exc:
            raise ValueError(EXPORT) from exc
    elif path.suffix.lower() in CITAVI:
        with file.open("rb") as stream:
            if b"CitaviExchangeData" in stream.read(4096):
                return "citavi"
    if not optional:
        raise ValueError(EXPORT)
    return None


def pdf_records(path):
    """Read embedded PDF metadata only while indexing approved userfiles, never during preview."""
    from .documents import _PDFIUM_LOCK
    import pypdfium2

    for record in folder_records(path, pdf_only=True):
        try:
            with _PDFIUM_LOCK, pypdfium2.PdfDocument(record.path) as pdf:
                meta = pdf.get_metadata_dict(skip_empty=True)
        except (pypdfium2.PdfiumError, ValueError, OSError, RuntimeError):
            meta = {}
        if title := meta.get("Title", "").strip():
            record.title = title[:1024]
        if author := meta.get("Author", "").strip():
            record.metadata["authors"] = [author[:1024]]
        record.metadata["metadata_source"] = "pdf" if meta else "filename"
        yield record


def default_base(kind, path):
    if kind == "endnote":
        if path.name.lower() == "sdb.eni" and path.parent.name.lower() == "sdb":
            return path.parent.parent / "PDF"
        return path.parent / (path.stem + ".Data") / "PDF"
    if kind == "citavi":
        return path.parent / "Citavi Attachments"
    return None


def _get(row, *names):
    for name in names:
        try:
            val = row[name]
        except IndexError:
            continue
        if val is not None and val != "":
            return val
    return ""


def _text(row, *names):
    value = _get(row, *names)
    return value.decode("utf8", "replace").strip() if isinstance(value, bytes) else str(value).strip()


def _related(db, kind, tables):
    files, authors, notes = defaultdict(list), defaultdict(list), defaultdict(list)
    if kind == "mendeley":
        for row in db.execute("""SELECT df.documentId,f.localUrl FROM DocumentFiles df
                                 JOIN Files f ON f.hash=df.hash WHERE f.localUrl IS NOT NULL"""):
            files[row[0]].append(row[1])
        if "documentcontributors" in tables:
            for row in db.execute("SELECT * FROM DocumentContributors"):
                if _text(row, "contribution").casefold() in {"", "author"}:
                    authors[row["documentId"]].append((_text(row, "firstNames") + " " + _text(row, "lastName")).strip())
    elif kind == "citavi":
        for row in db.execute("SELECT ReferenceID, Address FROM Location"):
            value = str(row[1] or "").strip()
            if value.startswith("{"):
                try:
                    data = json.loads(value)
                except ValueError:
                    continue
                value = data.get("UriString") or data.get("OriginalString") or ""
            if value and not str(value).lower().startswith(("http:", "https:", "doi:")):
                files[row[0]].append(value)
        if {"referenceauthor", "person"} <= tables:
            for key, first, last in db.execute("""SELECT a.ReferenceID,p.FirstName,p.LastName
                    FROM ReferenceAuthor a JOIN Person p ON p.ID=a.PersonID ORDER BY a.[Index]"""):
                authors[key].append(f"{first or ''} {last or ''}".strip())
        if "knowledgeitem" in tables:
            for row in db.execute("SELECT * FROM KnowledgeItem"):
                notes[row["ReferenceID"]].extend([_text(row, "CoreStatement"), _text(row, "Text")])
    else:
        for table in ("file_res", "enl_file_res"):
            if table in tables:
                for row in db.execute(f"SELECT * FROM {table}"):
                    files[_get(row, "refs_id", "ref_id", "id")].append(_text(row, "file_path", "path"))
    return files, authors, notes


def _records(db, kind, path, base):
    tables = _tables(db)
    if detect(tables) != kind:
        raise ValueError(EXPORT)
    files, authors, notes = _related(db, kind, tables)
    table = _reference_table(kind, tables)
    rows = db.execute(f"SELECT * FROM [{table}]")
    columns = {col[0].casefold() for col in rows.description}
    if not _has_reference_columns(columns):
        raise ValueError(EXPORT)
    for row in rows:
        key = _get(row, "id", "refs_id")
        if key == "" or _text(row, "trash_state", "inTrash", "isDeleted").lower() not in {"", "0", "false", "no"}:
            continue
        uid = key.hex() if isinstance(key, bytes) else str(key)
        names = authors[key] or re.split(r"[\r\n]+", _text(row, "author", "authors"))
        title = _text(row, "title") or f"{kind} {uid}"
        meta = {"DOI": _text(row, "doi", "electronic_resource_number"), "date": _text(row, "year"),
                "authors": [name for name in names if name], "library_record": uid,
                "publication": _text(row, "publication", "secondary_title")}
        blocks = [Block(b.text, "abstract", section="Abstract") for b in text_blocks(_text(row, "abstract"))]
        for note in [_text(row, "note", "notes"), _text(row, "research_notes"), *notes[key]]:
            if note:
                blocks.extend(Block(b.text, "export_note") for b in text_blocks(html_text(note) if "<" in note else note))
        found = {}
        for raw in files[key]:
            if not isinstance(raw, str) or not raw.strip():
                continue
            file = _pdf(raw.strip(), base) if base else None
            if file:
                found[file] = None
            else:
                meta["attachment_unavailable"] = True
        for n, file in enumerate(found or [None]):
            yield Record(f"{kind}:{uid}:{n}", title, file, meta, blocks, path.as_uri())


def records(kind, path, linked_base=None, stamp=None):
    path = local_path(path)
    file = _database(path)
    if stamp and file != path:
        stamp(file)
    base = local_path(Path(linked_base)) if linked_base else default_base(kind, path)
    if kind == "citavi" and not is_sqlite(file):
        if identify(path) != kind:
            raise ValueError(EXPORT)
        # Never fall back to the whole project directory for a missing attachment folder.
        yield from reference_records(path, str(base) if base and attachment_under(base, ".") else None,
                                     restrict_base=True)
        return
    if not is_sqlite(file):
        raise ValueError(EXPORT)
    try:
        with closing(_connect(file)) as db:
            yield from _records(db, kind, path, base)
    except (sqlite3.DatabaseError, IndexError) as exc:
        raise ValueError(EXPORT) from exc
