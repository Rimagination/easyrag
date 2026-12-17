"""Read-only adapters for installed research libraries and exported files."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat

from .documents import Block, SUPPORTED, html_text, text_blocks
from .references import REFERENCE_SUFFIXES, references


MANAGER_KINDS = {"endnote", "mendeley", "citavi"}
FOLDER_KINDS = {"mendeley_files", "folder", "obsidian", "logseq", "pdf_folder", "example"}
ARCHIVE_KINDS = {"zip", "jex", "enex"}
SOURCE_KINDS = MANAGER_KINDS | FOLDER_KINDS | ARCHIVE_KINDS | {"file", "zotero", "notion", "references"}
EMBEDDED_EXPORTS = REFERENCE_SUFFIXES - {".xml", ".json", ".txt"}


@dataclass(slots=True)
class Record:
    key: str
    title: str
    path: Path | None = None
    metadata: dict = field(default_factory=dict)
    blocks: list[Block] = field(default_factory=list)
    uri: str | None = None


@lru_cache(maxsize=64)
def _precise_windows_volume(root: str, device: int) -> bool:
    """Cache filesystem type by drive and volume serial, never by drive letter alone."""
    import ctypes

    name = ctypes.create_unicode_buffer(64)
    ok = ctypes.windll.kernel32.GetVolumeInformationW(root, None, 0, None, None, None, name, len(name))
    return bool(ok and name.value.upper() in {"NTFS", "REFS"})


def needs_content_check(path: Path, stamp: os.stat_result) -> bool:
    """A matching size and write time cannot rule out edits on coarse clocks."""
    if os.name == "nt":
        # Registered local paths exclude directory junctions and mount points.
        return not _precise_windows_volume(path.absolute().anchor, stamp.st_dev)
    # FAT timestamps on non-Windows mounts also fall on 10 ms boundaries.
    return stamp.st_mtime_ns % 10_000_000 == 0


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def readonly_sqlite(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(local_path(path).as_uri() + "?mode=ro", uri=True, timeout=10)
    conn.execute("PRAGMA query_only = ON")
    conn.row_factory = sqlite3.Row
    return conn


def _online_only(info):
    # FILE_ATTRIBUTE_OFFLINE, RECALL_ON_OPEN and RECALL_ON_DATA_ACCESS
    return getattr(info, "st_file_attributes", 0) & (stat.FILE_ATTRIBUTE_OFFLINE | 0x40000 | 0x400000)


def _redirected(path: Path):
    """Skip links, junctions and online-only placeholders without following them."""
    info = path.lstat()
    if os.name != "nt":
        return stat.S_ISLNK(info.st_mode)
    return (stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_reparse_tag", 0) == stat.IO_REPARSE_TAG_MOUNT_POINT
            or _online_only(info))


def local_path(path: Path) -> Path:
    """Check a user-selected path before probing it or resolving any aliases."""
    path = path.expanduser().absolute()
    if (str(path).startswith(("\\\\", "//")) or ".." in path.parts
            or os.name == "nt" and any(":" in part for part in path.parts[1:])):
        raise ValueError("请选择本机上的实际路径，暂不支持网络盘或设备路径。")
    if os.name == "nt":
        import ctypes
        if ctypes.windll.kernel32.GetDriveTypeW(path.anchor) == 4:
            raise ValueError("暂不支持映射网络盘，请先把所需资料放到本地。")
    for part in [*reversed(path.parents), path]:
        if _redirected(part):
            raise ValueError("请选择实际目录或已下载到本机的资料，跳过链接和仅云端文件。")
    return path


def zotero_discovery_database(path: Path) -> Path:
    """Resolve at most one junction at the Zotero data directory, never at an attachment."""
    if os.name != "nt":
        return path
    directory = path.parent
    if not directory.is_absolute() or ":" in directory.name or directory.name == "..":
        raise ValueError("Zotero 数据目录必须是本机绝对路径。")
    # Validate all ancestors before inspecting the last component without following it.
    local_path(directory.parent)
    info = directory.lstat()
    if info.st_reparse_tag != stat.IO_REPARSE_TAG_MOUNT_POINT or _online_only(info):
        return path
    target = Path(os.readlink(directory).removeprefix("\\\\?\\"))
    if not re.fullmatch(r"[A-Za-z]:\\", target.anchor) or not target.name:
        raise ValueError("Zotero 目录联接必须指向本机数据目录。")
    # Reapply every normal path check, including mapped drives and further junctions.
    return local_path(target / "zotero.sqlite")


def attachment_under(root: Path, value: str) -> Path | None:
    """Do not even stat a path outside the approved root, including UNC paths."""
    path = root / value
    if not path.is_relative_to(root) or ".." in path.parts:
        return None
    try:
        return local_path(path)
    except (OSError, ValueError):
        return None


def folder_records(root: Path, *, pdf_only=False):
    root = local_path(root)
    if not root.is_dir():
        raise ValueError(f"Source folder is unavailable: {root}")

    def error(exc):
        raise exc

    for current, directories, files in os.walk(root, onerror=error):
        directories[:] = sorted(name for name in directories if not name.startswith(".")
                                and not _redirected(Path(current) / name))
        for name in sorted(files):
            path = Path(current) / name
            if pdf_only and (name.startswith(".") or path.suffix.lower() != ".pdf"):
                continue
            if name.startswith("~$") or _redirected(path) or not path.is_file():
                continue
            key = path.relative_to(root).as_posix()
            if path.suffix.lower() in SUPPORTED:
                yield Record(key, path.stem, path)
            elif path.suffix.lower() in EMBEDDED_EXPORTS:
                yield from reference_records(path, None, prefix=key + ":")


def _resolve_attachment(db_path: Path, key: str, raw: str, linked_base: Path | None) -> Path | None:
    if not isinstance(raw, str) or not isinstance(key, str):
        return None
    if raw.startswith("storage:"):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", key):
            return None
        root = db_path.parent / "storage" / key
        return attachment_under(root, raw.removeprefix("storage:"))
    if raw.startswith("attachments:"):
        if linked_base is None:
            return None
        return attachment_under(linked_base, raw.removeprefix("attachments:"))
    if raw and linked_base is not None and Path(raw).is_absolute():
        return attachment_under(linked_base, raw)
    return None


def zotero_records(db_path: Path, linked_base: Path | None = None):
    with closing(readonly_sqlite(db_path)) as db:
        db.execute("BEGIN")
        rows = db.execute("""
            SELECT i.itemID, i.key, i.libraryID, i.version, ia.parentItemID, ia.path,
                   ia.contentType, parent.key AS parent_key, l.type AS library_type, g.groupID
            FROM items i
            LEFT JOIN itemAttachments ia ON ia.itemID = i.itemID
            LEFT JOIN items parent ON parent.itemID = ia.parentItemID
            LEFT JOIN libraries l ON l.libraryID = i.libraryID
            LEFT JOIN groups g ON g.libraryID = i.libraryID
            WHERE i.itemID NOT IN (SELECT itemID FROM deletedItems)
              AND (ia.parentItemID IS NULL OR ia.parentItemID NOT IN (SELECT itemID FROM deletedItems))
              AND i.itemID NOT IN (SELECT itemID FROM itemNotes)
              AND i.itemID NOT IN (SELECT itemID FROM itemAnnotations)
        """).fetchall()
        fields = {}
        for row in db.execute("""
            SELECT d.itemID, f.fieldName, v.value
            FROM itemData d JOIN fieldsCombined f USING(fieldID) JOIN itemDataValues v USING(valueID)
            WHERE f.fieldName IN ('title','DOI','date','publicationTitle','abstractNote','url','language')
        """):
            fields.setdefault(row["itemID"], {})[row["fieldName"]] = row["value"]

        # Zotero stores authors separately from itemData. Some older libraries
        # lack these tables, so keep the rest of the record usable in that case.
        tables = {row[0] for row in db.execute("SELECT lower(name) FROM sqlite_master WHERE type='table'")}
        if {"itemcreators", "creators", "creatortypes"} <= tables:
            for row in db.execute("""
                SELECT ic.itemID, c.firstName, c.lastName
                FROM itemCreators ic JOIN creators c USING(creatorID)
                JOIN creatorTypes t USING(creatorTypeID)
                WHERE t.creatorType='author' ORDER BY ic.itemID, ic.orderIndex
            """):
                author = " ".join(filter(None, (row["firstName"], row["lastName"]))).strip()
                if author:
                    fields.setdefault(row["itemID"], {}).setdefault("authors", []).append(author)

        note_blocks = {}
        for row in db.execute("""
            SELECT n.parentItemID, n.itemID, n.note, i.key
            FROM itemNotes n JOIN items i ON i.itemID = n.itemID
            WHERE n.itemID NOT IN (SELECT itemID FROM deletedItems)
        """):
            key = row["parentItemID"] or row["itemID"]
            notes = note_blocks.setdefault(key, [])
            for block in text_blocks(html_text(row["note"] or "")):
                block.kind = "zotero_note"
                block.location = row["key"]
                notes.append(block)
            if row["parentItemID"] is None and notes:
                yield Record(f"note:{row['key']}", notes[0].text[:100], blocks=notes)

        annotations = {}
        for row in db.execute("""
            SELECT a.parentItemID, a.text, a.comment, a.pageLabel, a.position, i.key
            FROM itemAnnotations a JOIN items i ON i.itemID = a.itemID
            WHERE a.itemID NOT IN (SELECT itemID FROM deletedItems)
        """):
            text = (row["text"] or "").strip()
            comment = (row["comment"] or "").strip()
            if not text and not comment:
                continue
            try:
                pos = json.loads(row["position"] or "{}")
            except ValueError:
                pos = {}
            index = pos.get("pageIndex") if isinstance(pos, dict) else None
            page = index + 1 if type(index) is int and index >= 0 else None
            entries = annotations.setdefault(row["parentItemID"], [])
            if text:
                entries.append(Block(text, "zotero_annotation", page, row["pageLabel"], location=row["key"]))
            if comment:
                entries.append(Block(comment, "zotero_comment", page, row["pageLabel"], location=row["key"]))

        for row in rows:
            item_id = row["itemID"]
            parent = row["parentItemID"]
            data = dict(fields.get(parent or item_id, {}))
            abstract = data.pop("abstractNote", "")
            own = fields.get(item_id, {})
            title = data.get("title") or own.get("title")
            data.update(zotero_key=row["parent_key"] or row["key"], library_id=row["libraryID"])
            library_segment = f"groups/{row['groupID']}" if row["groupID"] else "library"
            uri = f"zotero://select/{library_segment}/items/{data['zotero_key']}"
            blocks = list(annotations.get(item_id, []))
            if row["contentType"] is None:
                if abstract:
                    blocks.extend(Block(block.text, kind="abstract", section="Abstract")
                                  for block in text_blocks(abstract))
                blocks.extend(note_blocks.get(item_id, []))
            path = None
            if row["path"] and row["contentType"]:
                candidate = _resolve_attachment(db_path, row["key"], row["path"], linked_base)
                if candidate is not None and candidate.suffix.lower() in SUPPORTED and candidate.is_file():
                    path = candidate
                elif candidate is None or candidate.suffix.lower() in SUPPORTED:
                    data["attachment_unavailable"] = True
            if not title and path is not None:
                title = path.stem
            if title or blocks:
                yield Record(f"{row['libraryID']}:{row['key']}", title or row["key"], path, data, blocks, uri)


def _notion_text(properties: str | None) -> str:
    try:
        attributes = json.loads(properties or "{}")
    except ValueError:
        return ""
    if not isinstance(attributes, dict):
        return ""
    result = []
    for key in ("title", "caption"):
        rich_text = attributes.get(key)
        if isinstance(rich_text, list):
            result.extend(part[0] for part in rich_text if isinstance(part, list)
                          and part and isinstance(part[0], str))
    return "".join(result).strip()


def notion_records(db_path: Path):
    with closing(readonly_sqlite(db_path)) as db:
        rows = db.execute("""
            SELECT id, parent_id, type, properties FROM block
            WHERE alive = 1 AND (
                properties IS NOT NULL OR type IN ('page','collection_view_page','collection_view')
            )
        """).fetchall()
    by_id = {row["id"]: row for row in rows}
    grouped = {}

    def page_for(row):
        seen = {row["id"]}
        parent = row["parent_id"]
        while parent in by_id and parent not in seen:
            seen.add(parent)
            entry = by_id[parent]
            if entry["type"] in {"page", "collection_view_page"}:
                return parent
            parent = entry["parent_id"]
        return row["id"]

    for row in rows:
        value = _notion_text(row["properties"])
        if not value or not re.fullmatch(r"[a-fA-F0-9-]{32,36}", row["id"]):
            continue
        is_page = row["type"] in {"page", "collection_view_page"}
        page = row["id"] if is_page else page_for(row)
        uri = f"https://www.notion.so/{page.replace('-', '')}#{row['id'].replace('-', '')}"
        blocks = grouped.setdefault(page, [])
        for block in text_blocks(value):
            block.kind = "notion_title" if is_page else "notion_block"
            block.location = row["id"]
            block.uri = uri
            blocks.append(block)
    for key, blocks in grouped.items():
        title_row = by_id.get(key)
        title = _notion_text(title_row["properties"]) if title_row else ""
        yield Record(key, title or "Notion page", blocks=blocks,
                     uri=f"https://www.notion.so/{key.replace('-', '')}")


def reference_records(path: Path, linked_base: str | None, prefix: str = "", *, restrict_base=False):
    for key, title, meta, abstract, notes, files in references(path, linked_base, restrict_base=restrict_base):
        blocks = [Block(block.text, "abstract", section="Abstract") for block in text_blocks(abstract)]
        blocks.extend(Block(block.text, "export_note") for note in notes for block in text_blocks(note))
        for number, file in enumerate(files or [None]):
            yield Record(f"{prefix}{key}:{number}", title, file, meta, blocks, path.as_uri())


def records_for(kind: str, path: Path, linked_base: str | None = None, cache: Path | None = None):
    if kind in MANAGER_KINDS:
        from .managers import records
        yield from records(kind, path, linked_base)
    elif kind == "zotero":
        yield from zotero_records(path, Path(linked_base) if linked_base else None)
    elif kind == "notion":
        yield from notion_records(path)
    elif kind == "example":
        from .onboarding import example_files

        for pdf in example_files(path, create=False):
            yield Record(pdf.name, "EasyRAG synthetic example " + pdf.stem, pdf,
                         metadata={"synthetic": True})
    elif kind == "mendeley_files":
        from .managers import pdf_records
        yield from pdf_records(path)
    elif kind in FOLDER_KINDS:
        yield from folder_records(path, pdf_only=kind == "pdf_folder")
    elif kind == "file":
        yield Record(path.name, path.stem, path)
    elif kind == "references":
        yield from reference_records(path, linked_base)
    elif kind in ARCHIVE_KINDS:
        from .note_exports import archive_records

        yield from archive_records(kind, path, cache)
    else:
        raise ValueError(f"Unknown source kind: {kind}")
