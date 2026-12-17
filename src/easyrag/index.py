"""Incremental, transactional index for explicitly registered local sources."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import sys
from time import time

from .documents import Block, SUPPORTED, parse_file, parse_pdf_fallback, page_tables, render_pdf_preview
from .evidence_roles import evidence_role
from .evidence_state import cell_id, work_id
from .fast_index import ResidentIndex, SearchConnection
from .layout import export_for, load_layouts, parse_layout
from .page_evidence import has_layers, load_page_layer, native_cells
from .references import REFERENCE_SUFFIXES
from .sources import (ARCHIVE_KINDS, FOLDER_KINDS, SOURCE_KINDS, Record, digest_file,
                      local_path, needs_content_check, records_for)

LOG = logging.getLogger(__name__)
SCHEMA_VERSION = 2
PARSER_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    name TEXT PRIMARY KEY, kind TEXT NOT NULL, path TEXT NOT NULL,
    linked_base TEXT, layout_dir TEXT, refreshed REAL, summary TEXT
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, source TEXT NOT NULL REFERENCES sources(name) ON DELETE CASCADE,
    source_key TEXT NOT NULL, title TEXT NOT NULL, path TEXT, uri TEXT,
    digest TEXT NOT NULL, file_sha256 TEXT, stat_size INTEGER, stat_ns INTEGER,
    metadata TEXT NOT NULL, pages INTEGER NOT NULL, empty_pages TEXT NOT NULL,
    UNIQUE(source,source_key)
);
CREATE TABLE IF NOT EXISTS evidence (
    id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL, page INTEGER, location TEXT NOT NULL,
    quote TEXT NOT NULL, token_text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS evidence_document_page ON evidence(document_id, page, ordinal);
CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts USING fts5(
    token_text, title_terms, section_terms, tokenize='unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS document_fts USING fts5(
    title_terms, metadata_terms, tokenize='unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS evidence_vocab USING fts5vocab(evidence_fts, 'row');
CREATE TRIGGER IF NOT EXISTS drop_evidence_fts AFTER DELETE ON evidence
BEGIN DELETE FROM evidence_fts WHERE rowid = OLD.rowid; END;
CREATE TRIGGER IF NOT EXISTS drop_document_fts AFTER DELETE ON documents
BEGIN DELETE FROM document_fts WHERE rowid = OLD.rowid; END;
"""

CJK = r"\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF"
TOKENS = re.compile(rf"[{CJK}]+|[^\W_{CJK}]+", re.UNICODE)
DOI = re.compile(r"10\.\d{4,9}/[^\s<>]+", re.I)


def terms(text: str) -> list[str]:
    result = []
    for token in TOKENS.findall(text.casefold()):
        if len(token) > 1 and ord(token[0]) >= 0x3400 and re.fullmatch(rf"[{CJK}]+", token):
            result.extend(token[i:i+2] for i in range(len(token)-1))
        else:
            result.append(token)
    return result


def encoded(text: str) -> str:
    return " ".join(terms(text))


def doc_id_for(source: str, key: str) -> str:
    return hashlib.sha256(f"{source}\0{key}".encode()).hexdigest()[:32]


def _same_stamp(row, stamp):
    return (row["stat_size"], row["stat_ns"]) == (stamp.st_size, stamp.st_mtime_ns)


def _check_stamp(path, stamp, expected_sha):
    current = path.stat()
    if ((stamp.st_mtime_ns, stamp.st_size) != (current.st_mtime_ns, current.st_size)
            or (needs_content_check(path, current) and digest_file(local_path(path)) != expected_sha)):
        raise RuntimeError("Source was modified during indexing")


def _record_metadata(record: Record) -> dict:
    metadata = dict(record.metadata)
    doi = metadata.get("DOI") or next(iter(DOI.findall(record.title)), None)
    if doi:
        metadata["DOI"] = doi.strip().rstrip(".,;)]")
    return metadata


def _source_parser(db, source):
    summary = json.loads(source["summary"] or "{}")
    if summary.get("pdf_parser") in {"layout", "pdfium"}:
        return summary["pdf_parser"]
    # v1/v2 libraries may predate source policies. This is the default for
    # additions only. Existing PDFs also compare their own parser digest.
    sample = db.execute("""
        SELECT json_extract(e.location, '$.parser') FROM documents d
        JOIN evidence e ON e.document_id=d.id
        WHERE d.source=? AND lower(d.path) LIKE '%.pdf' AND e.page IS NOT NULL LIMIT 1
    """, (source["name"],)).fetchone()
    return "pdfium" if sample and sample[0] == "pdfium" else "layout"


def _move_match(db, name, record, by_size):
    # Only match a missing path in the same source. Existing copies are
    # independent records. Never guess between two missing identical files.
    stamp = record.path.stat()
    possible = [row for row in by_size.get(stamp.st_size, ())
                if Path(row["path"]).suffix.lower() == record.path.suffix.lower()
                and not Path(row["path"]).exists()]
    if not possible:
        return None
    sha = digest_file(record.path)
    matches = [row for row in possible if row["file_sha256"] == sha]
    if len(matches) != 1:
        return None
    previous = matches[0]
    _check_stamp(record.path, stamp, sha)
    changed = db.execute("""UPDATE documents SET source_key=?,path=?,stat_ns=?
                            WHERE id=? AND source=? AND source_key=?""",
                         (record.key, str(record.path), stamp.st_mtime_ns, previous["id"],
                          name, previous["source_key"])).rowcount
    if changed:
        return db.execute("SELECT * FROM documents WHERE id=?", (previous["id"],)).fetchone()


def _citation_row(db, eid):
    row = db.execute("""
        SELECT e.*, d.title,d.path,d.file_sha256,d.uri,d.source,d.metadata,0 AS historic
        FROM evidence e JOIN documents d ON d.id=e.document_id WHERE e.id=?
    """, (eid,)).fetchone()
    if row is not None or not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='retired_evidence'").fetchone():
        return row
    return db.execute("""
        SELECT e.*,d.title,d.path,d.uri,d.metadata,1 AS historic
        FROM retired_evidence e JOIN documents d ON d.id=e.document_id
          AND d.source=e.source AND d.file_sha256=e.file_sha256 WHERE e.id=?
    """, (eid,)).fetchone()


def default_home() -> Path:
    if location := os.getenv("EASYRAG_HOME"):
        return Path(location).expanduser().resolve()
    if appdata := os.getenv("LOCALAPPDATA"):
        return Path(appdata) / "EasyRAG"
    return Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "easyrag"


class Index:
    def __init__(self, home: Path | str | None = None):
        self.home = Path(home).expanduser().resolve() if home else default_home()
        self.db_path = self.home / "index.sqlite"
        self.resident = None

    def warm_search(self, sources=()):
        if not self.db_path.is_file():
            return False
        if self.resident is None:
            self.resident = ResidentIndex(self.db_path)
        return self.resident.warm(self, sources)

    @contextmanager
    def connect(self, write: bool = False):
        if not write and not self.db_path.is_file():
            raise FileNotFoundError("EasyRAG index has no registered sources")
        if write:
            self.home.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.db_path if write else self.db_path.as_uri() + "?mode=ro",
                             uri=not write, timeout=30, factory=SearchConnection)
        db.row_factory = sqlite3.Row
        try:
            generation = None
            if not write and self.resident is not None:
                db.resident = self.resident
                generation = self.resident.generation()
                # A connection-local mapping avoids thousands of small read
                # calls during vector and FTS lookups. SQLite may cap or ignore it.
                if sys.maxsize > 2**32:
                    db.execute("PRAGMA mmap_size=2147483648")
            db.execute("PRAGMA foreign_keys = ON")
            if not write:
                db.execute("BEGIN")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and write:
                db.execute("PRAGMA journal_mode = WAL")
                db.executescript(f"BEGIN IMMEDIATE; {SCHEMA} PRAGMA user_version={SCHEMA_VERSION}; COMMIT;")
            elif version == 1 and write:
                db.executescript("BEGIN IMMEDIATE; ALTER TABLE sources ADD COLUMN layout_dir TEXT; "
                                 "PRAGMA user_version=2; COMMIT;")
            elif version not in {1, SCHEMA_VERSION}:
                raise RuntimeError(f"Unsupported EasyRAG index schema: {version}")
            if write:
                db.execute("BEGIN IMMEDIATE")
            elif generation is not None:
                # Pin the read snapshot before confirming that the cache and
                # this transaction see the same index generation.
                db.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
                if generation == db.resident.generation():
                    db.generation = generation
            yield db
            if write:
                db.commit()
        except BaseException:
            if write:
                db.rollback()
            raise
        finally:
            db.close()

    def add_source(self, name: str, kind: str, path: str, linked_base: str | None = None,
                   layout_dir: str | None = None):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,59}", name):
            raise ValueError("Source name must contain lowercase letters, digits, hyphens or underscores")
        root = Path(path).expanduser().resolve(strict=True)
        if kind not in SOURCE_KINDS:
            raise ValueError(f"Unknown source type: {kind}")
        if not (root.is_dir() if kind in FOLDER_KINDS else root.is_file()):
            raise ValueError(f"Invalid path for {kind}: {root}")
        if kind == "example":
            if root != self.home / "examples" or linked_base or layout_dir:
                raise ValueError("Examples must use the dedicated EasyRAG example directory")
        elif root == self.home or (root.is_dir() and self.home.is_relative_to(root)) or root.is_relative_to(self.home):
            raise ValueError("EasyRAG data directory and source must be separate")
        if kind == "references" and root.suffix.lower() not in REFERENCE_SUFFIXES:
            raise ValueError("Use RIS, EndNote XML/Tagged, BibTeX, CSL JSON or PubMed NBIB")
        if kind == "file" and root.suffix.lower() not in SUPPORTED:
            raise ValueError("Unsupported document type")
        if kind in ARCHIVE_KINDS and root.suffix.lower() != "." + kind:
            raise ValueError(f"Expected a .{kind} export")
        base = str(Path(linked_base).expanduser().resolve(strict=True)) if linked_base else None
        if base and not Path(base).is_dir():
            raise ValueError("Linked attachment base must be a folder")
        layout = Path(layout_dir).expanduser().resolve(strict=True) if layout_dir else None
        if layout is not None and not layout.is_dir():
            raise ValueError("Docling export location must be a folder")
        with self.connect(write=True) as db:
            if db.execute("SELECT 1 FROM sources WHERE (kind='example') != ? LIMIT 1",
                          (kind == "example",)).fetchone():
                raise ValueError("示例库和真实资料须分开使用，请先断开示例库或另选空索引。")
            db.execute("INSERT INTO sources(name,kind,path,linked_base,layout_dir) VALUES(?,?,?,?,?)",
                       (name, kind, str(root), base, str(layout) if layout else None))
        return {"name": name, "kind": kind, "path": str(root)}

    def searched_sources(self, sources=(), document_ids=()):
        if not self.db_path.exists():
            return []
        with self.connect() as db:
            query = "SELECT name FROM sources"
            if document_ids:
                marks = ",".join("?" for _ in document_ids)
                query += f" WHERE name IN (SELECT source FROM documents WHERE id IN ({marks}))"
            return [r[0] for r in db.execute(query + " ORDER BY name", document_ids)
                    if not sources or r[0] in sources]

    def status(self, *, check_files=False, scope=()) -> dict:
        if not self.db_path.exists():
            return {"sources": [], "documents": 0, "evidence": 0, "home": str(self.home)}
        with self.connect() as db:
            from .semantic import vector_state

            vector_model = vector_state(db)
            vector_join = "LEFT JOIN vectors v ON v.evidence_id=e.id" if vector_model is not None else ""
            vector_count = "COUNT(v.evidence_id)" if vector_model is not None else "0"
            coverage = {row["source"]: (row["total"], row["embedded"]) for row in db.execute(f"""
                SELECT d.source, COUNT(*) AS total, {vector_count} AS embedded
                FROM evidence e JOIN documents d ON d.id=e.document_id {vector_join}
                GROUP BY d.source
            """)}
            sources = [dict(row) for row in db.execute("""
                SELECT s.name, s.kind, s.path, s.refreshed, s.summary, COUNT(d.id) AS documents,
                       COALESCE(SUM(LOWER(d.path) LIKE '%.pdf'), 0) AS pdf_files,
                       COUNT(CASE WHEN d.id IS NOT NULL AND d.path IS NULL AND NOT EXISTS (
                           SELECT 1 FROM evidence e WHERE e.document_id=d.id
                           AND json_extract(e.location,'$.kind') <> 'metadata') THEN 1 END) AS metadata_only,
                       COALESCE(SUM(d.pages), 0) AS pdf_pages,
                       COALESCE(SUM(json_array_length(d.empty_pages)), 0) AS pages_requiring_ocr,
                       COALESCE(SUM(json_extract(d.metadata, '$.attachment_unavailable')), 0) AS files_unavailable
                FROM sources s LEFT JOIN documents d ON d.source=s.name
                GROUP BY s.name ORDER BY s.name
            """)]
            checks = {}
            if check_files:
                for row in db.execute("""SELECT source,path,stat_size,stat_ns,file_sha256
                                         FROM documents WHERE path IS NOT NULL"""):
                    name = row["source"]
                    if scope and name not in scope:
                        continue
                    counts = checks.setdefault(name, {"changed_or_touched": 0, "unavailable": 0})
                    try:
                        path = Path(row["path"])
                        stamp = path.stat()
                        changed = not _same_stamp(row, stamp)
                        if not changed and needs_content_check(path, stamp):
                            changed = digest_file(local_path(path)) != row["file_sha256"]
                    except (OSError, ValueError):
                        counts["unavailable"] += 1
                    else:
                        counts["changed_or_touched"] += changed
            automatic = {}
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='knowledge_auto'").fetchone():
                automatic = dict(db.execute("SELECT source, model FROM knowledge_auto"))
            for source in sources:
                if source["name"] in automatic:
                    source["knowledge_model"] = automatic[source["name"]]
                source["summary"] = json.loads(source["summary"]) if source["summary"] else None
                evidence, embedded = coverage.get(source["name"], (0, 0))
                source.update(evidence=evidence, embedded_evidence=embedded,
                              pending_embeddings=evidence - embedded)
                if check_files:
                    source["file_check"] = checks.get(source["name"], {"changed_or_touched": 0, "unavailable": 0})
            evidence = sum(source["evidence"] for source in sources)
            embedding = None
            if vector_model is not None:
                embedded = sum(source["embedded_evidence"] for source in sources)
                embedding = {"model": vector_model["path"], "device": vector_model["device"],
                             "embedded_evidence": embedded, "pending_evidence": evidence - embedded}
            processing = {}
            if has_layers(db):
                resolved = dict(db.execute("""
                    SELECT d.source, count(*) FROM page_layers p JOIN documents d ON d.id=p.document_id
                    WHERE EXISTS (SELECT 1 FROM json_each(d.empty_pages) WHERE value=p.page)
                    GROUP BY d.source
                """).fetchall())
                for source in sources:
                    source["original_textless_pages"] = source["pages_requiring_ocr"]
                    source["pages_requiring_ocr"] -= resolved.get(source["name"], 0)
                for row in db.execute("""SELECT json_extract(payload,'$.status') AS kind, count(*) AS pages
                                         FROM page_layers GROUP BY kind"""):
                    processing[row["kind"]] = row["pages"]
            return {
                "embedding": embedding,
                "sources": sources,
                "documents": sum(source["documents"] for source in sources),
                "evidence": evidence,
                "processed_pdf_pages": processing,
                "home": str(self.home),
            }

    def refresh(self, name: str, force: bool = False, limit: int | None = None,
                pdf_parser: str | None = None) -> dict:
        if limit is not None and limit < 1:
            raise ValueError("Limit must be positive")
        if pdf_parser not in {None, "layout", "pdfium"}:
            raise ValueError("PDF parser must be layout or pdfium")
        report = {"source": name, "indexed": 0, "unchanged": 0, "removed": 0,
                  "empty_pages": 0, "files_unavailable": 0, "error_count": 0,
                  "errors": [], "limited": limit is not None}
        scanned_pdfs = []
        with self.connect(write=True) as db:
            source = db.execute("SELECT * FROM sources WHERE name=?", (name,)).fetchone()
            if source is None:
                raise ValueError(f"Unknown source: {name}")
            policy = _source_parser(db, source)
            parser = pdf_parser or policy
            report.update(pdf_parser=policy, moved=0)
            moves = {}
            if source["kind"] in FOLDER_KINDS:
                for row in db.execute("""SELECT id,source_key,path,file_sha256,stat_size
                                         FROM documents WHERE source=? AND path IS NOT NULL""", (name,)):
                    moves.setdefault(row["stat_size"], []).append(row)
            layouts = load_layouts(Path(source["layout_dir"]) if source["layout_dir"] else None)
            db.execute("CREATE TEMP TABLE seen(key TEXT PRIMARY KEY)")
            records = records_for(source["kind"], Path(source["path"]), source["linked_base"],
                                  self.home / "archives")
            for i, record in enumerate(records):
                if limit is not None and i >= limit:
                    break
                db.execute("INSERT INTO seen VALUES(?)", (record.key,))
                old = db.execute("SELECT * FROM documents WHERE source=? AND source_key=?",
                                 (name, record.key)).fetchone()
                try:
                    with _record_transaction(db):
                        moved = False
                        if record.path and source["kind"] in FOLDER_KINDS and not record.blocks and not record.uri:
                            if old is None and moves:
                                old = _move_match(db, name, record, moves)
                                moved = old is not None
                        updated, empty = self._index_record(db, name, record, old, force, layouts, parser,
                                                            preserve_parser=pdf_parser is None,
                                                            folder=source["kind"] in FOLDER_KINDS)
                    report["moved"] += moved
                    report["indexed" if updated else "unchanged"] += 1
                    report["empty_pages"] += empty
                    report["files_unavailable"] += bool(record.metadata.get("attachment_unavailable"))
                    if updated and record.path and record.path.suffix.lower() == ".pdf":
                        scanned_pdfs.append(db.execute(
                            "SELECT id FROM documents WHERE source=? AND source_key=?", (name, record.key)
                        ).fetchone()[0])
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    report["error_count"] += 1
                    if len(report["errors"]) < 30:
                        report["errors"].append({"record": record.key, "error": str(exc)[:400]})
                    LOG.debug("Failed to index %s", record.key, exc_info=True)

            if limit is None:
                report["removed"] = db.execute("""
                    DELETE FROM documents WHERE source=?
                      AND NOT EXISTS (SELECT 1 FROM seen WHERE key=documents.source_key)
                """, (name,)).rowcount
                if not report["error_count"]:
                    report["pdf_parser"] = parser
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='retired_evidence'").fetchone():
                    db.execute("""DELETE FROM retired_evidence WHERE source=? AND NOT EXISTS (
                        SELECT 1 FROM documents d WHERE d.id=retired_evidence.document_id
                        AND d.file_sha256=retired_evidence.file_sha256)""", (name,))
            db.execute("UPDATE sources SET refreshed=?, summary=? WHERE name=?",
                       (time(), json.dumps(report, ensure_ascii=False), name))
        if scanned_pdfs or report["removed"]:
            from .table_index import build_table_index

            try:
                tables = build_table_index(self, [name], scanned_pdfs if limit else (),
                                           changed_ids=None if limit else set(scanned_pdfs))
                if tables["documents"] or tables["reused"]:
                    report["table_index"] = tables
            except (OSError, sqlite3.Error, RuntimeError) as error:
                LOG.warning("Could not update the table index for %s: %s", name, error)
                report["table_index_error"] = str(error)
        if limit is None:
            from .knowledge_sync import on_refresh
            report.update(on_refresh(self, [name], changed=bool(report["indexed"])))
        return report

    @staticmethod
    def _index_record(db, name: str, record: Record, old, force: bool,
                      layouts: dict[int, Path], pdf_parser: str, *, preserve_parser=False,
                      folder=False) -> tuple[bool, int]:
        stamp = record.path.stat() if record.path else None
        same_stamp = stamp and old and old["path"] == str(record.path) and _same_stamp(old, stamp)
        file_sha = None
        if stamp:
            reuse = same_stamp and not force and not needs_content_check(record.path, stamp)
            file_sha = old["file_sha256"] if reuse else digest_file(record.path)
            # Preserve a moved file's original embedding title only while its bytes agree.
            if (folder and old and not record.blocks and not record.uri and record.title == record.path.stem
                    and old["title"] != record.title and file_sha == old["file_sha256"]):
                record = replace(record, title=old["title"])
        metadata = _record_metadata(record)
        layout = export_for(layouts, file_sha)
        layout_sha = digest_file(layout) if layout else None
        extension = record.path.suffix.lower() if record.path else ""
        fast_pdf = extension == ".pdf" and pdf_parser == "pdfium" and not layout
        parser_version = f"{PARSER_VERSION}:pdfium" if fast_pdf else PARSER_VERSION
        if extension == ".docx" or extension in {".md", ".txt", ".org", ".rst", ".html", ".htm"} or (
                extension == ".pdf" and not fast_pdf):
            parser_version = f"{PARSER_VERSION}:source-structure-v2"
        elif extension == ".pptx":
            parser_version = f"{PARSER_VERSION}:office-text"
        extra_blocks = []
        for block in record.blocks:
            attributes = asdict(block)
            for key in ("section_path", "column_labels"):
                if not attributes[key]:
                    attributes.pop(key)
            extra_blocks.append(attributes)
        digest_data = [parser_version, file_sha, layout_sha, record.title, record.uri, metadata, extra_blocks]
        digest = hashlib.sha256(json.dumps(digest_data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if (old and preserve_parser and extension == ".pdf" and not layout and old["digest"] != digest
                and old["file_sha256"] == file_sha):
            digest_data[0] = f"{PARSER_VERSION}:" + ("source-structure-v2" if fast_pdf else "pdfium")
            alternate = hashlib.sha256(json.dumps(digest_data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            if alternate == old["digest"]:
                digest, fast_pdf = alternate, not fast_pdf
            elif not force and db.execute("""
                    SELECT 1 FROM evidence WHERE document_id=?
                    AND json_extract(location, '$.parser')='docling' LIMIT 1""", (old["id"],)).fetchone():
                raise ValueError("Missing Docling export. Restore it or explicitly select a replacement parser.")
        if old and old["digest"] == digest and not force:
            # A sync tool may change only mtime. The freshly hashed bytes, parser,
            # metadata and layout still agree, so keep evidence, OCR and vectors.
            if stamp and not same_stamp:
                _check_stamp(record.path, stamp, file_sha)
                db.execute("UPDATE documents SET path=?, stat_size=?, stat_ns=? WHERE id=?",
                           (str(record.path), stamp.st_size, stamp.st_mtime_ns, old["id"]))
            return False, len(json.loads(old["empty_pages"]))

        if layout:
            extracted = parse_layout(layout, record.path, file_sha)
            if digest_file(layout) != layout_sha:
                raise RuntimeError("Docling export was modified during indexing")
        elif fast_pdf:
            try:
                extracted = parse_pdf_fallback(record.path)
            except Exception as error:
                raise RuntimeError(f"PDFium parser: {error}") from error
        else:
            extracted = parse_file(record.path) if record.path else None
        if stamp:
            _check_stamp(record.path, stamp, file_sha)
        doc_id = old["id"] if old else doc_id_for(name, record.key)
        # A moved document can still own the original path-derived ID.
        if not old:
            suffix = 0
            while db.execute("SELECT 1 FROM documents WHERE id=?", (doc_id,)).fetchone():
                suffix += 1
                doc_id = doc_id_for(name, f"{record.key}\0{suffix}")
        retain = bool(old and file_sha and file_sha == old["file_sha256"])
        if retain:
            db.execute("""CREATE TABLE IF NOT EXISTS retired_evidence(
                id TEXT PRIMARY KEY, document_id TEXT, source TEXT REFERENCES sources(name) ON DELETE CASCADE,
                file_sha256 TEXT, ordinal INTEGER, page INTEGER, location TEXT, quote TEXT)""")
            db.execute("""INSERT OR IGNORE INTO retired_evidence
                SELECT id,document_id,?,?,ordinal,page,location,quote FROM evidence
                WHERE document_id=? AND page IS NOT NULL""", (name, file_sha, doc_id))
        retained_layers = []
        retained_spans = []
        if old and file_sha and file_sha == old["file_sha256"] and has_layers(db):
            retained_layers = db.execute(
                "SELECT * FROM page_layers WHERE document_id=? AND page<=?", (doc_id, extracted.pages)
            ).fetchall()
            retained_spans = db.execute("""
                SELECT * FROM evidence WHERE document_id=? AND page<=? AND json_extract(location,'$.page_layer')=1
                ORDER BY ordinal
            """, (doc_id, extracted.pages)).fetchall()
        # Refresh changes evidence IDs even for untouched paragraphs. Hold
        # vectors only inside this record's transaction, before ON DELETE CASCADE.
        # The model and document prefix cannot change under the write lock.
        reuse_vectors = False
        if old and old["title"] == record.title:
            from .semantic import vector_state

            reuse_vectors = vector_state(db) is not None
        if reuse_vectors:
            db.execute("CREATE TEMP TABLE IF NOT EXISTS saved_vectors(quote TEXT PRIMARY KEY, embedding BLOB)")
            db.execute("""
                INSERT OR IGNORE INTO saved_vectors
                SELECT e.quote, v.embedding FROM evidence e JOIN vectors v ON v.evidence_id=e.id
                WHERE e.document_id=?
            """, (doc_id,))
        db.execute("DELETE FROM documents WHERE id=?", (doc_id,))
        doc = db.execute("""
            INSERT INTO documents(id,source,source_key,title,path,uri,digest,file_sha256,
                                  stat_size,stat_ns,metadata,pages,empty_pages)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (doc_id, name, record.key, record.title, str(record.path) if record.path else None,
              record.uri, digest, file_sha, stamp.st_size if stamp else None, stamp.st_mtime_ns if stamp else None,
              json.dumps(metadata, ensure_ascii=False), extracted.pages if extracted else 0,
              json.dumps(extracted.empty_pages if extracted else [])))
        title_terms = encoded(record.title)
        meta_terms = encoded(" ".join(str(value) for value in metadata.values()))
        db.execute("INSERT INTO document_fts(rowid,title_terms,metadata_terms) VALUES(?,?,?)",
                   (doc.lastrowid, title_terms, meta_terms))
        blocks = [*(extracted.blocks if extracted else []), *record.blocks]
        if not blocks:
            blocks = [Block(record.title, "metadata", uri=record.uri)]
        for order, block in enumerate(blocks):
            if not block.text.strip():
                continue
            tokens = encoded(" ".join([block.text, *block.column_labels]))
            locator = asdict(block)
            quote = locator.pop("text")
            blob = json.dumps(locator, ensure_ascii=False, sort_keys=True)
            ordinal = f"{order}\0{block.page}\0{block.kind}\0{quote}"
            evidence_id = hashlib.sha256(f"{doc_id}\0{file_sha or digest}\0{ordinal}".encode()).hexdigest()[:32]
            row = db.execute("""
                INSERT INTO evidence(id,document_id,ordinal,page,location,quote,token_text) VALUES(?,?,?,?,?,?,?)
            """, (evidence_id, doc_id, order, block.page, blob, quote, tokens))
            db.execute("INSERT INTO evidence_fts(rowid,token_text,title_terms,section_terms) VALUES(?,?,?,?)",
                       (row.lastrowid, tokens, title_terms,
                        encoded(" ".join(block.section_path) if block.section_path else block.section or "")))
        if retained_layers:
            db.executemany("INSERT INTO page_layers VALUES(?,?,?,?)", retained_layers)
        for offset, span in enumerate(retained_spans, len(blocks)):
            row = db.execute("""
                INSERT INTO evidence(id,document_id,ordinal,page,location,quote,token_text) VALUES(?,?,?,?,?,?,?)
            """, (span["id"], doc_id, offset, span["page"], span["location"], span["quote"], span["token_text"]))
            section = json.loads(span["location"]).get("section") or ""
            db.execute("INSERT INTO evidence_fts(rowid,token_text,title_terms,section_terms) VALUES(?,?,?,?)",
                       (row.lastrowid, span["token_text"], title_terms, encoded(section)))
        if reuse_vectors:
            db.execute("""
                INSERT INTO vectors(evidence_id, embedding)
                SELECT e.id,s.embedding FROM evidence e JOIN saved_vectors s ON s.quote=e.quote
                WHERE e.document_id=?
            """, (doc_id,))
            db.execute("DELETE FROM saved_vectors")
        if retain:
            db.execute("""DELETE FROM retired_evidence WHERE id IN
                          (SELECT id FROM evidence WHERE document_id=?)""", (doc_id,))
        return True, len(extracted.empty_pages) if extracted else 0

    def remove_source(self, name: str) -> bool:
        with self.connect(write=True) as db:
            removed = bool(db.execute("DELETE FROM sources WHERE name=?", (name,)).rowcount)
        if removed:
            from .table_index import remove_table_source

            try:
                remove_table_source(self, name)
            except (OSError, sqlite3.Error) as error:
                LOG.warning("Could not remove cached tables for %s: %s", name, error)
        return removed

    def document(self, document_id: str) -> dict:
        with self.connect() as db:
            doc = db.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
            if doc is None:
                raise ValueError(f"Document not present in current index: {document_id}")
            outline = [dict(row) for row in db.execute("""
                SELECT id AS evidence_id, page AS physical_page, quote AS heading,
                       json_extract(location, '$.page_label') AS page_label
                FROM evidence
                WHERE document_id=? AND json_extract(location, '$.kind')='heading'
                ORDER BY ordinal LIMIT 101
            """, (document_id,))]
            visuals = db.execute("""
                SELECT DISTINCT page, json_extract(location, '$.kind') AS kind
                FROM evidence WHERE document_id=? AND page IS NOT NULL
                    AND json_extract(location, '$.kind') IN ('table', 'caption')
                ORDER BY page
            """, (document_id,)).fetchall()
            processed = {row["page"]: row["status"] for row in db.execute("""
                SELECT page, json_extract(payload,'$.status') AS status FROM page_layers
                WHERE document_id=? ORDER BY page
            """, (document_id,))} if has_layers(db) else {}
            return {
                "document_id": document_id, "title": doc["title"], "source": doc["source"],
                "metadata": json.loads(doc["metadata"]), "physical_pages": doc["pages"],
                "ocr_pages": [page for page in json.loads(doc["empty_pages"]) if page not in processed],
                "source_state": source_state(doc),
                "processed_pages": processed,
                "locator": {"path": doc["path"], "record_uri": doc["uri"], "file_sha256": doc["file_sha256"],
                            "uri": Path(doc["path"]).as_uri() if doc["path"] else doc["uri"]},
                "outline": outline[:100], "outline_truncated": len(outline) > 100,
                "table_pages": [row["page"] for row in visuals if row["kind"] == "table"],
                "caption_pages": [row["page"] for row in visuals if row["kind"] == "caption"],
            }

    def _read_cell_id(self, eid):
        if not re.fullmatch(r"cell:[a-f0-9]{32}:[a-f0-9]{64}(:[1-9][0-9]{0,7}){4}", eid):
            raise ValueError("Invalid cell evidence ID")
        _, doc_id, sha, *coords = eid.split(":")
        doc = self.document(doc_id)
        if doc["locator"]["file_sha256"] != sha:
            raise ValueError("Cell evidence belongs to a different file version")
        found = self.read_cell(doc_id, *map(int, coords))
        if found["file_sha256"] != sha:
            raise ValueError("Cell evidence changed during verification")
        meta = doc["metadata"]
        return {"document_id": doc_id, "title": doc["title"], "source": doc["source"], "metadata": meta,
                "work_id": work_id(doc_id, sha, meta.get("DOI") or meta.get("doi")),
                "evidence_id": eid, "evidence_state": found["evidence_state"], "source_state": "same_version",
                "kind": "cell", "quote": found["cell"]["text"], "context": [], "verification": found["verification"],
                "locator": {**doc["locator"], "uri": found["uri"], "physical_page": found["physical_page"],
                            "table": found["table"], "row": found["requested_row"], "column": found["requested_column"]}}

    def read(self, evidence_id: str, context: int = 1) -> dict:
        if not 0 <= context <= 5:
            raise ValueError("Context must be between 0 and 5")
        with self.connect() as db:
            if evidence_id.startswith("cell:"):
                return self._read_cell_id(evidence_id)
            row = _citation_row(db, evidence_id)
            if row is None:
                raise ValueError(f"Evidence not present in current index: {evidence_id}")
            item = evidence_result(row)
            item["source_state"] = source_state(row)
            if item["source_state"] in {"unavailable", "changed"}:
                item["evidence_state"] = "stale"
            if row["historic"]:
                item.update(historical=True, context=[])
                return item
            neighbors = db.execute("""
                SELECT id, ordinal, quote FROM evidence
                WHERE document_id=? AND page IS ? AND ordinal BETWEEN ? AND ? AND id<>?
                ORDER BY ordinal
            """, (row["document_id"], row["page"], row["ordinal"]-context,
                  row["ordinal"]+context, evidence_id))
            item["context"] = [dict(neighbor) for neighbor in neighbors]
            return item

    def cite(self, evidence_ids: list[str]) -> dict:
        ids = list(dict.fromkeys(evidence_ids))
        if not 1 <= len(ids) <= 50:
            raise ValueError("Provide 1–50 unique evidence IDs")
        citations = []
        missing = []
        states = {}
        with self.connect() as db:
            for eid in ids:
                if eid.startswith("cell:"):
                    try:
                        citations.append(self._read_cell_id(eid))
                    except (OSError, ValueError):
                        missing.append(eid)
                    continue
                row = _citation_row(db, eid)
                if row is None:
                    missing.append(eid)
                    continue
                item = evidence_result(row)
                doc = row["document_id"]
                if doc not in states:
                    states[doc] = source_state(row)
                item["source_state"] = states[doc]
                if row["historic"]:
                    item["historical"] = True
                if states[doc] in {"unavailable", "changed"}:
                    item["evidence_state"] = "stale"
                citations.append(item)
        return {
            "citations": citations, "missing_evidence_ids": missing,
            "stale_evidence_ids": missing + [item["evidence_id"] for item in citations
                                              if item["evidence_state"] == "stale"],
            "all_pdf_versions_available": not missing and all(
                item["source_state"] == "same_version" for item in citations
                if item["locator"].get("file_sha256")
            ),
        }

    def read_page(self, document_id: str, page: int, tables: bool = False,
                  follow_tables: bool = True) -> dict:
        with self.connect() as db:
            doc = db.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
            if doc is None or not 1 <= page <= doc["pages"]:
                raise ValueError("Unknown PDF document or physical page outside its range")
            rows = db.execute("""
                SELECT e.*, d.title, d.path, d.file_sha256, d.uri, d.source, d.metadata
                FROM evidence e JOIN documents d ON d.id=e.document_id
                WHERE d.id=? AND e.page=? ORDER BY ordinal
            """, (document_id, page))
            rows = rows.fetchall()
            evidence = [evidence_result(row) for row in rows]
            state = source_state(doc)
            if state != "same_version":
                for item in evidence:
                    item["evidence_state"] = "stale"
            payload = {"document_id": document_id, "title": doc["title"], "physical_page": page,
                       "source_state": state, "requires_ocr": page in json.loads(doc["empty_pages"]),
                       "evidence": evidence, "file_sha256": doc["file_sha256"],
                       "uri": f"{Path(doc['path']).as_uri()}#page={page}" if doc["path"] else doc["uri"]}
            layer = load_page_layer(db, document_id, page) if state == "same_version" else None
            recovered = json.loads(layer["payload"]) if layer else {}
            if recovered:
                payload["page_processing"] = recovered["status"]
                payload["figures"] = recovered.get("figures", [])
                payload["requires_ocr"] = False
            if tables:
                if state != "same_version":
                    payload["table_error"] = "Refresh the source before extracting tables from a changed file."
                else:
                    cached = None
                    if not follow_tables and not recovered.get("tables") and not any(
                        isinstance(json.loads(row["location"]).get("table"), list) for row in rows
                    ):
                        from .table_index import indexed_page_tables

                        cached = indexed_page_tables(self, doc, page)
                    from .table_axes import recover_axes

                    grids = cached if cached is not None else _original_tables(doc, page, rows, recovered)
                    payload["tables"] = [recover_axes(grid) for grid in grids]
            if follow_tables and state == "same_version" and Path(doc["path"]).suffix.lower() == ".pdf":
                from .table_retrieval import referenced_tables

                payload["referenced_tables"] = referenced_tables(db, doc, page, evidence, payload.get("tables"))
            return payload

    def read_cells(self, document_id: str, coordinates) -> dict:
        """Check several citations using a single verified extraction of each page."""
        if not coordinates:
            return {}
        with self.connect() as db:
            doc = db.execute("SELECT path FROM documents WHERE id=?", (document_id,)).fetchone()
        if doc is None or not doc["path"]:
            return {}
        path = Path(doc["path"])
        try:
            before = path.stat()
        except OSError:
            return {}
        pages = {}
        proofs = {}
        for cell in dict.fromkeys(coordinates):
            try:
                proofs[cell] = self.read_cell(document_id, *cell, _pages=pages)
            except (OSError, KeyError, ValueError, sqlite3.Error):
                continue
        try:
            after = path.stat()
        except OSError:
            return {}
        before_stamp = before.st_size, before.st_mtime_ns, before.st_ctime_ns
        after_stamp = after.st_size, after.st_mtime_ns, after.st_ctime_ns
        return proofs if os.path.samestat(before, after) and before_stamp == after_stamp else {}

    def read_cell(self, document_id: str, page: int, table: int, row: int, column: int, *, _pages=None) -> dict:
        from .pdf_tables import INDEXED_TABLE_START, RECOVERED_TABLE_START
        from .table_alignment import BOUND_START

        if min(table, row, column) < 1:
            raise ValueError("Table, row and column are one-based")
        table_start = (table if table >= BOUND_START else INDEXED_TABLE_START if table >= INDEXED_TABLE_START
                       else RECOVERED_TABLE_START if table >= RECOVERED_TABLE_START else 1)
        key = (document_id, page, table_start)
        if _pages is None:
            _pages = {}
        if key not in _pages:
            _pages[key] = self._read_cell_page(document_id, page, table_start)
        payload, tables = _pages[key]
        if payload["source_state"] != "same_version":
            raise ValueError("The original PDF must match the indexed version")
        try:
            selected = tables[table - table_start]
        except IndexError as error:
            raise ValueError("No indexed table matches that number on the page") from error
        cells = selected["cells"] if "table" in selected else native_cells(selected)
        item = next((value for value in cells
                     if value["row"] <= row < value["row"] + value["row_span"]
                     and value["column"] <= column < value["column"] + value["column_span"]), None)
        if not item:
            rows = selected.get("rows", [])
            if row > len(rows) or column > len(rows[row - 1]):
                raise ValueError("No cell with coordinates at that table position")
            item = {"row": row, "column": column, "row_span": 1, "column_span": 1, "role": "unreadable_cell",
                    "text": None, "bbox": selected["cell_boxes"][row - 1][column - 1], "numeric_values": []}
        item = {**item, **{axis: [{"physical_page": page, **label} for label in item[axis]]
                           for axis in ("row_label_path", "column_label_path") if axis in item}}
        result = {"document_id": document_id, "title": payload["title"], "physical_page": page,
                "source_state": payload["source_state"], "table": table, "requested_row": row,
                "requested_column": column, "cell": item, "bbox_origin": "top-left", "bbox_unit": "pdf-point",
                "file_sha256": payload["file_sha256"], "uri": payload["uri"],
                "verification": _cell_verification(item)}
        result["evidence_id"] = cell_id(document_id, payload["file_sha256"], page, table, row, column)
        result["evidence_state"] = "verified" if result["verification"]["status"] == "located" else "candidate"
        if selected.get("table_label"):
            result["table_label"] = selected["table_label"]
        if item.get("bbox"):
            preceding = [span for span in payload["evidence"]
                         if span.get("section_path") and span["locator"].get("bbox")
                         and span["locator"]["bbox"][1] <= item["bbox"][1]]
            if preceding:
                parent = max(preceding, key=lambda span: span["locator"]["bbox"][1])
                result["section_path"] = parent["section_path"]
        if selected.get("source"):
            result["table_source"] = selected["source"]
        if selected.get("continued"):
            result["table_continued"] = True
        if selected.get("header_physical_page"):
            result["table_header_physical_page"] = selected["header_physical_page"]
        if selected.get("caption_physical_page"):
            result["table_caption_physical_page"] = selected["caption_physical_page"]
        if selected.get("continuation_method"):
            result["table_continuation_method"] = selected["continuation_method"]
            result["continued_from_physical_page"] = selected["continued_from_physical_page"]
        if selected.get("continuation_basis"):
            result["table_continuation_basis"] = selected["continuation_basis"]
        if selected.get("continuation_status"):
            result["table_continuation_status"] = selected["continuation_status"]
        return result

    def _read_cell_page(self, document_id, page, table_start):
        payload = self.read_page(document_id, page, tables=table_start == 1, follow_tables=False)
        if payload["source_state"] != "same_version" or table_start == 1:
            return payload, payload.get("tables", [])

        from .table_alignment import BOUND_START, load_grid
        if table_start >= BOUND_START:
            return payload, [load_grid(self.home, payload, table_start)]

        from .pdf_tables import INDEXED_TABLE_START, recover_page_grids
        from .table_index import indexed_grids, indexed_layouts, indexed_page_tables, native_page_recovery_hints

        with self.connect() as db:
            doc = db.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
        if doc is None or doc["file_sha256"] != payload["file_sha256"]:
            raise ValueError("The indexed PDF changed during table extraction")
        if table_start == INDEXED_TABLE_START:
            return payload, indexed_page_tables(self, doc, page, exact=True) or []
        saved = indexed_layouts(self, [doc]).get(document_id, {}).get(page)
        if saved is not None:
            return payload, saved[1]
        _, indexed = indexed_grids(self, [doc]).get(document_id, ({}, []))
        primary = next((grids for physical_page, _, grids in indexed if physical_page == page), [])
        marked, seam = native_page_recovery_hints(doc["path"], page)
        return payload, recover_page_grids(doc["path"], page, primary, continuation_hint=marked, seam_hint=seam)

    def render_page(self, document_id: str, page: int, dpi: int = 160,
                    bbox: list[float] | None = None, *, target=None) -> tuple[dict, bytes]:
        if not 72 <= dpi <= 200:
            raise ValueError("Render DPI must be between 72 and 200")
        with self.connect() as db:
            doc = db.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
        if doc is None or not 1 <= page <= doc["pages"] or not (doc["path"] or "").lower().endswith(".pdf"):
            raise ValueError("Unknown PDF document or physical page outside its range")
        path = Path(doc["path"])
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            if hashlib.file_digest(stream, "sha256").hexdigest() != doc["file_sha256"]:
                raise ValueError("The PDF changed since indexing. Refresh the source before rendering.")
            stream.seek(0)
            image, highlight = render_pdf_preview(stream, page, dpi, bbox, target=target)
            after = os.fstat(stream.fileno())
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("The PDF changed during rendering")
        locator = {
            "document_id": document_id, "title": doc["title"], "physical_page": page,
            "source_state": "same_version", "file_sha256": doc["file_sha256"],
            "uri": f"{path.as_uri()}#page={page}",
        }
        if bbox is not None:
            locator.update(bbox=bbox, bbox_origin="top-left", bbox_unit="pdf-point")
        if target is not None:
            locator["highlight_top"] = highlight
        return locator, image


_SOURCE_PLACEHOLDER = re.compile(
    r"^(?:[-−–—/／…]+|N\s*[/\.]?\s*[AD]\.?|未检出|未测|未测定|未监测|未报告|不适用|无数据)$", re.I)


def _cell_verification(cell):
    text = (cell.get("text") or "").strip()
    issues = []
    if cell.get("role") == "unreadable_cell" or not text:
        issues.append("cell_unreadable")
    elif _SOURCE_PLACEHOLDER.fullmatch(text):
        issues.append("source_placeholder")
    if cell.get("role") != "column_header":
        if not cell.get("column_label"):
            issues.append("column_label_unverified")
        if not cell.get("row_label"):
            issues.append("row_label_unverified")
    return {"status": "unverified" if issues else "located", "issues": issues}


def _original_tables(doc, page, rows, recovered):
    if recovered.get("tables"):
        return recovered["tables"]
    known = {}
    for row in rows:
        location = json.loads(row["location"])
        if isinstance(location.get("table"), list) and location.get("location"):
            known[location["location"]] = {
                "source": "docling", "bbox": location.get("bbox"), "bbox_origin": "top-left",
                "cells": location["table"], "page_size": location.get("page_size"),
            }
    return list(known.values()) or page_tables(Path(doc["path"]), page)


@contextmanager
def _record_transaction(db):
    db.execute("SAVEPOINT record")
    try:
        yield
    except BaseException:
        db.execute("ROLLBACK TO record")
        raise
    finally:
        db.execute("RELEASE record")


def source_state(row) -> str:
    if not row["path"]:
        return "indexed_record"
    try:
        path = Path(row["path"])
        return "same_version" if digest_file(path) == row["file_sha256"] else "changed"
    except OSError:
        return "unavailable"


def evidence_result(row) -> dict:
    loc = json.loads(row["location"])
    locator = {key: loc[key] for key in ("page_label", "bbox", "page_size", "location", "parser", "table",
                                        "row", "figure_panel", "ocr_confidence", "extraction", "column_labels")
               if loc.get(key) is not None}
    if not locator.get("column_labels"):
        locator.pop("column_labels", None)
    if "bbox" in locator:
        locator["bbox_origin"] = "top-left"
        locator["bbox_unit"] = "pdf-point"
    page = row["page"]
    uri = loc.get("uri") or row["uri"]
    if row["path"]:
        uri = Path(row["path"]).as_uri() + (f"#page={page}" if page and row["path"].lower().endswith(".pdf") else "")
        locator["path"] = row["path"]
    locator.update(uri=uri, physical_page=page, file_sha256=row["file_sha256"])
    if row["uri"]:
        locator["record_uri"] = row["uri"]
    result = {"evidence_id": row["id"], "document_id": row["document_id"], "source": row["source"],
            "title": row["title"], "metadata": json.loads(row["metadata"]), "quote": row["quote"],
            "kind": loc["kind"], "section": loc.get("section"), "locator": locator}
    meta = result["metadata"]
    result.update(work_id=work_id(row["document_id"], row["file_sha256"], meta.get("DOI") or meta.get("doi")),
                  evidence_state="candidate")
    path = loc.get("section_path") or ([loc["section"]] if loc.get("section") else [])
    if path:
        result["section_path"] = path
    if role := evidence_role(loc["kind"], path, row["quote"], loc.get("column_labels") or ()):
        result["evidence_role"] = role
    return result
