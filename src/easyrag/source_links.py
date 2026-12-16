"""Resolve a citation to an existing local PDF before using an online source."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import unicodedata
from urllib.parse import quote, unquote, urlsplit
from urllib.request import url2pathname

from .documents import is_native_text_location
from .index import digest_file
from .sources import local_path


def _file_path(uri, suffixes=(".pdf",)):
    parsed = urlsplit(uri)
    if parsed.scheme != "file":
        return None
    raw = f"//{parsed.netloc}{parsed.path}" if parsed.netloc not in {"", "localhost"} else parsed.path
    path = Path(url2pathname(raw))
    return path if path.is_absolute() and path.suffix.lower() in suffixes else None


def _exact_paths(index, proof, expected, *, current_source=False):
    if current_source:
        # A stored file: URI is not continuing permission to read after a source
        # is disconnected. Only current rows from the same source may relocate it.
        if not proof.get("source") or not index.db_path.is_file():
            raise FileNotFoundError("该资料库尚未连接。")
        with index.connect() as db:
            rows = db.execute("""SELECT path FROM documents
                                 WHERE source=? AND file_sha256=? AND lower(path) LIKE '%.pdf'
                                 ORDER BY id IS NOT ?, id""",
                              (proof["source"], expected, proof.get("document_id"))).fetchall()
            if not rows:
                if db.execute("SELECT 1 FROM documents WHERE source=? AND id=?",
                              (proof["source"], proof.get("document_id"))).fetchone():
                    raise ValueError("PDF 内容与保存引用时不同，无法确认原页。")
                raise FileNotFoundError("原文已移除或资料源已断开。请重新连接并刷新。")
        for path in dict.fromkeys(Path(row["path"]) for row in rows):
            if path.is_absolute():
                try:
                    yield local_path(path)
                except FileNotFoundError:
                    continue
        return
    original = _file_path(proof.get("uri") or "")
    if original is not None:
        yield original
    if index.db_path.is_file():
        with index.connect() as db:
            rows = db.execute("""SELECT path FROM documents
                                 WHERE file_sha256=? AND lower(path) LIKE '%.pdf'
                                 ORDER BY id IS NOT ?, source IS NOT ?, id""",
                              (expected, proof.get("document_id"), proof.get("source"))).fetchall()
        for path in dict.fromkeys(Path(row["path"]) for row in rows):
            if path.is_absolute() and path != original:
                yield path


@contextmanager
def open_exact_pdf(index, proof, *, current_source=False):
    """Open the saved PDF bytes, even if indexing assigned a moved copy a new ID."""
    expected = proof.get("file_sha256")
    if not expected:
        raise ValueError("该引用没有保存原 PDF 的校验记录。")
    changed = False
    for path in _exact_paths(index, proof, expected, current_source=current_source):
        try:
            stream = path.open("rb")
        except OSError:
            continue
        with stream:
            try:
                before = os.fstat(stream.fileno())
                matches = hashlib.file_digest(stream, "sha256").hexdigest() == expected
                after = os.fstat(stream.fileno())
                stream.seek(0)
            except OSError:
                continue
            if not matches or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                changed = True
                continue
            yield path, stream, before
            return
    if changed:
        raise ValueError("PDF 内容与保存引用时不同，无法确认原页。")
    raise FileNotFoundError("找不到已保存的原 PDF。文件移动后可刷新资料库。")


def normalize_doi(value):
    value = unquote((value or "").strip()).lower()
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value).rstrip(".,;，。；")
    while value.endswith(")") and value.count(")") > value.count("("):
        value = value[:-1].rstrip(".,;")
    return value


def question_dois(text):
    """Separate identifiers from surrounding prose without changing the index tokenizer."""
    values = re.findall(r"""(?<!\d)10\.\d{4,9}/[^\s<>"，。；：、！？“”《》（）【】\u3400-\u9fff]+""", text)
    return list(dict.fromkeys(normalize_doi(value.rstrip("?!")) for value in values))


def metadata_doi(metadata):
    recorded = metadata.get("DOI") or metadata.get("doi")
    url = metadata.get("url")
    if not recorded and isinstance(url, str) and re.match(r"^https?://(?:dx\.)?doi\.org/10\.\d{4,9}/", url, re.I):
        return normalize_doi(url.split("?", 1)[0].split("#", 1)[0])
    return recorded


class SourceLinks:
    def __init__(self, index=None, sources=()):
        self.index = index
        self.sources = tuple(sources)
        self.hashes = {}
        self.documents = {}
        self.pages = {}

    def resolve(self, proof, doi_hint="", title_hint=""):
        uri = proof.get("uri") or ""
        parsed = urlsplit(uri)
        if is_native_text_location(proof.get("location")) and proof.get("document_id"):
            path = _file_path(uri, (".docx", ".md", ".org", ".txt", ".rst"))
            if path is not None and self._matches(path, proof.get("file_sha256")):
                return _local(path, None)
        doi = normalize_doi(proof.get("doi") or doi_hint or
                            (parsed.path[1:] if parsed.hostname in {"doi.org", "dx.doi.org"} else ""))
        original = None
        path = _file_path(uri)
        if path is not None and self._present(path):
            original = path
            if self._matches(path, proof.get("file_sha256")):
                return _local(path, proof.get("physical_page"))

        for doc in self._documents(proof.get("document_id"), doi, title_hint or proof.get("title")):
            path = Path(doc["path"])
            if not self._present(path):
                continue
            original = original or path
            if self._matches(path, proof.get("file_sha256")):
                page = proof.get("physical_page")
                if page:
                    return _local(path, page)
            if self._matches(path, doc["file_sha256"]):
                page = self._matching_page(doc["id"], proof.get("quote"))
                if page:
                    return _local(path, page)
        if original is not None:
            return _local(original, None)
        if re.fullmatch(r"10\.\d{4,9}/[^\s<>]+", doi):
            return {"uri": "https://doi.org/" + quote(doi, safe="/:-._~"), "kind": "doi", "physical_page": None}
        return {"uri": uri if parsed.scheme in {"https", "http"} else None, "kind": "public", "physical_page": None}

    def _documents(self, doc_id, doi, title):
        key = (doc_id, doi, title)
        if key not in self.documents:
            self.documents[key] = []
            if self.index is None or not self.index.db_path.is_file() or not any(key):
                return []
            conditions = ["id = ?", "lower(trim(coalesce(json_extract(metadata, '$.DOI'), "
                          "json_extract(metadata, '$.doi'), ''), ' ')) IN (?, ?, ?, ?)", "title = ? COLLATE NOCASE"]
            values = [doc_id, doi, f"https://doi.org/{doi}", f"http://doi.org/{doi}", f"doi:{doi}", title]
            where = " OR ".join(conditions if doi else (conditions[0], conditions[-1]))
            if not doi:
                values = [doc_id, title]
            scope = ""
            if self.sources:
                scope = f" AND source IN ({','.join('?' for _ in self.sources)})"
                values.extend(self.sources)
            with self.index.connect() as db:
                self.documents[key] = db.execute(f"""
                    SELECT id, path, file_sha256 FROM documents
                    WHERE lower(path) LIKE '%.pdf' AND ({where}){scope}
                    ORDER BY id != ?, id
                """, (*values, doc_id)).fetchall()
        return self.documents[key]

    def _matching_page(self, document_id, evidence):
        if not evidence:
            return None
        parts = [_normalized(part) for part in re.split(r"…+|\.{3,}", evidence)]
        parts = [part for part in parts if part]
        if sum(map(len, parts)) < 12:
            return None
        if document_id not in self.pages:
            page_text = {}
            with self.index.connect() as db:
                for row in db.execute("""SELECT page, quote FROM evidence
                                         WHERE document_id=? AND page IS NOT NULL ORDER BY ordinal""", (document_id,)):
                    page_text.setdefault(row["page"], []).append(row["quote"])
            self.pages[document_id] = {page: _normalized("".join(text)) for page, text in page_text.items()}
        hits = [page for page, text in self.pages[document_id].items() if all(part in text for part in parts)]
        return hits[0] if len(hits) == 1 else None

    @staticmethod
    def _present(path):
        return path.is_absolute() and path.suffix.lower() == ".pdf" and path.is_file()

    def _matches(self, path, expected):
        if not expected:
            return False
        if path not in self.hashes:
            try:
                self.hashes[path] = digest_file(path)
            except OSError:
                self.hashes[path] = None
        return self.hashes[path] == expected


def _normalized(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value)).casefold()


def _local(path, page):
    page = page if isinstance(page, int) and page > 0 else None
    return {"uri": path.as_uri() + (f"#page={page}" if page else ""), "kind": "local", "physical_page": page}
