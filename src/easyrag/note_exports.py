"""Read portable note exports and retain the exact bytes of their PDF attachments."""

from base64 import b64decode
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import stat
from shutil import copyfileobj
import tarfile
from tempfile import TemporaryDirectory
from urllib.parse import quote
from zipfile import BadZipFile, ZipFile

from defusedxml import ElementTree as XML
from defusedxml.common import DefusedXmlException

from .documents import SUPPORTED, html_text, text_blocks
from .sources import EMBEDDED_EXPORTS, Record, folder_records


_NOTE_ID = re.compile(r"[0-9a-f]{32}", re.I)


@dataclass
class _ArchiveBudget:
    """One limit for the complete import, including a nested Notion export."""
    members: int = 50000
    remaining: int = 4 * 1024**3

    def consume(self, size):
        self.members -= 1
        self.remaining -= size
        if self.members < 0 or self.remaining < 0 or size > 512 * 1024**2 or size < 0:
            raise ValueError("Archive exceeds local import limits. Split it into smaller exports.")


def _relative(name):
    relative = PurePosixPath(name.replace("\\", "/"))
    if (not relative.parts or relative.is_absolute()
            or any(part == ".." or ":" in part or part.endswith((" ", "."))
                   or re.fullmatch(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", part, re.I)
                   for part in relative.parts)):
        raise ValueError(f"Archive contains an unsafe member path: {name}")
    return relative


def _copy(stream, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as output:
        copyfileobj(stream, output)


def _zip_tree(stream, root, depth=0, budget=None):
    budget = budget or _ArchiveBudget()
    with ZipFile(stream) as reader:
        for item in reader.infolist():
            budget.consume(item.file_size)
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Archive contains a symbolic link.")
            if item.is_dir():
                continue
            member = _relative(item.filename)
            if any(part.startswith(".") or part == "__MACOSX" for part in member.parts):
                continue
            suffix = member.suffix.lower()
            if suffix in SUPPORTED or suffix in EMBEDDED_EXPORTS:
                with reader.open(item) as body:
                    _copy(body, root / Path(*member.parts))
            elif depth == 0 and suffix == ".zip" and "export" in member.name.casefold():
                # Large Notion workspace exports sometimes wrap the actual export in a second ZIP.
                with TemporaryDirectory(dir=root) as scratch:
                    packed = Path(scratch) / "export.zip"
                    with reader.open(item) as body:
                        _copy(body, packed)
                    _zip_tree(packed, root / Path(*member.with_suffix("").parts), depth=1, budget=budget)


def _asset_record(key, title, location, stream, assets, archive_path):
    header = stream.read(5)
    if header != b"%PDF-":
        return None
    stream.seek(0)
    target = assets / (key + ".pdf")
    if not target.is_file():
        with TemporaryDirectory(dir=assets) as scratch:
            candidate = Path(scratch) / target.name
            _copy(stream, candidate)
            os.replace(candidate, target)
    return Record(f"attachment:{key}", title, target,
                  {"archive_member": location, "archive_path": str(archive_path)})


def _jex_records(stream, assets, archive_path):
    budget = _ArchiveBudget()
    with tarfile.open(fileobj=stream, mode="r:*") as reader:
        pdfs = {}
        resources = {}
        notes = []
        for item in reader:
            budget.consume(item.size)
            if item.issym() or item.islnk():
                raise ValueError("Archive contains a link.")
            if not item.isfile():
                continue
            member = _relative(item.name)
            name = member.stem
            if not _NOTE_ID.fullmatch(name):
                continue
            if len(member.parts) == 2 and member.parts[0] == "resources":
                pdfs[name] = item
            elif len(member.parts) == 1 and member.suffix.lower() == ".md":
                if item.size > 32 * 1024**2:
                    raise ValueError("JEX note exceeds 32 MiB.")
                with reader.extractfile(item) as entry:
                    raw = entry.read().decode("utf-8-sig").replace("\r\n", "\n").rstrip()
                payload, separator, tail = raw.rpartition("\n\n")
                if not separator:
                    continue
                values = dict(line.split(": ", 1) for line in tail.splitlines() if ": " in line)
                title, _, body = payload.strip().partition("\n")
                if values.get("type_") == "1":
                    if values.get("encryption_applied") == "1":
                        raise ValueError("The JEX contains locked notes. Export unlocked notes or Markdown.")
                    notes.append(Record(f"note:{name}", title or "Joplin note", blocks=text_blocks(body),
                                        metadata={"joplin_id": name, "parent_id": values.get("parent_id", "")},
                                        uri=f"joplin://x-callback-url/openNote?id={name}"))
                if values.get("type_") == "4" and (values.get("mime") == "application/pdf"
                                                   or title.lower().endswith(".pdf")):
                    resources[name] = values.get("filename") or title or name
        yield from notes
        for key, item in pdfs.items():
            if key in resources or Path(item.name).suffix.lower() == ".pdf":
                with reader.extractfile(item) as body:
                    record = _asset_record(key, resources.get(key, Path(item.name).name),
                                           item.name, body, assets, archive_path)
                    if record:
                        yield record


def _enex_records(stream, assets, archive_path):
    from io import BytesIO

    seen = defaultdict(int)
    root = None
    for event, element in XML.iterparse(stream, events=("start", "end")):
        if root is None:
            root = element
            if root.tag != "en-export":
                raise ValueError("Expected an Evernote ENEX export")
        if event != "end" or element.tag != "note":
            continue
        title = element.findtext("title") or "Evernote note"
        raw = element.findtext("content") or ""
        signature = hashlib.sha256((title + "\0" + (element.findtext("created") or "")).encode()).hexdigest()[:24]
        seen[signature] += 1
        key = f"{signature}:{seen[signature]}"
        blocks = text_blocks(html_text(raw))
        url = element.findtext("./note-attributes/source-url")
        metadata = {"tags": [tag.text for tag in element.findall("tag")], "source_url": url or ""}
        yield Record(f"note:{key}", title, metadata=metadata, blocks=blocks)
        for i, resource in enumerate(element.findall("resource"), 1):
            if resource.findtext("mime") != "application/pdf":
                continue
            value = resource.findtext("data")
            if not value:
                continue
            data = b64decode("".join(value.split()), validate=True)
            digest = hashlib.sha256(data).hexdigest()
            record = _asset_record(digest, resource.findtext("./resource-attributes/file-name") or title,
                                   f"note/{key}/resource/{i}", BytesIO(data), assets, archive_path)
            if record:
                record.key += f":{key}:{i}"
                yield record
        root.remove(element)


def archive_records(kind: str, path: Path, cache: Path):
    """Index the current export without writing into or following paths from it."""
    with path.open("rb") as stream:
        stamp = _stat_version(stream)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        cache.mkdir(parents=True, exist_ok=True)
        snapshot = cache / digest
        try:
            if kind == "zip":
                if not snapshot.is_dir():
                    with TemporaryDirectory(dir=cache) as scratch:
                        tree = Path(scratch) / "export"
                        tree.mkdir()
                        _zip_tree(stream, tree)
                        if _stat_version(stream) != stamp:
                            raise ValueError("Archive changed during refresh. Retry with the saved export.")
                        tree.rename(snapshot)
                records = folder_records(snapshot)
            else:
                snapshot.mkdir(exist_ok=True)
                records = (_jex_records if kind == "jex" else _enex_records)(stream, snapshot, path)
            for record in records:
                member = record.metadata.get("archive_member") or record.key
                record.metadata.update(archive_path=str(path), archive_sha256=digest, archive_member=member)
                if kind != "jex" or not record.uri:
                    record.uri = f"{path.as_uri()}#{quote(member)}"
                yield record
        except (BadZipFile, tarfile.TarError, XML.ParseError, DefusedXmlException) as error:
            raise ValueError(f"Unreadable {kind} export: {error}") from error
        if _stat_version(stream) != stamp:
            raise ValueError("Archive changed during refresh. Retry with the saved export.")


def _stat_version(stream):
    stat = os.fstat(stream.fileno())
    return stat.st_size, stat.st_mtime_ns
