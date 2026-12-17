"""Find known local library locations and connect explicitly selected sources."""

from contextlib import closing
from concurrent.futures import Future, wait
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import sqlite3
import sys
from threading import Lock
from time import monotonic
from uuid import uuid4

from .discovery import DiscoveryApp, candidates
from .documents import SUPPORTED
from .local_encoder import standard_models
from . import managers
from .references import REFERENCE_SUFFIXES, tagged_text_type
from .sources import (ARCHIVE_KINDS, MANAGER_KINDS, _resolve_attachment, attachment_under,
                      digest_file, folder_records, local_path, needs_content_check, readonly_sqlite,
                      zotero_discovery_database)


PRIVACY = ("索引保存在本机。检索结果、路径、摘录及按需读取的页图会交给当前智能体，"
           "可能由其云端模型处理。不会自动查库外资料或下载模型，这两项分别征求同意。")
EXAMPLE_QUERY = "What was the delayed recall score in the Linden study?"


@dataclass(frozen=True, slots=True)
class SourceLocation:
    kind: str
    path: Path
    linked_base: Path | None = None

    def result(self):
        item = {"kind": self.kind, "path": str(self.path)}
        if self.linked_base:
            item["linked_base"] = str(self.linked_base)
        return item


def _sqlite_kind(path):
    with closing(readonly_sqlite(path)) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if {"items", "itemAttachments", "itemData"} <= tables:
        return "zotero"
    if "block" in tables and path.name.casefold() == "notion.db":
        return "notion"
    return None


def _source_path(path: Path) -> Path:
    # Validate before resolving. Match Index.add_source even for Windows 8.3 aliases.
    return local_path(path).resolve(strict=True)


def identify_source(path: Path) -> SourceLocation:
    path = _source_path(path)
    if path.is_dir():
        if path.name.casefold() == "userfiles":
            return SourceLocation("mendeley_files", path)
        if (obsidian := attachment_under(path, ".obsidian")) and obsidian.is_dir():
            return SourceLocation("obsidian", path)
        if (logseq := attachment_under(path, "logseq/config.edn")) and logseq.is_file():
            return SourceLocation("logseq", path)
        for name in ("zotero.sqlite", "notion.db"):
            if (database := attachment_under(path, name)) and database.is_file():
                return identify_source(database)
        return SourceLocation("folder", path)
    suffix = path.suffix.lower()
    if suffix in managers.CITAVI | {".enl", ".eni"}:
        return SourceLocation(managers.identify(path), path)
    if suffix[1:] in ARCHIVE_KINDS:
        return SourceLocation(suffix[1:], path)
    if suffix in REFERENCE_SUFFIXES and (suffix != ".txt" or tagged_text_type(path)):
        return SourceLocation("references", path)
    if suffix in SUPPORTED:
        return SourceLocation("file", path)
    if suffix in {".sqlite", ".db"}:
        if not managers.is_sqlite(path):
            raise ValueError(managers.EXPORT)
        if path.name.casefold() not in {"zotero.sqlite", "notion.db"}:
            if kind := managers.identify(path, optional=True):
                return SourceLocation(kind, path)
        if kind := _sqlite_kind(path):
            return SourceLocation(kind, path)
        raise ValueError("Unknown library database. For reference managers, use a bibliography export and its PDF folder.")
    if suffix in {".enlx", ".nel"}:
        raise ValueError("Export the library as RIS, EndNote XML or BibTeX and supply its PDF folder.")
    raise ValueError(f"Unsupported source type: {suffix or '(no suffix)'}")


def discover_sources(home: Path | None = None, config: Path | None = None, *,
                     app: DiscoveryApp | None = None) -> list[SourceLocation]:
    """Only return verified, distinct local candidates. Never connect or index."""
    found = {}
    for expected, path, linked in candidates(home, config, app):
        try:
            if not path.is_absolute() or path == Path(path.anchor):
                continue
            if expected == "zotero":
                path = zotero_discovery_database(path)
            if path in found and not linked:
                continue
            path = _source_path(path)
            if expected in MANAGER_KINDS:
                if not path.is_file() or managers.identify(path, check_columns=True) != expected:
                    continue
            elif expected in {"logseq", "obsidian"}:
                marker = attachment_under(path, ".obsidian" if expected == "obsidian" else "logseq/config.edn")
                if not marker or not (marker.is_dir() if expected == "obsidian" else marker.is_file()):
                    continue
            elif expected == "mendeley_files":
                if not path.is_dir():
                    continue
            elif not path.is_file() or not managers.is_sqlite(path) or _sqlite_kind(path) != expected:
                continue
        except (OSError, ValueError, sqlite3.Error):
            continue
        if linked:
            try:
                linked = _source_path(linked) if linked.is_absolute() else None
                if linked and (not linked.is_dir() or linked == Path(linked.anchor)):
                    linked = None
            except (OSError, ValueError):
                linked = None
        if path not in found or linked:
            found[path] = SourceLocation(expected, path, linked)
    return list(found.values())


def connect_sources(index, paths, discover=False, linked_base=None):
    if discover or not paths:
        return {"status": "choose_source", "sources": [], "errors": [], "error_count": 0,
                "candidates": [item.result() for item in discover_sources()], "privacy": PRIVACY}
    locations = {}
    errors = []
    for path in paths:
        try:
            item = identify_source(path)
            if linked_base:
                item = SourceLocation(item.kind, item.path, _source_path(linked_base))
            locations[item.path] = item
        except (OSError, ValueError, sqlite3.Error) as error:
            errors.append({"path": str(path), "error": str(error)})
    return _connect(index, locations.values(), errors)


def _registered(index):
    if not index.db_path.is_file():
        return {}
    with index.connect() as db:
        return {Path(row["path"]): dict(row) for row in db.execute("SELECT * FROM sources ORDER BY name")}


def _connect(index, locations, errors):
    registered = _registered(index)
    taken = {row["name"] for row in registered.values()}
    results = []
    for source in locations:
        try:
            if previous := registered.get(source.path):
                name = previous["name"]
                if source.linked_base and str(source.linked_base) != previous["linked_base"]:
                    raise ValueError("This source is already registered with a different attachment base.")
            else:
                label = re.sub(r"[^a-z0-9]+", "-", source.path.stem.casefold()).strip("-")
                name = (label or source.kind)[:47]
                if source.kind == "example":
                    name = "easyrag-example"
                if name in taken:
                    checksum = hashlib.sha256(str(source.path).encode()).hexdigest()[:12]
                    name = f"{name}-{checksum}"
                index.add_source(name, source.kind, str(source.path),
                                 str(source.linked_base) if source.linked_base else None)
                taken.add(name)
            report = index.refresh(name, pdf_parser=None if previous else "pdfium")
            results.append({**source.result(), **report})
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
            errors.append({**source.result(), "error": str(error)})
    return {"sources": results, "errors": errors,
            "error_count": len(errors) + sum(item["error_count"] for item in results)}


def example_pdf(number: int) -> bytes:
    """Small, deterministic, explicitly fictional fixtures. No downloaded assets."""
    from pypdf import PdfWriter
    from pypdf.generic import (DecodedStreamObject, DictionaryObject, NameObject)

    writer = PdfWriter()
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    site = "Linden" if number == 1 else f"Study Unit {number:02d}"
    result = ("The delayed recall score in the Linden study was 37 percent (37%)." if number == 1
              else f"The study duration for {site} was {number + 12} minutes.")
    for page_number, content in enumerate((f"Study protocol for {site}.", result), 1):
        page = writer.add_blank_page(width=595, height=842)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        escaped = content.replace("(", r"\(").replace(")", r"\)")
        details = ""
        if number == 1 and page_number == 2:
            details = ("0 -26 Td (Day 7: spaced practice 37%, massed practice 25%.) Tj "
                       "0 -26 Td (No later assessment was conducted.) Tj ")
        group = "0 -26 Td (Spaced practice group - day 7) Tj " if details else ""
        stream.set_data((f"BT /F1 14 Tf 48 770 Td (EasyRAG synthetic data - example {number:02d}) Tj "
                         f"{group}0 -40 Td ({escaped}) Tj {details}0 -60 Td /F1 10 Tf "
                         f"(Fictional training material only. Do not cite. Page {page_number}) Tj ET").encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def example_files(folder, *, create):
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    local_path(folder)
    for number in range(1, 21):
        path = folder / f"practice-{number:02d}.pdf"
        contents = example_pdf(number)
        if create:
            try:
                with path.open("xb") as stream:
                    stream.write(contents)
            except FileExistsError:
                pass
        if (local_path(path).stat().st_size != len(contents)
                or path.read_bytes() != contents):
            raise ValueError("示例目录已有其他同名文件，未覆盖。请先核对。")
        yield path


def _summarize_zotero(source, stamp):
    with closing(readonly_sqlite(source.path)) as db:
        db.execute("BEGIN")
        counts = {table: db.execute(f"SELECT COUNT(*) FROM {table} WHERE itemID NOT IN "
                                    "(SELECT itemID FROM deletedItems)").fetchone()[0]
                  for table in ("items", "itemNotes", "itemAnnotations")}
        files = pdfs = excluded = 0
        for row in db.execute("""
            SELECT i.key, a.path FROM itemAttachments a JOIN items i USING(itemID)
            WHERE a.path IS NOT NULL AND a.contentType IS NOT NULL
              AND i.itemID NOT IN (SELECT itemID FROM deletedItems)
              AND (a.parentItemID IS NULL OR a.parentItemID NOT IN (SELECT itemID FROM deletedItems))
            ORDER BY i.itemID
        """):
            attachment = _resolve_attachment(source.path, row["key"], row["path"], source.linked_base)
            if not attachment or attachment.suffix.lower() not in SUPPORTED or not attachment.is_file():
                excluded += 1
                continue
            stamp(attachment)
            files += 1
            pdfs += attachment.suffix.lower() == ".pdf"
    return {"database_rows": counts, "storage": str(source.path.parent / "storage"), "files": files,
            "pdfs": pdfs, "excluded_attachments": excluded,
            "includes": "本数据库各文库的条目、摘要、笔记及批注，storage 内可用附件和明确选择的链接目录内附件。"}


def _library_preview(root, kind, base, stamp):
    from .sources import records_for

    if root.is_dir() and kind in {"mendeley", "library"}:
        files = attachment_under(root, "userfiles")
        if files and files.is_dir():
            root = files
    item = identify_source(root)
    if item.kind in {"obsidian", "logseq", "notion"} and kind == "library" and not base:
        data = item.path
        if item.kind == "notion":
            stamp(data)
            if wal := attachment_under(data.parent, data.name + "-wal"):
                stamp(wal)
            with closing(readonly_sqlite(data)) as db:
                count = db.execute("SELECT count(*) FROM block WHERE alive=1").fetchone()[0]
            return item, {"files": 1, "blocks": count, "pdfs": 0, "includes": "此 Notion 本地缓存的可读笔记块。"}
        total = pdfs = 0
        for row in folder_records(data):
            if row.path:
                stamp(row.path)
                pdfs += int(row.path.suffix.lower() == ".pdf")
            if export := row.metadata.get("export_path"):
                stamp(Path(export))
            total += 1
        if not total:
            raise ValueError("所选笔记库没有可读取的本地文件。")
        return item, {"files": total, "pdfs": pdfs, "includes": "笔记库中全部支持的本地文档、书目和附件，跳过点号开头的子目录。"}
    if item.kind not in MANAGER_KINDS | {"references", "mendeley_files"} or (
            kind != "library" and kind != item.kind and (kind, item.kind) != ("mendeley", "mendeley_files")):
        raise ValueError("请选择 EndNote .enl、Mendeley .sqlite / userfiles、Citavi 项目库或书目导出文件。")
    if item.kind == "mendeley_files" and base:
        raise ValueError("userfiles 只读取本目录内的 PDF，无需指定附件目录。")
    if root.is_file():
        stamp(root)
    if item.kind in MANAGER_KINDS:
        rows = managers.records(item.kind, root, base, stamp)
    elif item.kind == "mendeley_files":
        rows = folder_records(root, pdf_only=True)
    else:
        rows = records_for(item.kind, root, str(base) if base else None)
    count = missing = 0
    pdfs = set()
    for row in rows:
        count += 1
        if row.path and row.path not in pdfs:
            stamp(row.path)
            pdfs.add(row.path)
        missing += int(row.path is None)
    if not count:
        raise ValueError("所选资料库没有可读取的条目，请检查格式和本地文件。")
    scope = base or managers.default_base(item.kind, root)
    if item.kind == "references":
        scope = base or root.parent
    if item.kind == "mendeley_files":
        scope = root
    return SourceLocation(item.kind, root, base), {
        "pdfs": len(pdfs), "files": count, "without_pdf": missing,
        "attachment_scope": str(scope) if scope else None,
        "includes": ("本地 PDF 及其内置题名和作者，不读取云端书目与笔记。" if item.kind == "mendeley_files" else
                     "题录、摘要、可读取的笔记及附件范围内的 PDF。无 PDF 的条目不能作为原页证据。"),
    }


def preview_source(index, kind, path=None, linked_base=None):
    """Bind approval to the selected scope without parsing or indexing attachments."""
    digest = hashlib.sha256()
    checked = set()

    def stamp(file):
        info = file.stat()
        digest.update(json.dumps((str(file), info.st_ino, info.st_size, info.st_mtime_ns)).encode())
        if file not in checked and needs_content_check(file, info):
            # Only hash the explicitly selected local files. No content leaves this process.
            digest.update(digest_file(local_path(file)).encode("ascii"))
            checked.add(file)

    registered = _registered(index)
    if kind == "example":
        if path or linked_base:
            raise ValueError("示例库无需指定路径。")
        source = SourceLocation("example", index.home / "examples")
        details = {"pdfs": 20, "files": 20, "includes": "生成 20 篇虚构示例，仅供试用，不可用于研究。",
                   "example_query": EXAMPLE_QUERY}
    else:
        if not path or not Path(path).is_absolute() or linked_base and not Path(linked_base).is_absolute():
            raise ValueError("请选择所需来源的本地绝对路径。")
        root = _source_path(Path(path))
        if root == Path(root.anchor) or index.home.is_relative_to(root) or root.is_relative_to(index.home):
            raise ValueError("请单独选择文献目录，不能使用整盘或与索引目录重叠。")
        if kind == "folder" and not linked_base:
            source = SourceLocation("pdf_folder", root)
            count = 0
            for record in folder_records(root, pdf_only=True):
                stamp(record.path)
                count += 1
            if not count:
                raise ValueError("目录中没有本地可用的 PDF，请检查云端文件是否已下载。")
            details = {"pdfs": count, "files": count, "includes": "本目录及非点号开头子目录内的 PDF。"}
        elif kind in MANAGER_KINDS | {"library", "references"}:
            base = _source_path(Path(linked_base)) if linked_base else None
            if base and (not base.is_dir() or base == Path(base.anchor)
                         or index.home.is_relative_to(base) or base.is_relative_to(index.home)):
                raise ValueError("请选择独立的附件目录。")
            source, details = _library_preview(root, kind, base, stamp)
        elif kind == "zotero":
            if root.is_dir():
                root = local_path(root / "zotero.sqlite")
            if root.suffix.lower() != ".sqlite" or _sqlite_kind(root) != "zotero":
                raise ValueError("请选择 Zotero 数据目录或 zotero.sqlite。")
            base = _source_path(Path(linked_base)) if linked_base else None
            if base and (not base.is_dir() or base == Path(base.anchor)
                         or index.home.is_relative_to(base) or base.is_relative_to(index.home)):
                raise ValueError("请选择独立的附件目录。")
            source = SourceLocation("zotero", root, base)
            stamp(root)
            if wal := attachment_under(root.parent, root.name + "-wal"):
                stamp(wal)
            details = _summarize_zotero(source, stamp)
        else:
            raise ValueError("请核对资料类型和附件目录。")
    if any((row["kind"] == "example") != (kind == "example") for row in registered.values()):
        raise ValueError("为防止示例和真实文献混用，仅在空库试用示例。请先断开示例库再添加真实文献。")
    existing = registered.get(source.path)
    if existing and (existing["kind"] != source.kind or existing.get("layout_dir")
                     or existing["linked_base"] != source.result().get("linked_base")):
        raise ValueError("该路径已有不同的接入范围。请先核对已连接的资料库，不能沿用其他授权。")
    details.update(source.result(), privacy=PRIVACY, action="refresh" if existing else "connect",
                   excludes="跳过符号链接、目录联接及仅云端占位文件。暂不支持网络盘。"
                            "如路径位于同步目录，已下载内容会被索引，副本同步由操作系统管理。")
    if checked:
        details["content_check"] = "时间戳精度不足时，本机按文件内容校验变更。预览不解析附件正文，也不建库。"
    if kind != "example" and standard_models():
        details["embedding"] = "确认接入后，在本机生成检索向量。已有索引沿用原模型，只补齐本来源的缺失向量。"
    digest.update(json.dumps(details, sort_keys=True).encode())
    return source, details, digest.digest()


@dataclass(slots=True)
class _Preview:
    selection: tuple
    digest: bytes
    replay_id: str | None
    expires: float
    job: Future | None = None


def _machine_summary(home):
    """Optional, coarse device information. Never return device names or local paths."""
    import shutil
    from .semantic_setup import inspect_local_setup

    memory = free = None
    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("total", ctypes.c_uint64), ("rest", ctypes.c_uint64 * 6)]

        info = MemoryStatus()
        info.length = ctypes.sizeof(info)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            memory = round(info.total / 2**30, 1)
    try:
        root = next(p for p in (home, *home.parents) if p.is_dir())
        free = round(shutil.disk_usage(root).free / 2**30, 1)
    except (OSError, StopIteration):
        pass
    model = inspect_local_setup()
    if model["state"] == "repair":
        advice = "标准组件不完整，请重新运行安装器修复。已有关键词索引仍然可用。"
    elif model["state"] == "candidate" and standard_models():
        advice = "接入真实资料时自动在本机生成向量，之后默认结合语义和关键词检索。"
    elif model["state"] == "candidate":
        advice = "发现可复用候选。先查关键词，需要时再用原问题验证语义重搜。"
    elif model["state"] == "unknown":
        advice = "未能检查完整缓存，仍可用关键词。"
    elif model["state"] == "partial":
        advice = "只找到部分本地组件，先用关键词。需要语义检索时再确认缺少的组件。"
    else:
        advice = "未发现运行中的兼容服务或完整缓存。先用关键词，无需安装模型。"
    if free is not None and free < 1:
        advice = "索引盘可用空间不足 1 GiB，建议先释放空间再建库。"
    return {"memory_gib": memory, "index_disk_free_gib": free, "semantic": model, "advice": advice}


def _recommend(task, priority):
    if not task:
        return {"question": "你最常用文献做什么？", "field": "task",
                "options": {"lookup": "查原文和数据", "compare": "比较多篇研究", "review": "写综述",
                            "question": "先直接提问"}}
    if not priority:
        return {"question": "这次最在意什么？", "field": "priority",
                "options": {"speed": "尽快找到原文", "evidence": "核准每条证据",
                            "privacy": "尽量减少资料暴露", "default": "沿用默认设置"}}
    workflow = {
        "lookup": "先找论文，再回到原页核对数值、单位和脚注。",
        "compare": "按每篇研究的分组、方法和结果逐项对照，只补查缺项。",
        "review": "先定提纲，按节查证，逐项核对论点、引文和相反证据。",
    }[task]
    approach = {
        "speed": "本次先用关键词，证据不足再补读。",
        "evidence": "先核对原文和上下文，找不到证据就标明缺口。",
        "privacy": "只选必要资料，先确认宿主的云端处理范围。未经另行同意不查库外。",
        "default": "沿用自动检索，有需要再开启语义重搜。",
    }[priority]
    if standard_models() and priority in {"speed", "default"}:
        return {"advice": workflow + "自动使用混合检索，优先展示命中的原文。", "profile": "auto",
                "local_only": False, "applies_to": "current_task"}
    return {"advice": workflow + approach, "profile": "balanced" if priority == "speed" else "auto",
            "local_only": priority == "privacy", "applies_to": "current_task"}


class Onboarding:
    """Session-only, bounded, one-use approvals tied to a previewed selection."""

    def __init__(self, index, executor, restricted):
        self.index = index
        self.executor = executor
        self.restricted = restricted
        self.lock = Lock()
        self.replays = {}
        self.previews: dict[str, _Preview] = {}

    def manage(self):
        if self.restricted:
            raise ValueError("当前项目已限定来源。请在未限定的会话中管理资料库。")

    def empty(self):
        if self.restricted:
            return False
        if not self.index.db_path.is_file():
            return True
        with self.index.connect() as db:
            return not db.execute("SELECT 1 FROM sources LIMIT 1").fetchone()

    def guide(self, step, task=None, priority=None):
        """Stateless, optional onboarding. Never create a source, job, preference or approval."""
        if step == "skip":
            return {"step": step, "message": "已跳过引导。随时说「带我上手 EasyRAG」即可回来。"}
        if step == "question":
            return {"step": step, "question": "你现在想弄清什么？可以直接提问，也可以贴一句想核实的话。",
                    "next_step": "easyrag_search"}
        if step in ("check", "recommend"):
            result = {"step": step, **_recommend(task, priority)}
            if step == "check":
                device = result["device"] = _machine_summary(self.index.home)
                if not self.restricted and self.index.db_path.is_file():
                    coverage = self.index.status().get("embedding")
                    if coverage:
                        device["indexed_evidence"] = coverage["embedded_evidence"]
                        device["pending_evidence"] = coverage["pending_evidence"]
                        device["advice"] = "已有语义索引，优先沿用。实际可用性在重搜时验证。"
            if "field" in result:
                result["next_step"] = "easyrag_guide"
            else:
                result["next_step"] = "easyrag_search"
            return result
        if self.restricted:
            if step != "start":
                self.manage()
            return {"step": step, "question": "当前项目已限定资料范围，你想怎么开始？",
                    "options": {"question": "直接提问", "check": "检查本机并推荐配置", "skip": "暂时跳过"}}
        kinds = {row["kind"] for row in _registered(self.index).values()}
        if step == "example":
            if kinds - {"example"}:
                raise ValueError("已有真实资料库。请保留现有资料，在空库中体验示例。")
            return {"step": step, "synthetic": True, "query": EXAMPLE_QUERY, "profile": "balanced",
                    "next_step": "easyrag_search"}
        if step == "connect":
            if "example" in kinds:
                return {"step": step, "message": "请先确认是否断开示例库，再接入真实文献。",
                        "next_step": "easyrag_disconnect_source", "confirmation_required": True}
            return {"step": step, "question": "想怎么接入资料？", "privacy": PRIVACY,
                    "options": {"discover": "帮我找本机文献库和笔记库", "folder": "选择 PDF 文件夹",
                                "zotero": "接入 Zotero", "library": "选择其他文献库或笔记库", "skip": "暂时跳过"},
                    "on_discover": "easyrag_discover", "next_step": "easyrag_preview_source"}
        options = {"question": "直接提问或核实一句话",
                   "connect": "接入我的文献库" if not kinds else "接入其他资料"}
        if not kinds or kinds == {"example"}:
            options["example"] = "先用示例体验" if not kinds else "再试一次示例"
        options["check"] = "检查本机并推荐配置"
        return {"step": step, "question": "你想先解决什么问题？",
                "options": options, "can_skip": True}

    def offer(self, replay=None):
        info = {"choices": ["discover", "folder", "zotero", "library", "example"], "privacy": PRIVACY,
                "can_skip": True, "guide": "easyrag_guide",
                "next_step": "easyrag_preview_source",
                "on_discover": "easyrag_discover",
                "message": "还没接入资料。可以选择一个文件夹或文献库，也可以让我找本机资料库。确认范围后会接着查刚才的问题。"
                if replay else "可以选择一个文件夹或文献库，也可以让我找本机资料库。确认范围后再接入。"}
        if replay is not None:
            with self.lock:
                token = uuid4().hex
                if len(self.replays) >= 16:
                    self.replays.pop(next(iter(self.replays)))
                self.replays[token] = (monotonic() + 900, replay)
                info["replay_id"] = token
        return {"status": "choose_source", "onboarding": info, "documents": []}

    def _replay(self, token):
        if token is not None:
            entry = self.replays.get(token)
            if not entry or entry[0] < monotonic():
                raise ValueError("重搜请求已失效，请用原问题再次搜索。")
            return entry[1]

    def preview(self, kind, path, linked_base, replay_id):
        self.manage()
        selection = (kind, path, linked_base)
        _, details, digest = preview_source(self.index, *selection)
        with self.lock:
            self._replay(replay_id)
            for key, value in list(self.previews.items()):
                if value.expires < monotonic() and (not value.job or value.job.done()):
                    self.previews.pop(key)
            if len(self.previews) >= 16:
                raise ValueError("有过多待确认的来源，请先取消不用的预览。")
            token = uuid4().hex
            self.previews[token] = _Preview(selection, digest, replay_id, monotonic() + 900)
        return {**details, "status": "confirmation_required", "preview_id": token,
                "next_step": "easyrag_connect_source", "replay": replay_id is not None}

    def _run(self, entry, replay):
        source, details, digest = preview_source(self.index, *entry.selection)
        if digest != entry.digest:
            return {"status": "preview_changed", "next_step": "easyrag_preview_source"}
        if source.kind == "example":
            list(example_files(source.path, create=True))
        report = _connect(self.index, [source], [])
        if not report["sources"]:
            return {**report, "status": "failed"}
        summary = report["sources"][0]
        result = {**report, "status": "partial" if report["error_count"] else "ready"}
        if details.get("embedding"):
            from .semantic_setup import prepare

            try:
                vectors = prepare(self.index, sources=[summary["source"]])
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
                vectors = {"status": "unavailable", "reason": "embedding_failed", "error": str(error)[:240]}
            if vectors["status"] == "ready":
                result["embedding"] = {"status": "ready", "added": vectors.get("new_embeddings", 0)}
            else:
                result.update(status="partial", embedding=vectors,
                              warning="语义索引未完成，已保留关键词检索结果。请检查标准组件或原有索引的模型。")
        if replay:
            result["search"] = replay(summary["source"])
        return result

    def connect(self, token, confirmed):
        self.manage()
        with self.lock:
            entry = self.previews.get(token)
            if not entry or (entry.job is None and entry.expires < monotonic()):
                raise ValueError("预览已失效，请重新预览并确认来源。")
            if not entry.job:
                if not confirmed:
                    self.previews.pop(token)
                    return {"status": "cancelled"}
                if any(item.job and not item.job.done() for item in self.previews.values()):
                    return {"status": "busy"}
                replay = self._replay(entry.replay_id)
                entry.job = self.executor.submit(self._run, entry, replay)
        if not wait((entry.job,), timeout=1).done:
            return {"status": "indexing", "preview_id": token, "next_step": "easyrag_connect_source"}
        with self.lock:
            self.previews.pop(token, None)
        return entry.job.result()

    def disconnect(self, name, confirmed):
        self.manage()
        with self.lock:
            if any(item.job and not item.job.done() for item in self.previews.values()):
                return {"status": "busy"}
            found = next((row for row in _registered(self.index).values() if row["name"] == name), None)
            if not found:
                raise ValueError("找不到已连接的来源。")
            if not confirmed:
                return {"status": "confirmation_required", "source": name, "path": found["path"],
                        "message": "仅撤销接入并移除该来源索引。原件、独立稿件和历史记录保留。旧引文可能失效。"}
            self.previews.clear()
            return {"status": "disconnected", "source": name, "removed": self.index.remove_source(name)}
