"""Offline, opt-in library snapshots and reversible removal of EasyRAG-owned data."""
import argparse
from contextlib import closing, ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
from time import monotonic, sleep

from . import __version__, overlay
from .index import default_home, digest_file, Index
from .sources import local_path, readonly_sqlite
from .table_index import table_index_path
from .workspace_http import _single_workspace, workspace_origin
from .writing import preference_file

SERVICES = ("evidence-reader", "workspace")
SCHEMAS = {
    "index.sqlite": {"sources", "documents", "evidence", "evidence_fts"},
    "research.sqlite": {"questions", "projects"},
    "table-index.sqlite3": {"table_documents", "table_grids"},
    "writing.sqlite": {"preferences"},
}
DRAFT = re.compile(
    r"evidence-tables/(?:(?:review-plans/)?[0-9a-f]{32}\.json"
    r"|evidence-[a-f0-9]{8}-[a-f0-9]{8}\.xlsx"
    r"|review-[a-f0-9]{32}/[1-9]\d*/(?:review\.(?:md|html|docx)|review-links\.md|draft\.json|citations\.json|markdown\.sha256))"
)
EXAMPLE = re.compile(r"examples/example-(0[1-9]|1[0-9]|20)\.pdf")


def running(home, service):
    if not (home / f"{service}.lock").exists():
        return False
    try:
        with _single_workspace(home, service):
            return False
    except ValueError:
        return True


def stop(home, reader_only=False):
    for name in SERVICES[:1] if reader_only else SERVICES:
        if running(home, name):
            session = home / f"{name}.session"
            if not session.exists() or not re.fullmatch(r"[0-9a-f]{32}", token := session.read_text("ascii")):
                raise ValueError("旧版进程无法安全停止，请先正常退出。")
            (home / f".stop-{token}").touch(exist_ok=False)
            deadline = monotonic() + 10
            while running(home, name):
                if monotonic() >= deadline:
                    raise ValueError("阅读器仍有任务，未强制退出。")
                sleep(.1)
    return {"stopped": True, "reader_only": reader_only}


def _target(home, name):
    if name == "table-index.sqlite3":
        return table_index_path(home)
    if name == "writing.sqlite":
        return preference_file().absolute()
    if name in SCHEMAS or DRAFT.fullmatch(name) or EXAMPLE.fullmatch(name):
        return home / name
    raise ValueError("备份中的文件不在允许清单中。")


def _check_file(path):
    info = local_path(path).stat()
    if info.st_nlink != 1 or not path.is_file():
        raise ValueError("不处理硬链接或目录。")
    return info.st_size, info.st_mtime_ns, info.st_ino


def _check_db(path, name, *, prepare=False):
    # Do not move a database underneath an active writer or leave a WAL behind.
    sidecars = [Path(str(path) + suffix) for suffix in ("-wal", "-shm", "-journal")]
    if prepare and sidecars[0].exists():
        # A read-only search can leave an empty WAL even after normal exit.
        # Have SQLite reconcile its own files. Never unlink journal files.
        for sidecar in sidecars:
            if sidecar.exists():
                _check_file(sidecar)
        with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=1)) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not SCHEMAS[name] <= tables or db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                raise ValueError(f"{name} 有活动会话或不是指定的数据库。")
    if any(p.exists() for p in sidecars):
        raise ValueError(f"{name} 有活动或未合并的日志。请正常关闭 EasyRAG，必要时先用原版本恢复索引。")
    with closing(sqlite3.connect(path.as_uri() + "?immutable=1", uri=True)) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not SCHEMAS[name] <= tables or db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"{name} 未通过结构或完整性检查。")


def _viewer_log(home):
    # Only the standard installation's log, explicitly bound to this home.
    # Custom launcher directories must be inspected by their owner.
    if not (appdata := os.getenv("LOCALAPPDATA")):
        return None
    folder = Path(appdata) / "EasyRAG/workspace-startup"
    config = folder / "viewer.json"
    log = folder / "viewer.log"
    if not log.exists() or not config.exists():
        return None
    data = json.loads(local_path(config).read_text("utf-8-sig"))
    if Path(data["environment"]["EASYRAG_HOME"]) == home and (folder / "workspace_startup.pyw").is_file():
        return log


def _known(home, preferences, logs):
    if logs and (log := _viewer_log(home)):
        yield "viewer.log", log
    for name in SCHEMAS:
        if name == "writing.sqlite" and not preferences:
            continue
        if (path := _target(home, name)).exists():
            yield name, path
    tables = home / "evidence-tables"
    if tables.exists():
        for folder, subdirs, files in os.walk(local_path(tables)):
            for part in subdirs:
                local_path(Path(folder) / part)
            for file in files:
                path = Path(folder) / file
                if DRAFT.fullmatch(name := path.relative_to(home).as_posix()):
                    yield name, path
    from .onboarding import example_pdf
    for i in range(1, 21):
        name = f"examples/example-{i:02}.pdf"
        path = home / name
        if path.exists() and _check_file(path)[0] < 65536 and path.read_bytes() == example_pdf(i):
            yield name, path


def _marks(home):
    if not overlay.database().exists():
        return {}
    with closing(readonly_sqlite(overlay.database())) as db:
        return {row["id"]: row["data"] for row in db.execute("SELECT id, data FROM marks")
                if Path(json.loads(row["data"])["home"]) == home}


def _copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    local_path(target.parent)
    with source.open("rb") as src, target.open("xb") as out:
        shutil.copyfileobj(src, out)
        out.flush()
        os.fsync(out.fileno())


def snapshot(home, folder, *, clear=False, history=False, preferences=False, logs=False):
    # Index and overlay.bind store the long path even if Windows supplied an 8.3 alias.
    canonical_home = local_path(home).resolve(strict=True)
    parent = local_path(folder.parent).resolve(strict=True)
    if parent.is_relative_to(canonical_home) or folder.exists():
        raise ValueError("请选择资料库以外的全新备份目录。")
    with ExitStack() as stack:
        for name in SERVICES:
            stack.enter_context(_single_workspace(home, name))
        files = dict(_known(home, preferences, logs))
        if "index.sqlite" not in files:
            raise ValueError("未找到 EasyRAG 索引。")
        marks = _marks(canonical_home)
        for token in marks:
            overlay._entry_path(token)
        if marks:
            _check_file(overlay.database())
        for name, path in files.items():
            if name in SCHEMAS:
                _check_file(path)
                _check_db(path, name, prepare=True)
        state = {name: _check_file(path) for name, path in files.items()}
        folder.mkdir(mode=0o700)
        hashes = {}
        for name, path in files.items():
            dest = folder / name
            _copy(path, dest)
            hashes[name] = digest_file(dest)
            if digest_file(path) != hashes[name]:
                raise ValueError("备份校验失败。未清理任何文件。")
        if any(_check_file(path) != state[name] for name, path in files.items()):
            raise ValueError("备份期间资料有变动，请关闭其余会话再试。")
        manifest = {"format": 1, "version": __version__, "home": str(canonical_home), "files": hashes, "marks": marks,
                    "marks_sha256": hashlib.sha256(json.dumps(marks, sort_keys=True).encode()).hexdigest()}
        with (folder / "snapshot.json").open("x", encoding="utf-8") as out:
            json.dump(manifest, out, ensure_ascii=False)
            out.flush()
            os.fsync(out.fileno())
        removed = []
        if clear:
            # Only verified and recoverable files. Retain manuscripts by default.
            for name in sorted(files, key=lambda n: n == "index.sqlite"):
                if not history and (name == "research.sqlite" or DRAFT.fullmatch(name)):
                    continue
                path = files[name]
                if _check_file(path) != state[name]:
                    raise ValueError("文件有变动，已停止清理。备份仍保留。")
                if name in SCHEMAS:
                    _check_db(path, name)
                path.unlink()
                removed.append(name)
            if marks:
                with closing(sqlite3.connect(overlay.database())) as db, db:
                    for token, data in marks.items():
                        if db.execute("DELETE FROM marks WHERE id=? AND data=?", (token, data)).rowcount:
                            path = overlay._entry_path(token)
                            if path.exists() and _check_file(path)[0] == len(overlay.ENTRY) and path.read_bytes() == overlay.ENTRY:
                                path.unlink()
        return {"snapshot": str(folder), "files": len(files), "marks": len(marks), "removed": len(removed),
                "sensitive": True, "archive_cache_retained": (home / "archives").exists(),
                "viewer_log_archived": "viewer.log" in files,
                "history_retained": not (clear and history), "preferences_retained": not (clear and preferences)}


def restore(home, folder, *, preferences=False):
    manifest_path = local_path(folder / "snapshot.json")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    if manifest["format"] != 1 or "index.sqlite" not in manifest["files"]:
        raise ValueError("备份格式无效。")
    if hashlib.sha256(json.dumps(manifest["marks"], sort_keys=True).encode()).hexdigest() != manifest["marks_sha256"]:
        raise ValueError("备份引文校验失败。")
    previous = Path(manifest["home"])
    home.mkdir(parents=True, exist_ok=True)
    home = local_path(home).resolve(strict=True)
    with ExitStack() as stack:
        for name in SERVICES:
            stack.enter_context(_single_workspace(home, name))
        pending = {}
        for name, expected in manifest["files"].items():
            if name == "viewer.log" or (name == "writing.sqlite" and not preferences):
                continue
            dest = _target(home, name)
            source = folder / name
            _check_file(source)
            if digest_file(source) != expected:
                raise ValueError("备份校验失败，未恢复。")
            if name in SCHEMAS:
                _check_db(source, name)
            if dest.exists():
                _check_file(dest)
                if digest_file(dest) != expected:
                    raise ValueError(f"目标已有不同内容，未覆盖 {name}。")
            else:
                pending[name] = dest
        marks = manifest["marks"]
        if marks:
            db_path = overlay.database()
            db_path.parent.mkdir(parents=True, exist_ok=True)
            local_path(db_path.parent)
            if db_path.exists():
                _check_file(db_path)
            db = stack.enter_context(closing(sqlite3.connect(db_path)))
            stack.enter_context(db)
            db.execute("CREATE TABLE IF NOT EXISTS marks (id TEXT PRIMARY KEY, fingerprint TEXT UNIQUE, data TEXT)")
            for token, raw in marks.items():
                entry = overlay._entry_path(token)
                if entry.exists() and (_check_file(entry)[0] != len(overlay.ENTRY) or entry.read_bytes() != overlay.ENTRY):
                    raise ValueError("引文目标已有其他文件。")
                record = json.loads(raw)
                if Path(record["home"]) != previous or not record["items"]:
                    raise ValueError("备份引文不属于原库。")
                data = json.dumps({**record, "home": str(home)}, ensure_ascii=False, sort_keys=True)
                row = db.execute("SELECT data FROM marks WHERE id=?", (token,)).fetchone()
                if row and row[0] != data:
                    raise ValueError("该标记仍绑定其他库。请先撤销原库或在独立配置目录中恢复。")
                if not row:
                    db.execute("INSERT INTO marks VALUES (?,?,?)", (token, hashlib.sha256(data.encode()).hexdigest(), data))
        for name, dest in sorted(pending.items(), key=lambda pair: pair[0] == "index.sqlite"):
            _copy(folder / name, dest)
            if digest_file(dest) != manifest["files"][name]:
                raise ValueError("写入目标后校验失败。原始备份仍保留。")
        if previous != home and "index.sqlite" in pending:
            with closing(sqlite3.connect(home / "index.sqlite")) as db, db:
                db.execute("UPDATE sources SET path=? WHERE kind='example'", (str(home / "examples"),))
                for row_id, path in db.execute("SELECT id, path FROM documents WHERE source IN "
                                                "(SELECT name FROM sources WHERE kind='example')").fetchall():
                    new = home / "examples" / Path(path).name
                    db.execute("UPDATE documents SET path=?, uri=? WHERE id=?", (str(new), new.as_uri(), row_id))
        for token in marks:
            overlay.reader_url(token)
        return {"restored": len(pending), "marks": len(marks), "refresh_moved_sources": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description="EasyRAG 本地数据管理。仅使用自己生成并保管的备份。")
    parser.add_argument("--home", type=Path, default=default_home())
    actions = parser.add_subparsers(dest="command", required=True)
    actions.add_parser("status")
    actions.add_parser("start")
    actions.add_parser("stop").add_argument("--reader-only", action="store_true")
    for verb in ("backup", "restore", "clear"):
        command = actions.add_parser(verb)
        command.add_argument("folder", type=Path)
        command.add_argument("--include-preferences", action="store_true", help="包含所有资料库共用的本机写作偏好")
        if verb != "restore":
            command.add_argument("--include-logs", action="store_true", help="归档默认安装路径下本库的阅读器日志，不回写日志")
        if verb == "clear":
            command.add_argument("--confirm", choices=["CLEAR"], required=True)
            command.add_argument("--include-history", action="store_true", help="同时移出课题、笔记、摘录和历史稿件")
    args = parser.parse_args(argv)
    home = args.home.expanduser().absolute()
    try:
        if home.exists():
            home = local_path(home).resolve(strict=True)
        if args.command == "status":
            result = {"version": __version__, "indexed": (home / "index.sqlite").exists(),
                      "services": {k: running(home, k) for k in SERVICES},
                      "data_files": [n for n in SCHEMAS if _target(home, n).exists()], "marks": len(_marks(home))}
        elif args.command == "stop":
            result = stop(home, args.reader_only)
        elif args.command == "start":
            if not (home / "index.sqlite").is_file():
                raise ValueError("请先连接资料库，或解锁资料盘。")
            result = {"reader": workspace_origin(Index(home), reader=True)}
        elif args.command == "restore":
            result = restore(home, args.folder.expanduser().absolute(), preferences=args.include_preferences)
        else:
            result = snapshot(home, args.folder.expanduser().absolute(), clear=args.command == "clear",
                              history=getattr(args, "include_history", False), preferences=args.include_preferences,
                              logs=args.include_logs)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except (OSError, sqlite3.Error, ValueError, RuntimeError, TypeError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
