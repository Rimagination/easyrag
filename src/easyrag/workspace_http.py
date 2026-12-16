"""Browser workspace served only on the local loopback address."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import hashlib
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import BoundedSemaphore
from time import monotonic, sleep
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
import webbrowser

from . import __version__, overlay
from .documents import render_pdf_preview
from .source_links import SourceLinks, metadata_doi, open_exact_pdf
from .spreadsheet import evidence_workbook
from .workspace import Workspaces
from .workspace_agent import ask


ASSETS = Path(__file__).with_name("workspace_ui")
PROJECT = re.compile(r"/api/projects/([0-9a-f]{32})(?:/(questions|settings|export\.xlsx|export\.csv|export\.md))?")
NOTE = re.compile(r"/api/questions/([0-9a-f]{32})/note")
EVIDENCE = re.compile(r"/api/questions/([0-9a-f]{32})/evidence/(\d+)/(page|pdf|open)")
PREVIEW = re.compile(r"/api/previews/([0-9a-f]{32})(?:/(save)|/evidence/(\d+)/(page|pdf|open))?")
ERROR = {"error": "找不到此页面。"}


def _workspace_key(home):
    return hashlib.sha256(os.fsencode(os.path.normcase(str(home.resolve())))).hexdigest()


def _open_source(target):
    uri = target["uri"]
    if not uri:
        raise ValueError("没有可打开的本地 PDF 或 DOI。")
    if os.name == "nt" and target["kind"] == "local":
        for program_files in (os.getenv("ProgramFiles(x86)"), os.getenv("ProgramFiles")):
            if program_files:
                edge = Path(program_files) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
                if edge.is_file():
                    subprocess.Popen([str(edge), "--new-tab", uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
    if not webbrowser.open(uri):
        raise ValueError("系统没有打开 PDF 链接。")


def ensure_reader(index):
    """Reuse the signed-in viewer across libraries, or start it for an active plugin session."""
    for port in _reader_ports():
        if not _occupied(port):
            continue
        conn = HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            conn.request("GET", "/api/reader")
            response = conn.getresponse()
            info = json.loads(response.read(300)) if response.status == 200 else {}
            if (info.get("reader") == 1 and info.get("version") == __version__
                    and re.fullmatch(r"[0-9a-f]{32}", info.get("instance") or "")
                    and overlay.matches_endpoint(port, info["instance"])):
                return
        except (OSError, ValueError, TypeError, AttributeError, HTTPException):
            pass
        finally:
            conn.close()
    workspace_origin(index, reader=True)


def _reader_ports():
    try:
        port = int(overlay.database().with_name("reader-port").read_text("ascii"))
        if 0 < port <= 65535:
            return tuple(dict.fromkeys((port, *overlay.PORTS)))
    except (OSError, ValueError):
        pass
    return overlay.PORTS


def workspace_origin(index, *, reader=False):
    """Start the loopback viewer without opening a browser, or reuse the matching instance."""
    index.home.mkdir(parents=True, exist_ok=True)
    port_file = index.home / ("evidence-reader-port" if reader else "workspace-port")
    expected = _workspace_key(index.home)
    def ready():
        try:
            port = int(port_file.read_text(encoding="ascii"))
            if not 1 <= port <= 65535:
                return None
            connection = HTTPConnection("127.0.0.1", port, timeout=.25)
            try:
                connection.request("GET", "/api/reader" if reader else "/api/ready")
                reply = connection.getresponse()
                status = json.loads(reply.read(300)) if reply.status == 200 else {}
                if (status.get("reader") == 1 and status.get("version") == __version__
                        and overlay.matches_endpoint(port, status.get("instance"))
                        if reader else status.get("workspace") == expected):
                    return f"http://127.0.0.1:{port}"
            finally:
                connection.close()
        except (HTTPException, OSError, ValueError, AttributeError):
            pass
        return None

    if origin := ready():
        return origin
    for port in ((*overlay.PORTS, 0) if reader else (8743, 0)):
        if port and _occupied(port):
            continue
        arguments = [sys.executable, "-I", "-X", "utf8", "-m", "easyrag.cli", "--home", str(index.home),
                     "workspace", "--no-open", "--port", str(port)]
        if reader:
            arguments.append("--reader")
        stream_options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        if os.name == "nt":
            flags = subprocess.CREATE_NO_WINDOW
            try:
                process = subprocess.Popen(arguments, **stream_options,
                                           creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB)
            except PermissionError:
                process = subprocess.Popen(arguments, **stream_options, creationflags=flags)
        else:
            process = subprocess.Popen(arguments, **stream_options, start_new_session=True)
        deadline = monotonic() + 6
        while monotonic() < deadline:
            if origin := ready():
                return origin
            if process.poll() is not None:
                break
            sleep(.1)
    # Another chat may have won the workspace lock and still be starting.
    deadline = monotonic() + 2
    while monotonic() < deadline:
        if origin := ready():
            return origin
        sleep(.1)
    raise RuntimeError("原文查看器没有启动。请确认资料盘已解锁，然后在 Codex 请求 EasyRAG 恢复本机引文阅读器。")


def _occupied(port):
    import socket
    with socket.socket() as probe:
        probe.settimeout(.3)
        return probe.connect_ex(("127.0.0.1", port)) == 0


class LocalHTTPServer(ThreadingHTTPServer):
    def server_bind(self):
        if os.name == "nt":
            import socket
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def _sheet(project):
    yield ["问题", "字段", "组别", "原文值", "单位", "状态", "备注", "来源", "PDF 物理页", "表", "行", "列",
           "原文", "来源位置", "文件 SHA-256"]
    for query in reversed(project["questions"]):
        if query["state"] != "done":
            continue
        for entry in query["outcome"]["findings"]:
            proof = entry["proof"] or {}
            yield [query["question"], *[entry[key] for key in ("field", "group", "value", "unit", "status", "note")],
                   *[proof.get(key) for key in ("title", "physical_page", "table", "row", "column", "quote",
                                               "uri", "file_sha256")]]


def _export(project, extension):
    if extension == "xlsx":
        return evidence_workbook(_sheet(project)), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    if extension == "csv":
        buffer = StringIO(newline="")
        writer = csv.writer(buffer)
        for row in _sheet(project):
            writer.writerow([_spreadsheet_value(item) for item in row])
        return buffer.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8"
    rows = list(_sheet(project))
    lines = [f"# {project['name']}", "", "## 问题与回答", ""]
    for question in reversed(project["questions"]):
        if question["state"] == "done":
            lines.extend([f"### {question['question']}", "", question["outcome"]["summary"], ""])
            if question["note"]:
                lines.extend([question["note"], ""])
    lines.extend(["## 证据表", ""])
    included = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13]
    lines.append(_markdown_row(rows[0][i] for i in included))
    lines.append(_markdown_row(["---"] * len(included)))
    for row in rows[1:]:
        lines.append(_markdown_row(f"[原件](<{row[i]}>)" if i == 13 and row[i] else row[i] for i in included))
    return ("\n".join(lines) + "\n").encode("utf-8"), "text/markdown; charset=utf-8"


def _spreadsheet_value(value):
    if isinstance(value, str) and (value.startswith(("\t", "\r", "\n"))
                                   or value.lstrip().startswith(("=", "+", "-", "@"))):
        if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?", value):
            return "'" + value
    return value


def _markdown_row(values):
    return "| " + " | ".join(str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")
                              for value in values) + " |"


@contextmanager
def _single_workspace(home, name="workspace"):
    with (home / f"{name}.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("这个资料库的工作台已打开。") from error
        yield


def serve(index, port=8743, *, open_browser=True, reader=False):
    instance = uuid4().hex if reader else None
    service = "evidence-reader" if reader else "workspace"
    # Keep signed-in viewers read-only. The legacy project regression launcher
    # explicitly opts in to the full workspace for older /?preview= links.
    reader_only = reader and os.getenv("EASYRAG_READER_LEGACY_WORKSPACE") != "1"
    if reader and port and _occupied(port):
        port = next((p for p in overlay.PORTS if not _occupied(p)), 0)
    store = None if reader_only else Workspaces(index)
    slots = BoundedSemaphore(2)

    def answer(project, request_id, question):
        try:
            outcome = ask(index, project, question)
            store.finish(request_id, outcome)
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as error:
            store.finish(request_id, {"error": str(error)}, "failed")
        finally:
            slots.release()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(15)

        def write_headers(self, status, kind, count, **extra):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(count))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; img-src 'self' blob:; object-src 'none'; frame-ancestors 'none'")
            for key, value in extra.items():
                self.send_header(key, value)
            self.end_headers()

        def reply(self, payload, status=200, kind="application/json; charset=utf-8", **extra):
            raw = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
            self.write_headers(status, kind, len(raw), **extra)
            self.wfile.write(raw)

        def valid_host(self):
            return self.headers.get_all("Host") == [f"127.0.0.1:{self.server.server_port}"]

        def blob(self, row, action, query):
            if action == "open":
                return self.reply(ERROR, 404)
            proof = row["proof"]
            if not proof or not proof.get("physical_page") or not proof.get("file_sha256"):
                raise KeyError("该字段没有可回读的原 PDF。")
            if action == "page":
                view = query.get("view")
                bbox = proof.get("bbox") if view == ["crop"] else None
                target = None
                if view == ["marked"]:
                    target = {"bbox": proof.get("bbox"), "value": row["value"],
                              "quote": "" if proof.get("table") else (proof.get("quote") or "")}
                with open_exact_pdf(index, proof, current_source=True) as (_, handle, before):
                    picture, top = render_pdf_preview(handle, proof["physical_page"], 160, bbox, target=target,
                                                      native_table=proof.get("native_table", False))
                    after = os.fstat(handle.fileno())
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise ValueError("PDF 在读取时发生变更。")
                headers = {"X-EasyRAG-Highlight-Top": f"{top:.6f}"} if top is not None else {}
                self.reply(picture, kind="image/png", **headers)
            else:
                with open_exact_pdf(index, proof, current_source=True) as (_, handle, stat):
                    self.write_headers(200, "application/pdf", stat.st_size, **{"Content-Disposition": "inline"})
                    shutil.copyfileobj(handle, self.wfile)

        def open_original(self, row):
            proof = row["proof"]
            if not proof:
                raise KeyError("该字段没有已记录的文献来源。")
            if proof.get("file_sha256") and proof.get("physical_page"):
                with open_exact_pdf(index, proof, current_source=True) as (path, _, _):
                    page = proof["physical_page"]
                    target = {"kind": "local", "physical_page": page, "uri": f"{path.as_uri()}#page={page}"}
                _open_source(target)
                return self.reply({"opened": target["kind"], "physical_page": page})
            doi = proof.get("doi")
            if not doi and proof.get("document_id"):
                try:
                    doi = metadata_doi(index.document(proof["document_id"])["metadata"])
                except (ValueError, FileNotFoundError):
                    pass
            target = SourceLinks(index, [proof["source"]] if proof.get("document_id") else []).resolve(proof, doi or "")
            _open_source(target)
            return self.reply({"opened": target["kind"], "physical_page": target["physical_page"]})

        def marked_page(self, match, headers):
            from .index import Index

            record = overlay.load(match[1])
            items = record["items"]
            if not match[2]:
                return self.reply(overlay.standalone(), kind="text/html; charset=utf-8")
            item = items[int(match[2])]
            source = Index(record["home"])
            if match[3] == "pdf":
                with open_exact_pdf(source, item, current_source=True) as (_, handle, stat):
                    self.write_headers(200, "application/pdf", stat.st_size, **{"Content-Disposition": "inline"})
                    shutil.copyfileobj(handle, self.wfile)
                return
            layer = {"item": item}
            with open_exact_pdf(source, item, current_source=True) as (_, handle, before):
                image, _ = render_pdf_preview(handle, item["physical_page"], 160, layer=layer)
                after = os.fstat(handle.fileno())
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError("读取期间原件已改变。")
            marks = {"key": layer["key"], "context": layer["context"]}
            return self.reply(image, kind="image/png", **headers,
                              **{"X-Evidence": json.dumps(marks, separators=(",", ":"))})

        def do_GET(self):
            if not self.valid_host():
                return self.reply(ERROR, 403)
            headers = {}
            try:
                url = urlsplit(self.path)
                marker = overlay.MARK.fullmatch(url.path)
                origins = self.headers.get_all("Origin", [])
                local_origin = [f"http://127.0.0.1:{self.server.server_port}"]
                # Local HTML has an opaque Origin. Restrict it to discovery or
                # a page addressed by an unguessable per-citation capability.
                discover = url.path == "/api/reader"
                opaque = origins == ["null"] and (discover or (marker and marker[3] == "page"))
                if not opaque and ((origins and origins != local_origin)
                                   or (self.headers.get("Sec-Fetch-Site") == "cross-site"
                                       and self.headers.get("Sec-Fetch-Mode") != "navigate")):
                    return self.reply(ERROR, 403)
                if discover or (marker and marker[3] == "page"):
                    if opaque:
                        headers = {"Access-Control-Allow-Origin": "null",
                                   "Access-Control-Expose-Headers": "X-Evidence"}
                    if url.path == "/api/reader":
                        return self.reply({"reader": int(reader), "version": __version__, "instance": instance}, **headers)
                if marker:
                    return self.marked_page(marker, headers)
                if url.path in {"/evidence.js", "/evidence.css"}:
                    kind = "text/javascript" if url.path.endswith(".js") else "text/css"
                    return self.reply((ASSETS / url.path[1:]).read_bytes(), kind=kind + "; charset=utf-8")
                if (meta := re.fullmatch(r"/api/marks/([0-9a-f]{32})", url.path)):
                    items = overlay.load(meta[1])["items"]
                    return self.reply([{"page": item["physical_page"], "field": item["field"],
                                        "title": item["title"],
                                        **({"cell_hint": item["cell_hint"]} if item.get("cell_hint") else {})}
                                       for item in items])
                if url.path == "/api/ready":
                    return self.reply({"workspace": _workspace_key(index.home), "version": __version__,
                                       "reader_only": reader_only})
                if reader_only:
                    return self.reply(ERROR, 404)
                assets = {"/": ("index.html", "text/html"), "/workspace.css": ("workspace.css", "text/css"),
                          "/workspace.js": ("workspace.js", "text/javascript")}
                if url.path in assets:
                    name, kind = assets[url.path]
                    return self.reply((ASSETS / name).read_bytes(), kind=kind + "; charset=utf-8")
                if url.path == "/api/projects":
                    return self.reply({"projects": store.projects(), "sources": store.source_names()})
                if match := PROJECT.fullmatch(url.path):
                    project_id, action = match.groups()
                    if action is None:
                        return self.reply(store.project(project_id))
                    if action in {"export.md", "export.xlsx", "export.csv"}:
                        data, kind = _export(store.project(project_id), action.split(".")[1])
                        return self.reply(data, kind=kind, **{"Content-Disposition": f'attachment; filename="{action}"'})
                if match := EVIDENCE.fullmatch(url.path):
                    request, position, action = match.groups()
                    return self.blob(store.findings(request)[int(position)], action, parse_qs(url.query))
                if match := PREVIEW.fullmatch(url.path):
                    request, save, position, action = match.groups()
                    if save:
                        return self.reply(ERROR, 404)
                    preview = store.preview(request)
                    if action:
                        row = preview["outcome"]["findings"][int(position)]
                        if row["status"] != "已定位":
                            raise KeyError("这条引用还没有核实。")
                        return self.blob(row, action, parse_qs(url.query))
                    return self.reply(preview)
                self.reply(ERROR, 404)
            except (KeyError, IndexError) as error:
                self.reply({"error": str(error) or "找不到证据。"}, 404, **headers)
            except ValueError as error:
                self.reply({"error": str(error)}, 409, **headers)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            except FileNotFoundError as error:
                self.reply({"error": str(error)}, 404, **headers)
            except OSError:
                self.reply({"error": "原文件暂不可读。"}, 404, **headers)

        def do_POST(self):
            if (reader_only or not self.valid_host()
                    or self.headers.get_all("Origin") != [f"http://127.0.0.1:{self.server.server_port}"]
                    or self.headers.get_content_type() != "application/json"):
                return self.reply({"error": "仅接受工作台页面提交的请求。"}, 403)
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 1 <= length <= 60000:
                    raise ValueError("请求为空或内容过长。")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("请求格式无效。")
                if self.path == "/api/projects":
                    return self.reply({"id": store.create(data.get("name"), data.get("sources", []))}, 201)
                if (match := EVIDENCE.fullmatch(self.path)) and match[3] == "open":
                    return self.open_original(store.findings(match[1])[int(match[2])])
                if (match := PREVIEW.fullmatch(self.path)) and match[4] == "open":
                    row = store.preview(match[1])["outcome"]["findings"][int(match[3])]
                    if row["status"] != "已定位":
                        raise KeyError("这条引用还没有核实。")
                    return self.open_original(row)
                if (match := PREVIEW.fullmatch(self.path)) and match[2] == "save":
                    project = store.archive_preview(match[1], project_id=data.get("project_id"), name=data.get("name"))
                    return self.reply({"project_id": project, "question_id": match[1]})
                if match := NOTE.fullmatch(self.path):
                    store.save_note(match[1], data.get("note"))
                    return self.reply({"saved": True})
                match = PROJECT.fullmatch(self.path)
                if match and match[2] == "settings":
                    store.set_scope(match[1], data.get("sources", []))
                    return self.reply({"saved": True})
                if not match or match[2] != "questions":
                    return self.reply(ERROR, 404)
                project = store.project(match[1])
                question = data.get("question")
                if not slots.acquire(blocking=False):
                    return self.reply({"error": "已有两道问题在核验，稍后可以再问。"}, 429)
                try:
                    request_id = store.begin(project["id"], question)
                    executor.submit(answer, project, request_id, question.strip())
                except BaseException:
                    slots.release()
                    raise
                return self.reply({"id": request_id}, 202)
            except (KeyError, IndexError) as error:
                self.reply({"error": str(error)}, 404)
            except (ValueError, UnicodeError) as error:
                self.reply({"error": str(error)}, 400)
            except FileNotFoundError as error:
                self.reply({"error": str(error)}, 404)
            except OSError:
                self.reply({"error": "原 PDF 暂时无法打开。"}, 409)

    with _single_workspace(index.home, service), ThreadPoolExecutor(max_workers=2) as executor:
        if store:
            with store.connect() as db:
                db.execute("UPDATE questions SET state='failed', finished=strftime('%s','now'), outcome=? WHERE state='running'",
                           (json.dumps({"error": "上次核验中断，问题已保留。可以重新提问。"}, ensure_ascii=False),))
        with LocalHTTPServer(("127.0.0.1", port), Handler) as app:
            if reader:
                overlay.publish_reader(app.server_port, instance)
            url = f"http://127.0.0.1:{app.server_port}/"
            port_file = index.home / f"{service}-port"
            session = index.home / f"{service}.session"
            nonce = uuid4().hex
            session.write_text(nonce, encoding="ascii")
            pending = index.home / f".workspace-port-{uuid4().hex}"
            pending.write_text(str(app.server_port), encoding="ascii")
            pending.replace(port_file)
            print(f"EasyRAG 工作台 {url}", flush=True)
            if open_browser and not reader_only:
                webbrowser.open(url)
            # Shutdown requires local file access, never a browser or a PID.
            stop_file = index.home / f".stop-{nonce}"
            try:
                app.timeout = .5
                while not stop_file.is_file():
                    app.handle_request()
            except KeyboardInterrupt:
                pass
            finally:
                stop_file.unlink(missing_ok=True)
                session.unlink(missing_ok=True)
                port_file.unlink(missing_ok=True)
