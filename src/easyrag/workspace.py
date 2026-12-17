"""Saved research questions and source-checked findings for the local workspace."""

from contextlib import closing, contextmanager
import json
from pathlib import Path
import re
import sqlite3
from time import time
from uuid import uuid4

from .documents import is_native_text_location
from .evidence_state import cell_id, refresh_saved, work_id
from .measurements import cell_value, measurement_issue, quote_contains

PREVIEW_AGE = 30 * 86400


class Workspaces:
    def __init__(self, index):
        self.index = index
        self.path = index.home / "research.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, scope TEXT NOT NULL, created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS questions (
                    id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
                    question TEXT NOT NULL, created REAL NOT NULL, state TEXT NOT NULL,
                    finished REAL, outcome TEXT, note TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS project_questions ON questions(project_id, created);
                CREATE TABLE IF NOT EXISTS answer_previews (
                    id TEXT PRIMARY KEY, question TEXT NOT NULL, created REAL NOT NULL, outcome TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evidence_checks (
                    id TEXT PRIMARY KEY, revision INTEGER NOT NULL, payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS knowledge_links (
                    unit_id TEXT NOT NULL, claim TEXT NOT NULL, origin TEXT NOT NULL,
                    origin_id TEXT NOT NULL, row_number INTEGER NOT NULL,
                    relationship TEXT NOT NULL, rationale TEXT NOT NULL,
                    PRIMARY KEY (unit_id, origin, origin_id, row_number)
                );
            """)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            yield db

    def projects(self):
        with self.connect() as db:
            return [{**dict(row), "scope": json.loads(row["scope"])} for row in db.execute("""
                SELECT p.*, (SELECT COUNT(*) FROM questions q WHERE q.project_id=p.id) AS question_count
                FROM projects p ORDER BY created DESC
            """)]

    def source_names(self):
        if not self.index.db_path.exists():
            return []
        with self.index.connect() as db:
            return [row["name"] for row in db.execute("SELECT name FROM sources ORDER BY name")]

    def create(self, name, scope):
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100:
            raise ValueError("请输入 1–100 字的课题名称。")
        encoded_scope = self.encode_scope(scope)
        project_id = uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO projects VALUES (?, ?, ?, ?)",
                       (project_id, name.strip(), encoded_scope, time()))
        return project_id

    def encode_scope(self, scope):
        if (not isinstance(scope, list) or not all(isinstance(source, str) for source in scope)
                or not set(scope) <= set(self.source_names())):
            raise ValueError("请选择已接入 EasyRAG 的资料来源。")
        return json.dumps(list(dict.fromkeys(scope)))

    def set_scope(self, project_id, scope):
        with self.connect() as db:
            changed = db.execute("UPDATE projects SET scope=? WHERE id=?", (self.encode_scope(scope), project_id))
            if not changed.rowcount:
                raise KeyError("找不到此课题。")

    def save_note(self, request_id, note):
        if not isinstance(note, str) or len(note) > 12000:
            raise ValueError("笔记最多 12,000 字。")
        with self.connect() as db:
            changed = db.execute("UPDATE questions SET note=? WHERE id=? AND state='done'", (note, request_id))
            if not changed.rowcount:
                raise KeyError("找不到此条已保存的回答。")

    def project(self, project_id):
        with self.connect() as db:
            project = db.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
            if project is None:
                raise KeyError("找不到此课题。")
            rows = db.execute("SELECT * FROM questions WHERE project_id=? ORDER BY created DESC", (project_id,))
            versions = {}
            questions = [{**dict(row), "outcome": refresh_saved(self.index, json.loads(row["outcome"]), versions=versions)
                          if row["outcome"] else None}
                         for row in rows]
        return {**dict(project), "scope": json.loads(project["scope"]), "questions": questions}

    def begin(self, project_id, question):
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 3000:
            raise ValueError("请输入 1–3000 字的研究问题。")
        request_id = uuid4().hex
        with self.connect() as db:
            if not db.execute("SELECT 1 FROM projects WHERE id=?", (project_id,)).fetchone():
                raise KeyError("找不到此课题。")
            db.execute("INSERT INTO questions (id,project_id,question,created,state) VALUES (?,?,?,?,?)",
                       (request_id, project_id, question.strip(), time(), "running"))
        return request_id

    def finish(self, request_id, outcome, state="done"):
        with self.connect() as db:
            db.execute("UPDATE questions SET state=?, finished=?, outcome=? WHERE id=? AND state='running'",
                       (state, time(), json.dumps(outcome, ensure_ascii=False), request_id))

    def findings(self, request_id):
        with self.connect() as db:
            row = db.execute("SELECT outcome FROM questions WHERE id=? AND state='done'", (request_id,)).fetchone()
            if row is None:
                raise KeyError("找不到此条已保存的证据。")
            return json.loads(row["outcome"])["findings"]

    def make_preview(self, question, outcome):
        preview_id = uuid4().hex
        now = time()
        with self.connect() as db:
            db.execute("DELETE FROM answer_previews WHERE created < ?", (now - PREVIEW_AGE,))
            db.execute("INSERT INTO answer_previews VALUES (?, ?, ?, ?)",
                       (preview_id, question, now, json.dumps(outcome, ensure_ascii=False)))
        return preview_id

    def _preview_row(self, db, preview_id):
        saved = db.execute("SELECT * FROM questions WHERE id=? AND state='done'", (preview_id,)).fetchone()
        if saved is not None:
            return saved
        row = db.execute("SELECT * FROM answer_previews WHERE id=? AND created>=?",
                         (preview_id, time() - PREVIEW_AGE)).fetchone()
        if row is None:
            raise KeyError("这条临时引用已过期或找不到。")
        return row

    def preview(self, preview_id):
        with self.connect() as db:
            row = dict(self._preview_row(db, preview_id))
            return {**row, "outcome": refresh_saved(self.index, json.loads(row["outcome"]))}

    def archive_preview(self, preview_id, *, project_id=None, name=None):
        if project_id is not None and (not isinstance(project_id, str) or not re.fullmatch(r"[0-9a-f]{32}", project_id)):
            raise ValueError("课题编号无效。")
        if project_id is None:
            if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100:
                raise ValueError("请输入 1–100 字的课题名称。")
            name = name.strip()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = dict(self._preview_row(db, preview_id))
            if row.get("project_id"):
                saved_id = row["project_id"]
                if project_id and saved_id != project_id:
                    raise ValueError("这条回答已保存到另一个课题。")
                if name and db.execute("SELECT name FROM projects WHERE id=?", (saved_id,)).fetchone()["name"] != name:
                    raise ValueError("这条回答已保存到另一个课题。")
                return saved_id
            if project_id:
                project = db.execute("SELECT id FROM projects WHERE id=?", (project_id,)).fetchone()
                if project is None:
                    raise KeyError("找不到此课题。")
            else:
                matches = db.execute("SELECT id FROM projects WHERE name=?", (name,)).fetchall()
                if len(matches) > 1:
                    raise ValueError("有同名课题，请在引用页选择要保存到的课题。")
                project_id = matches[0]["id"] if matches else uuid4().hex
                if not matches:
                    scope = json.loads(row["outcome"]).get("scope", [])
                    db.execute("INSERT INTO projects VALUES (?, ?, ?, ?)",
                               (project_id, name, json.dumps(scope, ensure_ascii=False), time()))
            db.execute("""INSERT INTO questions (id,project_id,question,created,state,finished,outcome)
                          VALUES (?,?,?,?, 'done', ?,?)""",
                       (preview_id, project_id, row["question"], row["created"], time(), row["outcome"]))
            db.execute("DELETE FROM answer_previews WHERE id=?", (preview_id,))
            return project_id


def _answer_parts(summary, findings):
    parts = []
    for offset, part in enumerate(re.split(r"\[\[([0-9]{1,9})\]\]", summary)):
        if offset % 2 == 0:
            if part:
                parts.append(part)
            continue
        position = int(part) - 1
        if 0 <= position < len(findings):
            row = findings[position]
            proof = row["proof"] or {}
            if row["status"] == "已定位" and proof.get("physical_page") and proof.get("file_sha256"):
                parts.append(position)
                continue
        parts.append("（待核）")
    return parts


def check_findings(index, scope, response, *, max_findings=24):
    """Re-read every source independently of the Agent's proposed answer."""
    papers, targets, pages = {}, {}, {}
    findings = []
    items = response["findings"][:max_findings]
    for item in items:
        ref = item["reference"]
        if ref and ref["kind"] == "cell":
            key = ref["document_id"], ref["page"]
            targets.setdefault(key, []).append((ref["page"], ref["table"], ref["row"], ref["column"]))
    for item in items:
        ref = item["reference"]
        row = {key: item[key] for key in ("field", "group", "unit", "note")}
        row.update(status="待核", value="", proof=None, evidence_state="candidate")
        findings.append(row)
        if ref is None:
            continue
        try:
            if ref["kind"] == "cell":
                doc_id = ref["document_id"]
                if doc_id not in papers:
                    papers[doc_id] = index.document(doc_id)
                paper = papers[doc_id]
                if scope and paper["source"] not in scope:
                    raise ValueError("证据来自课题范围之外。")
                # Reuse one verified page extraction within this call only. A
                # failed read-back never falls back to a previous page version.
                key = doc_id, ref["page"]
                coords = ref["page"], ref["table"], ref["row"], ref["column"]
                if len(targets[key]) == 1:
                    found = index.read_cell(doc_id, *coords)
                else:
                    if key not in pages:
                        pages[key] = index.read_cells(doc_id, targets[key])
                    found = pages[key].get(coords)
                    if not found:
                        raise ValueError("未在同一版本的原页核实该单元格。")
                cell = found["cell"]
                row["proof"] = {
                    "document_id": doc_id, "title": paper["title"], "source": paper["source"],
                    "doi": (paper.get("metadata") or {}).get("DOI") or (paper.get("metadata") or {}).get("doi"),
                    "file_sha256": found["file_sha256"], "physical_page": found["physical_page"],
                    "uri": found["uri"], "bbox": cell["bbox"], "table": found.get("table_label") or ref["table"],
                    "row": ref["row"], "column": ref["column"], "quote": cell["text"],
                    "row_labels": cell.get("row_label_path", []), "column_labels": cell.get("column_label_path", []),
                }
                row["proof"]["evidence_id"] = cell_id(doc_id, found["file_sha256"], *coords)
                if cell.get("role") == "native_cell":
                    row["proof"]["native_table"] = True
                if found.get("section_path"):
                    row["proof"]["section_path"] = found["section_path"]
                if found["verification"]["status"] != "located":
                    row["note"] = _source_gap(found["verification"]["issues"])
                    continue
                literal = cell_value(cell["text"], item["value"], item["unit"])
                if literal is None:
                    row["note"] = "提取值与原单元格文字不一致。"
                    continue
            else:
                if not ref.get("evidence_id"):
                    raise ValueError("缺少引文编号。")
                if ref["evidence_id"].startswith("cell:"):
                    raise ValueError("单元格须按表、行和列核对。")
                found = index.read(ref["evidence_id"], context=0)
                locator = found["locator"]
                if scope and found["source"] not in scope:
                    raise ValueError("证据来自课题范围之外。")
                row["proof"] = {
                    "document_id": found["document_id"], "title": found["title"], "source": found["source"],
                    "doi": (found.get("metadata") or {}).get("DOI") or (found.get("metadata") or {}).get("doi"),
                    "file_sha256": locator.get("file_sha256"), "physical_page": locator.get("physical_page"),
                    "uri": locator.get("uri"), "bbox": locator.get("bbox"), "quote": found["quote"],
                    "evidence_id": found["evidence_id"],
                }
                if found.get("section_path"):
                    row["proof"]["section_path"] = found["section_path"]
                if locator.get("column_labels"):
                    row["proof"]["column_labels"] = [{"text": label} for label in locator["column_labels"]]
                if locator.get("location"):
                    row["proof"]["location"] = locator["location"]
                if found.get("kind"):
                    row["proof"]["kind"] = found["kind"]
                literal = item["value"]
                anchored = locator.get("physical_page") or is_native_text_location(locator.get("location"))
                if found["source_state"] != "same_version" or not anchored:
                    if found["source_state"] in {"changed", "unavailable"}:
                        row["evidence_state"] = "stale"
                    row["note"] = "当前证据没有可核对的原页、段落或表格位置。"
                    continue
                if not quote_contains(literal, found["quote"]):
                    row["note"] = "原文片段没有直接支持这项取值。"
                    continue
            if item["value"]:
                if issue := measurement_issue(item, row["proof"], item.get("measurement")):
                    row["note"] = issue
                    continue
                if witness := item.get("measurement"):
                    row["proof"]["measurement"] = witness
                proof = row["proof"]
                proof["work_id"] = work_id(proof["document_id"], proof["file_sha256"], proof.get("doi"))
                row.update(value=literal, status="已定位", evidence_state="verified")
        except (KeyError, TypeError, ValueError, OSError, sqlite3.Error) as error:
            row["note"] = f"原文定位未通过复核。{error}"
    parts = _answer_parts(response["summary"], findings)
    return {"summary": "".join(part for part in parts if isinstance(part, str)),
            "answer_parts": parts, "findings": findings}


def _source_gap(issues):
    labels = {"column_label_unverified": "列名未核实", "row_label_unverified": "行名未核实",
              "source_placeholder": "原表没有给出数值", "cell_unreadable": "单元格不可读"}
    return "、".join(labels.get(issue, issue) for issue in issues)
