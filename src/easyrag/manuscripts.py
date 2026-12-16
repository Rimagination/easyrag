"""Save review revisions and give editors only the requested section and evidence."""

from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from . import sharing, support
from .evidence_tables import read_table
from .review import Paragraph, ReviewDraft, compile_review, review_evidence, review_html, review_markdown
from .review_check import verify_render
from .review_plans import ReviewPlans, changed_evidence_rows, draft_sections, planned_impact, render_plan
from .source_links import SourceLinks
from .word import review_document
from .writing import preferences


ReviewFormat = Literal["markdown", "word", "html", "both"]
ReviewAudience = Literal["local", "share"]
LOCAL_ONLY = {"audience": "local", "notice": "仅供本机核对，可能包含原件路径及证据标记。对外请单独导出分享版。"}

_HEADINGS = {
    "abstract": "摘要", "introduction": "引言", "scope": "文献范围",
    "discussion": "讨论与局限", "conclusions": "结论",
}
_TEXT_SECTIONS = {"abstract", "scope"}
_RENDERERS = {
    "markdown": ("review.md", lambda blocks, terms: review_markdown(blocks, terms).encode("utf-8")),
    "word": ("review.docx", review_document),
    "html": ("review.html", lambda blocks, terms: review_html(blocks, terms).encode("utf-8")),
}


class SectionEdit(BaseModel):
    heading: str | None = Field(default=None, min_length=1, max_length=180, description="New heading for a thematic section")
    paragraphs: list[Paragraph] | None = Field(default=None, min_length=1, max_length=30)
    text: str | None = Field(default=None, min_length=1, max_length=4000, description="New abstract or literature-scope text")
    evidence_rows: list[int] | None = Field(default=None, max_length=120, description="Supporting rows for abstract or literature-scope text")


class Manuscripts:
    def __init__(self, home, *, index=None, sources=()):
        self.directory = Path(home) / "evidence-tables"
        self.home = home
        self.index = index
        self.sources = sources

    def create(self, table, draft, file_format: ReviewFormat = "markdown", plan_id=None):
        return self._save(uuid4().hex, 1, table, draft, file_format, plan_id=plan_id)

    def inspect_support(self, review_id, revision, claim_ids=(), query=""):
        _, table, draft, state = self._open(review_id, revision)
        rendered = self._render(table, draft, state.get("plan_id"))
        return support.inspect(self.index, rendered, table, state.get("support", {}), claim_ids, query)

    def apply_support(self, review_id, expected_revision, decisions, checked_abstract=None):
        path, table, draft, state = self._open(review_id)
        if int(path.name) != expected_revision:
            raise ValueError("稿件已有更新，请重新读取主张。")
        _check_markdown(path)
        plan_id = state.get("plan_id")
        before = dict(support.groups(self._render(table, draft, plan_id), table))
        revised = support.edit_claims(draft, before, decisions)
        if checked_abstract is not None:
            revised.abstract = checked_abstract
        revised = ReviewDraft.model_validate(revised.model_dump())
        rendered = self._render(table, revised, plan_id)
        checked, failures = support.assess(self.index, before, rendered, table, state.get("support", {}),
                                           decisions, checked_abstract)
        if failures:
            return {"saved": False, "revision": expected_revision, "issues": failures,
                    "next_step": "Review the returned passages, narrow the claim or change the source anchor and retry."}
        pending = _pending(state)
        return {"saved": True, **self._save(review_id, expected_revision+1, table, revised, "markdown",
                                           plan_id=plan_id, pending=pending, checked=checked)}

    def read(self, review_id, section_id=None, revision=None, paragraph_id=None):
        path, table, draft, state = self._open(review_id, revision)
        result = {"review_id": review_id, "revision": int(path.name), "table_id": table["table_id"],
                  "title": draft.title, "markdown": str((path / "review.md").resolve())}
        if self.index is not None:
            result["support"], _ = support.active(self._render(table, draft, state.get("plan_id")), table,
                                                  state.get("support", {}))
        if state.get("plan_id"):
            result.update(plan_id=state["plan_id"], needs_review=_pending(state))
        if paragraph_id is not None:
            actual_section, _, _ = _paragraph(draft, paragraph_id)
            if section_id is not None and section_id != actual_section:
                raise ValueError("指定段落不属于该章节。")
            section_id = actual_section
        if section_id is None:
            outline = list(_HEADINGS.items())
            outline[3:3] = [(f"theme-{number}", section.heading) for number, section in enumerate(draft.sections, 1)]
            return {**result, "sections": [{"section_id": key, "heading": label} for key, label in outline]}

        theme = _theme_index(draft, section_id)
        if section_id in _TEXT_SECTIONS:
            rows = getattr(draft, f"{section_id}_evidence_rows")
            section = {"heading": _HEADINGS[section_id], "text": getattr(draft, section_id)}
            if section_id == "abstract":
                section["keywords"] = draft.keywords
        else:
            paragraphs = draft.sections[theme].paragraphs if theme is not None else getattr(draft, section_id)
            if paragraph_id is not None:
                paragraphs = [item for item in paragraphs if item.paragraph_id == paragraph_id]
            heading = draft.sections[theme].heading if theme is not None else _HEADINGS[section_id]
            section = {"heading": heading, "paragraphs": [paragraph.model_dump(exclude_defaults=True) for paragraph in paragraphs]}
            rows = []
            for paragraph in paragraphs:
                rows.extend(paragraph.evidence_rows)
                for citation in paragraph.citations:
                    rows.extend(citation.evidence_rows)
        if state.get("plan_id") and section_id not in _TEXT_SECTIONS:
            section_plan = ReviewPlans(self.home, self.sources).read(state["plan_id"], section_id, paragraph_id)
            section["planned_paragraphs"] = section_plan["paragraphs"]
            section["objective"] = section_plan["objective"]
            return {**result, "section": {"section_id": section_id, **section}, "evidence": section_plan["evidence"]}
        findings = review_evidence(table, False, rows)["findings"]
        return {**result, "section": {"section_id": section_id, **section}, "evidence": findings}

    def update(self, review_id, section_id, expected_revision, edit):
        path, table, draft, state = self._open(review_id)
        if int(path.name) != expected_revision:
            raise ValueError("稿件已有更新，请重新读取该章节后再提交修改。")
        theme = _theme_index(draft, section_id)
        data = draft.model_dump()
        if section_id in _TEXT_SECTIONS:
            if edit.text is None or edit.paragraphs is not None or edit.heading is not None:
                raise ValueError("摘要和文献范围使用 text 修改，可同时更新对应证据行。")
            data[section_id] = edit.text
            if edit.evidence_rows is not None:
                data[f"{section_id}_evidence_rows"] = edit.evidence_rows
        else:
            if edit.text is not None or edit.evidence_rows is not None:
                raise ValueError("正文的证据行应跟随段落或段落中的具体引文。")
            if theme is None:
                if edit.paragraphs is None or edit.heading is not None:
                    raise ValueError("该章节使用 paragraphs 修改。")
                data[section_id] = edit.paragraphs
            else:
                if edit.heading is None and edit.paragraphs is None:
                    raise ValueError("请提供新的主题标题或段落。")
                target = data["sections"][theme]
                if edit.heading is not None:
                    target["heading"] = edit.heading
                if edit.paragraphs is not None:
                    target["paragraphs"] = edit.paragraphs
        revised = ReviewDraft.model_validate(data)
        reviewed = {p.paragraph_id for p in draft_sections(revised).get(section_id, [])}
        return self._save_edit(review_id, expected_revision, table, draft, revised, state, reviewed,
                               abstract_reviewed=section_id == "abstract")

    def update_paragraph(self, review_id, paragraph_id, expected_revision, paragraph):
        path, table, draft, state = self._open(review_id)
        if int(path.name) != expected_revision:
            raise ValueError("稿件已有更新，请重新读取该段后再提交修改。")
        if not state.get("plan_id") or paragraph.paragraph_id != paragraph_id:
            raise ValueError("局部改稿需要保存的写作计划和相同的段落编号。")
        section_id, position, _ = _paragraph(draft, paragraph_id)
        revised = draft.model_copy(deep=True)
        draft_sections(revised)[section_id][position] = paragraph
        return self._save_edit(review_id, expected_revision, table, draft, revised, state, {paragraph_id})

    def impact(self, review_id, evidence_rows=(), claim_ids=(), revision=None, updated_table_id=None):
        path, table, _, state = self._open(review_id, revision)
        if not state.get("plan_id"):
            raise ValueError("此稿件还没有可检查依赖的写作计划。")
        if any(not 1 <= i <= len(table["findings"]) for i in evidence_rows):
            raise ValueError("影响检查指定了不存在的证据行。")
        rows = set(evidence_rows)
        if updated_table_id:
            updated = read_table(self.home, updated_table_id, self.sources)
            rows.update(changed_evidence_rows(table, updated))
        plan, _ = ReviewPlans(self.home, self.sources).open(state["plan_id"], table["table_id"])
        return {"review_id": review_id, "revision": int(path.name), "changed_evidence_rows": sorted(rows),
                **planned_impact(plan, rows, claim_ids)}

    def _save_edit(self, review_id, revision, table, old, revised, state, reviewed, *, abstract_reviewed=False):
        plan_id = state.get("plan_id")
        pending = _pending(state)
        if plan_id:
            plan, _ = ReviewPlans(self.home, self.sources).open(plan_id, table["table_id"])
            original = {anchor.claim_id: anchor.span for group in draft_sections(old).values() for p in group
                        if p.paragraph_id in reviewed for anchor in p.claims}
            changed = [anchor.claim_id for group in draft_sections(revised).values() for p in group
                       if p.paragraph_id in reviewed for anchor in p.claims if original.get(anchor.claim_id) != anchor.span]
            impact = planned_impact(plan, claims=changed, include_direct=False)
            next_ids = {item["paragraph_id"] for item in impact["paragraphs"]}
            pending = {"abstract": (pending["abstract"] and not abstract_reviewed) or impact["abstract"],
                       "paragraphs": sorted((set(pending["paragraphs"]) | next_ids) - reviewed)}
        return self._save(review_id, revision + 1, table, revised, "markdown", plan_id=plan_id, pending=pending,
                          checked={"claims": state.get("support", {}).get("claims", {})})

    def _share(self, review_id, revision, *, file_format=None, paths=None):
        path, table, draft, state = self._open(review_id, revision)
        _check_markdown(path)
        rendered = self._render(table, draft, state.get("plan_id"))
        report, bindings = support.active(rendered, table, state.get("support", {}))
        audit = json.loads((path / "citations.json").read_text(encoding="utf-8"))
        if (report["pending"] or any(_pending(state).values()) or audit.get("support", {}).get("pending")
                or any(audit.get("needs_review", {}).values())):
            raise ValueError("分享前请先核对待审主张、受影响段落和摘要。")

        def render(formats):
            return sharing.render_share(table, rendered, bindings, audit, _RENDERERS, formats)

        if paths is not None:
            result = sharing.verify_share(path, paths, self.sources, render)
        else:
            formats = ("markdown", "word") if file_format == "both" else (file_format,)
            result = sharing.export_share(path, _RENDERERS, *render(formats))
        return {**result, "review_id": review_id, "revision": int(path.name), "support": report}

    def check_share(self, review_id, revision, paths):
        return self._share(review_id, revision, paths=paths)

    def export(self, review_id, file_format: ReviewFormat, revision=None, *, audience: ReviewAudience = "local"):
        if audience == "share":
            return self._share(review_id, revision, file_format=file_format)
        if audience != "local":
            raise ValueError("请选择 local（本机核对）或 share（对外分享）。")
        path, table, draft, state = self._open(review_id, revision)
        _check_markdown(path)
        rules = preferences()
        audit = json.loads((path / "citations.json").read_text(encoding="utf-8"))
        rendered = self._render(table, draft, state.get("plan_id"))
        report, bindings = support.active(rendered, table, state.get("support", {}))
        source = (path / "review.md").read_bytes()
        checks = {"markdown": verify_render(source, "markdown", audit, rules)}
        # Keep the hash-protected original intact. Re-render legacy delivery copies from the same revision.
        legacy = b"http://127.0.0.1:" in source and b"/evidence/" in source
        if file_format == "markdown" and not legacy:
            files = {"markdown": str((path / "review.md").resolve())}
        else:
            blocks, _, _ = compile_review(table, rendered, SourceLinks(self.index, self.sources), reviewed=bindings)
            formats = ("markdown", "word") if file_format == "both" else (file_format,)
            with TemporaryDirectory(dir=path) as temporary:
                files = {}
                for format_name in formats:
                    filename, render = _RENDERERS[format_name]
                    destination = path / filename
                    if format_name == "markdown" and legacy:
                        destination = path / "review-links.md"
                    if format_name != "markdown" or legacy:
                        pending = Path(temporary) / filename
                        pending.write_bytes(render(blocks, draft.italic_terms))
                        checks[format_name] = verify_render(pending.read_bytes(), format_name, audit, rules)
                        pending.replace(destination)
                    files[format_name] = str(destination.resolve())
        result = {**LOCAL_ONLY, "review_id": review_id, "revision": int(path.name), "files": files,
                  "support": report, "format_checks": checks, "editorial_preferences": rules,
                  "citation_audit": str((path / "citations.json").resolve())}
        if state.get("plan_id"):
            result["needs_review"] = _pending(state)
        return result

    def _open(self, review_id, revision=None):
        if not re.fullmatch(r"[0-9a-f]{32}", review_id):
            raise ValueError("稿件编号无效。")
        root = self.directory / f"review-{review_id}"
        if revision is None and root.is_dir():
            revision = max((int(path.name) for path in root.iterdir() if path.name.isascii() and path.name.isdecimal()),
                           default=None)
        path = root / str(revision)
        try:
            state = json.loads((path / "draft.json").read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise ValueError("当前资料库找不到这份稿件的指定修订版。") from error
        table = read_table(self.home, state["table_id"], self.sources)
        return path, table, ReviewDraft.model_validate(state["draft"]), state

    def _render(self, table, draft, plan_id):
        if plan_id:
            plan, _ = ReviewPlans(self.home, self.sources).open(plan_id, table["table_id"])
            return render_plan(plan, table, draft)
        if any(item.claims or "{{measure:" in item.text for section in draft_sections(draft).values() for item in section):
            raise ValueError("带主张编号或量化占位的稿件需要已保存的写作计划。")
        return draft

    def _save(self, review_id, revision, table, draft, file_format, *, plan_id=None, pending=None, checked=None):
        rendered = self._render(table, draft, plan_id)
        report, bindings = support.active(rendered, table, checked or {})
        blocks, citations, references = compile_review(table, rendered, SourceLinks(self.index, self.sources),
                                                       require_used_metadata=revision == 1, reviewed=bindings)
        markdown = _RENDERERS["markdown"][1](blocks, draft.italic_terms)
        rules = preferences()
        root = self.directory / f"review-{review_id}"
        root.mkdir(parents=True, exist_ok=True)
        path = root / str(revision)
        formats = ("markdown", "word") if file_format == "both" else (file_format,)
        with TemporaryDirectory(dir=root) as temporary:
            staging = Path(temporary) / "revision"
            staging.mkdir()
            (staging / "review.md").write_bytes(markdown)
            (staging / "markdown.sha256").write_text(sha256(markdown).hexdigest(), encoding="ascii")
            saved = {"table_id": table["table_id"], "draft": draft.model_dump()}
            audit = {"table_id": table["table_id"], "title": draft.title, "paragraphs": citations,
                     "references": list(references.values())}
            if checked:
                saved["support"] = checked
            if report["required"]:
                audit["support"] = report
                if not report["pending"]:
                    audit["checked_text"] = [rendered.abstract] + [
                        p.text for paragraphs in draft_sections(rendered).values() for p in paragraphs]
            checks = {"markdown": verify_render((staging / "review.md").read_bytes(), "markdown", audit, rules)}
            if plan_id:
                saved.update(plan_id=plan_id, needs_review=pending or _pending({}))
                audit.update(plan_id=plan_id, needs_review=saved["needs_review"])
            _write_json(staging / "draft.json", saved)
            _write_json(staging / "citations.json", audit)
            files = {}
            for format_name in formats:
                filename, render = _RENDERERS[format_name]
                if format_name != "markdown":
                    target = staging / filename
                    target.write_bytes(render(blocks, draft.italic_terms))
                    checks[format_name] = verify_render(target.read_bytes(), format_name, audit, rules)
                files[format_name] = str((path / filename).resolve())
            try:
                staging.rename(path)
            except OSError as error:
                if path.exists():
                    raise ValueError("稿件已有更新，请重新读取该章节后再提交修改。") from error
                raise
        result = {**LOCAL_ONLY, "review_id": review_id, "revision": revision, "table_id": table["table_id"], "files": files,
                "format_checks": checks, "editorial_preferences": rules,
                "citation_audit": str((path / "citations.json").resolve()), "references": len(references),
                "cited_paragraphs": len(citations), "support": report,
                "next_step": "easyrag_review_support" if report["pending"] else "easyrag_finalize_review",
                "missing_bibliography": [item["number"] for item in references.values() if not item["complete"]]}
        if plan_id:
            result.update(plan_id=plan_id, needs_review=pending or _pending({}))
        return result


def _theme_index(draft, section_id):
    if section_id in _HEADINGS:
        return None
    match = re.fullmatch(r"theme-([1-9][0-9]?)", section_id)
    if match and int(match[1]) <= len(draft.sections):
        return int(match[1]) - 1
    raise ValueError("稿件没有该章节，请先查看提纲。")


def _paragraph(draft, paragraph_id):
    for section_id, paragraphs in draft_sections(draft).items():
        for position, paragraph in enumerate(paragraphs):
            if paragraph.paragraph_id == paragraph_id:
                return section_id, position, paragraph
    raise ValueError("稿件没有指定的段落。")


def _pending(state):
    return state.get("needs_review", {"abstract": False, "paragraphs": []})


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _check_markdown(path):
    markdown = path / "review.md"
    if not markdown.is_file() or sha256(markdown.read_bytes()).hexdigest() != (path / "markdown.sha256").read_text(encoding="ascii"):
        raise ValueError("该版本的 Markdown 已在外部修改或移除。请通过 EasyRAG 将需要同步的章节保存为新版再导出。")
