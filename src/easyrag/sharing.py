"""Generate share copies from approved text, never from an enhanced local file."""

from hashlib import sha256
from html import unescape
from io import BytesIO
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata
from urllib.parse import quote, unquote, urlsplit
from uuid import uuid4
from zipfile import ZipFile

from .review import compile_review, review_markdown
from .review_check import verify_render
from .source_links import normalize_doi
from .writing import preferences


class _DoiLinks:
    """Never resolve a file, consult the reader or copy an arbitrary source URL."""

    @staticmethod
    def resolve(proof, doi_hint="", title_hint=""):
        source = urlsplit(proof["uri"])
        doi = normalize_doi(proof.get("doi") or doi_hint or
                            (source.path[1:] if source.hostname in {"doi.org", "dx.doi.org"} else ""))
        if doi:
            if (not re.fullmatch(r"10\.\d{4,9}/[^\s<>?#\\]+", doi)
                    or set(doi.split("/")) & {"", ".", ".."} or "%" in doi):
                raise ValueError("DOI 格式异常或夹带查询参数，请核对书目后重新导出分享稿。")
            return {"uri": "https://doi.org/" + quote(doi, safe="/:-._~"), "kind": "doi", "physical_page": None}
        return {"uri": None, "kind": "public", "physical_page": None}


# Check user-visible content as well as serialized output. Do not silently change a claim.
_PRIVATE = re.compile(
    r"(?<![a-z])[a-z]:[/\\]|\\\\|(?:^|[^\w:])//[\w.-]+/|(?<![\w:./])/(?:[\w.~-]+/)+"
    r"|(?:file|zotero|codex|javascript):|data:[\w.+-]+/|localhost\b|127\.\d+\.\d+\.\d+|\[::1\]"
    r"|data-evidence|X-Evidence|/evidence/|/citations/|(?:evidence|document|review|table|plan)_id"
    r"|(?:file_sha256|marker_item)|[0-9a-f]{32}|<\s*script\b", re.I,
)
_PARTS = {"[Content_Types].xml", "_rels/.rels", "word/document.xml", "word/styles.xml",
          "word/_rels/document.xml.rels"}
_SUFFIXES = {".md": "markdown", ".html": "html", ".docx": "word"}
_NOTICE = "对外分享版只含稿件及书目，保留可见作者与正文。请人工复阅，仅分享通过终检的文件。"


def _screen(text, location):
    for _ in range(4):
        decoded = unicodedata.normalize("NFKC", unescape(unquote(text)))
        if decoded == text:
            break
        text = decoded
    else:
        raise ValueError(f"分享版的{location}含多重编码，请核对后重新导出。")
    if _PRIVATE.search(text):
        raise ValueError(f"分享版的{location}含疑似本机路径、内部标记或脚本，请核对并修改原稿。")


def _scan_bytes(data, fmt):
    if fmt != "word":
        _screen(data.decode("utf-8"), fmt)
        return
    with ZipFile(BytesIO(data)) as archive:
        if set(archive.namelist()) != _PARTS or len(archive.namelist()) != len(_PARTS):
            raise ValueError("分享版 Word 含未预期的文档部件。")
        for name in _PARTS:
            text = archive.read(name).decode("utf-8")
            if name == "[Content_Types].xml":
                # OOXML uses absolute part names within the archive.
                text = text.replace('PartName="/word/document.xml"', "").replace('PartName="/word/styles.xml"', "")
            _screen(text, name)


def _public_audit(audit, refs):
    # Carry over the saved citation positions and text for the format check, not local markers.
    if [(r["number"], r["display"]) for r in audit["references"]] != [
            (r["number"], r["display"]) for r in refs]:
        raise ValueError("当前书目与已核对的版本不一致，请重新核验。")
    for ref in refs:
        if not ref["uri"] and not ref["complete"]:
            raise ValueError(f"文献 [{ref['number']}] 缺少可用 DOI，请先补齐作者、年份和出版信息。")
    paragraphs = [{"evidence": [
        {"after_character": row["after_character"], "reference": row["reference"],
         "uri": refs[row["reference"] - 1]["uri"]} for row in p["evidence"]]}
        for p in audit["paragraphs"]]
    return {"references": refs, "paragraphs": paragraphs, "checked_text": audit.get("checked_text")}


def render_share(table, draft, bindings, audit, renderers, formats):
    blocks, _, refs = compile_review(table, draft, _DoiLinks(), reviewed=bindings)
    public = _public_audit(audit, list(refs.values()))
    for i, (_, spans) in enumerate(blocks, 1):
        _screen("".join(value for value, elevated, _ in spans if not elevated), f"第 {i} 个文本块")
    data, checks = {}, {}
    rules = preferences()
    for fmt in dict.fromkeys(formats):
        if fmt == "markdown":
            content = review_markdown(blocks, draft.italic_terms, doi_links=True).encode("utf-8")
        else:
            content = renderers[fmt][1](blocks, draft.italic_terms)
        _scan_bytes(content, fmt)
        checks[fmt] = {**verify_render(content, fmt, public, rules), "sha256": sha256(content).hexdigest()}
        data[fmt] = content
    return data, checks


def export_share(root, renderers, data, checks):
    target = root / f"share-{uuid4().hex}"
    with TemporaryDirectory(dir=root) as temp:
        staging = Path(temp) / "share"
        staging.mkdir()
        files = {}
        for fmt, content in data.items():
            name = renderers[fmt][0]
            (staging / name).write_bytes(content)
            files[fmt] = str((target / name).resolve())
        staging.rename(target)
    return {"audience": "share", "notice": _NOTICE, "files": files, "format_checks": checks,
            "next_step": "easyrag_finalize_review"}


def verify_share(root, paths, scoped, render):
    targets = {}
    for entry in paths:
        path = Path(entry)
        if not path.is_absolute() or str(path).startswith(("\\\\", "//")):
            raise ValueError("请指定分享稿件的本机绝对路径。")
        path = path.resolve()
        if scoped and (path.parent.parent != root.resolve() or not re.fullmatch(r"share-[a-f0-9]{32}", path.parent.name)):
            raise ValueError("限定资料库时只检查该稿件的分享目录。")
        if not path.is_file() or path.suffix.lower() not in _SUFFIXES:
            raise ValueError("请选择本机分享稿件，只支持 Markdown、HTML 和 DOCX。")
        targets[path] = _SUFFIXES[path.suffix.lower()]
    expected, checks = render(targets.values())
    # Reject any change, including invisible comments, extra ZIP entries and unrelated links.
    reports = {}
    for path, fmt in targets.items():
        with path.open("rb") as stream:
            same = stream.read(len(expected[fmt]) + 1) == expected[fmt]
        reports[str(path)] = checks[fmt] if same else {
            "passed": False, "errors": ["文件与该版本的分享稿不一致，请修改原稿并重新导出分享版。"]}
    passed = bool(reports) and all(r["passed"] for r in reports.values())
    return {"audience": "share", "notice": _NOTICE, "passed": passed,
            "files": list(reports) if passed else [], "checks": reports}
