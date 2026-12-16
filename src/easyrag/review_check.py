"""Check the finished numeric-citation article, including tables and captions."""
from hashlib import sha256
from html.parser import HTMLParser
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import urldefrag
from zipfile import BadZipFile, ZipFile

from defusedxml import ElementTree

from . import overlay
from .writing import preferences


class _Article(HTMLParser):
    boundaries = {"p", "div", "br", "caption", "figcaption", "tr", "td", "th", "li", "h1", "h2", "h3", "h4"}

    def __init__(self):
        super().__init__()
        self.text = []
        self.skip = 0
        self.anchors = []
        self.anchor = None
        self.markers = []

    def handle_starttag(self, tag, attrs):
        if tag in {"head", "script", "style", "template"}:
            self.skip += 1
        if not self.skip and tag == "a":
            attrs = dict(attrs)
            if attrs.get("data-evidence"):
                self.markers.append(json.loads(attrs["data-evidence"]))
            self.anchor = (len(self.text), attrs.get("href") or "", attrs.get("data-cite"))
        if not self.skip and tag in self.boundaries:
            self.text.append("\n")

    def handle_endtag(self, tag):
        if tag == "a" and self.anchor:
            offset, url, number = self.anchor
            label = "".join(self.text[offset:]).strip()
            if number and re.fullmatch(r"\d{1,6}", number) and _PAGE.fullmatch(label):
                # The page picker is navigation, outside the printed numeric group.
                del self.text[offset:]
                self.anchors.append((label, url, int(number)))
            else:
                self.anchors.append((label, url, None))
            self.anchor = None
        if tag in {"head", "script", "style", "template"}:
            self.skip = max(0, self.skip - 1)
        if not self.skip and tag in self.boundaries:
            self.text.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.text.append(data)


_PAGE = re.compile(r"(?:第\s*|p\.\s*)(\d+)(?:\s*页)?")


def _word_text(doc, urls, anchors):
    def visible(node):
        return "".join(t.text or "" for t in node.iterfind(".//{*}t")).replace("\u2060", "")

    for paragraph in doc.iterfind(".//{*}p"):
        entry = re.match(r"^\[(\d{1,6})\]\s+\S", visible(paragraph))
        for link in paragraph.iterfind(".//{*}hyperlink"):
            label = visible(link).strip()
            url = urls.get(next((v for k, v in link.attrib.items() if k.endswith("}id")), None), "")
            if entry and _PAGE.fullmatch(label):
                anchors.append((label, url, int(entry[1])))
                link.clear()
            else:
                anchors.append((label, url, None))
        yield visible(paragraph)


def _visible(data, fmt, anchors, markers):
    if fmt == "word":
        with ZipFile(BytesIO(data)) as archive:
            if archive.getinfo("word/document.xml").file_size > 32_000_000:
                raise ValueError("Word 正文 XML 过大，请分章核对。")
            doc = ElementTree.fromstring(archive.read("word/document.xml"))
            relations = "word/_rels/document.xml.rels"
            urls = {}
            if relations in archive.namelist():
                if archive.getinfo(relations).file_size > 8_000_000:
                    raise ValueError("Word 链接记录过大。")
                urls = {r.get("Id"): r.get("Target", "") for r in ElementTree.fromstring(archive.read(relations))}
        text = "\n".join(_word_text(doc, urls, anchors))
        for pos, (label, url, page_for) in enumerate(anchors):
            if token := overlay.link_token(url):
                markers.append({"id": token, "number": int(label.strip("[]"))})
                try:
                    uri = overlay.load(token)["items"][0]["uri"]
                    anchors[pos] = label, uri, page_for
                except KeyError:
                    pass
        return text
    text = data.decode("utf-8-sig")
    if fmt == "html":
        parser = _Article()
        parser.feed(text)
        parser.close()
        anchors.extend(parser.anchors)
        markers.extend(parser.markers)
        return "".join(parser.text)
    def reader_link(match):
        token = overlay.link_token(match["url"])
        if not token:
            return match[0]
        markers.append({"id": token, "number": int(match["label"].strip("[]\\"))})
        return match["label"]

    text = re.sub(r"\[(?P<label>\\\[\d+\\\]|\d+)\]\((?P<url>(?:http://127\.0\.0\.1:|file:///|/)[^\s)]+)\)",
                  reader_link, text)
    # A share copy has DOI links in exactly the same numeric slots as the local reader.
    text = re.sub(r"\[(\\\[\d+\\\]|\d+)\]\(https://doi\.org/10\.\d{4,9}/[^\s)]+\)", r"\1", text)
    # Strip paired emphasis before unescaping. Preserve escaped literals and DOI underscores.
    text = re.sub(r"(?<![\\*])(\*{1,3})(?![\s*])([^*\r\n]+?)(?<![\s\\])\1(?!\*)", r"\2", text)
    text = re.sub(r"(?<![\\\w])(_{1,3})(?![\s_])([^_\r\n]+?)(?<![\s\\])\1(?!\w)", r"\2", text)
    return re.sub(r"\\([\\\[\]_*\x60<>&])", r"\1", text)


_CITE = re.compile(r"\[\s*(\d{1,6}(?:\s*[-–—]\s*\d{1,6})?(?:\s*[,，、]\s*\d{1,6}(?:\s*[-–—]\s*\d{1,6})?)*)\s*\]")
_HEADING = re.compile(r"(?im)^[ \t]*(?:#+\s*)?(?:\d+[.、]?\s*)?(?:参考文献|references)[ \t]*\r?$")
_ENTRY = re.compile(r"(?m)^[ \t]*\[(\d{1,6})\]\s*")
_CAPTION = re.compile(r"(?im)^[ \t]*(?:\*\*)?(图|表|Table|Fig(?:ure)?\.?)\s*(\d{1,4})(?=[ 　.：:\t])")


def _expand(label):
    group = []
    for piece in re.split("[,，、]", label):
        ends = [int(n) for n in re.split("[-–—]", piece)]
        if ends[-1] < ends[0] or ends[0] < 1 or ends[-1] > 10000:
            raise ValueError(f"引文范围无效 [{label}]")
        group.extend(range(ends[0], ends[-1] + 1))
    return group


def _caption_notes(body):
    counts = {"图": 0, "表": 0}
    for match in _CAPTION.finditer(body):
        table = match[1].lower() in {"表", "table"}
        kind = "表" if table else "图"
        counts[kind] += 1
        n = int(match[2])
        if n != counts[kind]:
            yield f"{kind}{n} 的题注顺序待核，按出现位置应为{kind}{counts[kind]}。"
        label = r"(?:表|table)" if table else r"(?:图|fig(?:ure)?\.?)"
        if not re.search(label + rf"\s*{n}(?!\d)", body[:match.start()], re.I):
            yield f"{kind}{n} 前未找到对应的正文提及，请检查引出位置。"


def _bindings(audit):
    for paragraph in audit["paragraphs"]:
        positions = {}
        for item in paragraph["evidence"]:
            group = positions.setdefault(item["after_character"], {})
            group.setdefault(item["reference"], []).append(item)
        for _, group in sorted(positions.items()):
            yield group


def _check_links(anchors, fmt, bindings, references, errors):
    reference_links = {}
    primary = []
    extra = {}
    for label, url, page_for in anchors:
        if page_for is not None:
            page = _PAGE.fullmatch(label)[1]
            if urldefrag(url).fragment != "page=" + page:
                errors.append(f"引文 [{page_for}] 标注的页码与链接不一致。")
            if fmt == "html":
                if not primary or primary[-1][0] != page_for:
                    errors.append(f"证据页与引文 [{page_for}] 未相邻。")
                else:
                    primary[-1][2].add(url)
            else:
                extra.setdefault(page_for, set()).add(url)
        elif match := re.match(r"^\[(\d{1,6})\]\s+\S", label):
            reference_links[int(match[1])] = url
        elif re.fullmatch(r"\d{1,6}|\[\d{1,6}\]", label):
            primary.append((int(label.strip("[]")), url, set()))
    for n, url, _ in primary:
        if n in reference_links and urldefrag(url).url != urldefrag(reference_links[n]).url:
            errors.append(f"引文 [{n}] 与文末链接指向不同文献。")
    if bindings is None:
        return {}
    for ref in references:
        if ref.get("uri") and reference_links.get(ref["number"]) != ref["uri"]:
            errors.append(f"文末第 {ref['number']} 条链接与引用记录不符。")
    required = set()
    linked = set()
    expected = []
    for group in bindings:
        for n, items in sorted(group.items()):
            pages = {i["uri"] for i in items if i.get("kind") == "local" and i.get("physical_page")}
            required.update(pages)
            choices = pages or {i["uri"] for i in items if i.get("uri")}
            if choices:
                expected.append((n, choices, pages))
    if len(primary) != len(expected):
        errors.append("正文可点击的引文数量与引用记录不符。")
    word_pages = {}
    for (n, choices, pages), (actual, url, menu) in zip(expected, primary):
        if n != actual or url not in choices:
            errors.append(f"引文 [{n}] 未指向本处绑定的原文页。")
        if fmt == "html" and ({url} | menu) - choices:
            errors.append(f"引文 [{n}] 含未绑定的页码链接。")
        if fmt == "word" and len(pages) > 1:
            word_pages.setdefault(n, set()).update(pages)
        available = {url} | (menu if fmt == "html" else extra.get(n, set()))
        linked.update(available & pages)
        if pages - available:
            missing = sorted(urldefrag(u).fragment.removeprefix("page=") for u in pages - available)
            errors.append(f"引文 [{n}] 未链接全部证据页，缺第 {', '.join(missing)} 页。")
    if fmt == "word" and word_pages != extra:
        errors.append("文末证据页与多页引文记录不符。")
    return {"linked_pages": len(linked), "evidence_pages": len(required)}


def check_article(data, fmt, *, references=None, expected_groups=None, rules=None, audit=None):
    """Validate order against the rendered text, not the draft's insertion order."""
    anchors, markers = [], []
    text = _visible(data, fmt, anchors, markers).translate(str.maketrans("［］", "[]"))
    heading = list(_HEADING.finditer(text))
    if not heading:
        return {"passed": False, "errors": ["未找到参考文献标题。"], "warnings": []}
    body, tail = text[:heading[-1].start()], text[heading[-1].end():]
    errors = []
    bindings = None
    if audit is not None:
        references = audit["references"]
        if "paragraphs" in audit:
            bindings = list(_bindings(audit))
            expected_groups = [sorted(group) for group in bindings]
            required = [(n, next(i["marker"] for i in rows if i.get("marker")))
                        for group in bindings for n, rows in sorted(group.items()) if any(i.get("marker") for i in rows)]
            if required and required != [(m.get("number"), m.get("id")) for m in markers]:
                errors.append("引文的证据标记与已保存的绑定不一致。")
    if audit and audit.get("checked_text"):
        visible = re.sub(r"[\s*\u2060]", "", _CITE.sub("", body))
        for paragraph in audit["checked_text"]:
            if re.sub(r"[\s*\u2060]", "", paragraph) not in visible:
                errors.append("正文与已核对的主张不一致，请对改后内容重新核验。")
                break
    if markers and fmt == "html" and b"X-Evidence" not in data:
        errors.append("成稿缺少证据标记阅读器。")
    for marker in markers:
        try:
            bound = overlay.load(marker["id"])["items"]
            if fmt == "html" and [(m["page"], m["uri"]) for m in marker["items"]] != [
                    (p["physical_page"], p["uri"]) for p in bound]:
                errors.append("高亮位置与引文原件不一致。")
        except (KeyError, TypeError):
            errors.append("本机找不到对应的证据标记。")
    warnings = list(_caption_notes(body))
    if re.search(r"<\s*/?\s*(?:sup|a\b)[^>]*>|\{\{measure:", body, re.I):
        errors.append("正文仍有未渲染的引文标签或数值占位符。")
    if re.search(r"\][^\S\r\n]*\[\s*\d+\s*(?:\]|,|–)", body):
        errors.append("同一处相邻的引文应合并在一组方括号内。")
    seen = set()
    groups = []
    for match in _CITE.finditer(body):
        try:
            nums = _expand(match[1])
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if nums != sorted(set(nums)):
            errors.append(f"同组引文 {match[0]} 应去重并按升序排列。")
        groups.append(nums)
        for n in nums:
            if n not in seen:
                expected = len(seen) + 1
                if n != expected and not any("首次引用" in msg for msg in errors):
                    errors.append(f"第 {len(groups)} 处引文首次引用了 [{n}]，应先出现 [{expected}]。请核对图表与正文顺序。")
                seen.add(n)
    entries = list(_ENTRY.finditer(tail))
    sequence = [int(item[1]) for item in entries]
    if not groups or not entries:
        errors.append("缺少数字引文或文末书目。")
    if sequence != list(range(1, len(entries) + 1)):
        errors.append("文末参考文献未从 1 起连续排列。")
    missing = sorted(set(seen) - set(sequence))
    extra = sorted(set(sequence) - set(seen))
    if missing:
        errors.append(f"正文有引文但书目缺项 {missing[:12]}。")
    if extra:
        errors.append(f"文末有未引用的文献 {extra[:12]}。")
    if expected_groups is not None and expected_groups != groups:
        errors.append("成稿引文与已绑定证据不一致，请移除手填编号并按证据行引用。")
    coverage = _check_links(anchors, fmt, bindings, references, errors) if fmt != "markdown" else {}
    if references is not None:
        if len(entries) != len(references):
            errors.append("书目条数与引用记录不一致。")
        for i, (entry, ref) in enumerate(zip(entries, references)):
            end = entries[i+1].start() if i+1 < len(entries) else len(tail)
            actual = " ".join(tail[entry.end():end].split())
            expected = " ".join(ref["display"].split())
            if int(entry[1]) != ref["number"] or actual != expected:
                errors.append(f"文末第 {i+1} 条与已保存的参考文献不符。")
            if not ref.get("complete", True):
                warnings.append(f"文献 [{i+1}] 的作者、年份或出版信息待补。")
    for key, setting in (preferences() if rules is None else rules).items():
        if (phrase := setting.get("avoid_literal")) and phrase in body:
            errors.append(f"正文命中写作偏好 {key} 明确禁用的字面文本。")
    return {"passed": not errors, "references": len(entries), "citation_groups": len(groups),
            "errors": errors[:10], "warnings": warnings[:12], "marked_citations": len(markers), **coverage}


def verify_render(data, fmt, audit, rules):
    report = check_article(data, fmt, audit=audit, rules=rules)
    if not report["passed"]:
        raise ValueError("成稿检查未通过。" + " ".join(report["errors"]))
    return report


def _file_report(path, audit):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 32_000_000:
        raise ValueError("请选择可读取的本地成稿（不超过 32 MB）。")
    fmt = {".html": "html", ".htm": "html", ".md": "markdown", ".docx": "word"}.get(path.suffix.lower())
    if not fmt:
        raise ValueError("成稿检查支持 Markdown、HTML 和 DOCX。")
    try:
        data = path.read_bytes()
        report = check_article(data, fmt, audit=audit)
        return {**report, "sha256": sha256(data).hexdigest()}
    except (BadZipFile, KeyError, ElementTree.ParseError) as error:
        raise ValueError("无法识别成稿或引文记录。") from error


def check_file(path, citation_audit=None):
    audit = json.loads(Path(citation_audit).read_text("utf-8-sig")) if citation_audit else None
    return _file_report(path, audit)


def check_delivery(paths, citation_audit):
    """Only return deliverable paths for a fully checked set of final files."""
    if not paths or not citation_audit:
        raise ValueError("整组交付必须提供最终文件和对应的引用记录。")
    audit = json.loads(Path(citation_audit).read_text("utf-8-sig"))
    if not audit.get("paragraphs") or not audit.get("references"):
        raise ValueError("交付检查需要完整的段落引文记录。")
    reports = {str(Path(p).resolve()): _file_report(p, audit) for p in paths}
    pending = audit.get("needs_review", {})
    support = audit.get("support", {})
    passed = not support.get("pending") and not any(pending.values()) and all(r["passed"] for r in reports.values())
    return {"passed": passed, "files": list(reports) if passed else [], "checks": reports,
            "needs_review": pending, "support": support}

