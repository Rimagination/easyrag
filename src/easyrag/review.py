"""Build a narrative review from a saved evidence table and a structured draft."""

from dataclasses import dataclass
from html import escape
import json
import re
from urllib.parse import urldefrag, urlsplit

from pydantic import BaseModel, Field

from . import overlay
from .source_links import normalize_doi


class InlineCitation(BaseModel):
    after: str = Field(min_length=1, max_length=500, description="An exact and unique phrase at the end of the supported claim")
    evidence_rows: list[int] = Field(min_length=1, max_length=20, description="One-based rows supporting this claim")


class ClaimAnchor(BaseModel):
    claim_id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    span: str = Field(min_length=1, max_length=900, description="Exact continuous claim text in the paragraph, including any measurement placeholders")


class Paragraph(BaseModel):
    text: str = Field(min_length=1, max_length=5000, description="One substantive paragraph in plain text")
    evidence_rows: list[int] = Field(default_factory=list, max_length=20, description="Rows supporting the whole paragraph")
    citations: list[InlineCitation] = Field(default_factory=list, max_length=20,
                                            description="Citations placed at the ends of distinct claims")
    paragraph_id: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    claims: list[ClaimAnchor] = Field(default_factory=list, max_length=20)


class ReviewSection(BaseModel):
    heading: str = Field(min_length=1, max_length=180)
    paragraphs: list[Paragraph] = Field(min_length=1, max_length=30)


class BibliographyEntry(BaseModel):
    evidence_row: int = Field(ge=1, description="Any evidence row identifying this work")
    title: str = Field(default="", max_length=500)
    authors: str = Field(default="", max_length=500)
    year: int | None = Field(default=None, ge=1500, le=2100)
    publication: str = Field(default="", max_length=300, description="Verified journal, volume, issue, and pages if available")
    doi: str = Field(default="", max_length=200)


class ReviewDraft(BaseModel):
    title: str = Field(min_length=1, max_length=220)
    abstract: str = Field(min_length=1, max_length=2500)
    abstract_evidence_rows: list[int] = Field(default_factory=list, max_length=120)
    keywords: list[str] = Field(min_length=1, max_length=8)
    introduction: list[Paragraph] = Field(min_length=1, max_length=12)
    scope: str = Field(min_length=1, max_length=4000, description="Actual literature scope and selection, without inferred search steps")
    scope_evidence_rows: list[int] = Field(default_factory=list, max_length=120)
    sections: list[ReviewSection] = Field(min_length=1, max_length=15)
    discussion: list[Paragraph] = Field(min_length=1, max_length=20)
    conclusions: list[Paragraph] = Field(min_length=1, max_length=10)
    bibliography: list[BibliographyEntry] = Field(default_factory=list, max_length=120)
    italic_terms: list[str] = Field(default_factory=list, max_length=150,
                                    description="Exact scientific names to italicize in prose and references")


@dataclass(frozen=True)
class PageLinks:
    """One printed citation, with all distinct local pages for this occurrence."""
    number: int
    pages: tuple[tuple[int, str], ...]
    marker: dict | None = None


def italic_pattern(terms):
    terms = sorted(set(terms), key=len, reverse=True)
    if not terms:
        return None
    if any(not t.strip() or len(t) > 180 or any(c in t for c in "*[]\r\n") for t in terms):
        raise ValueError("斜体词条应为不带格式的学名。")
    return re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(map(re.escape, terms)) + r")(?![A-Za-z0-9_])")


def styled_runs(text, pattern):
    start = 0
    if pattern:
        for match in pattern.finditer(text, 0, len(text.partition(" DOI ")[0])):
            if start < match.start():
                yield text[start:match.start()], False
            yield match[0], True
            start = match.end()
    if start < len(text):
        yield text[start:], False


def review_evidence(table, overview, row_numbers):
    if not overview and row_numbers is None:
        return table
    findings = table["findings"]
    selected = range(1, len(findings) + 1) if row_numbers is None else dict.fromkeys(row_numbers)
    rows = []
    for number in selected:
        if not 1 <= number <= len(findings):
            raise ValueError(f"证据表没有第 {number} 行。")
        item = findings[number - 1]
        if overview:
            item = {key: item[key] for key in ("study", "group", "field", "value", "unit", "status", "note")}
        rows.append({"row_number": number, **item})
    result = {**table, "findings": rows}
    if row_numbers is not None:
        result.pop("coverage", None)
    return result


def compile_review(table, draft, links, *, require_used_metadata=False, reviewed=None):
    findings = table["findings"]
    for row in {*draft.abstract_evidence_rows, *draft.scope_evidence_rows}:
        _proof(findings, row)
    references = {}
    citations = []
    metadata = {}
    for entry in draft.bibliography:
        proof = _proof(findings, entry.evidence_row)
        key = _work_key(proof)
        if key in metadata:
            raise ValueError("同一论文只需提供一条参考文献信息。")
        if entry.doi and proof.get("doi") and normalize_doi(entry.doi) != normalize_doi(proof["doi"]):
            raise ValueError(f"第 {entry.evidence_row} 行的 DOI 与证据表不一致。")
        metadata[key] = entry

    blocks = []

    def line(style, value, uri=None):
        blocks.append((style, [(_plain(value), False, uri)]))

    def section(heading, paragraphs, section_id, style="Heading1"):
        line(style, heading)
        for position, paragraph in enumerate(paragraphs, 1):
            text = _plain(paragraph.text)
            spans = []
            mapped_rows = []
            start = 0
            for j, (end, rows) in enumerate(_citation_positions(paragraph, text)):
                claim_id = paragraph.claims[j].claim_id if paragraph.claims else f"{section_id}.{position}.{j+1}"
                choices = (reviewed or {}).get(claim_id, {})
                spans.append((text[start:end], False, None))
                targets = {}
                pages = {}
                local = {}
                material = ((r, match) for r in dict.fromkeys(rows)
                            for match in choices.get(r, [None]))
                for evidence_row, match in material:
                    proof = _proof(findings, evidence_row)
                    if match:
                        proof = match["proof"]
                    key = _work_key(proof)
                    entry = metadata.get(key)
                    target = links.resolve(proof, entry.doi if entry else "", entry.title if entry else "")
                    if key not in references:
                        references[key] = _reference(len(references) + 1, proof, entry, target)
                    ref = references[key]
                    if _link_rank(target) > _link_rank(ref):
                        ref.update(target)
                    number = ref["number"]
                    if number not in targets or _link_rank(target) > _link_rank(targets[number]):
                        targets[number] = target
                    if target["kind"] == "local" and target["physical_page"]:
                        pages.setdefault(number, {})[target["uri"]] = target["physical_page"]
                        local.setdefault(number, []).append({**(match or findings[evidence_row - 1]),
                                                           "proof": {**proof, "uri": target["uri"]}})
                    location = proof.get("location") or f"PDF 第 {proof['physical_page']} 页"
                    if proof.get("table"):
                        location += f"，表 {proof['table']}，行 {proof['row']}，列 {proof['column']}"
                    mapped_rows.append({"after_character": end, "claim_id": claim_id, "evidence_row": evidence_row, "reference": number,
                                        "location": location, "source_uri": proof["uri"], **target})
                markers = {}
                for number, items in local.items():
                    bound = [i for i in mapped_rows if i["reference"] == number
                             and i["after_character"] == end and i["kind"] == "local" and i["physical_page"]]
                    if any(row["proof"]["physical_page"] != i["physical_page"] for row, i in zip(items, bound)):
                        continue
                    items, slots = _distinct_targets(items)
                    token = overlay.bind(links.index, items)
                    if token:
                        markers[number] = {"id": token, "number": number, "title": items[0]["proof"]["title"],
                                           "items": [{"page": row["proof"]["physical_page"],
                                                      "uri": row["proof"]["uri"], "field": row["field"]}
                                                     for row in items]}
                        for i, slot in zip(bound, slots, strict=True):
                            i["marker"] = token
                            i["marker_item"] = slot
                spans.extend(_citation_group(targets, pages, markers))
                start = end
            spans.append((text[start:], False, None))
            record = {"section": heading, "paragraph": position, "evidence": mapped_rows}
            if paragraph.paragraph_id:
                record.update(paragraph_id=paragraph.paragraph_id,
                              claims=[{"claim_id": claim.claim_id, "evidence_rows": citation.evidence_rows}
                                      for claim, citation in zip(paragraph.claims, paragraph.citations)])
            citations.append(record)
            blocks.append(("Normal", spans))

    line("Title", draft.title)
    line("Heading1", "摘要")
    line("Normal", draft.abstract)
    line("Normal", "关键词　" + "、".join(draft.keywords))
    section("引言", draft.introduction, "introduction")
    line("Heading1", "文献范围")
    line("Normal", draft.scope)
    line("Heading1", "主题综合")
    for i, item in enumerate(draft.sections, 1):
        section(item.heading, item.paragraphs, f"theme-{i}", style="Heading2")
    section("讨论与局限", draft.discussion, "discussion")
    section("结论", draft.conclusions, "conclusions")
    if require_used_metadata and set(metadata) - set(references):
        raise ValueError("参考文献信息含有正文未引用的论文。")
    line("Heading1", "参考文献")
    for item in references.values():
        line("Bibliography", f"[{item['number']}] {item['display']}", item["uri"])
    return blocks, citations, references


def _citation_positions(paragraph, text):
    groups = {}
    if paragraph.citations:
        if paragraph.evidence_rows:
            raise ValueError("每段请选择整段引文或按主张标注。")
        for citation in paragraph.citations:
            anchor = _plain(citation.after)
            start = text.find(anchor)
            if not anchor or start < 0 or text.find(anchor, start + 1) >= 0:
                raise ValueError(f"引文定位短语必须在段落中唯一出现：{anchor}")
            end = start + len(anchor.rstrip("。．.!！?？,，、;；:：… "))
            if end == start:
                raise ValueError("引文需贴在要支持的文字之后。")
            groups.setdefault(end, []).extend(citation.evidence_rows)
    elif paragraph.evidence_rows:
        end = len(text.rstrip("。．.!！?？,，、;；:：… "))
        if not end:
            raise ValueError("引文需贴在要支持的文字之后。")
        groups[end] = paragraph.evidence_rows
    else:
        raise ValueError("正文段落至少需要一条证据引用。")
    return sorted(groups.items())


def _citation_group(targets, pages, markers):
    # Even a repeat citation can have a new page. Keep every number clickable.
    single = len(targets) == 1
    if not single:
        yield "[", True, None
    for pos, number in enumerate(sorted(targets)):
        if pos:
            yield ",", True, None
        locations = pages.get(number, {})
        link = targets[number]["uri"]
        if len(locations) > 1 or number in markers:
            link = PageLinks(number, tuple((p, u) for u, p in locations.items()), markers.get(number))
        yield f"[{number}]" if single else str(number), True, link
    if not single:
        yield "]", True, None


def _link_rank(target):
    if target["kind"] == "local":
        return 3 if target["physical_page"] else 2
    return int(bool(target["uri"]))


def _proof(findings, row):
    if 1 <= row <= len(findings):
        item = findings[row - 1]
        proof = item["proof"] or {}
        uri = proof.get("uri", "")
        if (item["status"] in {"已定位", "库外摘录"} and uri
                and urlsplit(uri).scheme in {"http", "https", "file"} and not any(c in uri for c in "<>\r\n")):
            return proof
    raise ValueError(f"证据表第 {row} 行缺少已核对的出处。")


def _work_key(proof):
    return normalize_doi(proof.get("doi")) or proof.get("document_id") or urldefrag(proof["uri"]).url


def _reference(number, proof, entry, target):
    entry = entry or BibliographyEntry(evidence_row=1)
    title = _plain(entry.title or proof["title"])
    publication = _plain(entry.publication)
    fields = [_plain(entry.authors), title]
    if publication:
        journal, *details = re.split(r"[,，]", publication, maxsplit=3)
        if details and entry.year and details[0].strip() == str(entry.year):
            details.pop(0)
        if len(details) == 2 and re.fullmatch(r"\d+(?:\([\w–-]+\))?", details[0].strip()):
            details = [f"{details[0].strip()}: {details[1].strip()}"]
        publication = ", ".join(part.strip() for part in (journal, str(entry.year or ""), *details) if part.strip())
        fields.append(publication)
    elif entry.year:
        fields.append(str(entry.year))
    doi = normalize_doi(entry.doi or proof.get("doi"))
    if re.fullmatch(r"10\.\d{4,9}/[^\s<>]+", doi):
        fields.append(f"DOI {doi}")
    return {"number": number, "display": ". ".join(part.rstrip("。.") for part in fields if part) + ".",
            **target, "complete": bool(title and entry.authors.strip() and entry.year and entry.publication.strip())}


def _plain(value):
    return " ".join(value.split())


def review_markdown(blocks, italic_terms=(), *, doi_links=False):
    """Render citations as text for Markdown previews that display raw HTML literally."""
    prefixes = {"Title": "# ", "Heading1": "## ", "Heading2": "### ", "Normal": "", "Bibliography": ""}
    pattern = italic_pattern(italic_terms)
    lines = []
    for style, spans in blocks:
        pieces = []
        for text, elevated, link in spans:
            for part, italic in styled_runs(text, None if elevated else pattern):
                escaped = re.sub(r"([\\\[\]_*`<>&])", r"\\\1", part)
                if isinstance(link, PageLinks) and link.marker:
                    escaped = f"[{escaped}]({overlay.markdown_path(link.marker['id'])})"
                elif doi_links and elevated and link:
                    escaped = f"[{escaped}]({link})"
                pieces.append(f"*{escaped}*" if italic else escaped)
        lines.append(prefixes[style] + "".join(pieces))
    return "\n\n".join(lines) + "\n"


def _distinct_targets(rows):
    """Collapse only identical locations inside one citation. Keep the evidence ledger intact."""
    unique, slots, seen = [], [], {}
    for row in rows:
        p = row["proof"]
        key = (p.get("file_sha256"), p.get("uri"), p.get("physical_page"), p.get("quote"),
               row.get("value"), json.dumps([p.get("bbox"), p.get("focus_boxes"), p.get("table_note")]))
        if key not in seen:
            seen[key] = len(unique)
            unique.append(row)
        slots.append(seen[key])
    return unique, slots


def _page_links(value, link, language):
    first = escape(link.pages[0][1], quote=True)
    metadata = ""
    extra = ""
    if link.marker:
        data = json.dumps(link.marker, ensure_ascii=False, separators=(",", ":"))
        metadata = f' data-evidence="{escape(data, quote=True)}"'
        extra = ' data-evidence=""'
    if len(link.pages) == 1:
        return f'<a href="{first}"{metadata}>{value}</a>'
    label = "选择证据页" if language == "zh-CN" else "Evidence pages"
    choices = []
    for page, url in link.pages:
        page_label = f"第 {page} 页" if language == "zh-CN" else f"p. {page}"
        choices.append(f'<a data-cite="{link.number}"{extra} href="{escape(url, quote=True)}">{page_label}</a>')
    return (f'<span class="cite-pages"><a href="{first}" aria-label="{value} · {label}"{metadata}>{value}</a>'
            f'<span class="page-list" role="group" aria-label="{label}">{"".join(choices)}</span></span>')


def review_html(blocks, italic_terms=()):
    tags = {"Title": "h1", "Heading1": "h2", "Heading2": "h3", "Normal": "p", "Bibliography": "p"}
    prose = " ".join(text for style, spans in blocks if style in {"Title", "Normal"} for text, _, _ in spans)
    han_characters = len(re.findall(r"[\u3400-\u9fff]", prose))
    latin_words = len(re.findall(r"[A-Za-z]+", prose))
    language = "zh-CN" if han_characters > latin_words else "en"
    pattern = italic_pattern(italic_terms)
    lines = []
    for style, spans in blocks:
        tag = tags[style]
        content = []
        elevated = False
        for text, superscript, uri in spans:
            if elevated != superscript:
                content.append("<sup>" if superscript else "</sup>")
                elevated = superscript
            value = "".join(f"<i>{escape(part)}</i>" if italic else escape(part)
                            for part, italic in styled_runs(text, None if superscript else pattern))
            if isinstance(uri, PageLinks):
                content.append(_page_links(value, uri, language))
            else:
                content.append(f'<a href="{escape(uri, quote=True)}">{value}</a>' if uri else value)
        if elevated:
            content.append("</sup>")
        lines.append(f"<{tag}>{''.join(content)}</{tag}>")
    title = escape(blocks[0][1][0][0])
    body = "\n".join(lines)
    css, script = overlay.assets() if "data-evidence=" in body else ("", "")
    return f"""<!doctype html>
<html lang="{language}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
html[lang="zh-CN"] {{
  --body-font: "Times New Roman", SimSun, "Songti SC", "Noto Serif CJK SC", serif;
  --heading-font: SimHei, "Heiti SC", "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
  --title-size: clamp(1.55rem, 3vw, 2rem);
  --leading: 1.65;
}}
html[lang="en"] {{
  --body-font: Harding, Georgia, "Times New Roman", serif;
  --heading-font: var(--body-font);
  --title-size: clamp(1.9rem, 4vw, 2.55rem);
  --leading: 1.6;
}}
body {{ max-width: 46rem; margin: 3rem auto; padding: 0 1.5rem; color: #222;
       font: 1.0625rem/var(--leading) var(--body-font); }}
h1, h2, h3 {{ font-family: var(--heading-font); font-weight: 700; line-height: 1.35; }}
h1 {{ font-size: var(--title-size); }}
h2 {{ font-size: 1.325rem; }}
h3 {{ font-size: 1.125rem; }}
a {{ color: inherit; text-underline-offset: .2em; }}
sup {{ white-space: nowrap; }}
sup::before {{ content: "\\2060"; }}
sup a {{ text-decoration: none; }}
sup a:hover, sup a:focus-visible {{ text-decoration: underline; }}
.cite-pages {{ position: relative; }}
.cite-pages > a {{ border-bottom: 1px dotted currentColor; }}
.page-list {{ display: none; position: absolute; z-index: 2; left: 50%; top: 100%;
  transform: translateX(-50%); width: max-content; max-width: min(15rem, 80vw);
  max-height: 9rem; overflow: auto; flex-wrap: wrap; padding: .2rem; background: white;
  border: 1px solid #ddd; border-radius: .5rem; box-shadow: 0 3px 12px #0002;
  font: 14px/1.6 system-ui, sans-serif; }}
.cite-pages:hover .page-list, .cite-pages:focus-within .page-list {{ display: flex; }}
.page-list a {{ padding: .25rem .55rem; white-space: nowrap; }}
.page-list a:hover, .page-list a:focus-visible {{ background: #f1f3f5; border-radius: .3rem; }}
@media (max-width: 960px) {{
  .page-list {{ flex-flow: column nowrap; max-width: 5rem; }}
  .page-list a {{ padding-inline: .35rem; }}
}}
@media print {{
  .page-list {{ display: none !important; }}
  .cite-pages > a {{ border: none; }}
  body {{ max-width: none; margin: 0; padding: 0; }}
  html[lang="zh-CN"] body {{ font-size: 10.5pt; line-height: 1.5; }}
}}
</style>
{css}
</head>
<body><article>
{body}
</article>{script}</body>
</html>
"""
