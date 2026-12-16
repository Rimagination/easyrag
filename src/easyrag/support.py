"""Check prose and measured values at the claim occurrence, independently of citation formatting.

The host agent judges entailment. The plugin verifies that each proposed witness
belongs to the original, restores its sentence and rejects unsupported release.
"""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import re
from typing import Literal
import unicodedata

from pypdfium2.raw import FPDFText_GetUnicode
from pydantic import BaseModel, Field
import pypdfium2 as pdfium

from .documents import _quote_rects
from .review import _citation_positions, _plain, _proof
from .review_plans import _display_measurement, draft_sections
from .source_links import open_exact_pdf
from .support_context import context_options, verify_context
from .support_numbers import measure, numeric
from .qualifications import gaps

# Old releases did not check qualifiers independently of the agent's term list.
_CHECK_VERSION = 2


class EvidenceMatch(BaseModel):
    row: int = Field(ge=1)
    point: str = Field(min_length=2, max_length=500, description="Exact part of the final claim supported by this row")
    basis: Literal["observation", "association", "model", "interpretation", "example", "method"]
    required_terms: list[str] = Field(min_length=1, max_length=12, description=(
        "Before choosing anchors, name the concepts the point requires, in the paper's language. "
        "Use discriminating terms for the entity, comparison, method or outcome. All must occur "
        "across this row's selected sentences. Include at least one for each passage."))
    context_id: str = Field(default="", max_length=24, description=(
        "Copy the most relevant ID from this row's cross_context if offered. Compare the other passage "
        "and explain the result in reason. Include material qualifications in the anchors or narrow the text."))
    anchors: list[str] = Field(default_factory=list, max_length=6,
        description="Short verbatim search strings in this paper, one per needed sentence. Empty reuses the original witness.")
    reason: str = Field(min_length=6, max_length=500, description="Explain correspondence and limits, including any excluded group, model or proxy.")


class ClaimDecision(BaseModel):
    claim_id: str
    original: str = Field(min_length=1, max_length=5000)
    narrow_to: str | None = Field(default=None, min_length=2, max_length=900)
    scope: Literal["reported", "synthesis", "recommendation"]
    matches: list[EvidenceMatch] = Field(min_length=1, max_length=20)


def _key(text):
    # Ignore line-wrap artifacts only for finding candidates. Rendering requires
    # a unique literal match in the unmodified PDFium text, including punctuation.
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def _leading_clause(text):
    """Allow only a single open clause at the page edge or before trailing floats."""
    body = re.split(r"(?im)^[ \t]*(?:FIGURE|TABLE)\s+\d+[.:\s]", text)[0].rstrip()
    if not body.endswith((",", "，")):
        return ""
    part = re.split(r"(?<=[.!?。！？])\s+", body)[-1].strip()
    return part if 18 <= len(part) <= 420 and part[0].isupper() and "|" not in part else ""


def sentence(text, anchor, *, number=None, allow_continuation=False):
    """Return the shortest complete source sentence(s) enclosing a unique hint."""
    positions = []
    chars = []
    for i, c in enumerate(text):
        z = _key(c)
        chars.append(z)
        positions.extend([i] * len(z))
    source = "".join(chars)
    term = _key(anchor)
    left = source.find(term)
    if (not term or (len(term) < 5 and not number)) or left < 0 or source.find(term, left + 1) >= 0:
        return ""
    first, last = positions[left], positions[left + len(term)-1]
    start = 0
    for end in re.finditer(r"[。！？]|[.!?](?=\s+|$)", text):
        pos = end.end()
        if end[0] == "." and re.search(r"(?:(?<!°)\b[A-Z]|\bet al|\bFigs?|\be\.g|\bi\.e|\bDr|\bvs|\bca)\.$", text[max(0,pos-12):pos]):
            continue
        if pos <= first:
            start = pos
        elif pos > last:
            value = text[start:pos].strip()
            # PDF text can place consecutive section labels or a running head
            # directly before a sentence. Never remove part of the search hint.
            marker = re.search(r"(?im)^(?:results|methods|discussion|abstract)[ \t]*\r?\n(?=[A-Z])", value)
            if marker and _key(anchor) in _key(value[marker.end():]):
                value = value[marker.end():]
            value = re.sub(
                r"^(?:(?:\d+\s+of\s+\d+\s*\|[^\r\n]{1,75}et al\.|"
                r"[A-Z][^\r\n]{0,56}et al\.\s*\|\s*\d+\s+of\s+\d+|"
                r"\d+(?:\.\d+)*\s*\|[^\r\n.!?]{1,84}"
                r"(?:\r?\n[a-z][^\r\n.!?]{0,27}(?=\r?\n[A-Z]))?)[^\S\r\n]*\r?\n)+",
                "", value)
            value = re.sub(r"^(?:[\d.\s|]*\b(?:discussion|results|abstract|conclusions?)\b[ \t]*\r?\n)+", "", value, flags=re.I)
            value = re.sub(r"^\([rR]\s*=.{1,65}?\)\s*(?=[A-Z])", "", value)
            value = re.sub(r"^(?:\d+\s*(?:of\s+\d+)?\s*\|\s*[^\n]{1,55}et al\.|"
                           r"\d+(?:\.\d+)*\s*\|\s*[^\n.]{2,85}(?:\r?\n[^\n.]{2,28})?)\r?\n"
                           r"(?=[A-Z])", "", value)
            if re.match(r"^(?:Discussion|Results|Abstract)\s*\r?\n", text[start:pos].strip(), re.I):
                value = re.sub(r"^[^\n.!?]{4,65}\r?\n[a-z][^\n.!?]{2,28}\r?\n(?=[A-Z])", "", value)
            # Running heads can be in the opposite order on odd/even pages.
            value = re.sub(r"^\|?\s*[A-Z][A-Z .\-]{1,55}\s+et al\.\s*\|?\s*\d{1,6}\s*\r?\n", "", value)
            # Remove short standalone section labels only before a new sentence opening.
            value = re.sub(r"^[A-Z][a-z-]+(?: [a-z-]+){0,4}\r?\n"
                           r"(?=As (?:predicted|expected)|Among |Across |We |The |In (?:this|the) )","",value)
            value = re.sub(r"^\s*\d+(?:\.\d+)*\s*\|\s*(?:RESULTS|METHODS|DISCUSSION|ABSTRACT)\s*\r?\n",
                           "", value, flags=re.I)
            if _key(anchor) not in _key(value):
                return ""
            # Avoid returning a column break, abstract header or partial sentence
            # at the start of an unrelated page as a complete statement.
            if start == 0 and value and value[0].islower() and not allow_continuation:
                return ""
            if re.search(r"(?:\b\d+(?:\.\d+)?\s+){5,}", value):
                return ""
            return value if 10 <= len(value) <= 850 else ""
    return ""


def _eligible(item):
    p = item.get("proof") or {}
    return (item.get("status") == "已定位" and p.get("physical_page") and p.get("file_sha256")
            and p.get("quote") and p.get("document_id")
            and (numeric(item) or any(c.isalpha() for c in item.get("value", ""))))


def groups(rendered, table):
    for section, paragraphs in draft_sections(rendered).items():
        for n, par in enumerate(paragraphs, 1):
            text = _plain(par.text)
            start = 0
            for j, (end, rows) in enumerate(_citation_positions(par, text)):
                for row in rows:
                    _proof(table["findings"], row)
                rows = list(dict.fromkeys(rows))
                selected = {i: table["findings"][i-1] for i in rows if _eligible(table["findings"][i-1])}
                if selected:
                    claim = par.claims[j] if par.claims else None
                    key = claim.claim_id if claim else f"{section}.{n}.{j+1}"
                    span = claim.span if claim else text[start:end].lstrip("。．.!！?？,，、;；:：… ")
                    raw = json.dumps([text, rows, selected], ensure_ascii=False, sort_keys=True)
                    yield key, {"text": span, "section": section, "rows": selected,
                                "position": (section, n-1, j), "signature": sha256(raw.encode()).hexdigest()}
                start = end


def _terms(text):
    return set(re.findall(r"[a-z]{4,}", text.lower()) + re.findall(r"(?=([\u4e00-\u9fff]{2}))", text))


class Paper:
    """Only search inside the version of the document used by this row."""
    def __init__(self, index, proof):
        self.index = index
        self.proof = proof
        self.pages = {}
        with index.connect() as db:
            self.chunks = [(r[0], r[1]) for r in db.execute(
                "SELECT page, quote FROM evidence JOIN documents d ON d.id=evidence.document_id "
                "WHERE document_id=? AND d.file_sha256=? AND d.source=? AND page IS NOT NULL ORDER BY ordinal",
                (proof["document_id"], proof["file_sha256"], proof["source"]))]
        self.page_keys = {}
        for n, chunk in self.chunks:
            self.page_keys[n] = self.page_keys.get(n, "") + _key(chunk)
        if not self.chunks:
            raise ValueError("证据原件或索引已变化，需重新定位。")

    def candidates(self, terms, omit=None, limit=3, *, required=()):
        words = _terms(terms)
        ranked = []
        for n, quote in self.chunks:
            if n == omit:
                continue
            # A match of a missing concept takes priority over shared background words.
            score = len(words & _terms(quote))
            if required:
                normalized = _key(quote)
                score += (len(words) + 1) * sum(_key(t) in normalized for t in required)
            if score:
                ranked.append((score, n, quote))
        return [{"page": n, "quote": quote[:1000]} for _, n, quote in sorted(ranked, reverse=True)[:limit]]

    def _page(self, page, n):
        if n not in self.pages:
            with closing(page.get_textpage()) as tp:
                self.pages[n] = "".join(chr(FPDFText_GetUnicode(tp, i)) for i in range(tp.count_chars()))
        return self.pages[n]

    def resolve(self, seed, preferred, *, number=None):
        token = _key(seed)
        if not token or (len(token) < 5 and not number):
            return None
        pages = list(dict.fromkeys([preferred, *(n for n, text in self.page_keys.items() if token in text)]))
        with open_exact_pdf(self.index, self.proof) as (path, stream, _), closing(pdfium.PdfDocument(stream)) as pdf:
            for n in pages:
                if not 1 <= n <= len(pdf):
                    continue
                with closing(pdf[n-1]) as page:
                    text = self._page(page, n)
                    quote = sentence(text, seed, number=number)
                    leading = {}
                    if not quote and n > 1 and number is None:
                        tail = sentence(text, seed, allow_continuation=True)
                        if re.match(r"(?:resulting|suggesting|indicating|showing|yielding|whereas|which|with)\b", tail):
                            with closing(pdf[n-2]) as prev:
                                first = _leading_clause(self._page(prev, n-1))
                                if first and _quote_rects(prev, first, ""):
                                    leading["lead_in"] = {"physical_page": n-1, "searched": True,
                                                          "uri": path.as_uri() + "#page=" + str(n-1),
                                                          "quote": first}
                                    quote = tail
                    if quote and _quote_rects(page, quote, ""):
                        return {"physical_page": n, "uri": path.as_uri() + "#page=" + str(n),
                                "quote": quote, "searched": n != preferred, **leading}
        return None


_NEG = re.compile(r"\b(?:no (?:evidence|significant|association|difference)|not significant\w*|"
                  r"lack of significant|not statistically|neither showed|did not detect)\b|未(?:检出|发现|达)|不显著", re.I)
_LACK = re.compile(r"不显著|未|没有|未见|无显著|无关联|not\b|no\b|neither|lack of|didn.t", re.I)
_OVER = re.compile(r"证明了?|证实了?|必然|导致|造成|确证|确定了|完全排除|\b(?:causes?|proves?|demonstrates? that)\b", re.I)
_ABSOLUTE = re.compile(r"一律|无一例外|所有物种|均能|普遍(?:能|会|适用)|\b(?:always|universally|all species)\b", re.I)
_TENTATIVE = re.compile(r"可能|提示|推断|推测|估计|假说|或许|潜在|模型|模拟|预测|may\b|might\b|suggest|estimated|model|potential", re.I)
_HEDGE = re.compile(r"\b(?:probably|likely|may|might|suggests?|hypothesi[sz]e|could)\b|推测|可能", re.I)
_SCOPE = re.compile(r"本次|本文|本综述|上述|这些|案例|纳入|所引|所选|研究中|研究里|样本|限于|本组|these |included |in this |we (?:suggest|recommend)", re.I)
_ADVICE = re.compile(r"建议|(?:本文|本综述|我们)提出|可考虑|宜将|本文认为|we (?:suggest|recommend|propose)", re.I)


def issues(point, sentence_text, basis):
    """Conservative contradictions. Semantic interpretation still belongs to the reading agent."""
    flags = []
    # Match the reading order across PDF soft hyphens, without changing the quote we display.
    sentence_text = re.sub(r"(?<=\w)(?:[\x02\u00ad]\s*|[-‐]\s*\r?\n\s*)(?=\w)", "", sentence_text)
    sentence_text = " ".join(sentence_text.split())
    if _OVER.search(point) and not _TENTATIVE.search(point):
        flags.append("关联、模型或假说不支持确定性因果表述")
    if _NEG.search(sentence_text) and not _LACK.search(point) and re.search(
            r"有显著|显著(?:的?基因流|增加|提高|上升|下降|降低|相关|差异|变化)|significant", point, re.I):
        flags.append("原文否定或未达显著，主张遗漏否定")
    if (_NEG.search(point) and not _NEG.search(sentence_text)
            and re.search(r"\b(?:was|were|is|are) (?:statistically )?significant\b|\bsignificantly (?:increased|decreased|higher|lower)|差异显著", sentence_text, re.I)
            and not re.search(r"并非|未达|不显著|not\b|neither|non.?significant|marginally|borderline", sentence_text, re.I)):
        flags.append("原文明确报告显著结果，需核对子组和方向后再写未检出")
    if _HEDGE.search(sentence_text) and re.search(r"检出|确认|证实|证明|确定|confirmed|detected", point, re.I) and not _TENTATIVE.search(point):
        flags.append("推断写成了直接检出")
    if re.search(r"\b(?:in the absence of|only when|only if|after excluding)\b", sentence_text, re.I) and not re.search(
            r"条件|排除|去除|移除|剔除|不含|仅在|缺少|没有|only|exclud|absence", point, re.I):
        flags.append("主张缺少原文的前提条件")
    if basis == "model" and not _TENTATIVE.search(point):
        flags.append("模型结果需标明模拟、估计或推断")
    if _ABSOLUTE.search(point):
        flags.append("结论超出了本次适用范围")
    return flags


def _prose(row, highlight, point):
    # This is an occurrence-specific passage, never mutate the shared evidence row.
    proof = {k: v for k, v in row["proof"].items() if k not in {"location", "evidence_id", "page_label"}}
    proof.update({k: highlight[k] for k in ("quote", "physical_page", "uri")})
    if "boxes" in highlight:
        proof.update(focus_boxes=highlight["boxes"], table_note=highlight.get("table_note",""))
        proof["bbox"] = highlight["boxes"][0]
    elif numeric(row):
        proof.pop("bbox",None)
    return {**row, "proof": proof, "field": point, "value": highlight["quote"]}


def _caption(rows, match):
    """Use the row's own labels for a table and expand planned values in prose."""
    row = rows[match.row]
    proof = row["proof"]
    if proof.get("table"):
        labels = [label["text"] for axis in ("column_labels", "row_labels")
                  for label in proof.get(axis, []) if label.get("text")]
        return " · ".join([*labels, _display_measurement(row)])
    def fill(m):
        other = rows.get(int(m[1]))
        return _display_measurement(other) if other is not None else "…"
    return re.sub(r"\{\{measure:(\d+)\}\}", fill, match.point)


def approved_rows(group, decision):
    return {item["row"]: [_prose(group["rows"][item["row"]], h,
                                item.get("caption", item["point"])) for h in item["highlights"]]
            for item in decision["matches"]}


def _current(g, decision):
    return (decision.get("check_version") == _CHECK_VERSION and decision.get("cross_checked")
            and decision["signature"] == g["signature"] and
            all(m.get("required_terms") for m in decision["matches"]))


def active(rendered, table, state):
    """A text change invalidates the affected paragraph and downstream synthesis."""
    keys = dict(groups(rendered, table))
    saved = state.get("claims", {})
    valid = {k: saved[k] for k, g in keys.items() if k in saved and _current(g, saved[k])}
    if len(valid) != len(saved):
        valid = {k: d for k, d in valid.items() if d["scope"] == "reported"}
    pending = [k for k in keys if k not in valid]
    if keys and (pending or state.get("abstract") != rendered.abstract):
        pending.append("abstract")
    rows = {k: approved_rows(keys[k], d) for k, d in valid.items()}
    return {"required": len(keys), "checked": len(valid), "pending": pending,
            "numeric_claims": sum(any(numeric(row) for row in g["rows"].values()) for g in keys.values()),
            "cross_passages": sum(bool(m.get("compared") and m["compared"]["id"] != "unrelated")
                                  for d in valid.values() for m in d["matches"])}, rows


def _paper(cache, index, item):
    proof = item["proof"]
    ident = (proof["source"], proof["document_id"], proof["file_sha256"])
    if ident not in cache:
        cache[ident] = Paper(index, proof)
    return cache[ident]


def inspect(index, rendered, table, state, claim_ids, query):
    report, _ = active(rendered, table, state)
    items, papers = [], {}
    by_id = dict(groups(rendered, table))
    repeated = Counter(n for g in by_id.values() for n in g["rows"])
    selected = claim_ids or [k for k in report["pending"] if k in by_id][:4]
    for k in selected:
        if k not in by_id:
            raise ValueError(f"当前稿件没有待检查的本地主张 {k}。")
        g = by_id[k]
        rows = []
        for n, row in g["rows"].items():
            p = row["proof"]
            paper = _paper(papers, index, row)
            flags = []
            if numeric(row):
                try:
                    candidate = " ".join(h["quote"] for h in measure(paper,row))
                except ValueError as e:
                    flags.append(str(e))
                    candidate = ""
            else:
                proposed = paper.resolve(row["value"], p["physical_page"])
                candidate = proposed["quote"] if proposed else ""
                if proposed and proposed.get("lead_in"):
                    candidate = proposed["lead_in"]["quote"] + " " + candidate
            flags.extend(issues(g["text"], candidate, "interpretation"))
            if repeated[n] > 1:
                flags.append("同一证据行用于多个主张，需核实本处论点")
            more = []
            if query or flags or not candidate:
                more = paper.candidates(query or (row["field"] + " " + row["value"]), limit=3 if query else 1)
            rows.append({"row": n, "title": p["title"], "page": p["physical_page"], "old": row["value"],
                         "sentence": candidate, "flags": flags, "candidates": more,
                         "cross_context": context_options(paper,row),
                         "measurement": p.get("measurement") or ({"value":row["value"]} if numeric(row) else None)})
        # Without the author's assignment, a multi-paper sentence cannot yet
        # be attributed to a particular study. Its checks run at submission.
        missing = []
        if len({v["proof"]["file_sha256"] for v in g["rows"].values()}) == 1:
            missing = gaps(g["text"], [v["sentence"] for v in rows], paper)
        items.append({"claim_id": k, "original": g["text"], "section": g["section"], "rows": rows,
                      "qualifier_gaps": missing,
                      "review": state.get("claims", {}).get(k) if k not in report["pending"] else None})
    return {"support": report, "claims": items, "abstract": rendered.abstract,
            "next_step": "Inspect qualifier_gaps and verify any suggested methods or tests on the original page. Read cross_context for each row. Copy a relevant context_id if offered and explain any qualification in reason. "
                         "For measured values retain the exact {{measure:N}} in point. The original sentence or table is bound automatically. "
                         "Never approve a guess. Use a targeted source-language query for more passages."}


def edit_claims(draft, original, decisions):
    revised = draft.model_copy(deep=True)
    seen = set()
    for decision in decisions:
        k = decision.claim_id
        if k not in original or k in seen or decision.original != original[k]["text"]:
            raise ValueError(f"主张 {k} 重复、已变化或不属于当前修订。")
        seen.add(k)
        if decision.narrow_to is None:
            continue
        sec, pos, j = original[k]["position"]
        par = draft_sections(revised)[sec][pos]
        old, new = decision.original, decision.narrow_to
        if par.text.count(old) != 1:
            raise ValueError(f"无法唯一定位主张 {k}，请按段落修订。")
        par.text = par.text.replace(old, new)
        if par.claims:
            par.claims[j].span = new
        elif par.citations:
            cite = next((c for c in par.citations if old.endswith(_plain(c.after).rstrip("。．.!！?？,，、;；:：… "))), None)
            if not cite:
                raise ValueError("无法安全改动行内引文，请按段落修订。")
            cite.after = new[-500:]
    return revised


def assess(index, groups_before, rendered, table, existing, decisions, checked_abstract):
    current = dict(groups(rendered, table))
    if current.keys() != groups_before.keys():
        raise ValueError("主张位置改变，需要重新读取证据。")
    saved = {k: v for k, v in existing.get("claims", {}).items()
             if k in current and _current(current[k], v)}
    if (len(saved) != len(existing.get("claims", {})) or
            any(g["signature"] != groups_before[k]["signature"] for k, g in current.items())):
        saved = {k: d for k, d in saved.items() if d["scope"] == "reported"}
    papers, failures = {}, []
    for decision in decisions:
        k = decision.claim_id
        g = current[k]
        text = g["text"]
        if set(g["rows"]) != {d.row for d in decision.matches} or len(g["rows"]) != len(decision.matches):
            raise ValueError(f"{k} 必须逐行核对，不能删除或重复原有证据。")
        if decision.scope == "reported" and _ADVICE.search(text):
            raise ValueError(f"{k} 请将建议与论文直接报告的结果分开。")
        if _ABSOLUTE.search(text) or (decision.scope != "reported" and not _SCOPE.search(text)):
            raise ValueError(f"{k} 请将综合或建议明确限定到本文、纳入案例或目标范围。")
        if decision.scope == "recommendation" and not _ADVICE.search(text):
            raise ValueError(f"{k} 需要标明这是作者建议。")
        if all(d.basis == "example" for d in decision.matches) and decision.scope == "reported":
            raise ValueError(f"{k} 案例不能代替直接实证，请限定综合范围。")
        works = dict.fromkeys(row["proof"]["file_sha256"] for row in g["rows"].values())
        if len(works) > 1 and decision.scope == "reported":
            raise ValueError(f"{k} 引用了多项研究，需明确综合范围或标明建议。")
        covered = text
        for point in sorted((d.point for d in decision.matches), key=len, reverse=True):
            if text.count(point) != 1:
                raise ValueError(f"{k} 子句需在本主张中唯一。")
            covered = covered.replace(point, "")
        for part in re.split(r"[。！？;；]|\.\s", covered):
            if len(_key(part)) >= 10 and not (decision.scope != "reported" and _ADVICE.search(part)):
                raise ValueError(f"{k} 尚有未分配证据的文字，请按分句核对或收窄：{part[:100]}")
        checked = []
        for d in decision.matches:
            item = g["rows"][d.row]
            paper = _paper(papers, index, item)
            highlights = []
            flags = []
            if d.point not in text or not d.point.strip():
                raise ValueError(f"{k} 行 {d.row} 必须绑定修改后的原文子句。")
            is_number = numeric(item)
            if is_number:
                placeholder = "{{measure:" + str(d.row) + "}}"
                if "{{measure:" in text and placeholder not in d.point:
                    flags.append("数值分句未绑定本行的量化占位符 " + placeholder)
                try:
                    highlights = measure(paper,item)
                except ValueError as e:
                    flags.append(str(e))
            primary_count = len(highlights)
            lead_ins = []
            # For numbers the measured original is mandatory. Additional anchors
            # can supply a comparison or definition but cannot replace it.
            for seed in (d.anchors if is_number else (d.anchors or [item["value"]])):
                match = paper.resolve(seed, item["proof"]["physical_page"])
                if not match:
                    flags.append("原件中未找到可唯一定位的完整句")
                    continue
                leading = match.pop("lead_in", None)
                if leading and leading not in highlights:
                    lead_ins.append(leading)
                    highlights.append(leading)
                if match not in highlights:
                    highlights.append(match)
            terms = list(dict.fromkeys(t.strip() for t in d.required_terms))
            if any(not 2 <= len(_key(t)) <= 90 for t in terms):
                raise ValueError(f"{k} 行 {d.row} 需给出有区分度的原文概念或短语。")
            texts = [_key(h["quote"]) for h in highlights]
            missing = [t for t in terms if not any(_key(t) in s for s in texts)]
            if missing:
                flags.append("证据缺少分句要求的概念：" + "、".join(missing))
            if any(h not in lead_ins and not any(_key(t) in _key(h["quote"]) for t in terms)
                   for h in highlights[primary_count:]):
                flags.append("存在与分句要求无关的高亮，请移除或核对其作用")
            flags.extend(issues(d.point, " ".join(h["quote"] for h in highlights), d.basis))
            options = context_options(paper, item)
            context, problems = verify_context(options, d.context_id, [h["quote"] for h in highlights], d.point)
            flags.extend(problems)
            if flags:
                failures.append({"claim_id": k, "row": d.row, "issues": flags, "cross_context":options, "follow_up": paper.candidates(
                    " ".join(terms), required=missing or terms, limit=3)})
            checked.append({**d.model_dump(), "highlights": highlights, "compared":context,
                            "caption":_caption(g["rows"],d)})
        # Check each study separately. Reused evidence from another claim cannot
        # supply a missing sample definition, even on the very same page.
        for work in works:
            matches = [m for m in checked if g["rows"][m["row"]]["proof"]["file_sha256"] == work]
            point = text if len(works) == 1 else "。".join(dict.fromkeys(m["point"] for m in matches))
            row = matches[0]["row"]
            paper = _paper(papers, index, g["rows"][row])
            missing = gaps(point, [h["quote"] for m in matches for h in m["highlights"]], paper)
            if missing:
                failures.append({"claim_id": k, "row": row, "study_rows": [m["row"] for m in matches],
                                 "issues": [item["issue"] for item in missing], "qualifier_gaps": missing})
        saved[k] = {"check_version": _CHECK_VERSION, "cross_checked": True,
                    "signature": g["signature"], "scope": decision.scope,
                    "original": decision.original, "text": text, "matches": checked}
    if failures:
        return None, failures
    if checked_abstract is not None and _ABSOLUTE.search(rendered.abstract):
        raise ValueError("请核对最终摘要并限制结论范围。")
    return {"claims": saved, "abstract": rendered.abstract if checked_abstract is not None else None}, []


def answer_witnesses(index, summary, rows):
    """Restore complete sentences also for quick prose answers. Never move a
    chat reference to another page under the original evidence ID."""
    papers = {}
    results = []
    for n, row in enumerate(rows, 1):
        if not _eligible(row):
            results.append(row)
            continue
        paper = _paper(papers, index, row)
        pg = row["proof"]["physical_page"]
        highlights = []
        flags = []
        if numeric(row):
            try:
                hits = measure(paper,row)
                if len(hits) != 1 and (not row["proof"].get("table") or not hits
                                      or hits[0]["physical_page"] != pg or any(not h.get("boxes") for h in hits)):
                    raise ValueError("续表的数值和表头需逐页核验")
                highlights = hits
            except ValueError as e:
                flags.append(str(e))
        else:
            match = paper.resolve(row["value"], pg)
            if match and not match.get("lead_in") and match["physical_page"] == pg:
                highlights = [match]
            else:
                flags.append("请补读能在原页唯一定位的完整证据")
        if highlights:
            quotes = [hit["quote"] for hit in highlights]
            for occurrence in re.finditer(re.escape(f"[[{n}]]"), summary):
                claim = re.split(r"[。！？\n]|\.\s", summary[:occurrence.start()].rstrip("。！？. "))[-1]
                flags.extend(issues(claim, " | ".join(quotes), "interpretation"))
                flags.extend(item["issue"] for item in gaps(claim, quotes, paper))
        if flags:
            row.update(status="待核", note="；".join(dict.fromkeys(flags)))
            results.append(None)
        else:
            primary = _prose(row, highlights[0], row["field"])
            for hit in highlights[1:]:
                related = _prose(row, hit, "续表标签")
                related["proof"].pop("row_labels", None)
                primary.setdefault("related_pages", []).append(related)
            results.append(primary)
    return results

