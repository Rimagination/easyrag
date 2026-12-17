"""Read-only research tasks. Only freshly opened pages may supply field evidence."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from functools import cached_property
from hashlib import sha256
import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from . import conditions, evidence_batch as batch, fallback, measurements, research, semantic, table_consistency
from . import paper_identity, retrieval
from .evidence_state import current_proof
from .page_rank import method_region, normalized

OptionalLabel = Annotated[str, StringConstraints(strip_whitespace=True, max_length=100)]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]


class Target(BaseModel):
    """Literal labels in the language of the paper. Omit unknown labels."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    metric: Label
    group: OptionalLabel = ""
    comparator: OptionalLabel = ""
    unit: OptionalLabel = ""
    condition: OptionalLabel = ""
    significance: bool = False

    @cached_property
    def labels(self):
        return [s for s in (self.metric, self.group, self.comparator, self.unit, self.condition) if s]

    @cached_property
    def words(self):
        return batch._query_words(" ".join(self.labels))


class ResearchTask(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: Query
    fields: list[Target | Label] = Field(min_length=1, max_length=10)
    terms: str = Field(default="", max_length=600)
    title: str = Field(default="", max_length=600)
    author: OptionalLabel = ""
    doi: str = Field(default="", max_length=240)
    year: int | None = Field(default=None, ge=1000, le=2100)

    @cached_property
    def targets(self):
        return [f if isinstance(f, Target) else Target(metric=f) for f in self.fields]

    @cached_property
    def query(self):
        return self.terms or self.question


_STAT = re.compile(r"\b[pP]\s*[<>=≤≥]|显著|significan|置信区间|confidence interval", re.I)
_NUM = re.compile(r"(?<![\d.])[-+−]?\d+(?:\.\d+)?")
_COUNT_REQUEST = re.compile(r"数量|数目|多少(?:项|篇|个|人|例)|\b(?:counts?|numbers?|how many)\b", re.I)
_SHARE_REQUEST = re.compile(r"占比|比例|百分|占多少|[%％]|\b(?:percent(?:ages?)?|proportions?|shares?)\b", re.I)
_PERCENT = re.compile(r"\d+(?:\.\d+)?\s*%")
_INTEGER = re.compile(r"(?<![\d.])(?!(?:19|20)\d{2}\b)\d+(?![\d.]|\s*%)")
_STOP = re.compile(r"(?<=[。！？!?])|(?<=\.)(?<!\bvs\.)(?<!\bFig\.)(?<!\b[A-Z]\.)"
                   r"(?<!\bet al\.)\s+(?=[A-Z0-9\u4e00-\u9fff(])")
_ABSTRACT_END = re.compile(r"(?im)^[ \t]*(?:key[ \t]*words|关键词|引言|(?:1[.、]?\s*)?introduction\b|"
                           r"table of contents|目[ \t]*录|(?:chapter\s+1|第一章)\b)")


def _key(text):
    return re.sub(r"[\W_]+", "", batch._clean(text).casefold())


def _blocks(text, budget=950):
    """Keep the result, units and exceptions together within a short section."""
    block = ""
    for sentence in _STOP.split(batch._clean(text)):
        if block and len(block) + len(sentence) >= budget:
            yield block
            block = ""
        if len(sentence) >= budget:
            yield from (sentence[i:i + budget] for i in range(0, len(sentence), budget))
        else:
            block = (block + (" " if block.endswith(".") else "") + sentence).strip()
    if block:
        yield block


def _method_windows(sections, seed):
    """At most 14 windows from an identified methods section, including its final subsection."""
    windows = []
    carry, previous = False, None
    for page, parts in sorted(sections.items()):
        body = normalized("\n".join(parts))
        region, _, carry = method_region(body, carry and previous == page - 1)
        previous = page
        if region:
            windows.extend((page, window) for window in _blocks(region, 480))
    if not windows:
        for page in range(seed - 1, seed + 2):
            if page in sections:
                windows.extend((page, window) for window in _blocks("\n".join(sections[page]), 480))
    if len(windows) > 14:
        return [windows[round(i * (len(windows) - 1) / 13)] for i in range(14)]
    return windows


def _asks_pair(text):
    return bool(_COUNT_REQUEST.search(text) and _SHARE_REQUEST.search(text))


def _count_share_bonus(text):
    """Prefer repeated count/share patterns over one total and a list of percentages.

    This guides navigation only. Never infer a denominator or assign numbers to groups.
    """
    best = 0
    for part in _STOP.split(text):
        previous, pairs = 0, 0
        for percent in _PERCENT.finditer(part):
            if _INTEGER.search(part[max(previous, percent.start() - 80):percent.start()]):
                pairs += 1
            previous = percent.end()
        if pairs:
            best = max(best, 10 + 4 * min(2, pairs - 1))
        elif previous and _INTEGER.search(part[previous:previous + 40]):
            best = max(best, 6)
    return best


def _score(text, target, terms, asked, pair_terms=None):
    """Score the same field on navigation text and on verified page sentences."""
    folded = text.casefold()
    words = sum(word in folded for word in target.words)
    exact = sum(batch._contains(text, label) for label in target.labels)
    field = 3 * exact + min(5, words)
    context = sum(word in folded for word in terms)
    # The search terms can describe the paper while the question names the
    # comparison. Use the latter to route a missing count + share within a PDF.
    paired = 0
    if pair_terms is not None and "%" in text:
        context += sum(word in folded for word in pair_terms)
        if field or context:
            paired = _count_share_bonus(text)
    if not field and not context:
        return 0
    score = field + min(6, context) + 2 * bool(batch._MEASURE.search(text)) + paired
    if target.significance and _STAT.search(text):
        score += 4
    if target.comparator and batch._COMPARISON.search(text):
        score += 2
    if asked:
        labels = conditions.cues(text)
        if labels & conditions.alternatives(asked) and not labels & asked:
            return 0
        score += 2 * len(labels & asked)
    return score


def _sentences(text):
    """Retain full statements including the end of a comparison. Bound malformed text layers."""
    text = batch._clean(text)
    parts = _STOP.split(text)
    for i, sentence in enumerate(parts):
        if not sentence:
            continue
        # Keep qualifications with their claim. Only return actual page substrings.
        if i + 1 < len(parts) and re.match(r"However\b|In contrast\b|Yet\b|但|然而|相反", parts[i + 1], re.I):
            joined = sentence + (" " if sentence.endswith(".") else "") + parts[i + 1]
            if len(joined) <= 850 and joined in text:
                sentence = joined
        if len(sentence) <= 850:
            yield sentence, False
        else:
            for i in range(0, len(sentence), 560):
                yield sentence[i:i + 760], True


def _bound(target, quote, question):
    """Accept only a literal single measurement, never infer a paired effect or p-value."""
    if (not target.unit or target.comparator or target.significance or len(quote) > 320
            or batch._COMPARISON.search(quote) or _STAT.search(quote) or len(_STOP.split(quote.rstrip("。！？!?"))) > 1
            or re.search(r"分别|与|及|和|、|未|不|约|\b(?:and|or|not|respectively|vs|about|approximately)\b|[±<>≤≥≈~]", quote, re.I)
            or any(not batch._contains(quote, s) for s in target.labels)):
        return None
    values = _NUM.findall(quote)
    if len(values) != 1 or not re.search(re.escape(values[0]) + r"\s*" + re.escape(target.unit)
                                          + r"(?=$|[\s.,，。；;)）])", quote):
        return None
    requested = conditions.cues(question) | conditions.cues(target.condition)
    found = conditions.cues(quote)
    if (not requested <= found or found & conditions.alternatives(requested)
            or len(requested) > 1
            or not conditions.months(question) <= conditions.months(quote)
            or conditions.group_codes(question) or batch._COMPARISON.search(question)
            or _STAT.search(question)):
        return None
    # Single metric and group adjacent to the printed quantity. Do not accept
    # another quantity, group list or an unrelated metric in the same sentence.
    pattern = r"\s*(?:为|是|达到|等于|was|is|of|=|:|：)?\s*"
    if not re.search(re.escape(target.metric) + pattern + re.escape(values[0]), quote, re.I):
        return None
    if target.group and not re.search(re.escape(target.group) + r"\s*(?:的\s*)?" + re.escape(target.metric),
                                      quote, re.I):
        return None
    finding = {"field": target.metric, "group": target.group, "value": values[0], "unit": target.unit}
    witness = {"excerpt": quote, "metric_label": target.metric, "group_label": target.group}
    if not measurements.measurement_issue(finding, {"quote": quote}, witness):
        return values[0]


def _valid_page(key, page):
    return (page.get("status") == "opened" and page.get("source_state") == "same_version"
            and page.get("document_id") == key[1] and page.get("file_sha256") == key[2]
            and page.get("physical_page") == key[3])


def _language_terms(text):
    # Codes and names survive translation. Avoid words from the question's subject
    # drowning out a two-letter variable or a date during the within-paper scan.
    return list(dict.fromkeys(re.findall(r"(?<![A-Za-z])(?:[A-Z][A-Za-z0-9-]{1,25}|(?:19|20)\d{2})(?![A-Za-z])",
                                        text)))[:10]


def _rank(task, papers):
    distinct = {}
    for p in papers:
        loc = p["evidence"][0]["locator"]
        distinct.setdefault((loc["file_sha256"], loc["physical_page"]), p)
    papers = list(distinct.values())[:14]
    if not papers:
        return []
    previews = [p["title"][:100] + " " + p["evidence"][0]["quote"][:480] for p in papers]
    scores = research.rerank_scores(task.query, previews)
    return [paper for _, paper in sorted(zip(scores, papers), key=lambda pair: pair[0], reverse=True)]


def _identity(paper):
    span = paper["evidence"][0]
    return span["source"], paper["document_id"], span["locator"]["file_sha256"]


def _page(index, paper, number, pages):
    key = (*_identity(paper), number)
    if key not in pages:
        span = paper["evidence"][0]
        span = {**span, "locator": {**span["locator"], "physical_page": number}}
        pages[key] = research.open_lookup_page(index, {**paper, "evidence": [span]})
    return pages[key]


def _navigate(index, paper):
    """Passages are hints for which original pages to reopen, never returned as evidence."""
    with index.connect() as db:
        return list(db.execute(
            "SELECT e.page,e.quote FROM evidence e JOIN documents d ON d.id=e.document_id "
            "WHERE d.source=? AND d.id=? AND d.file_sha256=? AND e.page>0 ORDER BY e.ordinal LIMIT 600",
            _identity(paper)))


class Investigation:
    """A request-local work list. No background jobs, index writes or hidden agent turns."""
    def __init__(self, index, task, sources, pages):
        self.index, self.task, self.sources, self.cache = index, task, sources, pages
        self.words = batch._query_words(task.query)
        paired = [t for t in task.targets if _asks_pair(t.metric)]
        if not paired and _asks_pair(task.question):
            paired = [t for t in task.targets if not t.unit or _SHARE_REQUEST.search(t.unit)]
        self.pair_terms = {tuple(t.labels): batch._query_words(task.question) - self.words for t in paired}
        self.requested = conditions.cues(task.question)
        intent = task.question + " " + task.query
        self.section = ("abstract" if re.search(r"摘\s*要|\babstract\b", intent, re.I)
                        else "methods" if re.search(r"方法(?:章节|部分|中|段)|统计方法|\bmethods\b", intent, re.I)
                        else "table" if re.search(r"(?:表|table)\s*\d+", intent, re.I) else "")
        self.sections = {}
        self.language = ("zh" if re.search(r"中文摘要|chinese abstract", intent, re.I)
                         else "en" if re.search(r"英文摘要|english abstract", intent, re.I) else "")
        self.passage_hints = {}
        self.field_windows = {}
        self.opened, self.papers, self.unavailable = {}, {}, set()
        self.matched_title = False
        self.identity = paper_identity.parse(task)
        self.accepted = {}
        self.leads = None
        self.reranked = False
        self.ocr = []
        self.events = []

    def open(self, paper, number):
        # Duplicate imports may alternate between pages of the same PDF. Reopen
        # the page through the first authorized record, never splice their proofs.
        digest = _identity(paper)[2]
        paper = next((p for key, p in self.papers.items() if key[2] == digest), paper)
        key = (*_identity(paper), number)
        if key in self.opened or key in self.unavailable or number < 1:
            return
        if paper["evidence"][0]["locator"]["physical_page"] != number:
            span = paper["evidence"][0]
            paper = {**paper, "evidence": [{**span, "quote": ""}]}
        page = _page(self.index, paper, number, self.cache)
        if page.get("status") == "requires_ocr":
            self.ocr.append({"document_id": key[1], "page": number})
        if not _valid_page(key, page):
            self.unavailable.add(key)
            return
        self.papers[key[:3]] = paper
        self.opened[key] = page

    def identified(self, candidates):
        """Read the title page independently of topic ranking, in the same source scope."""
        if self.leads is None:
            self.leads = paper_identity.discover(self.index, self.identity, self.sources)
        seen = set()
        for paper in [*self.leads, *candidates]:
            key = _identity(paper)
            if key in seen or key[2] in self.accepted:
                continue
            if len(seen) >= 12:
                break
            seen.add(key)
            page = _page(self.index, paper, 1, self.cache)
            if _valid_page((*key, 1), page) and paper_identity.supports(self.identity, paper, page["text"]):
                self.accepted[key[2]] = paper
        self.matched_title = len(self.accepted) == 1 and bool(self.identity.title or self.identity.doi)
        self.events.append({"action": "check_identity", "versions": len(self.accepted)})
        # Cover pages let us navigate a paper even when hybrid retrieval missed it.
        return [p for p in candidates if _identity(p)[2] in self.accepted] + list(self.accepted.values())

    def first(self, result):
        candidates = [p for p in batch._candidates(result)
                      if not self.sources or _identity(p)[0] in self.sources]
        if self.identity.active:
            candidates = self.identified(candidates)
        try:
            ranked = _rank(self.task, candidates)
            self.reranked |= bool(ranked)
        except semantic.BackendUnavailable:
            ranked = candidates
            self.events.append({"action": "reranker_unavailable"})
        if not self.matched_title and ranked:
            top = _identity(ranked[0])[2]
            ranked[1:] = sorted(ranked[1:], key=lambda p: _identity(p)[2] == top)
        before = len(self.opened)
        for paper in ranked[:4]:
            self.open(paper, paper["evidence"][0]["locator"]["physical_page"])
            if len(self.opened) >= before + 2:
                break

    def alternate(self):
        if self.ocr or (self.identity.active and self.opened):
            return ""
        if self.identity.active:
            return " ".join(self.identity.labels().values())[:600]
        passages = [{"title": self.papers[key[:3]]["title"], "text": page["text"]}
                    for key, page in self.opened.items()]
        missing = fallback.absent_anchors(self.task.question, passages)
        if passages and not missing:
            return ""
        labels = [s for target in self.task.targets for s in target.labels]
        if re.search(r"[\u3400-\u9fff]", self.task.question):
            anchors = _language_terms(self.task.question + " " + self.task.query)
            if len(anchors) > 1:
                return " ".join(anchors)
        return batch._clean(" ".join(dict.fromkeys([*missing, *labels])))[:600]

    def candidates(self, target):
        options = []
        pair_terms = self.pair_terms.get(tuple(target.labels))
        asked = conditions.cues(target.condition) or self.requested
        for key, page in self.opened.items():
            title = self.papers[key[:3]]["title"]
            periods = conditions.months(self.task.question)
            if periods and conditions.months(title) and not periods & conditions.months(title):
                continue
            text = page["text"]
            heading_page = self.sections.get(key[:3])
            in_section = heading_page == key[3]
            if self.section == "abstract" and in_section:
                if heading := self.abstract_heading(text):
                    text = _ABSTRACT_END.split(text[heading.end():], maxsplit=1)[0]
                else:
                    in_section = False
            elif self.section == "abstract" and heading_page and key[3] == heading_page + 1:
                first = self.opened.get((*key[:3], heading_page))
                if (first and not first["truncated"] and self.abstract_heading(first["text"])
                        and not research.abstract_heading(text)
                        and not _ABSTRACT_END.search(first["text"])):
                    text = _ABSTRACT_END.split(text, maxsplit=1)[0]
                    in_section = True
            if self.section == "abstract" and self.language and not in_section:
                continue
            if self.section == "abstract" and in_section:
                # A short abstract is cheaper than re-reading the page. Preserve
                # any continuation on its own physical page. No numeric binding.
                for block in _blocks(text):
                    if block in batch._clean(page["text"]):
                        score = _score(block, target, self.words, asked)
                        options.append((25 + score, key, block, len(block) >= 950, None))
                continue
            hint = self.passage_hints.get(key)
            if excerpt := self.field_windows.get((key, target.metric)):
                options.append((32, key, excerpt, True, None))
            if hint:
                # Match against the actual page, never emit text from the navigation index.
                clean = batch._clean(text)
                start = clean.find(hint[:65])
                if start >= 0:
                    radius = 740 if self.section == "methods" else 240
                    excerpt = clean[max(0, start - 180):start + len(hint) + radius]
                    if not self.section:
                        # Keep this as a separate recovery hint. A topical match
                        # must not evict an existing lexical result for the field.
                        options.append((0, key, excerpt, True, None))
                    else:
                        options.append((35 + _score(excerpt, target, self.words, asked), key, excerpt, True, None))
            # Splitting a bibliography can turn journal titles into high-scoring
            # sentences. Keep any real text before the list on a mixed page.
            if fallback.reference_excerpt(text):
                text = re.split(r"(?im)^\s*(?:references|bibliography|参考文献)\s*[:：]?\s*$", text, 1)[0]
                if fallback.reference_excerpt(text):
                    continue
            for sentence, clipped in _sentences(text):
                score = _score(sentence, target, self.words, asked, pair_terms)
                if not score or fallback.reference_excerpt(sentence):
                    continue
                if in_section:
                    score += 12
                elif (self.section == "abstract" and not heading_page and key[3] == 1
                      and key[2] in self.accepted and batch._MEASURE.search(sentence)
                      and any(word in sentence.casefold() for word in target.words)):
                    # A headingless first page is a lead only. Keep section_unconfirmed.
                    score += 10
                bound = None
                if (pair_terms is None and not self.section and not clipped
                        and not page["truncated"] and not page.get("referenced_tables")
                        and (self.matched_title or not self.task.title)):
                    bound = _bound(target, sentence, self.task.question)
                options.append((score + 10 * bool(bound), key, sentence, clipped, bound))
        return sorted(options, key=lambda x: -x[0])

    def abstract_heading(self, text):
        heading = research.abstract_heading(text)
        if not heading or not self.language:
            return heading
        return heading if ("摘" in heading[0]) == (self.language == "zh") else None

    def section_page(self, paper, sections):
        if self.section == "abstract":
            return next((n for n, parts in sections.items()
                         if n <= 24 and self.abstract_heading("\n".join(parts))), None)
        seed = paper["evidence"][0]["locator"]["physical_page"]
        chosen = research._section_hint(sections, seed, self.section, self.task.query, ())
        if self.section == "methods":
            windows = _method_windows(sections, chosen)
        elif not self.section:
            # When labels and source use different scripts, compare the original
            # labels to a bounded set of native passages with the local ranker.
            windows = [(n, block) for n, parts in sections.items() for part in parts
                       for block in _blocks(part, 520) if len(block) > 60 and not fallback.reference_excerpt(block)]
            if len(windows) > 14:
                codes = set(_language_terms(self.task.question))
                windows.sort(key=lambda x: -(sum(batch._contains(x[1], c) for c in codes)
                                               + int(bool(batch._MEASURE.search(x[1])))))
                windows = windows[:8] + windows[8::max(1, (len(windows) - 8) // 6)][:6]
        else:
            windows = []
        if windows:
            question = " ".join(t.metric for t in self.task.targets)[:360]
            try:
                scores = research.rerank_scores(question, [s for _, s in windows])
            except semantic.BackendUnavailable:
                self.events.append({"action": "section_rerank_unavailable"})
                return chosen
            page, window = windows[max(range(len(scores)), key=scores.__getitem__)]
            self.passage_hints[(*_identity(paper), page)] = window
            self.events.append({"action": "section_rerank", "windows": len(windows)})
            return page
        return chosen

    def supplement(self, initial):
        gaps = [i for i, matches in enumerate(initial) if not any(m[-1] for m in matches)]
        if not gaps or not self.papers:
            return
        # Rank within the actual candidates, never assume the first paper is the requested one.
        proposals, selected = {}, []
        for paper in self.papers.values():
            rows = _navigate(self.index, paper)
            chinese = re.compile(r"[\u3400-\u9fff]")
            cross_language = (bool(chinese.search(self.task.query))
                              != bool(chinese.search(" ".join(text[:250] for _, text in rows[:4]))))
            if rows and (self.section or cross_language):
                sections = defaultdict(list)
                for number, text in rows:
                    sections[number].append(text)
                chosen = self.section_page(paper, sections)
                if (chosen is None and self.section == "abstract" and not self.language
                        and _identity(paper)[2] in self.accepted):
                    # Identity checking already read this page. Keep it available for
                    # citation even if the best topic matches are in later sections.
                    front = (*_identity(paper), 1)
                    if front not in self.opened and front in self.cache:
                        selected.append(front)
                if chosen is not None:
                    key = (*_identity(paper), chosen)
                    if self.section:
                        self.sections[_identity(paper)] = chosen
                    if self.section and key not in self.opened:
                        selected.append(key)
                    if (self.section == "abstract" and chosen + 1 in sections
                            and (*_identity(paper), chosen + 1) not in self.opened
                            and not _ABSTRACT_END.search("\n".join(sections[chosen]))):
                        selected.append((*_identity(paper), chosen + 1))
            tail = {}
            for number, text in rows:
                text = batch._clean(text)
                key = (*_identity(paper), number)
                if key in self.opened or key in self.unavailable or fallback.reference_excerpt(text):
                    continue
                # A count and its parenthesized share can straddle two indexed
                # blocks. The bridge is never quoted; only the reopened PDF is.
                joined = text
                if self.pair_terms:
                    joined = tail.get(number, "") + " " + text
                    tail[number] = text[-100:]
                scores = proposals.setdefault(key, {})
                for i in gaps:
                    target = self.task.targets[i]
                    pair_terms = self.pair_terms.get(tuple(target.labels))
                    score = _score(joined if pair_terms is not None else text, target, self.words,
                                   conditions.cues(target.condition) or self.requested, pair_terms)
                    if score:
                        scores[i] = max(scores.get(i, 0), score)
        # Give each gap a turn before taking a second result for the same field.
        for rank in range(2):
            for i in gaps:
                ordered = sorted((k for k in proposals if i in proposals[k]),
                                 key=lambda k: -proposals[k][i])
                if rank < len(ordered) and ordered[rank] not in selected:
                    selected.append(ordered[rank])
        selected = selected[:3]
        if not self.section:
            extra = next((k for k in self.passage_hints if k not in self.opened and k not in selected), None)
            if extra:
                selected.append(extra)
        for key in selected:
            self.open(self.papers[key[:3]], key[3])
        self.events.append({"action": "within_document", "fields": [i + 1 for i in gaps],
                            "pages_opened": sum(k in self.opened for k in selected)})

    def recover_fields(self, gaps):
        """Select distinct original-page passages when a joint methods hit covers only one label."""
        if self.section != "methods" or len(gaps) < 2:
            return
        for key in self.passage_hints:
            if key not in self.opened:
                continue
            text = batch._clean(self.opened[key]["text"])
            windows = [b for b in _blocks(text, 690) if b in text and len(b) > 40][:14]
            if len(windows) < 2:
                continue
            for i in gaps[:4]:
                metric = self.task.targets[i].metric
                if (key, metric) in self.field_windows or batch._contains(text, metric):
                    continue
                try:
                    scores = research.rerank_scores(metric, windows)
                except semantic.BackendUnavailable:
                    self.events.append({"action": "field_rerank_unavailable"})
                    return
                self.field_windows[key, metric] = windows[max(range(len(scores)), key=scores.__getitem__)]
        if self.field_windows:
            self.events.append({"action": "recover_fields", "windows": len(self.field_windows)})

    def boundaries(self, options):
        edges = {}
        for matches in options:
            for _, key, sentence, clipped, bound in matches[:3]:
                if clipped or bound:
                    continue
                page = self.opened[key]
                text = batch._clean(page["text"])
                # A clipped page is not a physical boundary. Keep the two pieces separate.
                # A floating chart can interrupt an unfinished sentence before
                # the physical page break. Verify the next page separately.
                chart_break = re.search(
                    r"\b(?:in|of|the|to|by|for|with)\s+\d+(?:\s+[a-z]){2,}\s+.+?\bFig(?:ure)?\.?\s*\d+",
                    sentence, re.I)
                if not page["truncated"] and (chart_break or (
                        text.endswith(sentence) and not re.search(r"[.。？！!?]$", sentence))):
                    edges[key, sentence] = key[3] + 1
                elif text.startswith(sentence) and key[3] > 1 and re.match(r"[a-z]", sentence):
                    edges[key, sentence] = key[3] - 1
        continuations = {}
        for (key, sentence), number in list(edges.items())[:2]:
            self.open(self.papers[key[:3]], number)
            other = (*key[:3], number)
            page = self.opened.get(other)
            if not page or number < key[3] and page["truncated"]:
                continue
            text = batch._clean(page["text"])
            if self.section == "abstract" and (research.abstract_heading(page["text"])
                                                or _ABSTRACT_END.match(page["text"])):
                continue
            continuations[key, sentence] = (other, text[:440] if number > key[3] else text[-440:])
        if edges:
            self.events.append({"action": "check_boundary", "pairs": len(continuations)})
        return continuations

    def packet(self):
        initial = [self.candidates(t) for t in self.task.targets]
        clean_start = not self.unavailable and not self.ocr
        self.supplement(initial)
        self.recover_fields([i for i, matches in enumerate(initial) if not any(m[-1] for m in matches)])
        options = [self.candidates(t) for t in self.task.targets] if self.events else initial
        neighbors = self.boundaries(options)
        stale = set()
        versions = {}
        for key in self.papers:
            proof = {"source": key[0], "document_id": key[1], "file_sha256": key[2]}
            if not current_proof(self.index, proof, versions, allow_synthetic=False):
                stale.add(key)
        if stale:
            self.opened = {k: p for k, p in self.opened.items() if k[:3] not in stale}
            self.events.append({"action": "discard_changed_sources", "count": len(stale)})
        if neighbors or stale:
            options = [self.candidates(t) for t in self.task.targets]
        passages, originals = [], {}
        for key, page in self.opened.items():
            source, doc, digest, number = key
            originals.setdefault((doc, digest), (source, {}))[1][number] = page["text"]
            passages.append({"document_id": doc, "file_sha256": digest, "page": number,
                             "title": self.papers[key[:3]]["title"], "text": page["text"],
                             "check_tables": bool(page.get("referenced_tables"))})
        passages.sort(key=lambda p: not p["check_tables"])
        review = {"passages": passages}
        conditions.annotate(review, self.task.question)
        table_consistency.annotate(self.index, review, self.task.question, originals)
        warnings = {k: review[k] for k in ("possible_value_conflict", "separate_conditions",
                                         "unconfirmed_conditions") if review.get(k)}
        table_info = []
        for part in passages:
            info = {k: part[k] for k in ("table_rows", "table_note", "table_prose_conflicts") if k in part}
            if info:
                table_info.append({"document_id": part["document_id"], "page": part["page"], **info})
        if self.identity.active and not self.opened:
            warnings["identity_unresolved"] = True
        if len(self.accepted) > 1:
            warnings["multiple_versions_or_studies"] = len(self.accepted)
        if self.identity.title and not self.matched_title:
            warnings["check_title"] = True
        if self.section == "abstract" and not any(
            self.sections.get(key[:3]) == key[3] and self.abstract_heading(p["text"])
            for key, p in self.opened.items()
        ):
            warnings["section_unconfirmed"] = self.section
        if missing := fallback.absent_anchors(self.task.question, passages):
            warnings["missing_anchors"] = missing
        if self.unavailable:
            warnings["unavailable_pages"] = len(self.unavailable)
        if self.ocr:
            warnings["requires_ocr"] = self.ocr
        if stale:
            warnings["stale_sources"] = len(stale)

        evidence, documents, fields = {}, {}, []

        def add(key, sentence, clipped):
            source, doc, digest, number = key
            ref = sha256(f"{source}/{doc}/{digest}/{number}/{sentence}".encode()).hexdigest()[:16]
            evidence.setdefault(ref, {"document_id": doc, "page": number, "quote": sentence})
            if clipped:
                evidence[ref]["partial"] = True
            return ref

        for target, matches, previous in zip(self.task.targets, options, initial):
            row = {"requested": target.model_dump(exclude_defaults=True), "refs": [], "state": "missing"}
            fields.append(row)
            if not matches:
                row["next"] = "change_terms_or_check_original"
                continue
            values = {}
            for match in matches:
                if match[-1]:
                    values.setdefault(match[-1], match)
            conflict = len(values) > 1 or review.get("possible_value_conflict")
            # A failed supplemental page for another field cannot invalidate
            # the exact same original quote. Every semantic/identity warning,
            # change of version and newly observed conflict still blocks it.
            keep_literal = (clean_start and len(values) == 1
                            and warnings.keys() <= {"unavailable_pages", "requires_ocr"}
                            and next(iter(values.values())) in previous)
            row["state"] = "conflict" if conflict else "candidate"
            chosen = list(values.values()) if len(values) > 1 else matches
            shortlist = chosen[:3]
            if not conflict and not values and len(shortlist) == 3 and shortlist[-1][0]:
                shortlist += [m for m in matches[3:] if not m[0]][:1]
            for _, key, sentence, clipped, _ in shortlist:
                row["refs"].append(add(key, sentence, clipped))
                if other := neighbors.get((key, sentence)):
                    evidence[row["refs"][-1]]["possible_continuation"] = add(*other, True)
                    evidence[row["refs"][-1]]["check_pages"] = sorted([key[3], other[0][3]])
            if conflict:
                row["next"] = "compare_originals"
            elif len(values) == 1 and (not warnings or keep_literal) and len(self.papers) == 1 and not table_info:
                value, match = next(iter(values.items()))
                row.update(state="literal", value=value, refs=[add(*match[1:4])])
            else:
                row["next"] = "check_group_condition_and_unit" if not table_info else "inspect_table"
                if tuple(target.labels) in self.pair_terms:
                    row["check_together"] = ["group", "count", "percentage"]
                # Never pool partial labels or significance from different passages.
                checks = [[s for s in target.labels if not batch._contains(m[2], s)]
                          + (["significance"] if target.significance and not _STAT.search(m[2]) else [])
                          for m in shortlist]
                if missing := min(checks, key=len):
                    row["missing_together"] = missing
        referenced = {r for row in fields for r in row["refs"]}
        referenced.update(evidence[r]["possible_continuation"] for r in list(referenced)
                          if "possible_continuation" in evidence[r])
        evidence = {k: v for k, v in evidence.items() if k in referenced}
        needed = {p["document_id"] for p in [*evidence.values(), *table_info]}
        for identity, paper in self.papers.items():
            if identity[1] in needed:
                documents[identity[1]] = {"title": paper["title"], "file_sha256": identity[2], "source": identity[0]}
        extra = {}
        if self.identity.active:
            extra["identity"] = {"requested": self.identity.labels(),
                                 "state": "unresolved" if not self.opened else
                                          "ambiguous" if len(self.accepted) > 1 else "front_page_match"}
        pending = [i for i, f in enumerate(fields, 1) if f["state"] != "literal"]
        if pending:
            extra["recovery"] = {
                "fields": pending,
                "action": "independent_lookup" if not evidence or len(self.accepted) > 1
                          else "verify_then_lookup_gaps",
                "search_keys": list(self.identity.labels().values()) or _language_terms(self.task.question)
                               or [self.task.query],
                "instruction": "Keep supported answers. For any gap, search the author or title separately "
                               "in the original language, then read the matching paper. Do not stop at a candidate."}
        return {**extra, "fields": fields, "evidence": evidence, "documents": documents,
                "checks": self.events, "warnings": warnings, **({"tables": table_info} if table_info else {})}


def investigate(index, tasks, sources=()):
    if not 1 <= len(tasks) <= 12:
        raise ValueError("Supply 1–12 research tasks.")
    with index.connect() as db:
        state = semantic.vector_state(db)
    if not state:
        raise ValueError("An existing vector index is required. Use easyrag_search for lexical lookup.")
    queries = list(dict.fromkeys(t.query for t in tasks))
    pages = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        hits = {}

        def fill(requested, retry=False):
            if not requested:
                return
            try:
                hits.update(batch.search_round(index, sources, pool, requested, state, retry=retry))
            except semantic.BackendUnavailable:
                # The generator may already have delivered independent queries.
                pass
            for query in requested:
                if query not in hits:
                    found = retrieval.search(index, query, profile="balanced", sources=sources,
                                             limit=8, evidence_per_document=3)
                    hits[query] = {**found, "warning": "Hybrid unavailable. Using lexical retrieval."}

        fill(queries)
        plans = [Investigation(index, task, sources, pages) for task in tasks]
        for plan in plans:
            plan.first(hits[plan.task.query])
        # Reuse any previous hits without replacing first-round evidence.
        alternates = {}
        for i, plan in enumerate(plans):
            alt = plan.alternate()
            if alt and alt.casefold() != plan.task.query.casefold():
                alternates[i] = alt
        extra = list(dict.fromkeys(q for q in alternates.values() if q not in hits))
        fill(extra, retry=True)
        for i, query in alternates.items():
            available = query in hits
            if available:
                try:
                    plans[i].first(hits[query])
                except semantic.BackendUnavailable:
                    available = False
            plans[i].events.append({"action": "alternate", "query": query, "available": available})
    profiles = {h.get("profile", "hybrid") for h in hits.values()}
    return {"profile": next(iter(profiles)) if len(profiles) == 1 else "mixed",
            "reranked": any(p.reranked for p in plans), "queries": len(queries) + len(extra),
            "items": [plan.packet() for plan in plans],
            "warnings": list(dict.fromkeys(str(h["warning"]) for h in hits.values() if h.get("warning")))}
