"""Recover physical PDF sections from printed contents and indexed body lines."""
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
import re
import unicodedata

import pypdfium2 as pdfium


_TITLE = re.compile(r"(?:table\s+of\s+)?contents|目\s*[录錄]", re.I)
_LIST = re.compile(r"list of (?:figures|tables|illustrations|appendices|abbreviations)|图目录|表目录", re.I)
_DOTS = re.compile(r"(?:[.·…]\s*){3,}")
_ROW = re.compile(r"^(.+?)(?:(?:[.·…]\s*){2,}|\s+)([0-9]{1,6})$")
_NUMBER = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){0,8})(?:[.、)]?\s+|(?=[\u3400-\u9fff]))")
_FOLIO = re.compile(r"^(?:page\s+)?\d{1,5}(?:\s*(?:/|of)\s*\d{1,5})?$", re.I)
_UNIT = re.compile(
    r"^(?:[munμµkcd]?m(?:[23]|[²³])?|[kmunμµ]?g|[mμµ]?l|[kmg]?w(?:h)?|[kmunμµ]?s|"
    r"ha|hz|h|hours?|days?|weeks?|months?|years?|mins?|seconds?|units?|percent|"
    r"°[cf]|[°%]|千米|厘米|毫米|公里|米|公顷|小时|年|月|日|人|例|个|种|属)(?=$|[\s,./;:，。；、)⁻−-])", re.I)
_CUT = re.compile(r"(?:\b(?:and|or|of|at|for|by|from|to|with|between|the|an|a|in|on|was|were|is|are|using)"
                  r"|[,，、]|[a-z]-|以及|分别为|包括|与|和)\s*$", re.I)


@dataclass(frozen=True)
class Line:
    block: int
    start: int
    end: int
    text: str

    @property
    def pos(self):
        return self.block, self.start


def _lines(rows):
    for b, (_, _, text, loc) in enumerate(rows):
        if loc.get("kind") not in {"heading", "text"}:
            continue
        for m in re.finditer(r"[^\r\n]+[\r\n]*", text):
            if s := m[0].strip():
                yield Line(b, m.start(), m.end(), s)


def _key(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def _edge(text):
    # Alternating layouts can put the page number before or after the same byline.
    return re.sub(r"^(?:page\s+)?\d{1,5}\s+|\s+\d{1,5}$", "", text.casefold())


def _furniture(lines):
    counts = Counter()
    for page in lines.values():
        for sign, edge in ((1, page[:3]), (-1, page[-2:][::-1])):
            counts.update((sign*i, _edge(x.text)) for i, x in enumerate(edge, 1) if len(x.text) <= 180)
    hidden = defaultdict(dict)
    for pg, page in lines.items():
        for sign, edge in ((1, page[:3]), (-1, page[-2:][::-1])):
            for i, x in enumerate(edge, 1):
                if len(x.text) > 180:
                    break
                if _FOLIO.fullmatch(x.text) or counts[sign*i, _edge(x.text)] >= 3:
                    hidden[pg][x.pos] = x.end
                else:
                    break
    return hidden


def _contents(lines):
    """Join wrapped titles up to a leader/page number. Keep the printed folio."""
    rows, pages = [], set()
    started = False
    for pg, page in lines.items():
        if not started and pg > 60:
            break
        leaders = sum(bool(_DOTS.search(x.text)) for x in page)
        head = next((i for i, x in enumerate(page[:5]) if _TITLE.fullmatch(x.text)), None)
        if any(_LIST.fullmatch(x.text) for x in page[:3]):
            if started:
                break
            continue
        if head is None and not started and leaders < 3:
            continue
        if head is None and started and leaders == 0 and not any(_ROW.match(x.text) for x in page[:4]):
            break
        pending = []
        found = []
        for line in page[head+1 if head is not None else 0:]:
            s = unicodedata.normalize("NFKC", line.text)
            if _LIST.fullmatch(s):
                break
            if _NUMBER.match(s) or (pending and len(pending) >= 7):
                pending.clear()
            pending.append(s)
            joined = " ".join(pending)
            if len(joined) > 500:
                pending.clear()
                continue
            match = _ROW.match(joined)
            if not match:
                continue
            title = match[1].strip(" .·…")
            if any(c.isalpha() for c in title) and len(title) <= 250:
                found.append((title, int(match[2])))
            pending.clear()
        if not found and head is None:
            if started:
                break
            continue
        started = True
        pages.add(pg)
        rows.extend(found)
    return pages, rows


def _align(lines, pages, rows):
    """Determine printed-to-physical page offset from independent body matches."""
    if len(rows) < 2:
        return [], None
    by_prefix = defaultdict(list)
    for i, (title, _) in enumerate(rows):
        key = _key(title)
        if len(key) >= 2:
            by_prefix[key[:2]].append((i, key))
            short = re.sub(r"^\d+(?=chapter\d)", "", key)
            if short != key:
                by_prefix[short[:2]].append((i, short))
    hits = defaultdict(list)
    last_page = max(pages)
    for pg, page in lines.items():
        if pg <= last_page:
            continue
        keys = [_key(x.text) for x in page]
        for j, key in enumerate(keys):
            if not key or len(key) > 250:
                continue
            prefix = (key + (keys[j+1] if j+1 < len(keys) else ""))[:2]
            if prefix not in by_prefix:
                continue
            joined = ""
            for k in range(j, min(j+10, len(keys))):
                joined += keys[k]
                if len(joined) > 250:
                    break
                for i, target in by_prefix[prefix]:
                    if joined == target:
                        hits[i].append((pg, j, k))
                if not any(target.startswith(joined) and target != joined for _, target in by_prefix[prefix]):
                    break
    votes = Counter()
    for i, choices in hits.items():
        votes.update({pg - rows[i][1] for pg, _, _ in choices})
    if not votes:
        return [], None
    offset, support = votes.most_common(1)[0]
    if support < 2:
        return [], None
    matches = []
    previous = (0, -1)
    for i, (title, folio) in enumerate(rows):
        aligned = [pos for pos in hits[i] if pos[0] == folio + offset and pos[:2] > previous]
        if not aligned:
            continue
        pg, j, k = aligned[0]
        match = _NUMBER.match(title)
        level = match[1].count(".")+1 if match else 1
        matches.append((pg, j, k, level, title))
        previous = pg, k
    return matches, offset


def _table_rows(page):
    """Identify runs of row labels near captions, including repeated decimal coordinates."""
    candidates = set()
    table = -100
    run = []
    for i, line in enumerate(page):
        if re.match(r"^(?:table|表)\s*[A-Z]?\d+", line.text, re.I):
            table = i
            run.clear()
        match = _NUMBER.match(line.text)
        if not match or "." in match[1] or i - table > 50:
            run.clear()
            continue
        row = int(match[1])
        if run and row == run[-1][0] + 1:
            candidates.update((run[-1][1], line.pos))
        run.append((row, line.pos))
    return candidates


def _row_noise(s, previous, repeated, seen):
    match = _NUMBER.match(s)
    if not match:
        return False
    tail = s[match.end():]
    if match[1] in repeated:
        return True
    if unit := _UNIT.match(tail):
        # A title-case word such as "Second" can also name a time unit.
        parent, _, suffix = match[1].rpartition(".")
        if not (len(unit[0]) > 3 and unit[0].istitle() and parent in seen
                and f"{parent}.{int(suffix)-1}" in seen and not _CUT.search(previous)):
            return True
    if re.search(r"\b\d+(?:\.\d+)?\s+\d+(?:\.\d+)?\b", tail):
        return True
    if _CUT.search(previous) and (tail[:1].islower() or re.search("[,，;；]", tail)):
        return True
    if "." not in match[1]:
        if tail[:1].islower() and len(tail.split()) >= 5:
            return True
    return False


def restore(grouped, schedule):
    """Only for PDFs without usable native bookmarks. Never modify the stored evidence."""
    lines = {pg: list(_lines(rows)) for pg, rows in grouped.items()}
    hidden = _furniture(lines)
    pages, rows = _contents(lines)
    visible = {pg: [x for x in page if x.pos not in hidden[pg]] for pg, page in lines.items()}
    matches, offset = _align(visible, pages, rows)
    if not matches:
        pages = set()
    elif len(matches) < len(rows):
        # A real title may be identical to a running head. Reconsider only
        # headings that match the established physical page and printed title.
        seen = {(pg, _key(title)) for pg, _, _, _, title in matches}
        for title, folio in rows:
            pg = folio + offset
            if pg in lines and (pg, _key(title)) not in seen:
                candidates = [x for x in lines[pg] if x.pos in hidden[pg] and _key(x.text) == _key(title)]
                if len(candidates) == 1:
                    hidden[pg].pop(candidates[0].pos)
                    visible[pg] = [x for x in lines[pg] if x.pos not in hidden[pg]]
        matches, offset = _align(visible, pages, rows)
    # Repeated decimal distances in neighbouring table rows can look like section IDs.
    page_values = Counter()
    repeated = set()
    for page in visible.values():
        values = [m[1] for x in page if (m := _NUMBER.match(x.text)) and m[1].count(".") == 1]
        if len(values) >= 2:
            page_values.update(values)
            repeated.update(k for k, count in Counter(values).items() if count > 1)
    repeated.update(k for k, count in page_values.items() if count >= 3)
    previous = ""
    seen_numbers = set()
    for pg, events in schedule.items():
        if pg in pages:
            events.clear()
            if pg == min(pages):
                header = next((x for x in lines[pg][:5] if _TITLE.fullmatch(x.text)), None)
                if header:
                    events[header.pos] = [(1, header.text, "front_matter")]
            continue
        if matches and pg < matches[0][0]:
            for x in visible[pg][:3]:
                if _LIST.fullmatch(x.text) or re.fullmatch(r"abstract|summary|摘要|致谢|acknowledg[e]?ments?", x.text, re.I):
                    events[x.pos] = [(1, x.text, "front_matter")]
        for pos in hidden[pg]:
            events.pop(pos, None)
        page = visible[pg]
        table = _table_rows(page)
        for line in page:
            item = events.get(line.pos)
            if item and item[0][2] == "inferred":
                if line.pos in table or _row_noise(line.text, previous, repeated, seen_numbers):
                    del events[line.pos]
                elif m := _NUMBER.match(line.text):
                    seen_numbers.add(m[1])
            previous = line.text
    for pg, j, k, level, title in matches:
        if re.fullmatch(r"appendices|附录", title, re.I):
            for p, events in schedule.items():
                if p >= pg:
                    for pos, choices in events.items():
                        if re.match(r"^(?:appendix\s+[a-z0-9]+|附录\s*[a-z0-9]+)(?:\s|$)", choices[0][1], re.I):
                            events[pos] = [(level+1, choices[0][1], "appendix")]
        page = visible[pg]
        for line in page[j:k+1]:
            schedule[pg].pop(line.pos, None)
        schedule[pg][page[j].pos] = [(level, title, "printed_toc")]
    strategy = "printed_toc" if matches else "body"
    details = dict(strategy=strategy, contents_pages=sorted(pages), matched_entries=len(matches),
                   printed_entries=len(rows) if matches else 0, page_offset=offset,
                   excluded_running_lines=sum(len(entries) for entries in hidden.values()))
    return hidden, details


def _native_text(pdf, number):
    with closing(pdf[number-1]) as page, closing(page.get_textpage()) as text:
        return text.get_text_bounded().replace("\r\n", "\n")


def _after_unique_suffix(text, excerpt):
    # Return a raw character offset. Normalized text is only used for locating the suffix.
    key = _key(excerpt)[-64:]
    if len(key) < 14:
        return None
    norm, offsets = [], []
    for i, char in enumerate(text):
        for c in _key(char):
            norm.append(c)
            offsets.append(i+1)
    s = "".join(norm)
    start = s.find(key)
    if start < 0 or s.find(key, start+1) >= 0:
        return None
    pos = offsets[start+len(key)-1]
    # The normalized anchor omits punctuation already present in the quote.
    tail = re.search(r"[\W_]+$", excerpt)
    if tail and text.startswith(tail[0], pos):
        pos += len(tail[0])
    return pos


def check_end(pdf, last, last_page, next_title, budget):
    """Inspect an unfinished final sentence. Supplemental text is never spliced into evidence."""
    quote = last["quote"].rstrip()
    if last["kind"] != "text" or not quote:
        return None
    if not (_CUT.search(quote) or (len(quote.split()) >= 9 and quote[-1].islower())):
        return None
    pg = last["physical_page"]
    check = dict(status="review_original", physical_page=pg, anchor_evidence_id=last["evidence_id"])
    try:
        raw = _native_text(pdf, pg)
        pos = _after_unique_suffix(raw, quote)
        if pos is None:
            return check
        suffix = raw[pos:]
        if re.match(r"^[ \t]*[.?!。！？](?:\s|$)", suffix):
            return None
        if not suffix.strip() and pg < last_page:
            # The next page belongs to this section but may have no indexed text.
            pg += 1
            check["physical_page"] = pg
            raw = _native_text(pdf, pg)
            pos = 0
        start = pos + len(raw[pos:]) - len(raw[pos:].lstrip())
        if start >= len(raw):
            return check
        if (next_title and re.search(r"(?:^|\n)\s*\(\d+\)[,，]$", quote)
                and _key(raw[start:]).startswith(_key(next_title))):
            return None
        snippet = raw[start:start+min(700, budget)]
        if not snippet:
            return check
        # Stop before any heading, particularly a verified sibling on the same page.
        for m in re.finditer(r"(?m)^[ \t]*(\S[^\n]*)", snippet):
            line = m[1].strip()
            key = _key(line)
            if ((next_title and key and (_key(next_title).startswith(key) or key.startswith(_key(next_title))))
                    or (_NUMBER.match(line) and not _UNIT.match(_NUMBER.sub("", line, count=1)))
                    or re.match(r"^(?:chapter\s+\d+|第.{1,8}[章节]|appendix\s+\w+)", line, re.I)):
                snippet = snippet[:m.start()]
                break
        end = re.search(r"[.!?](?=\s|$)|[。！？]", snippet)
        if end:
            snippet = snippet[:end.end()]
        snippet = snippet.rstrip()
        if _key(snippet) and (_CUT.search(quote) or snippet[0].islower()):
            check.update(status="original_continuation", quote=snippet, page_text_start=start,
                         page_text_end=start+len(snippet), evidence_state="candidate")
    except (pdfium.PdfiumError, IndexError, ValueError, OSError):
        check["status"] = "page_unreadable"
    return check
