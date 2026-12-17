"""Version-bound section navigation over existing local evidence. No index migration."""
from collections import Counter, defaultdict, deque
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import re
import unicodedata

import pypdfium2 as pdfium

from . import body_outline, printed_outline
from .documents import _quote_rects
from .evidence_roles import REPORT_HEADING
from .page_coverage import _mark, page_report, repeated_edges, snapshot, summary


_SCIENCE = re.compile(
    r"abstract|summary|keywords|introduction|background|related work|literature review|"
    r"(?:materials? and |data and |experimental )?methods?|materials? & methods?|methodology|"
    r"experiments?|study area|statistical analys[ie]s|data analysis|research design|"
    r"results?(?: and discussion)?|discussion|limitations?|conclusions?|references|bibliography|"
    r"acknowledg[e]?ments?|data availability|supplementary (?:materials?|information)|"
    r"(?:declaration of )?(?:competing interests?|conflicts? of interest)|"
    r"摘要|关键词|引言|前言|绪论|研究背景|文献综述|研究区(?:概况)?|材料与方法|数据与方法|"
    r"研究方法|数据来源|统计分析|实验设计|结果(?:与(?:分析|讨论))?|讨论|结论(?:与展望)?|"
    r"参考文献|附录|致谢|补充材料|研究局限", re.I)
_NUMBERED = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){0,9})(?:[.、)]\s*|\s+|(?=[\u3400-\u9fff]))(.+)$")
_CHAPTER = re.compile(r"^第[〇零一二三四五六七八九十百千万\d]+([篇部章节款])")
_LEADER = re.compile(r"(?:\.{3,}|…{2,}|·{3,})\s*\d+\s*$")
_PREFIX = re.compile(r"^(?:\d+(?:\.\d+)*[.、)]?\s*|第[〇零一二三四五六七八九十百千万\d]+[章节]\s*)")


def _key(title):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", title)).casefold().rstrip(":：")


def _guess(line):
    text = unicodedata.normalize("NFKC", line).strip()
    if not text or len(text) > 125 or _LEADER.search(text) or text.endswith(("。", "；", ";", "!", "?")):
        return 0
    if match := _CHAPTER.match(text):
        return {"节": 2, "款": 3}.get(match[1], 1)
    if re.match(r"^(?:chapter\s+(?:\d+|[ivxlcdm]+)|appendix(?:\s+[a-z0-9]+)?|附录\s*[A-Za-z\d一二三四五]+)(?:[ .:：]|$)", text, re.I):
        return 1
    if re.match(r"^[一二三四五六七八九十百]+、", text):
        return 1
    if re.match(r"^\([一二三四五六七八九十百]+\)", text):
        return 2
    if match := _NUMBERED.match(text):
        tail = match[2].strip()
        if (tail and not tail.endswith(".") and tail[0].isalpha()
                and not re.match(r"^(?:kg|cm|mm|km|mg|ml|years?|days?|个|年|人|月|米|例)(?:\s|$)", tail, re.I)):
            return match[1].count(".") + 1
    if _SCIENCE.fullmatch(text.rstrip(":：.")) or REPORT_HEADING.fullmatch(text):
        return 1
    return 0


@dataclass
class Part:
    page: int | None
    eid: str
    text: str
    loc: dict
    start: int
    end: int
    owner: int = 0


def _bookmarks(pdf):
    """Use internal destinations only. Preserve parents having destinations only on children."""
    by_page = defaultdict(list)
    if pdf is None:
        return by_page, []
    warnings = []
    try:
        marks = []
        for item in pdf.get_toc(max_depth=64):
            title = " ".join(item.get_title().split())
            dest = item.get_dest()
            idx = dest.get_index() if dest else None
            number = idx + 1 if idx is not None and 0 <= idx < len(pdf) else None
            if title:
                marks.append([number, item.level + 1, title])
        for j in range(len(marks)-1, -1, -1):
            number, level, title = marks[j]
            if not number and j+1 < len(marks) and marks[j+1][1] > level:
                marks[j][0] = marks[j+1][0]
        for number, level, title in marks:
            if number:
                by_page[number].append((level, title))
            elif "bookmark_without_page" not in warnings:
                warnings.append("bookmark_without_page")
    except (ValueError, UnicodeError, pdfium.PdfiumError):
        warnings.append("bookmark_read_failed")
    return by_page, warnings


def _events(rows, bookmarks, running, infer):
    """Return heading starts in (block, character) order, including intra-block headings."""
    marks = defaultdict(list)
    lines = []
    for b, (_, _, text, loc) in enumerate(rows):
        if loc.get("kind") == "heading":
            path = loc.get("section_path") or []
            title = str(path[-1] if path else text).strip()
            level = len(path) or 1
            if infer and len(path) <= 1:
                level = _guess(title) or level
            if title and not _LEADER.search(title):
                marks[b, 0].append((level, title, "indexed"))
        if loc.get("kind") not in {"heading", "text"}:
            continue
        for line in re.finditer(r"[^\r\n]+", text):
            title = line[0].strip()
            if not title or len(title) > 250 or _LEADER.search(title):
                continue
            pos = (b, line.start())
            lines.append((pos, _key(title)))
            if infer and loc["kind"] == "text" and _mark(title) not in running:
                level = _guess(title)
                if level:
                    marks[pos].append((level, title, "inferred"))
    # Do not assign two identical headings on one page to the first occurrence.
    free = dict(lines)
    previous = (0, 0)
    for level, title in bookmarks:
        key = _key(title)
        pos = next((p for p, label in free.items() if p >= previous and label == key), None)
        if pos is None:
            bare = _PREFIX.sub("", key)
            pos = next((p for p, label in free.items()
                        if p >= previous and bare and _PREFIX.sub("", label) == bare), None)
        if pos is None:
            # A bookmark may name an image, a translated heading or a grouping.
            # Page-only sections share their boundary page instead of losing it.
            marks[previous].append((level, title, "bookmark_page"))
        else:
            previous = pos
            free.pop(pos)
            loose = [m for m in marks[pos] if m[2] == "bookmark_page"]
            marks[pos] = loose + [(level, title, "bookmark")]
    return marks


def _header_before_bookmark(rows, events, headers):
    """A running title and folio above a bookmark don't extend the preceding section."""
    if not events:
        return None
    block, pos = first = min(events)
    _, title, origin = events[first][0]
    if origin != "bookmark" or block > 2 or pos > 160:
        return None
    prefix = "\n".join([row[2] for row in rows[:block]] + [rows[block][2][:pos]])
    lines = [s.strip() for s in prefix.splitlines() if s.strip()]
    if not lines or len(lines) > 2 or not re.fullmatch(r"\d{1,5}|[IVXLCDM]{1,8}", lines[-1]):
        return None
    if len(lines) == 1 or headers[lines[0]] >= 2 or _key(lines[0]) == _PREFIX.sub("", _key(title)):
        return first
    return None


def _number(title):
    match = _NUMBERED.match(unicodedata.normalize("NFKC", title))
    if match:
        return tuple(int(n) for n in match[1].split("."))
    return ()


def _fits_gap(event, active, following, labels, numbers):
    level, title, origin = event
    # A shallower heading would close a parent needed by the next native bookmark.
    if following and level < following[0]:
        return False
    if level > 1 and level - 1 not in active:
        return False
    number = _number(title)
    key = _key(title)
    if key in labels or number in numbers:
        return False
    if number and _PREFIX.sub("", key) in labels and len(number) == 1:
        return False

    left = active.get(level, ())
    right = _number(following[1]) if following and following[0] == level else ()
    if number:
        parent = active.get(level - 1, ())
        if parent and number[:-1] != parent:
            return False
        if left and left[:-1] == number[:-1] and number <= left:
            return False
        if right and right[:-1] == number[:-1] and number >= right:
            return False
        if len(number) > 1:
            return True

    if origin in {"indexed", "appendix"}:
        return True
    body = _PREFIX.sub("", title).strip().rstrip(":：.")
    if _SCIENCE.fullmatch(body) or REPORT_HEADING.fullmatch(title):
        return True
    if number:
        # Bare integers also start table rows and numbered lists. Require a gap
        # between numbered siblings, or an explicit heading signal above.
        return len(left) == len(right) == 1 and left[0] + 1 == number[0] < right[0]
    return bool(_CHAPTER.match(title) or re.match(r"^chapter\s", title, re.I))


_ANCHORS = {"bookmark", "bookmark_page", "printed_toc", "front_matter"}


def _supplement(events_by_page):
    """Reserve the verified hierarchy before adding any missing headings."""
    positions = [(events, pos) for events in events_by_page.values() for pos in sorted(events)]
    native = deque()
    labels, numbers = set(), set()
    for events, pos in positions:
        anchors = [event for event in events[pos] if event[2] in _ANCHORS]
        if anchors:
            events[pos] = anchors
            native.extend(anchors)
            for _, title, _ in anchors:
                labels.update((_key(title), _PREFIX.sub("", _key(title))))
                if number := _number(title):
                    numbers.add(number)

    active = {}
    for events, pos in positions:
        kept = []
        for event in events[pos]:
            level, title, origin = event
            if origin in _ANCHORS:
                native.popleft()
            elif not _fits_gap(event, active, native[0] if native else None, labels, numbers):
                continue
            for depth in list(active):
                if depth >= level:
                    del active[depth]
            active[level] = _number(title)
            if active[level]:
                numbers.add(active[level])
            kept.append(event)
        if kept:
            events[pos] = kept
        else:
            del events[pos]


@dataclass
class Node:
    title: str
    parent: int | None
    origin: str
    first: int
    level: int
    stop: int = 0
    children: int = 0
    uncertain_end: bool = False


class Tree:
    def __init__(self, doc, entries, layers, pdf):
        self.doc = doc
        self.nodes = [Node(doc["title"], None, "document", 0, 0)]
        self.parts = []
        running = repeated_edges(entries, doc["pages"])
        self.pages = page_report(doc, entries, layers, edges=running) if pdf is not None else []
        bookmarks, self.warnings = _bookmarks(pdf)
        grouped = defaultdict(list)
        for entry in entries:
            grouped[entry[0]].append(entry)
        # Empty physical pages must remain addressable in section ranges.
        order = range(1, len(self.pages)+1) if pdf is not None else list(grouped)
        for page in order:
            if not grouped[page]:
                grouped[page].append((page, "", "", {}))
        schedule = {page: _events(grouped[page], bookmarks.get(page, ()), running, pdf is not None)
                    for page in order}
        headers = Counter()
        hidden = {}
        repairs = {}
        restored = {}
        self.checks = {}
        self.structure = {"strategy": "bookmarks" if bookmarks else "indexed"}
        if bookmarks:
            _supplement(schedule)
            headers.update(rows[0][2].partition("\n")[0].strip() for rows in grouped.values())
        elif pdf is not None:
            hidden, self.structure = printed_outline.restore(grouped, schedule)
            if self.structure["matched_entries"]:
                _supplement(schedule)
                if self.structure["matched_entries"] < self.structure["printed_entries"]:
                    self.warnings.append("unmatched_contents_entries")
            else:
                stats, repairs = body_outline.refine(pdf, grouped, schedule, hidden, _SCIENCE)
                self.structure.update(stats)
        stack = [(0, 0)]
        ends = {}
        fingerprint = hashlib.sha256()
        fingerprint.update(json.dumps([doc["source"], doc["id"], doc["file_sha256"],
                                       doc["digest"], layers], sort_keys=True).encode())
        for page in order:
            page_start = len(self.parts)
            shared = []
            rows = grouped[page]
            events = schedule[page]
            header = _header_before_bookmark(rows, events, headers) if bookmarks else None
            offsets = defaultdict(set)
            for block, pos in events:
                offsets[block].add(pos)
            excluded = hidden.get(page, {})
            for (b, start), stop in excluded.items():
                offsets[b].update((start, stop))
                fingerprint.update(json.dumps([page, b, start, stop]).encode())
            for b, (_, eid, text, loc) in enumerate(rows):
                fingerprint.update(eid.encode())
                if loc.get("page_layer"):
                    fingerprint.update(json.dumps(loc, sort_keys=True).encode())
                points = sorted({0, *offsets[b]})
                for n, pos in enumerate(points):
                    if (b, pos) in excluded or pos and pos == len(text):
                        continue
                    for level, title, origin in events.get((b, pos), ()):
                        # Stop overlapping candidates at the next known heading on this page.
                        if origin != "bookmark_page" and shared and shared[0].stop < len(self.parts):
                            for node in shared:
                                node.stop = len(self.parts)
                            shared.clear()
                        num = body_outline.number(title) if self.structure["strategy"] == "body" else ()
                        while len(stack) > 1:
                            depth, parent = stack[-1]
                            prefix = body_outline.number(self.nodes[parent].title) if num else ()
                            if depth < level and (not prefix or num[:len(prefix)] == prefix):
                                break
                            closing_node = self.nodes[stack.pop()[1]]
                            closing_node.stop = page_start if header == (b, pos) else len(self.parts)
                            if origin == "bookmark_page" and (closing_node.first >= page_start
                                                               or len(self.parts) > page_start):
                                # An unresolved sibling must not erase a matched heading on this page.
                                closing_node.uncertain_end = True
                                shared.append(closing_node)
                        parent = stack[-1][1]
                        if header == (b, pos):
                            # Keep the original characters in the common parent / full document.
                            for part in self.parts[page_start:]:
                                part.owner = parent
                        self.nodes[parent].children += 1
                        if (page, (b, pos)) in repairs:
                            restored[len(self.nodes)] = repairs[page, (b, pos)]
                        stack.append((level, len(self.nodes)))
                        self.nodes.append(Node(title, parent, origin, len(self.parts), len(stack)-1))
                        fingerprint.update(json.dumps([title, level, origin, eid, pos]).encode())
                    end = points[n+1] if n+1 < len(points) else len(text)
                    self.parts.append(Part(page, eid, text, loc, pos, end, stack[-1][1]))
            if len(self.parts) == page_start:
                self.parts.append(Part(page, "", "", {}, 0, 0, stack[-1][1]))
            ends[page] = len(self.parts)
            for node in shared:
                node.stop = ends[page]
        for _, i in stack:
            self.nodes[i].stop = len(self.parts)
        # Unknown intra-page boundaries cannot safely exclude adjoining content.
        for node in self.nodes:
            if node.origin == "bookmark_page" and node.first == node.stop:
                node.stop = ends[self.parts[node.first].page]
        for node in reversed(self.nodes[1:]):
            parent = self.nodes[node.parent]
            parent.stop = max(parent.stop, node.stop)
        if self.structure["strategy"] == "body":
            self.checks = body_outline.audit(self.nodes, restored, self.parts)
            self.structure["numbering_reviews"] = sum(c["status"] == "review" for c in self.checks.values())
            if self.structure["numbering_reviews"]:
                self.warnings.append("check_section_numbering")
            fingerprint.update(json.dumps([n.parent for n in self.nodes]).encode())
        self.lengths = [0]
        for part in self.parts:
            self.lengths.append(self.lengths[-1] + part.end - part.start)
        self.version = fingerprint.hexdigest()[:20]
        if len(self.nodes) == 1:
            self.warnings.append("no_headings_found")
        if any(n.origin == "bookmark_page" for n in self.nodes):
            self.warnings.append("approximate_bookmark_boundaries")

    def sid(self, i):
        return f"{self.version}-{i}"

    def describe(self, i):
        node = self.nodes[i]
        item = dict(section_id=self.sid(i), title=node.title[:250], depth=node.level, origin=node.origin,
                    parent_id=self.sid(node.parent) if node.parent is not None else None,
                    children=node.children, subtree_chars=self.lengths[node.stop]-self.lengths[node.first])
        if node.uncertain_end:
            item["end_boundary"] = "page_only"
        if i in self.checks:
            item["numbering"] = self.checks[i]["status"]
        if self.pages and node.first < node.stop:
            item.update(first_page=self.parts[node.first].page, last_page=self.parts[node.stop-1].page)
        return item

    def path(self, i):
        titles = []
        while i:
            titles.append(self.nodes[i].title[:250])
            i = self.nodes[i].parent
        return titles[::-1]

    def info(self):
        return dict(document_id=self.doc["id"], file_sha256=self.doc["file_sha256"],
                    source=self.doc["source"], physical_pages=len(self.pages) or None,
                    source_state="same_version", warnings=self.warnings)


def outline(index, document_id, *, allowed=(), offset=0, limit=80, revision=None):
    if offset < 0 or not 1 <= limit <= 200:
        raise ValueError("Use offset >= 0 and limit 1–200.")
    with snapshot(index, document_id, allowed) as args:
        tree = Tree(*args)
        if revision is not None and revision != tree.version:
            raise ValueError("Document structure changed. Request the outline again.")
        total = len(tree.nodes)
        if offset >= total:
            raise ValueError("Offset outside the outline.")
        end = min(total, offset + limit)
        return dict(**tree.info(), revision=tree.version, total_nodes=total, structure=tree.structure,
                    nodes=[tree.describe(i) for i in range(offset, end)],
                    next_offset=end if end < total else None,
                    index_coverage=summary(tree.pages) if tree.pages else None)


def _locator(pdf, part, excerpt):
    """Confirm a unique page-text witness where possible. Never invent a box for OCR."""
    loc = part.loc
    result = {k: loc[k] for k in ("page_label", "location", "parser", "ocr_confidence", "row")
              if loc.get(k) is not None}
    # Full cell grids can dwarf the requested passage. Read those through the table tools.
    if loc.get("table"):
        result["has_table"] = True
    if pdf is None:
        result["status"] = "indexed_location"
        return result
    result["status"] = "review_original"
    if loc.get("bbox"):
        result.update(block_bbox=loc["bbox"], page_size=loc.get("page_size"),
                      origin="top-left", unit="pdf-point")
    if loc.get("page_layer"):
        result["status"] = "review_ocr"
        return result
    try:
        with closing(pdf[part.page-1]) as page:
            boxes = _quote_rects(page, excerpt, "")
            if boxes:
                result["status"] = "unique_page_text"
                # Native PDF rectangles use bottom-left coordinates. Convert
                # only for a page where the displayed coordinate frame is known.
                if not page.get_rotation():
                    left, _, _, top = page.get_bbox()
                    result.update(origin="top-left", unit="pdf-point", page_size=list(page.get_size()),
                                  text_bbox=[round(min(b[0] for b in boxes)-left, 2),
                                             round(top-max(b[3] for b in boxes), 2),
                                             round(max(b[2] for b in boxes)-left, 2),
                                             round(top-min(b[1] for b in boxes), 2)])
    except (pdfium.PdfiumError, ValueError, IndexError, OSError):
        result["status"] = "page_unreadable"
    return result


def _bounded_end(text, start, end):
    """Prefer a natural boundary while keeping every character for the next call."""
    mid = start + (end-start)//2
    for delim in ("\n", "。", ". ", "；", "; ", " "):
        cut = text.rfind(delim, mid, end)
        if cut >= 0:
            return cut + len(delim)
    return end


def read_section(index, document_id, section_id, *, allowed=(), include_children=True, offset=0, max_chars=4500):
    if offset < 0 or not 256 <= max_chars <= 12000:
        raise ValueError("Use offset >= 0 and max_chars 256–12000.")
    with snapshot(index, document_id, allowed) as args:
        pdf = args[-1]
        tree = Tree(*args)
        version, _, number = section_id.partition("-")
        if (version != tree.version or not re.fullmatch(r"[0-9]{1,9}", number)
                or int(number) >= len(tree.nodes) or section_id != tree.sid(int(number))):
            raise ValueError("Section does not match this document/version. Request a new outline.")
        i = int(number)
        node = tree.nodes[i]
        uncertain = set()
        if node.origin == "bookmark_page":
            uncertain.add(tree.parts[node.first].page)
        if node.uncertain_end:
            uncertain.add(tree.parts[node.stop-1].page)
        parts = [p for p in tree.parts[node.first:node.stop]
                 if include_children or p.owner == i or (p.page in uncertain and not node.children)]
        length = sum(p.end-p.start for p in parts)
        if offset > length:
            raise ValueError("Offset exceeds this section's length.")
        result = []
        skip, remaining = offset, max_chars
        for part in parts:
            size = part.end-part.start
            if skip >= size:
                skip -= size
                continue
            if len(result) >= 20 or remaining <= 0:
                break
            start = part.start + skip
            skip = 0
            end = part.end
            if end-start > remaining:
                if result:
                    break  # Keep the next indexed span intact when possible.
                end = _bounded_end(part.text, start, start + remaining)
            excerpt = part.text[start:end]
            owner = part.owner
            item = dict(section_id=tree.sid(owner), evidence_id=part.eid,
                        physical_page=part.page, kind=part.loc["kind"],
                        char_start=start, char_end=end, quote=excerpt,
                        evidence_state="candidate", locator=_locator(pdf, part, excerpt))
            if part.page in uncertain or tree.nodes[owner].origin == "bookmark_page":
                item["boundary_uncertain"] = True
                uncertain.add(part.page)
            if end < part.end or start > part.start:
                item["partial"] = True
            result.append(item)
            remaining -= end-start
            if end < part.end:
                break
        resume = offset + max_chars - remaining
        end_check = None
        if (pdf is not None and result and resume == length and (include_children or not node.children)
                and not uncertain and not node.uncertain_end):
            following = tree.parts[node.stop].owner if node.stop < len(tree.parts) else None
            next_title = tree.nodes[following].title if following else None
            end_check = printed_outline.check_end(pdf, result[-1], parts[-1].page, next_title, remaining)
            if end_check:
                uncertain.add(end_check["physical_page"])
        pages = {part.page for part in parts}
        check = tree.checks.get(i) if include_children else None
        if check:
            uncertain.update(check["review_pages"])
        issue = sorted(uncertain | {r["physical_page"] for r in tree.pages
                                    if r.get("check") and r["physical_page"] in pages})
        owners = dict.fromkeys(p["section_id"] for p in result)
        return dict(**tree.info(), section=tree.describe(i), path=tree.path(i), include_children=include_children,
                    section_paths={sid: tree.path(int(sid.split("-")[1])) for sid in owners},
                    passages=result, section_chars=length, next_offset=resume if resume < length else None,
                    review_pages=issue[:30], review_count=len(issue), end_check=end_check,
                    section_check=check)
