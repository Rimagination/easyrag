"""Layout and numbering checks for PDFs without a reliable external outline."""
from collections import defaultdict
from contextlib import closing
import ctypes
from dataclasses import dataclass
import re
import unicodedata

import pypdfium2 as pdfium

from .printed_outline import _lines, _NUMBER


def number(title):
    m = _NUMBER.match(unicodedata.normalize("NFKC", title))
    return tuple(int(s) for s in m[1].split(".")) if m else ()


@dataclass(frozen=True)
class Style:
    x: float
    y: float
    height: float
    font: bytes
    bold: bool


def _sample(text, line):
    # Probe the title letters, not a superscript footnote or a regular-weight label.
    word = re.search(r"[^\W\d_]", line)
    if not word:
        return None
    query = line[word.start():word.start()+48].strip()
    with closing(text.search(query, match_case=True)) as search:
        hit = search.get_next()
        if not hit or search.get_next():
            return None
    j = hit[0]
    x, y, _, top = text.get_charbox(j, loose=True)
    if top <= y:
        return None
    buf, flags = ctypes.create_string_buffer(256), ctypes.c_int()
    pdfium.raw.FPDFText_GetFontInfo(text, j, buf, len(buf), ctypes.byref(flags))
    font = buf.value.lower()
    bold = b"bold" in font or pdfium.raw.FPDFText_GetFontWeight(text, j) >= 600
    # Some producers use a nominal 1 pt font and scale the text matrix.
    return Style(x, y, top-y, font, bold)


def _styles(pdf, pg, lines, events):
    if not isinstance(pdf, pdfium.PdfDocument):
        return {}
    probes = set()
    for i, line in enumerate(lines):
        if line.pos in events and number(line.text):
            probes.update(range(max(0, i-1), min(len(lines), i+4)))
    if not probes:
        return {}
    styles = {}
    try:
        with closing(pdf[pg-1]) as page, closing(page.get_textpage()) as text:
            if not page.get_rotation():
                for j in sorted(probes):
                    style = _sample(text, lines[j].text)
                    if style:
                        styles[j] = style
    except (pdfium.PdfiumError, ValueError, IndexError, OSError, UnicodeError):
        pass  # An OCR-only page or an ambiguous line still has its text cues.
    return styles


_JOIN = re.compile(r"(?:\b(?:of|the|a|an|in|for|and|to|on|with|between|from)|[-–])$", re.I)
_END = re.compile(r"^(?:references|bibliography|appendix\b.*|附录.*|参考文献|chapter\s+\d+.*|第.+章.*)$", re.I)
_CITATION = re.compile(r"^\d+[.)、]?\s*(?:https?://|doi\s*:|www\.)", re.I)


def _noise(line, previous, style, neighbour):
    if _CITATION.match(line):
        return True
    m = _NUMBER.match(line)
    if not m:
        return False
    tail = line[m.end():]
    if "." in m[1]:
        # A sentence may wrap just before a value, including "0.16. We ...".
        if re.search(r"(?:\b(?:from|to|between|of|was|were|and|at|by|is)|[=<>±])\s*$", previous, re.I):
            if re.match(r"^\d+\.\d+[.,;:]\s", line) or tail[:1].islower():
                return not (style and style.bold)
        return bool(m[1].startswith("0.") and re.match(r"^(?:we|it|the|this|they)\b", tail, re.I))
    if re.match(r"^[A-Za-zµμ]{1,10}\s*=", tail):
        return True
    if style and neighbour and not style.bold:
        if style.height < .88*neighbour.height and style.y < 10*style.height:
            return True
        if (previous.endswith((":", "：")) and style.x > neighbour.x + style.height
                and style.height <= neighbour.height*1.03):
            return True
    return False


def _join(title, line, first, prev, cur, large):
    if len(title)+len(line) >= 250 or _NUMBER.match(line) or re.match(
            r"^(?:fig(?:ure)?\.?|table|note)\s*\d", line, re.I):
        return False
    if first and prev and cur:
        return (first.font == cur.font and abs(first.height-cur.height) <= .08*first.height
                and (first.bold or large or _JOIN.search(title))
                and abs(first.x-cur.x) <= 2*first.height
                and .55*first.height < prev.y-cur.y < 1.65*first.height)
    # Without geometry require a syntactically unfinished heading and a short continuation.
    return bool(_JOIN.search(title) and line[:1].islower() and len(line) <= 65
                and not line.endswith((".", ";", "。", "；")))


def refine(pdf, grouped, schedule, hidden, science):
    """Resolve provisional breaks before assigning ownership of any evidence."""
    strong = set()
    previous = ""
    metrics = dict(layout_pages=0, joined_titles=0, suppressed_breaks=0)
    for pg, events in schedule.items():
        lines = [line for line in _lines(grouped[pg]) if line.pos not in hidden[pg]]
        styles = _styles(pdf, pg, lines, events)
        metrics["layout_pages"] += bool(styles)
        for j, line in enumerate(lines):
            pos = line.pos
            prior, previous = previous, line.text
            if pos not in events or events[pos][0][2] != "inferred":
                continue
            level, title, origin = events[pos][0]
            style = styles.get(j)
            neighbour = styles.get(j-1) or styles.get(j+1)
            if _noise(title, prior, style, neighbour):
                del events[pos]
                metrics["suppressed_breaks"] += 1
                continue
            if not (m := _NUMBER.match(title)):
                continue
            large = style and neighbour and style.height > neighbour.height*1.12
            if (style and style.bold) or large or science.fullmatch(title[m.end():].rstrip(".:：")):
                strong.add((pg, pos))
            for k in range(j+1, min(j+4, len(lines))):
                nxt = lines[k]
                if nxt.pos in events or not _join(title, nxt.text, style, styles.get(k-1), styles.get(k), large):
                    break
                title += " " + nxt.text
            if title != line.text:
                events[pos] = [(level, title, origin)]
                metrics["joined_titles"] += 1
    repairs = _reconcile(schedule, strong)
    metrics["restored_breaks"] = sum(len(pages) for pages in repairs.values())
    return metrics, repairs


def _reconcile(schedule, strong):
    """Restore contiguous ranges when later descendants disprove a provisional split.

    Scan in both directions. A confirmed chapter or an indexed boundary prevents
    a later stray number from extending a section across that boundary.
    """
    rows = [(pg, pos, *events[pos][0]) for pg, events in schedule.items() for pos in sorted(events)]
    upcoming = {}
    right = {}
    for pg, pos, level, title, origin in reversed(rows):
        key = pg, pos
        num = number(title)
        if _END.fullmatch(title) or (origin != "inferred" and not num):
            upcoming.clear()
            continue
        if key in strong or origin != "inferred":
            upcoming = {d: n for d, n in upcoming.items() if d < level}
        else:
            # Keep the expected ancestors through weak lists or a standalone heading.
            right[key] = tuple(n for d, n in upcoming.items() if d >= level)
        for d in range(1, len(num)):
            upcoming[d] = num[:d]

    active = {}
    repairs = defaultdict(list)
    for pg, pos, level, title, origin in rows:
        key = pg, pos
        num = number(title)
        if key in right:
            # A future child needs a still-open parent. Keep intervening text
            # but cancel the unconfirmed break, including a forward list item.
            needed = [n for n in right[key] if n in active]
            if needed:
                owner = max(needed, key=len)
                repairs[active[owner]].append(pg)
                del schedule[pg][pos]
                continue
            sibling = next((n for n in active if num and n[:-1] == num[:-1]), None)
            if sibling and num <= sibling:
                repairs[active.get(num[:-1], active[sibling])].append(pg)
                del schedule[pg][pos]
                continue
        active = {n: loc for n, loc in active.items() if len(n) < level and num[:len(n)] == n}
        if num:
            active[num] = key
    return repairs


def audit(nodes, restored, parts):
    """Independently compare numbered descendants with the finalized subtree ranges."""
    reports = {}
    active = {}
    last_child = {}
    for i, node in enumerate(nodes):
        num = number(node.title) if i else ()
        if not num:
            if _END.fullmatch(node.title):
                active.clear()
            continue
        page = parts[node.first].page
        report = dict(number=".".join(map(str, num)), numbered_descendants=0,
                      restored_breaks=len(restored.get(i, ())), review_pages=set())
        reports[i] = report
        parent = active.get(num[:-1])
        if len(num) > 1 and node.parent != parent:
            report["review_pages"].add(page)
        for depth in range(1, len(num)):
            ancestor = active.get(num[:depth])
            if ancestor is None:
                continue
            target = reports[ancestor]
            target["numbered_descendants"] += 1
            target["restored_breaks"] += report["restored_breaks"]
            if nodes[ancestor].stop < node.stop or report["review_pages"]:
                target["review_pages"].add(page)
                report["review_pages"].add(page)
        if parent is not None:
            prev = last_child.get(parent, 0)
            if num[-1] != prev+1:
                for depth in range(1, len(num)):
                    ancestor = active.get(num[:depth])
                    if ancestor is not None:
                        reports[ancestor]["review_pages"].add(page)
            last_child[parent] = num[-1]
        active[num] = i
    for item in reports.values():
        pages = sorted(item["review_pages"])
        item["review_pages"] = pages[:30]
        item["status"] = "review" if pages else "recovered" if item["restored_breaks"] else "matched"
    return reports
