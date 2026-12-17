"""Find figure pages in existing evidence and show bounded, version-checked previews."""

from collections import Counter
from io import BytesIO
from math import log, sqrt
import re
from typing import NamedTuple
import unicodedata

from .index import CJK, Index, terms
from .retrieval import _fts, _query_terms, _restrict

# PDFium groups lines into paragraphs, while pdfplumber also indexes standalone
# caption labels. Never assume that the first embedded bitmap is the whole figure.
_LABEL = re.compile(r"(?im)^[ \t]*(?:fig(?:ure)?\.?|图)[ \t]*([Ss]?\d+(?:[-–.]\d+)*)"
                    r"(?=[ \t\n.:：|、]|[\u3400-\u9fff]|$)")
_GENERIC = {"fig", "figure", "figures", "show", "showing", "find", "那张", "帮我", "张图", "幅图"}


class _Candidate(NamedTuple):
    score: float
    lexical: float
    row: dict
    excerpt: str


def _captions(text):
    text = unicodedata.normalize("NFKC", text)
    matches = list(_LABEL.finditer(text))
    for i, label in enumerate(matches):
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        lines = text[label.start():min(label.start()+460, end)].strip().splitlines()
        excerpt = lines[0]
        if re.match(r"(?i)\s*(?:shows?|illustrates?|depicts?|presents?)\b", text[label.end():end]):
            continue
        for line in lines[1:5]:
            if excerpt.startswith("图") and len(excerpt) >= 10:
                break
            if not line.strip() or re.match(r"(?i)^\s*(?:table|表)\s*\d", line):
                break
            if len(excerpt) > 18 and len(lines[0]) < 50 and re.match(r"^[A-Z]", line):
                break
            if len(excerpt) > 18 and excerpt.endswith((".", "。", "！", "？")):
                break
            excerpt += " " + line.strip()
        yield " ".join(excerpt.split())


def _caption_hits(db, tokens, sources, document_ids):
    # Run the label AND the content test in FTS, before fetching PDF chunks.
    scope, names = _restrict(sources, "d.source")
    documents, ids = _restrict(document_ids, "d.id")
    match = f'token_text : (("fig" OR "figure" OR "图") AND ({_fts(tokens)}))'
    yield from db.execute(f"""
        SELECT e.id, e.document_id, e.quote, e.page, d.title, d.source, d.file_sha256,
               bm25(evidence_fts) AS lexical
        FROM evidence_fts JOIN evidence e ON e.rowid=evidence_fts.rowid
        JOIN documents d ON d.id=e.document_id
        WHERE evidence_fts MATCH ? AND e.page IS NOT NULL AND d.path LIKE '%.pdf'
              {scope} {documents}
        ORDER BY lexical, e.rowid LIMIT 100
    """, (match, *names, *ids))

    # Sometimes a PDF text chunk ends at the label, with the actual caption in
    # the next chunk. Probe exact keyword intersections only, on the same page.
    if len(tokens) < 2:
        return
    full = 'token_text : (' + ' AND '.join(f'"{t}"' for t in tokens) + ')'
    for row in db.execute(f"""
        SELECT e.id, e.document_id, e.quote, e.page, d.title, d.source, d.file_sha256,
               bm25(evidence_fts) AS lexical, prev.quote AS previous, prev.id AS label_id
        FROM evidence_fts JOIN evidence e ON e.rowid=evidence_fts.rowid
        JOIN documents d ON d.id=e.document_id
        JOIN evidence prev ON prev.document_id=e.document_id AND prev.page=e.page
                          AND prev.ordinal=e.ordinal-1
        WHERE evidence_fts MATCH ? AND d.path LIKE '%.pdf' {scope} {documents}
        ORDER BY lexical, e.rowid LIMIT 20
    """, (full, *names, *ids)):
        last = row["previous"].rstrip().split("\n")[-1]
        if _LABEL.fullmatch(last.rstrip(" .:|：")):
            yield {**dict(row), "quote": last + "\n" + row["quote"]}


def _candidates(db, query, variants, sources, document_ids):
    # Keep both languages in play even if one dominates the initial BM25 list.
    groups = []
    hits = {}
    for text in [query, *variants]:
        tokens = [t for t in _query_terms(text, 40) if t not in _GENERIC]
        if not tokens:
            continue
        groups.append(set(tokens))
        for row in _caption_hits(db, tokens, sources, document_ids):
            if "label_id" in row.keys() or row["id"] not in hits:
                hits[row["id"]] = row
    if not hits:
        return []
    tokens = set.union(*groups)
    counts = Counter()
    options = []
    for row in hits.values():
        for excerpt in _captions(row["quote"]):
            normalized = re.sub(rf"(?<=[{CJK}])\s+(?=[{CJK}])", "", excerpt)
            matched = tokens.intersection(terms(normalized))
            if matched:
                counts.update(matched)
                options.append((row, excerpt, matched))
    weights = {t: 1 + log((1 + len(options)) / (1 + n)) for t, n in counts.items()}
    pages = {}
    for row, excerpt, matched in options:
        # Do not inflate a score by repeating keywords or supplying translations.
        # Chinese bigrams produce far more tokens than the corresponding
        # English phrase. Compare coverage, with a modest bonus for specificity.
        score = max(sum(weights[t] for t in sorted(matched & group)) / sqrt(len(group))
                    for group in groups)
        key = (row["file_sha256"] or row["document_id"], row["page"])
        candidate = _Candidate(score, -row["lexical"], dict(row), excerpt)
        if key not in pages or candidate[:2] > pages[key][:2]:
            pages[key] = candidate
    return sorted(pages.values(), key=lambda item: item[:2], reverse=True)


def _sheet(images):
    from PIL import Image, ImageDraw

    width, height = (320, 420) if len(images) > 1 else (480, 640)
    canvas = Image.new("RGB", (width * len(images), height + 26), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (slot, png) in enumerate(images):
        with Image.open(BytesIO(png)) as page:
            page.thumbnail((width - 4, height), Image.Resampling.LANCZOS)
            x = i * width
            draw.rectangle((x, 0, x + width - 2, 24), fill="#193947")
            draw.text((x + 8, 3), f"#{slot}", fill="white", font_size=16)
            canvas.paste(page, (x + (width - page.width)//2, 26))
    out = BytesIO()
    canvas.save(out, format="PNG", compress_level=2)
    return out.getvalue()


def find_figures(index: Index, query, *, sources=(), document_ids=(), variants=(), limit=3, preview="auto"):
    """Return candidate pages, never a claim that the pictured result is verified."""
    if not query.strip() or len(query) > 3000 or len(variants) > 2 or any(len(x) > 1000 for x in variants):
        raise ValueError("Use a question and up to two short translations or keyword variants.")
    if len(sources) > 30 or len(document_ids) > 100 or not 1 <= limit <= 3:
        raise ValueError("Use at most 30 sources, 100 documents and 1–3 previews.")
    result = {"basis": "indexed_figure_text", "candidates": [],
              "searched_sources": index.searched_sources(sources, document_ids)}
    if not index.db_path.exists():
        return result, None
    with index.connect() as db:
        ranked = _candidates(db, query, variants, sources, document_ids)
    # A dominant match merits a larger first look. Keep the other references
    # available for review without sending every page to the host model.
    previews = limit if preview else 0
    if preview == "auto" and len(ranked) > 1 and ranked[0].score > 1.5 * ranked[1].score:
        previews = 1
    images = []
    for candidate in ranked[:limit]:
        row = candidate.row
        slot = len(result["candidates"]) + 1
        item = dict(slot=slot, source=row["source"], document_id=row["document_id"], physical_page=row["page"],
                    evidence_id=row["id"], title=row["title"][:72], excerpt=candidate.excerpt[:160],
                    status="index_only", evidence_state="candidate")
        if "label_id" in row:
            item["label_evidence_id"] = row["label_id"]
        result["candidates"].append(item)
        if len(images) < previews:
            try:
                locator, png = index.render_page(row["document_id"], row["page"], dpi=72)
                if locator["file_sha256"] != row["file_sha256"]:
                    item.update(status="source_changed", evidence_state="stale")
                    continue
            except (OSError, ValueError, RuntimeError):
                item["status"] = "preview_unavailable"
                try:
                    if index.document(row["document_id"])["source_state"] != "same_version":
                        item["evidence_state"] = "stale"
                except (OSError, ValueError):
                    item["evidence_state"] = "stale"
                continue
            item["status"] = "page_rendered"
            images.append((slot, png))
    if not result["candidates"]:
        result["next_step"] = "Try translated keywords or easyrag_search. Captions can be missing."
    return result, _sheet(images) if images else None
