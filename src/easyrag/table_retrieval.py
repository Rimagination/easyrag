"""Page and table candidates built from the current evidence snapshot."""

from collections import defaultdict
from contextlib import closing
import json
import re
import sqlite3

from .index import _original_tables, encoded
from .page_evidence import load_page_layer
from .pdf_tables import is_continuation, table_caption, table_key, table_references
from pathlib import Path


_TABLE = re.compile(r"^\s*(?:table|tab\.|表)\s*[A-Z]?\s*\d+[A-Z]?(?=\s|$|[.:：、\u3400-\u9fff])", re.I)
_VISUAL = re.compile(r"^\s*(?:fig(?:ure)?\.?|图)\s*[A-Z]?\s*\d+", re.I)
_NUMBER = re.compile(r"(?<![\w.])[-+−]?(?:\d+(?:[.,]\d+)?|\.\d+)(?:[eE][-+]?\d+)?%?(?![\w.])")
_ALIAS_GROUPS = (
    ("coefficient", "coefficients", "estimate", "estimates", "beta", "β", "系数"),
    ("standard error", "standard errors", "se", "标准误"),
    ("confidence interval", "confidence intervals", "ci", "置信区间"),
    ("p-value", "p-values", "p value", "p values", "p", "显著性"),
    ("standard deviation", "sd", "标准差"),
)


def referenced_tables(db, doc, page, evidence, current_tables, *, captions_only=False):
    """Resolve prose references in the same PDF, even in a text-only index."""
    keys = set(list(dict.fromkeys(key for item in evidence for key in table_references(item["quote"])))[:4])
    doc_id = doc["id"]
    path_uri = Path(doc["path"]).as_uri()
    if not keys:
        return _continuation_references(current_tables or [], path_uri, doc["file_sha256"])
    indexed = defaultdict(list)
    captions = {}
    for row in db.execute(
        "SELECT page, quote, location FROM evidence WHERE document_id=? AND page IS NOT NULL ORDER BY ordinal",
        (doc_id,),
    ):
        candidate = row["page"]
        indexed[candidate].append(row)
        for line in row["quote"].splitlines():
            match = table_caption(line)
            if match and (key := table_key(match)) in keys:
                captions.setdefault((key, candidate), (match[0], line.strip()))
    # A physical caption and grid are stronger evidence than an indexed caption alone.
    parsed = {} if current_tables is None else {page: current_tables}
    ordered = sorted(captions, key=lambda item: (abs(item[1] - page), item[1], item[0]))
    if captions_only:
        # Navigation hints only. Defer grid extraction to an explicit table read.
        return [{"table_label": captions[key, candidate][0], "physical_page": candidate,
                 "status": "caption_candidate"} for key, candidate in ordered[:8]]
    results = []
    for key, candidate in ordered[:8]:
        if candidate not in parsed:
            layer = load_page_layer(db, doc_id, candidate)
            recovered = json.loads(layer["payload"]) if layer else {}
            parsed[candidate] = _original_tables(doc, candidate, indexed[candidate], recovered)
        label, caption = captions[key, candidate]
        related = sorted(other_page for other_key, other_page in captions if other_key == key)
        packet = {"table_label": label, "caption": caption, "physical_page": candidate,
                  "related_physical_pages": related, "continued": is_continuation(caption),
                  "file_sha256": doc["file_sha256"], "uri": f"{path_uri}#page={candidate}"}
        tables = parsed[candidate]
        labeled = [(n, table) for n, table in enumerate(tables, 1) if table.get("table_key") == key]
        if labeled:
            results.extend({**packet, "status": "table_parsed", "table": n,
                            "continued": packet["continued"] or table.get("continued", False),
                            "caption": table.get("caption", caption), "bbox": table["bbox"]} for n, table in labeled)
        elif len(tables) == 1 and not tables[0].get("table_key") and sum(
            other_page == candidate for _, other_page in captions
        ) == 1:
            results.append({**packet, "status": "caption_and_grid", "table": 1, "bbox": tables[0]["bbox"]})
        else:
            results.append({**packet, "status": "caption_candidate"})
    linked = _continuation_references([table for tables in parsed.values() for table in tables],
                                     path_uri, doc["file_sha256"])
    unique = {(item["physical_page"], item.get("table"), item["table_label"]): item for item in [*results, *linked]}
    return sorted(unique.values(), key=lambda item: ("table" not in item, abs(item["physical_page"] - page)))


def _continuation_references(tables, path_uri, sha256):
    linked = {}
    for table in tables:
        if not table.get("related_tables"):
            continue
        start = table["header_physical_page"]
        for entry in table["related_tables"]:
            physical_page = entry["physical_page"]
            linked[(physical_page, entry["table"])] = {
                **entry, "table_label": table["table_label"], "status": "table_parsed",
                "continued": physical_page != start, "header_physical_page": start,
                "related_physical_pages": table["related_physical_pages"],
                "uri": f"{path_uri}#page={physical_page}", "file_sha256": sha256,
            }
    return list(linked.values())


def _numeric_row(line):
    numbers = list(_NUMBER.finditer(line))
    return len(numbers) >= 2 and len(line) <= 155 and sum(
        len(part.strip()) for part in _NUMBER.split(line)
    ) <= 72 and not re.search(r"\b(?:et al\.|https?://)", line, re.I)


def _text_tables(parts):
    """Recover candidate regions from caption and numeric lines in unstructured PDFs."""
    lines = [(line.strip(), row["id"]) for row in parts for line in row["quote"].splitlines()
             if line.strip()]
    anchors = [i for i, (line, _) in enumerate(lines) if _TABLE.match(line)]
    caption_regions = {}
    for start in anchors:
        end = start + 1
        while end < min(start + 4, len(lines)) and not (
            _TABLE.match(lines[end][0]) or _VISUAL.match(lines[end][0])
        ):
            if _numeric_row(lines[end][0]):
                break
            end += 1
        caption_regions[start] = lines[start:end]
    regions = []
    numeric = [i for i, (line, _) in enumerate(lines) if _numeric_row(line)]
    runs = []
    for i in numeric:
        if runs and i - runs[-1][-1] <= 3 and not any(
            _TABLE.match(lines[j][0]) or _VISUAL.match(lines[j][0]) for j in range(runs[-1][-1] + 1, i)
        ):
            runs[-1].append(i)
        else:
            runs.append([i])
    covered = set()
    for run in runs:
        nearby = [start for start in anchors if 0 < start - run[-1] <= 8 or 0 <= run[0] - start <= 12]
        anchor = min(nearby, key=lambda pos: min(abs(pos - run[0]), abs(pos - run[-1]))) if nearby else None
        if len(run) < 2 and anchor is None:
            continue
        start = run[0]
        for previous in range(start - 1, max(-1, start - 4), -1):
            line = lines[previous][0]
            if len(line) > 75 or _TABLE.match(line) or _VISUAL.match(line) or _numeric_row(line):
                break
            start = previous
        content = lines[start:run[-1] + 1]
        caption = caption_regions.get(anchor, [])
        if anchor is not None:
            covered.add(anchor)
        regions.append((content, caption, len(run), False))
    regions.extend((caption, caption, 0, False) for start, caption in caption_regions.items()
                   if start not in covered)
    return regions


def _indexed_pages(db, document_ids):
    slots = ",".join("?" for _ in document_ids)
    grouped = defaultdict(list)
    for row in db.execute(f"""
        SELECT id, document_id, page, quote, location FROM evidence
        WHERE document_id IN ({slots}) AND page IS NOT NULL
        ORDER BY document_id, page, ordinal
    """, document_ids):
        grouped[(row["document_id"], row["page"])].append(row)
    return grouped


def _table_regions(parts):
    for row in parts:
        loc = json.loads(row["location"])
        if loc["kind"] != "table":
            continue
        # Structured tables already have source-native row and column geometry.
        yield ([(row["quote"], row["id"])], [], 0, True)
    yield from _text_tables(parts)


def _expand(tokens, query):
    normalized = f" {encoded(query)} "
    extras = [encoded(word) for group in _ALIAS_GROUPS
              if any(f" {encoded(word)} " in normalized for word in group)
              for word in group]
    aliases = tuple(dict.fromkeys(term for phrase in extras for term in phrase.split() if term not in tokens))
    return aliases


def _match_expression(tokens, aliases):
    return " OR ".join(f'"{term}"' for term in (*tokens, *aliases))


def _page_tables_index(candidates, groups):
    candidates.executescript("""
        CREATE VIRTUAL TABLE page_text USING fts5(content, tokenize='unicode61');
        CREATE VIRTUAL TABLE table_text USING fts5(content, caption, tokenize='unicode61');
    """)
    pages, tables = [], []
    for key, parts in groups.items():
        raw = " ".join(row["quote"] for row in parts)
        page_id = len(pages)
        pages.append(key)
        candidates.execute("INSERT INTO page_text(rowid,content) VALUES(?,?)", (page_id, encoded(raw)))
        for content, caption, rows, structured in _table_regions(parts):
            tokens = encoded(" ".join(line for line, _ in content))
            caption_tokens = encoded(" ".join(line for line, _ in caption))
            table_id = len(tables)
            candidates.execute("INSERT INTO table_text(rowid,content,caption) VALUES(?,?,?)",
                               (table_id, tokens, caption_tokens))
            tables.append((key, tuple(dict.fromkeys(eid for _, eid in (*content, *caption))),
                           tokens, caption_tokens, rows, structured))
    return pages, tables


def rank_pages(db, document_ids, query, tokens, distances, passage_scores):
    """Return full-page and table-aware evidence orders for selected PDFs."""
    groups = _indexed_pages(db, document_ids)
    if not groups:
        return {}
    aliases = _expand(tokens, query)
    match = _match_expression(tokens, aliases)
    with closing(sqlite3.connect(":memory:")) as candidates:
        pages, tables = _page_tables_index(candidates, groups)
        page_matches = dict(candidates.execute(
            "SELECT rowid, -bm25(page_text) FROM page_text WHERE page_text MATCH ?", (match,)
        )) if match else {}
        table_matches = dict(candidates.execute(
            "SELECT rowid, -bm25(table_text, 1.0, 0.5) FROM table_text WHERE table_text MATCH ?", (match,)
        )) if match else {}

    wanted = set(tokens)
    table_rank = {}
    for i, (key, ids, content, caption, rows, structured) in enumerate(tables):
        words = set(content.split())
        lexical = table_matches.get(i, 0)
        exact = len(wanted & words)
        caption_hits = len(wanted & set(caption.split()))
        confidence = (2 if structured or rows >= 2 and caption else 1 if rows >= 2 else 0)
        semantic = max((distances.get(eid, 0) for eid in ids), default=0)
        # Avoid promoting a body paragraph that merely mentions a table.
        if not confidence and not caption:
            continue
        score = (exact * 1.25 + caption_hits * 0.35 + min(lexical, 20) * 0.1
                 + confidence * 0.9 + min(rows, 6) * 0.08 + semantic * 2)
        if not lexical and not confidence:
            continue
        if key not in table_rank or score > table_rank[key][0]:
            table_rank[key] = (score, ids)

    by_document = defaultdict(list)
    for i, key in enumerate(pages):
        did, page = key
        parts = groups[key]
        semantic = max(distances.get(row["id"], 0) for row in parts)
        existing = max(passage_scores.get(row["id"], 0) for row in parts)
        lexical = page_matches.get(i, 0)
        table = table_rank.get(key)
        by_document[did].append((page, parts, lexical, semantic, existing, table))
    result = {}
    for did, options in by_document.items():
        page_order = sorted(options, key=lambda item: (-item[2], -item[3], -item[4], item[0]))
        features_order = sorted((item for item in options if item[5]),
                                key=lambda item: (-item[5][0], -item[3], item[0]))
        page_ranks = {item[0]: rank for rank, item in enumerate(page_order, 1)}
        table_ranks = {item[0]: rank for rank, item in enumerate(features_order, 1)}
        reranked = sorted(options, key=lambda item: (
            -(1.9 / (2 + table_ranks[item[0]]) if item[0] in table_ranks else 0)
            - 0.65 / (2 + page_ranks[item[0]]) - 0.30 * item[3] - item[4], item[0]
        ))

        def best_passage(item, table_focus):
            _, parts, _, _, _, table = item
            if table_focus and table:
                ids = set(table[1])
                parts = [row for row in parts if row["id"] in ids]
            return max(parts, key=lambda row: (
                len(wanted.intersection(encoded(row["quote"]).split())),
                distances.get(row["id"], 0), passage_scores.get(row["id"], 0)
            ))["id"]

        result[did] = (
            [(item[0], best_passage(item, True)) for item in reranked],
            [(item[0], best_passage(item, False)) for item in page_order],
        )
    return result


def focus_table_evidence(db, documents, query, tokens, similarities, per_document):
    """Keep structural, full-page and original candidates within the existing evidence budget."""
    original_scores = {item["evidence_id"]: 0.045 / rank for doc in documents
                       for rank, item in enumerate(doc["evidence"], 1)}
    ranks = rank_pages(db, [doc["document_id"] for doc in documents], query, tokens,
                       similarities, original_scores)
    selections = {}
    for document in documents:
        did = document["document_id"]
        if did not in ranks:
            continue
        reranked, pages = ranks[did]
        original = [(item["locator"]["physical_page"], item["evidence_id"])
                    for item in document["evidence"]]
        options = reranked[:1] + pages[:1] + original + reranked[1:]
        selected = {}
        for page, evidence_id in options:
            selected.setdefault(page, evidence_id)
            if len(selected) == per_document:
                break
        # Match the normal search contract for papers with few distinct pages.
        selections[did] = list(dict.fromkeys([*selected.values(), *(eid for _, eid in original)]))[:per_document]
    return selections
