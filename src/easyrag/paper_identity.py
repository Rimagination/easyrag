"""Scoped bibliographic lookup. A topic hit is never evidence of authorship."""
from dataclasses import dataclass
import json
import re
import unicodedata

from .index import evidence_result, terms
from .source_links import metadata_doi, normalize_doi, question_dois


def fold(text):
    text = unicodedata.normalize("NFKD", text).casefold()
    return "".join(c for c in text if not unicodedata.combining(c))


def key(text):
    return re.sub(r"[\W_]+", "", fold(text))


_NAME = r"[A-ZÀ-Þ][a-zà-ÿ]+(?:[-’'][A-ZÀ-Þ]?[a-zà-ÿ]+)*"
_AUTHOR = re.compile(rf"(?<![A-Za-z])({_NAME}(?:\s+{_NAME}){{0,2}})\s*(?:等|et al\b)")
_PAIR = re.compile(rf"(?<![A-Za-z])({_NAME}\s+{_NAME})(?=\s*[\u3400-\u9fff])")
_HAN = re.compile(r"(?:请查|依据|根据|核对|只看|查找|^|[，。；：、\s])([\u3400-\u9fff]{2,3})等")
_YEAR = re.compile(r"(?:发表于|出版于|published in|published in the year)\s*((?:19|20)\d{2})", re.I)
_BOUNDARY = re.compile(r"(?im)^[ \t]*(?:abstract\b|摘\s*要|references\b|参考文献|1\.?\s+introduction\b)")


@dataclass(frozen=True)
class Identity:
    title: str = ""
    author: str = ""
    doi: str = ""
    year: str = ""

    @property
    def active(self):
        return bool(self.title or self.author or self.doi)

    def labels(self):
        return {k: v for k, v in vars(self).items() if v}


def parse(task):
    text = task.question
    title = re.search(r"《([^》]{4,240})》", text)
    doi = question_dois(text)
    author = _AUTHOR.search(text) or _HAN.search(text)
    if not author and not title and not task.title:
        pair = _PAIR.search(text)
        if pair and pair.start() < 18 and pair[1].split()[0] not in {"The", "In", "For", "From", "Using"}:
            author = pair
    if not author and not task.title:
        author = re.search(r"^(?:请查|依据|根据|核对|只看)?([\u3400-\u9fff]{2,3})(?=关于.{4,}的(?:硕士|博士)论文)", text)
    year = _YEAR.search(text)
    if author and not year:
        year = re.match(r"\s*(?:于|[（(])?\s*((?:19|20)\d{2})(?=年发表|[）)])", text[author.end():])
    return Identity(title[1] if title else task.title, task.author or (author[1] if author else ""),
                    doi[0] if len(doi) == 1 else normalize_doi(task.doi), str(task.year or (year[1] if year else "")))


def _byline(text, author):
    if not author:
        return True
    # A single MCP string may contain several names. Each must occur in the
    # same byline, with other authors and affiliation markers allowed between.
    authors = re.split(r"\s*(?:[;；、&]|\band\b)\s*", author, flags=re.I)
    if len(authors) > 1:
        return all(name and _byline(text, name) for name in authors)
    if re.search(r"[\u3400-\u9fff]", author):
        return key(author) in key(text)
    tokens = re.findall(r"[a-z]+", fold(author))
    if not tokens:
        return False
    body = fold(text)
    forms = [tokens]
    if len(tokens) > 1:
        forms.append([tokens[-1], *tokens[:-1]])
    return any(re.search(r"(?<![a-z])" + r"[\s,.'’\-]+".join(parts) + r"(?![a-z])", body) for parts in forms)


def supports(identity, paper, front):
    """Require all supplied constraints on this file. Never count a reference-list author."""
    span = paper["evidence"][0]
    title, meta = paper["title"], span.get("metadata", {})
    header = _BOUNDARY.split(front[:2600], 1)[0]
    if identity.title and (not key(identity.title) or
                           (key(identity.title) not in key(title) and key(identity.title) not in key(header))):
        return False
    if identity.author and not _byline(header, identity.author):
        return False
    # Metadata belongs to a catalogue record. A different identifier on the
    # attached file is grounds for review, even if the titles are identical.
    recorded = normalize_doi(metadata_doi(meta))
    printed = question_dois(header)
    expected = identity.doi or recorded
    if expected and printed and expected not in printed:
        return False
    if identity.doi:
        if recorded and recorded != identity.doi:
            return False
        if not recorded and identity.doi not in printed:
            return False
    if identity.year:
        dated = re.search(r"\b(?:19|20)\d{2}\b", str(meta.get("date", "")))
        if dated:
            if dated[0] != identity.year:
                return False
        elif not re.search(r"(?<!\d)" + re.escape(identity.year) + r"(?!\d)", header[:900]):
            return False
    return True


def _front_ids(db, identity, selector, sources):
    """Find name/title tokens in front matter even if they lost the global ranking."""
    seeds = re.sub(r"\band\b", " ", identity.author, flags=re.I) or identity.doi or identity.title
    tokens = [t for t in terms(fold(seeds)) if len(t) >= 2]
    if not tokens:
        return []
    # A superscript affiliation may have become a digit attached to the surname.
    query = "token_text : (" + " AND ".join('"' + t + '"*' for t in tokens[:5]) + ")"
    sql = ("SELECT d.id FROM evidence_fts f JOIN evidence e ON e.rowid=f.rowid "
           "JOIN documents d ON d.id=e.document_id WHERE evidence_fts MATCH ? AND e.page=1 "
           "AND lower(d.path) LIKE '%.pdf' " + selector + " GROUP BY d.id ORDER BY d.id LIMIT 48")
    return [r[0] for r in db.execute(sql, (query, *sources))]


def discover(index, identity, sources):
    """Collect scoped leads. Test live originals separately before admitting any."""
    if not identity.active:
        return []
    selector = (" AND d.source IN (" + ",".join("?" for _ in sources) + ")") if sources else ""
    with index.connect() as db:
        ids = []
        if identity.title or identity.doi:
            sql = "SELECT d.id,d.title,d.metadata FROM documents d WHERE lower(d.path) LIKE '%.pdf'"
            needle = key(identity.title)
            for doc, title, metadata in db.execute(sql + selector, tuple(sources)):
                if ((len(needle) >= 4 and needle in key(title))
                        or (identity.doi and normalize_doi(metadata_doi(json.loads(metadata))) == identity.doi)):
                    ids.append(doc)
        ids.extend(_front_ids(db, identity, selector, sources))
        found = []
        for doc in dict.fromkeys(ids):
            row = db.execute(
                "SELECT e.*, d.title,d.path,d.file_sha256,d.uri,d.source,d.metadata "
                "FROM evidence e JOIN documents d ON d.id=e.document_id "
                "WHERE d.id=? AND e.page=1 " + selector + " ORDER BY e.ordinal LIMIT 1", (doc, *sources)).fetchone()
            if row and row["file_sha256"]:
                span = evidence_result(row)
                if not span.get("metadata", {}).get("synthetic"):
                    found.append({"document_id": doc, "title": row["title"], "evidence": [span]})
            if len(found) >= 20:
                break
    return found
