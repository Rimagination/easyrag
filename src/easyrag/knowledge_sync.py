"""Incremental local knowledge extraction. Index foreign keys own all machine-generated rows."""

from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import re
import sqlite3

from .index import source_state
from .knowledge import Claim
from .knowledge_model import Equivalence, grounded_direction, local_model
from .measurements import normalize
from .sources import needs_content_check

DEFAULT_MODEL = "qwen3.5:4b"
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS knowledge_auto (
        source TEXT PRIMARY KEY REFERENCES sources(name) ON DELETE CASCADE, model TEXT NOT NULL,
        cohort TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS knowledge_processed (
        evidence_id TEXT PRIMARY KEY REFERENCES evidence(id) ON DELETE CASCADE, version TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS knowledge_candidates (
        evidence_id TEXT NOT NULL REFERENCES knowledge_processed(evidence_id) ON DELETE CASCADE,
        unit_id TEXT NOT NULL, claim TEXT NOT NULL, direction TEXT NOT NULL, excerpt TEXT NOT NULL, vector BLOB,
        PRIMARY KEY(evidence_id, claim, excerpt))""",
    "CREATE INDEX IF NOT EXISTS knowledge_by_unit ON knowledge_candidates(unit_id)",
)


def _installed(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='knowledge_auto'").fetchone()


def _scope(db, sources):
    registered = {r[0] for r in db.execute("SELECT name FROM sources")}
    if set(sources) - registered:
        raise ValueError("指定的资料源没有连接。")
    if not registered:
        raise ValueError("请先接入资料源并建立索引。")
    return sorted(set(sources) or registered)


def _filter(sources):
    return " AND d.source IN (" + ",".join("?" for _ in sources) + ")" if sources else ""


def candidates(index, sources, unit_id):
    if not index.db_path.is_file():
        return
    with index.connect() as db:
        if not _installed(db):
            return
        sql = """SELECT c.unit_id, c.claim, c.direction, c.excerpt, c.evidence_id, p.version,
                        e.document_id, e.page AS physical_page,
                        json_extract(e.location,'$.location') AS location,
                        d.source, d.path, d.title, d.file_sha256
                 FROM knowledge_candidates c JOIN knowledge_processed p ON p.evidence_id=c.evidence_id
                 JOIN evidence e ON e.id=c.evidence_id JOIN documents d ON d.id=e.document_id
                 WHERE 1""" + _filter(sources)
        args = list(sources)
        if unit_id:
            sql += " AND c.unit_id=?"
            args.append(unit_id)
        yield from db.execute(sql + " ORDER BY c.unit_id, c.rowid", args)


def _configure(index, sources, model):
    with index.connect(write=True) as db:
        for statement in _SCHEMA:
            db.execute(statement)
        sources = _scope(db, sources)
        if model:
            cohort = json.dumps(sources)
            db.executemany("INSERT OR REPLACE INTO knowledge_auto VALUES (?,?,?)",
                           [(s, model, cohort) for s in sources])
        else:
            db.executemany("DELETE FROM knowledge_auto WHERE source=?", [(s,) for s in sources])
    return sources


def disable(index, sources):
    return {"status": "disabled", "sources": _configure(index, sources, None)}


def _batches(rows):
    batch = []
    size = 0
    for row in rows:
        if batch and (len(batch) >= 6 or size + len(row["quote"]) > 2400):
            yield batch
            batch, size = [], 0
        batch.append(row)
        size += len(row["quote"])
    if batch:
        yield batch


def _parts(text):
    while len(text) > 2400:
        # Overlap sentence boundaries in unusually long PDF/OCR blocks.
        yield text[:2400]
        text = text[2200:]
    yield text


def _reported_elsewhere(excerpt):
    # A trailing reference alone is insufficient. Require explicit attribution too.
    if re.search(r"本研究|本文|我们|\b(?:our|we|this study)\b", excerpt, re.I):
        return False
    if re.search(r"^(?:已有|以往|前人|先前|既往)(?:的)?研究(?:曾|已经|均)?(?:表明|报道|发现|指出)|"
                 r"等\s*[（(](?:19|20)\d{2}[a-z]?[）)][^。；;]{0,80}(?:研究表明|发现|指出|报道)|"
                 r"^(?:previous|prior|earlier) (?:studies|research|work) (?:have |has )?"
                 r"(?:shown|showed|found|reported|suggested)\b|"
                 r"\bet al\.?\s*(?:\(\d{4}[a-z]?\)|\[[\d, –-]+\])?\s*"
                 r"(?:found|showed|reported|observed|highlighted|demonstrated)\b", excerpt, re.I):
        return True
    reference = r"[\[［]\s*\d+(?:\s*[,，–-]\s*\d+)*\s*[\]］]"
    if re.search(r"等\s*" + reference + r"\s*(?:研究|发现|报道|指出)", excerpt):
        return True
    if not re.search(reference + r"\s*[。.！!]?\s*$", excerpt):
        return False
    return bool(re.search(r"研究(?:发现|表明|指出)|文献报道|已有研究|"
                          r"\b(?:previous|prior|earlier) (?:studies|research|work)\b", excerpt, re.I))


_UNIT = r"(?:[umμnk]?g|[μcmk]?m[23]?|[mμ]?[lL]|ha|[kM]?Pa|h|days?|years?)"
_VALUE = re.compile(r"(?<![\d.])([<>≤≥]=?|[+-])?\s*(\d+(?:\.\d+)?|\.\d+)(?:\s*"
                    rf"(%|°C|{_UNIT}(?:/{_UNIT})*(?![A-Za-z0-9])|天|年|小时))?")
_CONTROL = re.compile(r"对照|空白组|\b(?:control(?:s)?|CK|placebo|untreated|unexposed)\b", re.I)
_COMPARISON = re.compile(r"相比|相较|相对于|对比|高于|低于|优于|劣于|"
                         r"\b(?:vs|versus|relative to|compared (?:with|to)|than)\b", re.I)
_PAIRED = re.compile(r"对照|差异|两组|组间|之间|(?:与|和).{1,24}(?:相同|不同)|"
                     r"\b(?:between|comparisons?|comparing|control|baseline|highest|lowest|respectively)\b", re.I)
_JOINT_NULL = re.compile(r"(?:均|皆)(?:无显著|不显著|未达到?显著)|"
                         r"\b(?:(?:both|all)\s+(?:(?:were|are)\s+)?(?:not significant|non[- ]?significant)"
                         r"|neither (?:was|is) significant)\b", re.I)


def _values(text):
    # Keep the comparator and unit bound to their own number, including PDF
    # decimals broken by whitespace. Do not join tokens across claim fields.
    text = re.sub(r"(?<=\d)\.\s+(?=\d)", ".", normalize(text))
    text = text.replace("<=", "≤").replace(">=", "≥")
    return [(op or "", value, unit or "") for op, value, unit in _VALUE.findall(text)]


def _numbers_supported(claim, excerpt, result_sentence=""):
    printed = _values(excerpt)
    for name, field in claim.model_dump().items():
        source = _values(result_sentence) if result_sentence and name == "predicate" else printed
        for op, value, unit in _values(field):
            if not any(value == number and (not unit or unit == suffix)
                       and (not op or op == sign) for sign, number, suffix in source):
                return False
    return True


def _unsupported_context(claim, excerpt, *, zh=False):
    # A comparison between two measured groups does not imply a control arm.
    fields = " ".join(claim.model_dump().values())
    if _CONTROL.search(fields) and not _CONTROL.search(excerpt):
        return True
    # Two treatments reported side-by-side may each differ from an unstated
    # reference. Do not infer that they were compared to one another.
    if _COMPARISON.search(fields) and not (_COMPARISON.search(excerpt) or _PAIRED.search(excerpt)):
        return True
    if re.search(r"基线|\bbaseline\b", fields, re.I) and not re.search(
            r"基线|基准|初始|\b(?:baseline|initial|pre[- ]treatment)\b", excerpt, re.I):
        return True
    # Truncated equations and broken author-year citations cannot stand alone.
    if re.match(r"^[=<>≤≥±]\s*[-+.\d]", excerpt):
        return True
    if re.search(r"[(（][^()（）]*\bet al\.,?\s*(?:19|20)\d{2}[^()（）]*$", excerpt, re.I):
        return True
    # A combined list of endpoints cannot be assigned a single effect. Keep
    # coordinated comparisons (e.g. left and right vs middle) intact.
    if _COMPARISON.search(fields) or re.search(r"\bbetween\b|与对照", fields, re.I):
        return False
    joint = r"、|(?<!饱)和|以及|\band\b" if zh else r"、|和|以及|\band\b"
    return bool(re.search(joint, claim.object, re.I)
                and re.search(r"均|分别|各自|\b(?:both|respectively)\b", excerpt, re.I))


def _lost_joint_null(claim, excerpt):
    """Do not drop a shared significance qualifier from a series of changes."""
    if not _JOINT_NULL.search(excerpt):
        return False
    parts = re.split(r"[;；]|[,，]\s*(?=但|而|然而|可是)|\b(?:whereas|but|however)\b", excerpt, flags=re.I)
    return len(parts) == 1 or any(_JOINT_NULL.search(p) and claim.object.casefold() in p.casefold()
                                  for p in parts)


def _extract(model, batch):
    zh = getattr(model, "zh_comparisons", False)
    texts = [row["quote"] for row in batch]
    groups = ([part] for part in _parts(texts[0])) if len(texts) == 1 else [texts]
    results = {}
    rejected = 0
    for passages in groups:
        for item in model.extract(passages):
            if not 1 <= item.passage <= len(passages):
                rejected += 1
                continue
            i = item.passage - 1
            excerpt = " ".join(item.excerpt.split())
            claim = item.claim()
            if (len(excerpt) < 4 or excerpt not in " ".join(passages[i].split())
                    or not _numbers_supported(claim, excerpt, item.result_sentence)):
                rejected += 1
                continue
            if (any(term.casefold() in {"null", "none", "n/a", "[unspecified]", "unknown", "未说明"}
                    for term in (claim.subject, claim.predicate, claim.object))
                    or _reported_elsewhere(excerpt) or _unsupported_context(claim, excerpt, zh=zh)
                    or re.search(r"\[[JMDCR](?:/OL)?\]\s*[.,。]?\s*$", excerpt, re.I)
                    or re.search(r"(?:学报|杂志).{0,24}(?:19|20)\d{2}\s*[,，]\s*\d+\s*[(（]", excerpt)
                    or re.match(r"^[A-Z][\w'-]+(?:\s+et al\.?)?\s*\(\d{4}[a-z]?\)\s+", excerpt)):
                rejected += 1
                continue
            sentence = item.result_sentence or excerpt
            direction = grounded_direction(claim, item.direction, sentence, zh=zh)
            if direction is None or (direction in {"increase", "decrease"} and _lost_joint_null(claim, sentence)):
                rejected += 1
                continue
            results[batch[i]["id"], claim.model_dump_json(), excerpt] = (claim, direction)
    return results, rejected


def _write(index, batch, version, rows):
    with index.connect(write=True) as db:
        for passage in batch:
            # Replacement cascades only inside this transaction. A failed batch stays retryable.
            db.execute("DELETE FROM knowledge_processed WHERE evidence_id=?", (passage["id"],))
            db.execute("INSERT INTO knowledge_processed VALUES (?,?)", (passage["id"], version))
        db.executemany("INSERT INTO knowledge_candidates VALUES (?,?,?,?,?,?)", rows)


def _pending(index, sources, version, force):
    """A null version on automatic refresh keeps completed work from earlier extractors."""
    with index.connect() as db:
        counts = db.execute("""SELECT d.id, count(*) AS total,
                sum(CASE WHEN p.version=coalesce(?,p.version) AND ?=0 THEN 1 ELSE 0 END) AS reused
            FROM evidence e JOIN documents d ON d.id=e.document_id
            LEFT JOIN knowledge_processed p ON p.evidence_id=e.id
            WHERE d.file_sha256 IS NOT NULL AND NOT coalesce(json_extract(d.metadata,'$.synthetic'),0)
            AND json_extract(e.location,'$.kind') NOT IN ('heading','metadata','bibliography','reference')"""
            + _filter(sources) + " GROUP BY d.id", [version, force, *sources]).fetchall()
    return {r["id"] for r in counts if r["total"] > r["reused"]}, sum(r["reused"] for r in counts)


def _passages(index, doc, version, force):
    with index.connect() as db:
        return db.execute("""SELECT e.id, e.quote FROM evidence e JOIN documents d ON d.id=e.document_id
            LEFT JOIN knowledge_processed p ON p.evidence_id=e.id
            WHERE d.id=? AND d.digest=? AND (p.version IS NULL OR p.version<>? OR ?)
            AND json_extract(e.location,'$.kind') NOT IN ('heading','metadata','bibliography','reference')
            ORDER BY e.ordinal""", (doc["id"], doc["digest"], version, force)).fetchall()


def sync(index, sources=(), model_name=DEFAULT_MODEL, *, auto=True, force=False, progress=None,
         cancelled=None, backend=None, cohort=(), only_new=False):
    with index.connect() as db:
        sources = _scope(db, sources)
        docs = db.execute("SELECT d.id,d.path,d.file_sha256,d.digest,d.metadata FROM documents d WHERE 1" + _filter(sources) +
                          " ORDER BY d.source, d.id", sources).fetchall()
    stats = dict(status="running", documents=len(docs), visited=0, skipped_documents=0, reused=0,
                 processed=0, extracted=0, merged=0, rejected=0, failures=0, errors=[])
    with (nullcontext(backend) if backend is not None else local_model(model_name)) as model:
        if auto:
            _configure(index, sources, model_name)
        else:
            with index.connect(write=True) as db:
                for statement in _SCHEMA:
                    db.execute(statement)
        pool = Equivalence(model)
        scope = cohort or sources
        # A refresh must not turn a rule upgrade into an implicit full-library job.
        # Explicit sync still supports re-evaluating old candidates. Only the
        # current extractor version can contribute representatives for merging.
        version = None if only_new else model.version
        pending, stats["reused"] = _pending(index, sources, version, force)
        stats["model_version"] = model.version
        with index.connect() as db:
            for row in db.execute("""SELECT c.unit_id,c.claim,c.direction,c.vector
                    FROM knowledge_candidates c JOIN evidence e ON e.id=c.evidence_id
                    JOIN documents d ON d.id=e.document_id
                    JOIN knowledge_processed p ON p.evidence_id=e.id WHERE p.version=?
                    AND ?"""
                    + _filter(scope) + " ORDER BY c.rowid", [model.version, bool(pending) and not force, *scope]):
                pool.add(Claim.model_validate_json(row["claim"]), row["direction"], row["unit_id"], row["vector"])
        for doc in docs:
            if cancelled and cancelled():
                return {**stats, "status": "cancelled"}
            stats["visited"] += 1
            if not doc["file_sha256"] or json.loads(doc["metadata"]).get("synthetic"):
                stats["skipped_documents"] += 1
                continue
            if doc["id"] not in pending:
                continue
            path = Path(doc["path"])
            try:
                stamp = path.stat()
            except OSError:
                stats["skipped_documents"] += 1
                continue
            if source_state(doc) != "same_version":
                stats["skipped_documents"] += 1
                continue
            todo = _passages(index, doc, version, force)
            for batch in _batches(todo):
                if cancelled and cancelled():
                    return {**stats, "status": "cancelled"}
                try:
                    results, rejected = _extract(model, batch)
                    rows = []
                    merged = 0
                    # Distinct outcomes co-reported in a sentence often have nearly identical
                    # embeddings. Do not let one become the other's representative.
                    assigned = defaultdict(set)
                    for (eid, raw, excerpt), (claim, direction) in results.items():
                        unit_id, vector = pool.match(claim, direction, excluded=assigned[eid, excerpt])
                        assigned[eid, excerpt].add(unit_id)
                        merged += int(unit_id != claim.unit_id)
                        pool.add(claim, direction, unit_id, vector)
                        rows.append((eid, unit_id, raw, direction, excerpt, vector))
                    current = path.stat()
                    if ((current.st_mtime_ns, current.st_size) != (stamp.st_mtime_ns, stamp.st_size)
                            or (needs_content_check(path, current) and source_state(doc) != "same_version")):
                        raise ValueError("提取期间原件发生变化。")
                    _write(index, batch, model.version, rows)
                except (OSError, ValueError, sqlite3.IntegrityError) as error:
                    stats["failures"] += 1
                    if len(stats["errors"]) < 10:
                        stats["errors"].append({"document_id": doc["id"], "error": type(error).__name__})
                else:
                    stats["processed"] += len(batch)
                    stats["extracted"] += len(rows)
                    stats["merged"] += merged
                    stats["rejected"] += rejected
                stats["runner_restarts"] = getattr(model, "restarts", 0)
                if progress:
                    progress(dict(stats))
    stats["status"] = "partial" if stats["failures"] or stats["rejected"] or stats["skipped_documents"] else "done"
    return stats


def on_refresh(index, sources, *, changed=True):
    """Opt-in, scoped to existing sources. Knowledge failure never rolls back indexing."""
    try:
        with index.connect() as db:
            if not _installed(db):
                return {}
            groups = defaultdict(list)
            for source, model, cohort in db.execute("SELECT source, model, cohort FROM knowledge_auto"):
                if source in sources:
                    groups[model, cohort].append(source)
            enabled = {row[0] for row in db.execute("SELECT source FROM knowledge_auto")}
        if not changed:
            # An unchanged refresh must not start Ollama or upgrade extraction rules.
            return {"knowledge": [{"status": "unchanged", "processed": 0} for _ in groups]} if groups else {}
        updates = [sync(index, group, name, auto=False, only_new=True,
                        cohort=sorted(enabled.intersection(json.loads(cohort))))
                   for (name, cohort), group in groups.items()]
        return {"knowledge": updates} if updates else {}
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        return {"knowledge_error": str(error)[:300]}
