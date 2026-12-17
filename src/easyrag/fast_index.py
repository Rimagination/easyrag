"""Bounded, in-memory acceleration for the current SQLite index generation."""

from bisect import bisect_right
from collections import OrderedDict, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
import logging
import os
import sqlite3
from threading import Lock
from time import monotonic

LOG = logging.getLogger(__name__)


def load_numpy():
    # Exact single-query cosine scans are memory-bandwidth bound.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import numpy

    return numpy


class SearchConnection(sqlite3.Connection):
    resident = None
    generation = None


class LookupCache:
    """Small process-local LRU. Callers include scope/version in the key."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.items = OrderedDict()
        self.lock = Lock()

    def get(self, key):
        with self.lock:
            if key not in self.items:
                return None
            self.items.move_to_end(key)
            value = self.items[key]
        return deepcopy(value)

    def put(self, key, value):
        value = deepcopy(value)
        with self.lock:
            self.items[key] = value
            self.items.move_to_end(key)
            if len(self.items) > self.capacity:
                self.items.popitem(last=False)


@dataclass
class PaperText:
    text: str
    starts: list[int]
    rows: list[dict]
    parts: list[str]

    def witnesses(self, groups, excluded):
        by_term = defaultdict(list)
        for field, number, aliases in groups:
            for term in aliases:
                by_term[term].append((field, number))
        positions = defaultdict(lambda: defaultdict(set))
        for term, roles in by_term.items():
            offset = self.text.find(term)
            left = term[0].isascii() and term[0].isalnum()
            right = term[-1].isascii() and term[-1].isalnum()
            while offset >= 0:
                start, end = offset, offset + len(term)
                if not (left and start and self.text[start-1].isascii() and self.text[start-1].isalnum() or
                        right and end < len(self.text) and self.text[end].isascii() and self.text[end].isalnum()):
                    row = bisect_right(self.starts, offset) - 1
                    if self.rows[row]["id"] not in excluded:
                        for field, number in roles:
                            positions[row][field].add(number)
                offset = self.text.find(term, offset + 1)
        return ((self.rows[pos], self.parts[pos], positions[pos].items()) for pos in sorted(positions))


@dataclass
class Snapshot:
    generation: tuple
    sources: tuple
    ids: list[str]
    matrix: object
    papers: OrderedDict[str, PaperText] = field(default_factory=OrderedDict)
    paper_lock: Lock = field(default_factory=Lock)
    rankings: LookupCache = field(default_factory=lambda: LookupCache(48))
    lexical: LookupCache = field(default_factory=lambda: LookupCache(64))

    def paper(self, db, document_id):
        with self.paper_lock:
            if cached := self.papers.get(document_id):
                self.papers.move_to_end(document_id)
                return cached
        from .multi_field import _normalized

        # Build a text index only for a paper whose shortlisted evidence fell short.
        rows = []
        size = 0
        for row in db.execute("""
            SELECT document_id,id,quote,location,ordinal FROM evidence
            WHERE document_id=? ORDER BY ordinal LIMIT 3001
        """, (document_id,)):
            size += len(row["quote"]) + len(row["location"])
            if size > 256_000 or len(rows) == 3000:
                return None
            rows.append(dict(row))
        if not rows:
            return None
        starts, parts, end = [], [], 0
        for row in rows:
            starts.append(end)
            part = _normalized(row["quote"])
            parts.append(part)
            end += len(part) + 1
        paper = PaperText("\n".join(parts), starts, rows, parts)
        with self.paper_lock:
            self.papers[document_id] = paper
            self.papers.move_to_end(document_id)
            if len(self.papers) > 64:
                self.papers.popitem(last=False)
        return paper

    def vector_hits(self, db, embedding, budget):
        import numpy as np

        query = np.frombuffer(embedding, dtype="<f4")
        if query.size != self.matrix.shape[1] or not np.isfinite(query).all():
            return None
        norm = np.linalg.norm(query)
        if not norm:
            return None
        distances = 1 - self.matrix @ (query / norm)
        count = min(budget, len(self.ids))
        if not count:
            return []
        cutoff = np.partition(distances, count - 1)[count - 1]
        ranks = sorted(np.flatnonzero(distances <= cutoff), key=lambda i: (distances[i], self.ids[i]))[:count]
        ids = [self.ids[i] for i in ranks]
        slots = ",".join("?" for _ in ids)
        rows = db.execute(f"""
            SELECT e.id, e.document_id, e.token_text, e.quote, e.location, e.page, e.ordinal,
                   d.title, d.path, d.digest, d.file_sha256, d.metadata
            FROM evidence e JOIN documents d ON d.id=e.document_id WHERE e.id IN ({slots})
        """, ids)
        # Callers also accept sqlite3.Row. Keep candidate order and distance.
        indexed = {row["id"]: dict(row) for row in rows}
        if len(indexed) != count:
            return None
        return [dict(indexed[key], distance=float(distances[i])) for key, i in zip(ids, ranks, strict=True)]


class ResidentIndex:
    VECTOR_BYTES = 1024 * 1024**2

    @staticmethod
    def _memory_budget():
        """Leave headroom for PDF workers, competing MCP sessions and OS commit."""
        if os.name != "nt":
            return 384 * 1024**2
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("physical", ctypes.c_uint64), ("available", ctypes.c_uint64),
                        ("commit", ctypes.c_uint64), ("remaining", ctypes.c_uint64),
                        ("virtual", ctypes.c_uint64), ("free_virtual", ctypes.c_uint64),
                        ("extended", ctypes.c_uint64)]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return 384 * 1024**2
        return min(status.available, status.remaining) // 4

    def __init__(self, path):
        self.path = path
        self.page_text = LookupCache(48)
        self.snapshot = None
        self._attempted = None
        self._retry_after = 0.0
        self._observer = None
        self._identity = None
        self._serial = 0
        self._observe_lock = Lock()
        self._build_lock = Lock()

    def generation(self):
        # All comparisons use the same observer. data_version values from
        # separate connections are not comparable.
        with self._observe_lock:
            try:
                stat = self.path.stat()
                identity = stat.st_dev, stat.st_ino
                if self._identity != identity or self._observer is None:
                    if self._observer is not None:
                        self._observer.close()
                    self._observer = None
                    self._observer = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True,
                                                     isolation_level=None, check_same_thread=False)
                    self._identity = identity
                    self._serial += 1
                return self._serial, self._observer.execute("PRAGMA data_version").fetchone()[0]
            except (OSError, sqlite3.Error):
                return None

    def get(self, db, sources):
        snapshot = self.snapshot
        scope = tuple(sorted(set(sources)))
        if snapshot and snapshot.sources == scope and snapshot.generation == db.generation:
            return snapshot
        return None

    def warm(self, index, sources=()):
        scope = tuple(sorted(set(sources)))
        generation = self.generation()
        if generation is None:
            return False
        key = generation, scope
        with self._build_lock:
            if self._attempted == key:
                if self.snapshot and (self.snapshot.generation, self.snapshot.sources) == key:
                    return True
                if monotonic() < self._retry_after:
                    return False
            # A long-lived host can recover from temporary memory pressure.
            self._attempted = key
            self._retry_after = monotonic() + 60
            self.snapshot = None
            try:
                with index.connect() as db:
                    if db.generation != generation:
                        return False
                    snapshot = self._load(db, scope)
            except (OSError, sqlite3.Error, ImportError, MemoryError) as error:
                LOG.warning("Using disk-based search because the index could not be warmed: %s", error)
                return False
            if snapshot and generation == self.generation():
                self.snapshot = snapshot
            return self.snapshot is not None

    def _load(self, db, sources):
        from .semantic import embedding_scope, vector_state

        if vector_state(db) is None:
            return None
        scope, args = embedding_scope(sources, ())
        # Collect only in-scope row numbers via the covering key index, then
        # read the BLOBs once in SQLite rowid order. Never sort the BLOBs.
        sql = "SELECT evidence_id, embedding, (SELECT count(*) FROM vectors) FROM vectors"
        if args:
            sql = f"""
                WITH wanted(k) AS MATERIALIZED (
                    SELECT v.rowid FROM vectors v JOIN evidence e ON e.id=v.evidence_id
                    JOIN documents d ON d.id=e.document_id WHERE 1=1 {scope}
                )
                SELECT evidence_id, embedding, (SELECT count(*) FROM wanted)
                FROM vectors WHERE rowid IN (SELECT k FROM wanted)
            """
        rows = iter(db.execute(sql, args))
        first = next(rows, None)
        if first is None:
            return None
        width, count = len(first[1]), first[2]
        if not width or width % 4 or count * width > min(self.VECTOR_BYTES, self._memory_budget()):
            return None
        np = load_numpy()
        matrix = np.empty((count, width // 4), dtype=np.float32)
        ids = [first[0]]
        matrix[0] = np.frombuffer(first[1], dtype="<f4")
        for i, row in enumerate(rows, 1):
            if len(row[1]) != width or i >= count:
                return None
            ids.append(row[0])
            matrix[i] = np.frombuffer(row[1], dtype="<f4")
        if len(ids) != count:
            return None
        norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix))
        if not np.isfinite(norms).all() or not norms.all():
            return None
        matrix /= norms[:, None]
        matrix.flags.writeable = False
        return Snapshot(db.generation, sources, ids, matrix)

    def close(self):
        with self._observe_lock:
            if self._observer is not None:
                self._observer.close()
                self._observer = None
