"""Bounded lexical, metadata and cross-document evidence retrieval."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re

from .index import CJK, DOI, Index, encoded, evidence_result, terms
from .evidence_roles import APPROVAL_SOURCE, EvidenceRole, evidence_role, is_secondary, query_role, query_subject
from .source_links import metadata_doi, normalize_doi, question_dois
from .query_plan import expansion, identifiers, quoted_phrases, weights

STOP = set("""
a an and are as at be by can could did do does for from had has have how in into is it
its may of on or that the their this to use used using was were what when where which
who why will with would research study results method methods paper data document
哪些 什么 如何 研究 影响 是什 以及 可以 哪篇 提供 结果 进行 是否 这个 那些
""".split())
PROFILES = {"fast": (100, 1), "balanced": (220, 3), "deep": (360, 5), "hybrid": (220, 3)}
METHOD_QUERY = re.compile(r"调查方法|测定方法|测量方法|采样方法|观测方法|传感器深度|研究方法|处理方法|"
                          r"\b(?:methodology|measurement|sampling design|field survey)\b", re.I)
METHOD_SECTION = re.compile(r"材料.{0,3}方法|研究方法|试验设计|实验设计|野外调查|密度调查|"
                            r"(?<![A-Za-z])(?:methods?|measurements?|sampling)(?![A-Za-z])", re.I)
BIBLIOGRAPHY = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*[.、\s]+)?(?:references\b|bibliography\b|literature cited\b|参考文献|引用文献)", re.I
)
REFERENCE_QUERY = re.compile(
    r"参考文献|被引(?:论文|文献)|引用了|引自|\b(?:references|bibliography|cited (?:sources|papers|works)|which (?:article|paper) did .+ cite)\b",
    re.I,
)
FIGURE_QUERY = re.compile(r"哪(?:一?[张幅个]图|幅图)|图几|which figure|what figure", re.I)
TABLE_QUERY = re.compile(r"哪一?[张个]表|表几|计数表|which table|what table|count(?:s|ing)? table", re.I)
AVERAGE_QUERY = re.compile(r"日均|日平均|\b(?:daily (?:mean|average)|(?:mean|average) daily)\b", re.I)
INTRADAY = re.compile(r"日内|逐时|日变化|\b(?:diurnal|hourly|daily (?:(?:mean|average) )?evolution|time of day)\b", re.I)
BOUNDARY_QUERY = re.compile(r"分界|阈值|临界值|\b(?:threshold|cutoff|cut-off|boundary)\b", re.I)
_LOWER_BOUND = re.compile(r"(?:(?:\b(?:less|lower) than|\bbelow)\s*|低于\s*|[<≤]\s*)(\d+(?:\.\d+)?)", re.I)
_UPPER_BOUND = re.compile(r"(?:(?:\b(?:greater|higher) than|\babove)\s*|高于\s*|[>≥]\s*)(\d+(?:\.\d+)?)", re.I)
_HAN = re.compile(f"[{CJK}]")


def _language(text):
    if len(_HAN.findall(text)) >= 4:
        return "zh"
    if len(re.findall(r"\b[A-Za-z]{2,}\b", text)) >= 3:
        return "en"
    return None


def _translation(query, variants):
    language = _language(query)
    if language:
        return next((item.strip() for item in variants if _language(item) and _language(item) != language), None)


def _embed_questions(index, state, questions):
    from .semantic import query_embeddings, vector_state

    with index.connect() as reader:
        current = vector_state(reader)
        if current is None or tuple(current) != tuple(state):
            return None
        return query_embeddings(reader, questions)


def _document_key(document):
    evidence = document["evidence"][0]
    return evidence["locator"]["file_sha256"] or document["document_id"]


def _is_bibliography(kind, section_path):
    return kind == "text" and any(BIBLIOGRAPHY.search(section) for section in section_path if section)


def _location_path(location):
    return location.get("section_path") or [location.get("section")]


def _merge_language_results(primary, secondary, translation, limit, per_doc):
    """Use both searches for paper discovery, then prefer the paper's own language for page order."""
    key_name = "semantic_variants" if primary["profile"] == "hybrid" else "keyword_variants"
    result = {**primary, "documents": [], key_name: [translation]}
    lists = primary["documents"], secondary["documents"]
    by_channel = [{_document_key(document): document for document in documents} for documents in lists]
    seen = set()
    for rank in range(max(map(len, lists))):
        for channel, documents in enumerate(lists):
            if rank >= len(documents):
                continue
            document = documents[rank]
            key = _document_key(document)
            if key in seen:
                continue
            seen.add(key)
            other = by_channel[1-channel].get(key)
            if other and other["document_id"] == document["document_id"]:
                if _language(document["title"]) == _language((translation, primary["query"])[channel]):
                    document, other = other, document
                spans = list(document["evidence"])
                pages = {span["locator"]["physical_page"] for span in spans}
                remainder = []
                ids = {span["evidence_id"] for span in spans}
                for span in other["evidence"]:
                    page = span["locator"]["physical_page"]
                    if span["evidence_id"] not in ids and page and page not in pages:
                        remainder.append(span)
                        pages.add(page)
                order = [spans[0]]
                for index in range(max(len(remainder), len(spans) - 1)):
                    if index + 1 < len(spans):
                        order.append(spans[index + 1])
                    if index < len(remainder):
                        order.append(remainder[index])
                document = {**document, "evidence": order[:per_doc]}
            result["documents"].append(document)
            if len(result["documents"]) == limit:
                return result
    return result


def _query_terms(query: str, count: int = 75) -> list[str]:
    tokens = list(dict.fromkeys(t for t in terms(query) if t not in STOP and len(t) >= 2))
    if not tokens and len(_HAN.findall(query)) >= 4:
        # PDF text layers can put spaces between every Han character. Keep
        # the original string intact for the separate literal phrase lookup.
        joined = re.sub(rf"(?<=[{CJK}])\s+(?=[{CJK}])", "", query)
        tokens = list(dict.fromkeys(t for t in terms(joined) if len(t) >= 2 and t not in STOP))
    return tokens[:count]


def _fts(tokens: list[str]) -> str:
    return " OR ".join(f'"{token}"' for token in tokens)


def _restrict(values, field: str) -> tuple[str, tuple]:
    values = tuple(dict.fromkeys(values))
    if not values:
        return "", ()
    return f" AND {field} IN ({','.join('?' for _ in values)})", values


def _evidence_hits(db, tokens, budget, sources, documents=(), *, phrase=False):
    if not tokens:
        return []
    # Reordered keywords can share the FTS shortlist, never the final
    # ranking, vector or answer. Quoted phrases are order-sensitive.
    snapshot = None
    if not phrase and not documents and budget <= 360 and getattr(db, "resident", None):
        snapshot = db.resident.get(db, sources)
    if not snapshot:
        return _fts_hits(db, tokens, budget, sources, documents, phrase=phrase)
    key = (tuple(sorted(tokens)), budget)
    ranked = snapshot.lexical.get(key)
    if ranked is None:
        hits = _fts_hits(db, tokens, budget, sources, documents, phrase=False)
        snapshot.lexical.put(key, [(r["id"], r["lexical"]) for r in hits])
        return hits
    if not ranked:
        return []
    slots = ",".join("?" for _ in ranked)
    rows = db.execute(f"""
        SELECT e.id,e.document_id,e.token_text,e.quote,e.location,e.page,e.ordinal,
               d.title,d.path,d.digest,d.file_sha256,d.metadata
        FROM evidence e JOIN documents d ON d.id=e.document_id WHERE e.id IN ({slots})
    """, [eid for eid, _ in ranked])
    found = {row["id"]: dict(row) for row in rows}
    return [dict(found[eid], lexical=score) for eid, score in ranked]


def _fts_hits(db, tokens, budget, sources, documents, *, phrase):
    match = 'token_text : "' + " ".join(tokens) + '"' if phrase else _fts(tokens)
    if not sources and not documents:
        return db.execute("""
            WITH top AS MATERIALIZED (
                SELECT rowid, rank AS lexical FROM evidence_fts
                WHERE evidence_fts MATCH ? AND rank MATCH 'bm25(1.0, 0.18, 0.32)'
                ORDER BY rank LIMIT ?
            )
            SELECT e.id, e.document_id, e.token_text, e.quote, e.location, e.page, e.ordinal,
                   d.title, d.path, d.digest, d.file_sha256, d.metadata, top.lexical
            FROM top JOIN evidence e ON e.rowid=top.rowid
            JOIN documents d ON d.id=e.document_id ORDER BY top.lexical, top.rowid
        """, (match, budget)).fetchall()
    selector, source_args = _restrict(sources, "d.source")
    doc_selector, doc_args = _restrict(documents, "d.id")
    sql = f"""
        SELECT e.id, e.document_id, e.token_text, e.quote, e.location, e.page, e.ordinal,
               d.title, d.path, d.digest, d.file_sha256, d.metadata,
               bm25(evidence_fts, 1.0, 0.18, 0.32) AS lexical
        FROM evidence_fts JOIN evidence e ON e.rowid=evidence_fts.rowid
        JOIN documents d ON d.id=e.document_id
        WHERE evidence_fts MATCH ? {selector} {doc_selector}
        ORDER BY lexical LIMIT ?
    """
    return db.execute(sql, (match, *source_args, *doc_args, budget)).fetchall()


def _literal_passages(db, query, sources, document_ids):
    """A pasted excerpt may begin and end halfway through a word."""
    text = " ".join(query.casefold().split())
    if len(text) < 32:
        return []
    # Probe an interior phrase in the body index only. Confirm every
    # character, including punctuation and both edges, against the quote.
    interior = terms(text)[1:-1]
    if len(interior) < 4:
        return []
    hits = _evidence_hits(db, interior[:24], 32, sources, document_ids, phrase=True)
    return [hit for hit in hits if text in " ".join(hit["quote"].casefold().split())]


def _body_scores(hits, query, tokens):
    """Keep the strength of the best body match when fusing ranks with titles.

    Adjacent RRF ranks are very close even if the leading passage is much
    stronger. A title mentioning just one common word can otherwise outrank it.
    Only compare BM25 magnitudes within the same scoped FTS query.
    """
    if not hits or len(tokens) < 2 or not hits[0]["lexical"]:
        return {}
    query_terms = set(tokens)
    # Uppercase abbreviations and mixed-case names can be the only shared
    # spelling between a translated query and the original methods section.
    labels = {word.casefold() for word in re.findall(r"[A-Za-z0-9]{3,}", query)
              if any(ch.isupper() for ch in word[1:])} & query_terms
    lead = hits[0]["lexical"]
    matches = defaultdict(Counter)
    supported = defaultdict(set)
    docs = set()
    scores = {}
    for row in hits:
        did = row["document_id"]
        docs.add(did)
        overlap = query_terms.intersection(row["token_text"].split())
        if len(overlap) >= 2 and did not in scores:
            scores[did] = 0.02 * (row["lexical"] / lead) ** 2
        for label in labels & overlap:
            matches[label][did] += 1
            if len(overlap) >= 2:
                supported[label].add(did)
    # One bounded bonus per paper. Ignore widespread acronyms and isolated
    # mentions without any supporting term in the same passage.
    best = set()
    for label, counts in matches.items():
        if len(counts) * 10 > len(docs):
            continue
        for did, count in counts.items():
            if count > 1 or did in supported[label]:
                best.add(did)
    for did in best:
        scores[did] = scores.get(did, 0) + 0.05
    return scores


def _document_hits(db, tokens, sources, documents, doi=None):
    if not tokens:
        return []
    selector, args = _restrict(sources, "d.source")
    doc_selector, doc_args = _restrict(documents, "d.id")
    # Match the whole identifier before LIMIT. Common publisher prefixes
    # otherwise fill the shortlist before the requested record is considered.
    match = f'metadata_terms : "{encoded(doi)}"' if doi else _fts(tokens)
    return db.execute(f"""
        SELECT d.id, d.title, d.metadata, bm25(document_fts, 2, 1) AS relevance
        FROM document_fts JOIN documents d ON d.rowid=document_fts.rowid
        WHERE document_fts MATCH ? {selector} {doc_selector} ORDER BY relevance LIMIT 25
    """, (match, *args, *doc_args)).fetchall()


def _paper_evidence_hits(db, tokens, document_ids, per_document):
    selector, doc_args = _restrict(document_ids, "e.document_id")
    return db.execute(f"""
        WITH lexical_passages AS MATERIALIZED (
            SELECT e.rowid AS passage_rowid, e.document_id,
                   bm25(evidence_fts, 1.0, 0.18, 0.32) AS lexical
            FROM evidence_fts JOIN evidence e ON e.rowid=evidence_fts.rowid
            WHERE evidence_fts MATCH ? {selector}
        ), ranked AS (
            SELECT passage_rowid,
                   ROW_NUMBER() OVER (PARTITION BY document_id ORDER BY lexical, passage_rowid) AS paper_rank
            FROM lexical_passages
        )
        SELECT e.id, e.document_id, e.token_text, e.quote, e.location, e.page, e.ordinal,
               d.title, d.path, d.digest, d.file_sha256, d.metadata, ranked.paper_rank
        FROM ranked JOIN evidence e ON e.rowid=ranked.passage_rowid
        JOIN documents d ON d.id=e.document_id
        WHERE ranked.paper_rank <= ?
    """, (_fts(tokens), *doc_args, per_document)).fetchall()


def _expansion(db, hits, original):
    """Add distinctive anchors from strong evidence in several different documents."""
    counts = Counter()
    seeds = set()
    for row in hits:
        identity = row["file_sha256"] or row["document_id"]
        if identity in seeds:
            continue
        seeds.add(identity)
        counts.update(set(row["token_text"].split()) - original - STOP)
        if len(seeds) >= 4:
            break
    terms_with_counts = [(t, n) for t, n in counts.items()
                         if (len(t) >= 4 or re.fullmatch(r"[\u3400-\u9fff]{2}", t)) and not t.isnumeric()]
    if not terms_with_counts:
        return []
    candidates = sorted(terms_with_counts, key=lambda item: (-item[1], -len(item[0]), item[0]))[:100]
    slots = ",".join("?" for _ in candidates)
    vocab = dict(db.execute(f"SELECT term,doc FROM evidence_vocab WHERE term IN ({slots})",
                            tuple(term for term, _ in candidates)).fetchall())
    eligible = [(term, weight) for term, weight in candidates if vocab.get(term, 0) >= 2]
    eligible.sort(key=lambda item: (-(item[1] / math.log2(2 + vocab[item[0]])), item[0]))
    return [term for term, _ in eligible[:10]]


def _search_by_source(index, query, profile, limit, sources, variants, evidence_per_document, table_query, role, fields):
    per_source, remainder = divmod(limit, len(sources))
    if not per_source:
        raise ValueError("The result limit must allow at least one paper per balanced source")
    quotas = {source: per_source + (position < remainder) for position, source in enumerate(sources)}
    passes = {source: search(index, query, profile, quota, sources=[source], variants=variants,
                             evidence_per_document=evidence_per_document, table_query=table_query,
                             required_role=role, fields=fields)
              for source, quota in quotas.items()}
    profiles = {source: found["profile"] for source, found in passes.items()}
    result = {
        "query": query, "profile": next(iter(profiles.values())) if len(set(profiles.values())) == 1 else "mixed",
        "source_limits": quotas, "source_profiles": profiles, "documents": [],
        "expansion_terms": list(dict.fromkeys(term for found in passes.values() for term in found["expansion_terms"])),
    }
    warnings = [f"{source}: {found['warning']}" for source, found in passes.items() if found.get("warning")]
    if warnings:
        result["warning"] = " | ".join(warnings)
    if table_query is not None:
        result["table_query"] = table_query
    if role:
        result["requested_evidence_role"] = role
    if translations := list(dict.fromkeys(term for found in passes.values() for term in found.get("semantic_variants", []))):
        result["semantic_variants"] = translations
    if fields:
        result["field_queries"] = next(iter(passes.values()))["field_queries"]
    seen = set()
    for rank in range(max(quotas.values())):
        for found in passes.values():
            if rank >= len(found["documents"]):
                continue
            document = found["documents"][rank]
            identity = document["evidence"][0]["locator"]["file_sha256"] or document["document_id"]
            if identity not in seen:
                seen.add(identity)
                result["documents"].append(document)
    return result


def search(index: Index, query: str, profile="auto", limit=10, sources=(),
           variants=(), evidence_per_document: int | None = None, document_ids=(),
           balance_sources: bool = False, table_query: str | None = None,
           required_role: EvidenceRole | None = None, *, fields=(), _use_translation: bool = True,
           _collect_within_paper: bool = True, _keep_language_candidates: bool = False,
           _batch_embedding=None, _page_ranks=False, _passage_seeds=None, _numeric_hits=None) -> dict:
    automatic = profile == "auto"
    if automatic:
        profile = "balanced"
    if profile not in PROFILES or not 1 <= limit <= 30 or len(sources) > 30:
        raise ValueError("Choose auto/fast/balanced/deep/hybrid, limit 1–30, and up to 30 source names")
    if len(query) > 3000 or len(variants) > 4 or any(len(item) > 1000 for item in variants):
        raise ValueError("Query is too long or has more than four bounded variants")
    if len(document_ids) > 30 or any(not re.fullmatch(r"[0-9a-f]{32}", doc) for doc in document_ids):
        raise ValueError("Provide up to 30 valid EasyRAG document IDs")
    budget, per_doc = PROFILES[profile]
    if evidence_per_document is not None:
        if not 1 <= evidence_per_document <= 8:
            raise ValueError("Evidence per document must be 1–8")
        per_doc = evidence_per_document
    tokens = _query_terms(query)
    result = {"query": query, "profile": profile, "expansion_terms": [], "documents": []}
    role = required_role or query_role(query)
    if role:
        result["requested_evidence_role"] = role
    subject = set(_query_terms(query_subject(query, role))) if role else set()
    table_tokens = []
    if table_query is not None:
        if len(table_query) > 1000:
            raise ValueError("Table query must be at most 1000 characters")
        table_tokens = _query_terms(table_query) or list(dict.fromkeys(terms(table_query)))[:75]
        if not table_tokens:
            raise ValueError("Table query needs searchable row or column terms and at most 1000 characters")
        result["table_query"] = table_query
    if document_ids:
        result["document_ids"] = list(dict.fromkeys(document_ids))
    if not tokens or not index.db_path.exists():
        return result
    if balance_sources and not document_ids:
        scopes = list(dict.fromkeys(sources))
        if not scopes:
            with index.connect() as db:
                scopes = [row["name"] for row in db.execute("""
                    SELECT name FROM sources s
                    WHERE EXISTS (SELECT 1 FROM documents d WHERE d.source=s.name)
                    ORDER BY name
                """)]
        if len(scopes) > 1:
            return _search_by_source(index, query, "auto" if automatic else profile, limit, scopes,
                                     variants, evidence_per_document, table_query, role, fields)

    if fields:
        from .multi_field import search_fields

        return search_fields(index, query, "auto" if automatic else profile, limit, sources,
                             variants, per_doc, document_ids, table_query, role, fields)

    with index.connect() as db:
        if automatic:
            from .semantic import embedding_scope, vector_state

            scope, parameters = embedding_scope(sources, document_ids)
            available = f"""
                SELECT 1 FROM vectors v JOIN evidence e ON e.id=v.evidence_id
                JOIN documents d ON d.id=e.document_id WHERE 1=1 {scope} LIMIT 1
            """ if parameters else "SELECT 1 FROM vectors LIMIT 1"
            if vector_state(db) and db.execute(available, parameters).fetchone():
                profile = "hybrid"
                result["profile"] = profile
        bilingual_keywords = (profile == "balanced" and limit > 1 and not document_ids
                              and not role and not table_tokens and not DOI.search(query)
                              and not REFERENCE_QUERY.search(query))
        if _use_translation and (profile == "hybrid" or bilingual_keywords):
            translation = _translation(query, variants)
            if translation:
                filters = {"limit": limit, "sources": sources, "document_ids": document_ids,
                           "evidence_per_document": per_doc, "table_query": table_query, "required_role": role,
                           "_collect_within_paper": _collect_within_paper}
                def first_language(prefetch=None):
                    return search(index, query, profile,
                                  variants=[item for item in variants if item.strip() != translation],
                                  _use_translation=False, _batch_embedding=prefetch, **filters)

                if bilingual_keywords:
                    # A translated query may use a completely different script.
                    # Rank it independently instead of rewarding incidental
                    # matches in the language used to ask the question.
                    return _merge_language_results(
                        first_language(), search(index, translation, profile, **filters),
                        translation, limit, per_doc)

                from .semantic import BackendUnavailable, vector_state

                primary = None
                try:
                    if _batch_embedding or (db.resident and db.resident.get(db, sources)):
                        state = vector_state(db)
                        use_batch = state is not None and json.loads(state["settings"]).get("endpoint")
                        pending = None
                        if _batch_embedding and state is not None and tuple(state) == tuple(_batch_embedding[1]):
                            pending = _batch_embedding[0]
                        with ThreadPoolExecutor(max_workers=2 if use_batch and not pending else 1,
                                                thread_name_prefix="easyrag-language") as pool:
                            if use_batch and not pending:
                                pending = pool.submit(_embed_questions, index, state, [query, translation])
                            translated = pool.submit(search, index, translation, profile,
                                                     _batch_embedding=(pending, state, 1) if pending else None, **filters)
                            primary = first_language((pending, state, 0) if pending else None)
                            secondary = translated.result()
                    else:
                        primary = first_language()
                        secondary = search(index, translation, profile, **filters)
                except BackendUnavailable as error:
                    if automatic:
                        # Neither language alone represents the original bilingual request.
                        fallback = search(index, query, "balanced", variants=variants, **filters)
                        return {**fallback, "warning": str(error)}
                    if primary is None:
                        raise
                    return {**primary, "warning": str(error)}
                merged_limit = len(primary["documents"]) + len(secondary["documents"]) if _keep_language_candidates else limit
                return _merge_language_results(primary, secondary, translation, merged_limit, per_doc)
        seeds = _evidence_hits(db, tokens, budget, sources, document_ids)
        if _passage_seeds is not None:
            # Batch extraction may need the best original pages before document aggregation.
            _passage_seeds.extend(seeds[:48])
        seen = {}
        passage_scores = defaultdict(float)
        paper_scores = defaultdict(float)
        embedding = None
        location_cache = {}
        penalize_references = profile == "hybrid" and not REFERENCE_QUERY.search(query)

        def location(passage):
            if passage["id"] not in location_cache:
                location_cache[passage["id"]] = json.loads(passage["location"])
            return location_cache[passage["id"]]

        def add(hits, weight):
            papers = set()
            for rank, passage in enumerate(hits, 1):
                eid = passage["id"]
                did = passage["document_id"]
                seen[eid] = passage
                passage_scores[eid] += weight / (35 + rank)
                if penalize_references:
                    loc = location(passage)
                    if _is_bibliography(loc["kind"], _location_path(loc)):
                        continue
                if did not in papers:
                    papers.add(did)
                    paper_scores[did] += weight / (30 + len(papers))

        dense_hits = ()
        if profile == "hybrid":
            from .semantic import BackendUnavailable, query_embedding, vector_hits, vector_state

            try:
                if _batch_embedding:
                    pending, state, position = _batch_embedding
                    current = vector_state(db)
                    if current is not None and tuple(current) == tuple(state):
                        try:
                            vectors = pending.result()
                            embedding = vectors[position or 0] if vectors else None
                        except (BackendUnavailable, ValueError, OSError):
                            if position is None:
                                raise
                            # Retry individually so one bad variant never discards the main query.
                            pass
                if table_tokens and embedding is None:
                    embedding = query_embedding(db, query)
                if embedding is None:
                    dense_hits = vector_hits(db, query, budget, sources, document_ids)
                else:
                    dense_hits = vector_hits(db, query, budget, sources, document_ids, embedding=embedding)
            except BackendUnavailable as error:
                if not automatic:
                    raise
                profile = "balanced"
                penalize_references = False
                result.update(profile=profile, warning=str(error))
        doi = question_dois(query)
        exact_doi = doi[0] if doi else None
        direct = (profile in {"balanced", "hybrid"} and not exact_doi and not role and
                  not table_tokens and not REFERENCE_QUERY.search(query))
        if _numeric_hits is not None and not exact_doi and not table_tokens and not REFERENCE_QUERY.search(query):
            # Request-local only. Keep the two scoped rankings before paper-level
            # fusion can discard a numerical sentence in a less prominent PDF.
            _numeric_hits.extend((dense_hits[:64], seeds[:48]))
        labels = identifiers(query) if direct else ()
        aliases = expansion(query) if direct and not variants and _use_translation else ""
        strong_literal = False
        if aliases and seeds:
            lead = seeds[0]
            runner_up = next((abs(row["lexical"]) for row in seeds
                              if row["document_id"] != lead["document_id"]), 0)
            strong_literal = (len(set(tokens).intersection(lead["token_text"].split())) >= 6 and
                              abs(lead["lexical"]) > 1.2 * runner_up)
        lexical_weight, dense_weight, translated_weight = (
            weights(query, aliases, labels, strong_literal=strong_literal) if direct else (1, .8, 0))
        add(seeds, lexical_weight)
        add(dense_hits, dense_weight)
        if direct:
            for phrase in quoted_phrases(query):
                matches = _evidence_hits(db, terms(phrase), min(budget, 60), sources, document_ids, phrase=True)
                matches = [r for r in matches if phrase.casefold() in r["quote"].casefold()]
                if matches and len({r["document_id"] for r in matches}) <= 3:
                    add(matches, 2.0)
        if aliases and (translated := _query_terms(aliases)):
            result["expansion_terms"] = translated
            alternate = _evidence_hits(db, translated, budget, sources, document_ids)
            add(alternate, translated_weight)
            # Rank strength within this language only. Combining absolute
            # BM25 scores across scripts would favor the longer question.
            for did, bonus in _body_scores(alternate, aliases, translated).items():
                paper_scores[did] += bonus * translated_weight
            for rank, doc in enumerate(_document_hits(db, translated, sources, document_ids), 1):
                coverage = len(set(translated).intersection(terms(doc["title"]))) / len(translated)
                paper_scores[doc["id"]] += translated_weight * (.42 / (30 + rank) + .06 * coverage)
        for alternative in dict.fromkeys(variants):
            extra = _query_terms(alternative)
            if extra and extra != tokens:
                add(_evidence_hits(db, extra, budget // 2, sources, document_ids), 0.65)
        if profile == "deep":
            new_terms = _expansion(db, seeds, set(tokens))
            result["expansion_terms"] = new_terms
            if new_terms:
                add(_evidence_hits(db, tokens[:45] + new_terms, budget, sources, document_ids), 0.30)

        literal_pages = defaultdict(set)
        if profile in {"balanced", "hybrid"} and not (role or table_tokens or exact_doi):
            literal = _literal_passages(db, query, sources, document_ids)
            add(literal, 2.0)
            for hit in literal:
                if hit["page"]:
                    literal_pages[hit["document_id"]].add(hit["page"])
        body_ranking = (profile in {"balanced", "hybrid"} and not exact_doi and not role and not table_tokens
                        and not variants and not document_ids and not REFERENCE_QUERY.search(query))
        if body_ranking:
            body_hits = seeds
            if penalize_references:
                body_hits = [row for row in seeds if not _is_bibliography(
                    location(row)["kind"], _location_path(location(row)))]
            for did, bonus in _body_scores(body_hits, query, tokens).items():
                paper_scores[did] += bonus
        headers = _document_hits(db, tokens, sources, document_ids, exact_doi)
        metadata_leads = set()
        if labels:
            # Probe title phrases separately. A long OR query can lose a
            # rare identifier before the normal metadata shortlist is cut.
            scope, args = _restrict(sources, "d.source")
            docs, params = _restrict(document_ids, "d.id")
            anchored = set()
            for label in labels:
                matches = db.execute(f"""
                    SELECT d.id FROM document_fts JOIN documents d ON d.rowid=document_fts.rowid
                    WHERE document_fts MATCH ? {scope} {docs} LIMIT 4
                """, (f'title_terms : "{label}"', *args, *params)).fetchall()
                if len(matches) <= 3:
                    anchored.update(row["id"] for row in matches)
            for did in anchored:
                paper_scores[did] += .09
            metadata_leads.update(anchored)
        query_words = set(tokens)
        for rank, document in enumerate(headers, 1):
            metadata = json.loads(document["metadata"])
            if exact_doi:
                if normalize_doi(metadata_doi(metadata)) != exact_doi:
                    continue
                paper_scores[document["id"]] += 0.09
                metadata_leads.add(document["id"])
            elif any(query_words.intersection(terms(str(metadata[key])))
                     for key in ("authors", "author", "publicationTitle", "date", "PMID") if key in metadata):
                metadata_leads.add(document["id"])
            paper_scores[document["id"]] += 0.42 / (30 + rank)

        missing_scope = [did for did in document_ids if did not in paper_scores]
        if table_tokens and missing_scope:
            add(_evidence_hits(db, table_tokens, budget, sources, missing_scope), 0.65)

        selected = sorted(paper_scores, key=lambda doc: (-paper_scores[doc], doc))[:limit * 4]
        boundary_focus = profile == "hybrid" and BOUNDARY_QUERY.search(query)
        if _collect_within_paper and profile != "fast" and selected:
            # Independently fetch pages inside candidate papers so dominant long PDFs
            # cannot consume the entire global candidate budget.
            by_paper = {row["document_id"] for row in seen.values()}
            local_terms = list(dict.fromkeys([*tokens, *result["expansion_terms"]])) if aliases else tokens
            hits = _paper_evidence_hits(db, local_terms, selected[:limit * 2], max(6, per_doc * 2))
            for hit in hits:
                eid = hit["id"]
                seen[eid] = hit
                local_score = 0.3 / (35 + hit["paper_rank"])
                if body_ranking and profile == "balanced":
                    # A page found globally must not lose to a weaker page just
                    # because only the latter was missing from the global pool.
                    passage_scores[eid] = max(passage_scores[eid], local_score)
                elif eid not in passage_scores or hit["document_id"] not in by_paper:
                    passage_scores[eid] += local_score
            if boundary_focus:
                bound_terms = _query_terms("lower higher below above 低于 低于阈值 高于")
                for hit in _paper_evidence_hits(db, bound_terms, selected[:limit * 2], 3):
                    eid = hit["id"]
                    seen[eid] = hit
                    if eid not in passage_scores:
                        passage_scores[eid] = 0.3 / (35 + hit["paper_rank"])

        by_document = defaultdict(list)
        matching_documents = set()
        approval_documents = set()
        asks_for_approval = role == "requirement" and APPROVAL_SOURCE.search(query)
        method_focus = bool(METHOD_QUERY.search(query))
        figure_focus = profile == "hybrid" and FIGURE_QUERY.search(query)
        table_focus = profile == "hybrid" and TABLE_QUERY.search(query)
        average_figure = figure_focus and AVERAGE_QUERY.search(query) and not INTRADAY.search(query)
        for eid, row in seen.items():
            score = passage_scores[eid]
            if role or method_focus or penalize_references or figure_focus or table_focus:
                loc = location(row)
            reference = penalize_references and _is_bibliography(loc["kind"], _location_path(loc))
            if reference:
                score *= 0.10
            if figure_focus and loc["kind"] == "caption" and re.match(r"^(?:fig(?:ure)?[.\s]|图)", row["quote"], re.I):
                score *= 1.40
                if average_figure and AVERAGE_QUERY.search(row["quote"]) and not INTRADAY.search(row["quote"]):
                    score *= 1.25
            if table_focus and (loc["kind"] in {"table", "table_row"}
                                or loc["kind"] == "caption" and re.match(r"^(?:table\s|表)", row["quote"], re.I)):
                score *= 1.35
            if boundary_focus and not reference:
                lower = set(_LOWER_BOUND.findall(row["quote"]))
                upper = set(_UPPER_BOUND.findall(row["quote"]))
                if lower & upper and len(set(tokens).intersection(row["token_text"].split())) >= min(2, len(tokens)):
                    score += 0.025 if loc["kind"] == "caption" else 0.050
                elif lower or upper:
                    score *= 1.2
            if role:
                path = loc.get("section_path") or ([loc["section"]] if loc.get("section") else [])
                actual = evidence_role(loc["kind"], path, row["quote"], loc.get("column_labels") or ())
                if actual == role and (not subject or subject.intersection(row["token_text"].split())):
                    matching_documents.add(row["document_id"])
                    score *= 1.75
                    if asks_for_approval and APPROVAL_SOURCE.search(row["title"]):
                        approval_documents.add(row["document_id"])
                elif actual or is_secondary(loc["kind"], path):
                    score *= 0.65
            if method_focus:
                if loc["kind"] in {"caption", "heading"}:
                    score *= 0.75
                elif METHOD_SECTION.search(loc.get("section") or ""):
                    score *= 1.30
            by_document[row["document_id"]].append((score, row))
        if matching_documents:
            for did in matching_documents:
                paper_scores[did] *= 1.90 if did in approval_documents else 1.45
            selected = sorted(paper_scores, key=lambda doc: (-paper_scores[doc], doc))[:limit * 4]
        found = set()
        for did in selected:
            passages = by_document.get(did, [])
            metadata_only = not passages and did in metadata_leads
            if metadata_only:
                # Preserve a real, readable evidence ID for downstream tools. This
                # excerpt is context for a bibliographic match, not a passage hit.
                lead = db.execute("""
                    SELECT e.id, e.page, e.ordinal, d.title, d.path, d.file_sha256
                    FROM evidence e JOIN documents d ON d.id=e.document_id
                    WHERE e.document_id=? ORDER BY e.page, e.ordinal LIMIT 1
                """, (did,)).fetchone()
                if lead:
                    passages = [(0.0, lead)]
            if not passages:
                continue
            passages.sort(key=lambda item: (-item[0], item[1]["ordinal"]))
            # A short protocol can outrank the measurement because the site ID
            # is rare while the metric occurs in most papers. Resolve that
            # ambiguity within this paper only, without overriding role ranking.
            if (profile in {"balanced", "fast"} and len(tokens) > 1 and not role
                    and not method_focus and not table_tokens and not variants
                    and not REFERENCE_QUERY.search(query) and len(passages) > 1):
                required = set(tokens)
                lead = passages[0][1]
                if not required.issubset(lead["token_text"].split()):
                    for pos, (_, other) in enumerate(passages[1:], 1):
                        if not required.issubset(other["token_text"].split()):
                            continue
                        loc = location(other)
                        if loc["kind"] == "text" and not _is_bibliography("text", _location_path(loc)):
                            passages.insert(0, passages.pop(pos))
                            break
            first = passages[0][1]
            identity = first["file_sha256"] or did
            if identity in found:
                continue
            found.add(identity)
            group = {"document_id": did, "title": first["title"], "score": round(paper_scores[did], 6),
                     "evidence": []}
            if len(literal_pages.get(did, ())) > 1:
                group["matching_excerpt_pages"] = sorted(literal_pages[did])
            if metadata_only:
                group.update(match_kind="metadata", has_local_file=bool(first["path"]))
            used_pages = set()
            for distinct in (True, False):
                for _, passage in passages:
                    if len(group["evidence"]) >= per_doc:
                        break
                    page = passage["page"]
                    if distinct and page in used_pages:
                        continue
                    eid = passage["id"]
                    if any(item["evidence_id"] == eid for item in group["evidence"]):
                        continue
                    row = db.execute("""
                        SELECT e.*, d.title, d.path, d.file_sha256, d.uri, d.source, d.metadata
                        FROM evidence e JOIN documents d ON d.id=e.document_id WHERE e.id=?
                    """, (eid,)).fetchone()
                    group["evidence"].append(evidence_result(row))
                    used_pages.add(page)
            result["documents"].append(group)
            if len(result["documents"]) == limit:
                break
        if _page_ranks and direct and dense_hits:
            # Preserve the original query's global semantic ranks before
            # within-paper lexical rescoring. No extra embedding or PDF text.
            ranks = defaultdict(dict)
            for rank, hit in enumerate(dense_hits[:40], 1):
                if hit["page"]:
                    ranks[hit["document_id"]].setdefault(hit["page"], rank)
            for doc in result["documents"]:
                if doc["document_id"] in ranks:
                    doc["_page_ranks"] = ranks[doc["document_id"]]
        if table_tokens and result["documents"]:
            _focus_tables(db, result["documents"], query, table_query, table_tokens, per_doc, embedding)
    return result


def search_interactive(index, query, profile="auto", limit=10, sources=(), variants=(),
                       evidence_per_document=None, document_ids=(), balance_sources=False,
                       table_query=None, *, fields=(), _page_ranks=False, _lookup=False):
    # Reserve room for a PDF even when a catalogue record wins the first position.
    simple = not (fields or balance_sources or REFERENCE_QUERY.search(query))
    wanted = question_dois(query) if simple and _lookup else []
    cap = max(5, limit) if simple and _lookup and 1 <= limit <= 30 else limit
    result = _initial_search(index, query, profile, cap, sources, variants,
                             evidence_per_document, document_ids, balance_sources, table_query, fields=fields,
                             _page_ranks=_page_ranks)
    result["searched_sources"] = index.searched_sources(sources, document_ids)
    if simple and (_lookup or not document_ids) and result["documents"]:
        from .research import _doi_matches, prefer_publications, prefer_translation

        papers = result["documents"]
        if wanted:
            papers[:] = [p for p in papers if any(_doi_matches(doi, p) for doi in wanted)]
        if not document_ids:
            prefer_publications(papers)
            if (_lookup and variants and not (wanted or table_query or os.getenv("EASYRAG_RERANK_MODEL")
                                              or os.getenv("EASYRAG_RERANK_GGUF"))):
                prefer_translation(result, variants)
        del papers[limit:]
    if wanted:
        result["requested_dois"] = wanted
        if not result["documents"]:
            result["lookup_message"] = "当前范围内未匹配到指定 DOI 的书目或文件名。请核对 DOI 或资料范围。"
            result.pop("evidence_follow_up", None)
    if not fields and not balance_sources and result.get("documents"):
        from .report_pages import supplement

        supplement(index, result, query, variants, table_query, evidence_per_document or PROFILES["hybrid"][1])
    return result


def _initial_search(index, query, profile="auto", limit=10, sources=(), variants=(),
                       evidence_per_document=None, document_ids=(), balance_sources=False,
                       table_query=None, *, fields=(), _page_ranks=False):
    """Run the normal search, then look for missing evidence in its leading papers."""
    prefetch = None
    if (profile in {"auto", "hybrid"} and not document_ids and not balance_sources
            and query.strip() and len(query) <= 3000 and len(sources) <= 30):
        # Don't open a persistent reader just to answer a keyword-only request.
        if index.resident is not None:
            index.warm_search(sources)
        elif index.db_path.is_file():
            from .semantic import embedding_scope, vector_state

            with index.connect() as db:
                state = vector_state(db)
                parallel = (state is not None and not fields and 1 <= limit <= 30 and len(variants) <= 4
                            and (evidence_per_document is None or 1 <= evidence_per_document <= 8)
                            and (table_query is None or 1 <= len(table_query) <= 1000)
                            and all(len(v) <= 1000 for v in variants) and _query_terms(query)
                            and "settings" in state.keys() and json.loads(state["settings"]).get("endpoint"))
                if parallel:
                    scope, args = embedding_scope(sources, ())
                    parallel = db.execute("SELECT 1 FROM vectors v JOIN evidence e ON e.id=v.evidence_id "
                                          "JOIN documents d ON d.id=e.document_id WHERE 1=1 " + scope +
                                          " LIMIT 1", args).fetchone()
            if parallel:
                # Only encode the user's question(s). Start the local model while
                # reading the existing vectors. No speculative query on plugin launch.
                questions = [query]
                if other := _translation(query, variants):
                    questions.append(other)
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="easyrag-query") as pool:
                    pending = pool.submit(_embed_questions, index, state, questions)
                    index.warm_search(sources)
                prefetch = pending, state, None
            elif state is not None:
                index.warm_search(sources)
    from .page_focus import focus_pages, requested_page
    from .table_index import table_index_path

    defer_table = (table_query is not None and isinstance(table_query, str) and 1 <= len(table_query) <= 1000
                   and bool(_query_terms(table_query) or terms(table_query)) and not fields
                   and profile in {"hybrid", "auto"} and table_index_path(index.home).is_file())
    request = dict(sources=sources, variants=variants, document_ids=document_ids,
                   balance_sources=balance_sources, table_query=None if defer_table else table_query)
    page_request = requested_page(query, variants, table_query)
    use_table_index = (not fields and page_request and page_request.kind == "table"
                       and profile in {"hybrid", "auto"} and table_index_path(index.home).is_file())
    # Only reuse index-derived candidates. Original reads, page selection
    # and table checks below always run against the current source.
    snapshot = None
    if (index.resident and not (fields or document_ids or balance_sources or table_query)
            and profile in {"auto", "hybrid"} and len(query) <= 3000 and len(variants) <= 4):
        with index.connect() as db:
            snapshot = index.resident.get(db, sources)
    result = None
    if snapshot:
        key = (query.strip(), tuple(variants), profile, limit, evidence_per_document, use_table_index, _page_ranks)
        result = snapshot.rankings.get(key)
        if result is not None:
            result["query"] = query
            result["cached_ranking"] = True
    if result is None:
        result = search(index, query, profile, limit, evidence_per_document=evidence_per_document,
                        fields=fields, _collect_within_paper=not use_table_index, _page_ranks=_page_ranks,
                        _batch_embedding=prefetch, **request)
        if (snapshot and result.get("profile") == "hybrid" and not result.get("warning")
                and snapshot.generation == index.resident.generation()
                and len(json.dumps(result, ensure_ascii=False)) <= 100_000):
            snapshot.rankings.put(key, result)
    if defer_table:
        result["table_query"] = table_query
        if result["profile"] != "hybrid" and table_query != query:
            warning = result.get("warning")
            result = search(index, query, "balanced" if result["profile"] == "balanced" else profile,
                            limit, evidence_per_document=evidence_per_document, fields=fields,
                            **{**request, "table_query": table_query})
            if warning:
                result["warning"] = warning
    if fields:
        return result
    # Cell matching uses the local table grids and original PDF, even without vectors.
    if page_request and (table_query or result["profile"] == "hybrid"):
        cap = evidence_per_document or PROFILES.get(result["profile"], PROFILES["balanced"])[1]
        focus_pages(index, result, page_request, cap)
        return result
    if result["profile"] != "hybrid":
        return result

    leading = result["documents"][:3]
    vocabulary = set(_query_terms(query)) | set(result.get("expansion_terms", ()))
    for variant in variants:
        vocabulary.update(_query_terms(variant))
    role = result.get("requested_evidence_role")
    references = REFERENCE_QUERY.search(query)

    def supported(span):
        kind, path = span["kind"], span.get("section_path", ())
        suitable = (_is_bibliography(kind, path) if references else
                    not is_secondary(kind, path) and not _is_bibliography(kind, path))
        return (suitable and (not role or span.get("evidence_role") == role)
                and len(vocabulary.intersection(terms(span["quote"]))) >= min(2, len(vocabulary)))

    if any(supported(span) for document in leading for span in document["evidence"]):
        return result

    candidates = [document["document_id"] for document in leading]
    if not vocabulary or not candidates and not index.db_path.is_file():
        return result
    extra = search(index, query, "deep", len(candidates) or limit,
                   evidence_per_document=max(6, evidence_per_document or 3), required_role=role,
                   **{**request, "document_ids": candidates or document_ids})
    supplements = {doc["document_id"]: doc for doc in extra["documents"]}
    cap = evidence_per_document or PROFILES["hybrid"][1]
    if not result["documents"]:
        result["documents"] = [{**doc, "evidence": doc["evidence"][:cap]} for doc in extra["documents"]]
    for document in leading:
        additional = supplements.get(document["document_id"], {}).get("evidence", ())
        supported_spans = [span for span in additional if supported(span)]
        if supported_spans:
            by_id = {span["evidence_id"]: span for span in [*supported_spans, *document["evidence"]]}
            document["evidence"] = list(by_id.values())[:cap]
    result["evidence_follow_up"] = {"candidate_papers": len(candidates), "checked": len(supplements),
                                   "body_match": any(supported(span) for doc in result["documents"][:3]
                                                     for span in doc["evidence"])}
    return result


def _focus_tables(db, documents, query, table_query, tokens, per_doc, embedding):
    from .table_retrieval import focus_table_evidence

    similarities = {}
    if embedding is not None:
        from .semantic import vector_hits

        ids = [document["document_id"] for document in documents]
        similarities = {row["id"]: 1 - row["distance"]
                        for row in vector_hits(db, query, None, (), ids, embedding=embedding)}
    orders = focus_table_evidence(db, documents, table_query, tokens, similarities, per_doc)
    for document in documents:
        order = orders.get(document["document_id"])
        if not order:
            continue
        slots = ",".join("?" for _ in order)
        indexed = {row["id"]: evidence_result(row) for row in db.execute(f"""
            SELECT e.*, d.title, d.path, d.file_sha256, d.uri, d.source, d.metadata
            FROM evidence e JOIN documents d ON d.id=e.document_id WHERE e.id IN ({slots})
        """, order)}
        document["evidence"] = [indexed[eid] for eid in order]
