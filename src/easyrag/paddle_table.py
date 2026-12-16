"""Optional offline table recognition. All model output remains separate from indexed text."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unicodedata import normalize

from . import page_assist

ENGINE = "paddleocr_vl"
_TOKEN = re.compile(r"<(fcel|ecel|ucel|lcel|xcel|nl)>")
_REVISION = 1


def settings():
    """Paths come from a local user preference, never a PDF or MCP argument."""
    from .writing import preference_file

    path = preference_file().with_name("table-reader.json")
    if not path.is_file():
        if os.getenv("EASYRAG_STANDARD_MODELS") == "1":
            config = dict(engine=ENGINE, auto=True, python=os.getenv("EASYRAG_PADDLE_PYTHON"),
                          model=os.getenv("EASYRAG_PADDLE_MODEL"), libraries=os.getenv("EASYRAG_PADDLE_LIBRARIES"))
            if (config["python"] and config["model"]
                    and all(Path(config[k]).is_absolute() for k in ("python", "model", "libraries") if config[k])):
                return config
        return None
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or data.get("engine") != ENGINE:
        raise ValueError("Unsupported table-reader.json")
    for key in ("python", "model", "libraries"):
        if key == "libraries" and not data.get(key):
            continue
        if not isinstance(data.get(key), str) or not Path(data[key]).is_absolute():
            raise ValueError(f"Expected absolute {key} path in table-reader.json")
    return data


def _plain(text):
    # Preserve signs, inequalities and significance marks. Leave unfamiliar formulas intact.
    text = text.strip()
    if "$" in text:
        text = text.replace("$", "").replace(r"\pm", "±").replace(r"\Delta", "Δ").replace(r"\%", "%")
        text = re.sub(r"\^\{([*]+)\}", r"\1", text)
        text = re.sub(r"\s*±\s*", "±", text)
    return text


def decode(otsl):
    """Decode the model's table language, retaining origins of merged cells."""
    if not isinstance(otsl, str) or len(otsl) > 64000:
        raise ValueError("Invalid table output")
    parts = _TOKEN.split(otsl.strip())
    if parts[0] or len(parts) > 8193 or parts[-2:-1] != ["nl"]:
        raise ValueError("Incomplete table output")
    rows, refs, row, origins = [], [], [], []
    for tag, value in zip(parts[1::2], parts[2::2], strict=True):
        i, j = len(rows), len(row)
        if tag != "fcel" and value.strip():
            raise ValueError("Unexpected text outside an OCR cell")
        if tag == "nl":
            if not row or len(row) > 96 or (rows and j != len(rows[0])) or i >= 256:
                raise ValueError("Irregular table rows")
            rows.append(row)
            refs.append(origins)
            row, origins = [], []
            continue
        if tag in ("fcel", "ecel"):
            origin = i, j
        else:
            left = origins[-1] if origins else None
            up = refs[-1][j] if refs and j < len(refs[-1]) else None
            if tag == "xcel" and up != left:
                raise ValueError("Inconsistent merged cell")
            origin = left if tag == "lcel" else up
            if origin is None:
                raise ValueError("Missing merged cell origin")
        row.append(_plain(value) if tag == "fcel" else "")
        origins.append(origin)
    if not rows or len(rows[0]) < 2:
        raise ValueError("No table grid")
    areas = {}
    for i, line in enumerate(refs):
        for j, ref in enumerate(line):
            span = areas.setdefault(ref, [1, 1, 0])
            span[0], span[1] = max(span[0], i-ref[0]+1), max(span[1], j-ref[1]+1)
            span[2] += 1
    if any(h*w != n for h, w, n in areas.values()):
        raise ValueError("Non-rectangular merged cell")
    spans = [dict(row=i+1, column=j+1, row_span=h, column_span=w)
             for (i, j), (h, w, n) in areas.items() if n > 1]
    return dict(rows=rows, spans=spans)


def _model_stamp(config):
    model = Path(config["model"])
    if not Path(config["python"]).is_file() or (config.get("libraries") and not Path(config["libraries"]).is_dir()):
        raise ValueError("Local PaddleOCR-VL runtime unavailable")
    files = [model / name for name in ("config.json", "model.safetensors", "tokenizer.json", "preprocessor_config.json")]
    if not all(f.is_file() for f in files):
        raise ValueError("Incomplete local PaddleOCR-VL model")
    spec = json.loads(files[0].read_bytes())
    if not isinstance(spec, dict) or spec.get("model_type") != "paddleocr_vl":
        raise ValueError("Incomplete local PaddleOCR-VL model")
    return [(str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files]


def _run(config, tmp, images):
    from .table_jobs import PaddleProcess

    worker = PaddleProcess()
    try:
        return worker.run(config, tmp, images)
    finally:
        worker.close()


def _result(raw):
    if not isinstance(raw, dict) or not isinstance(raw.get("otsl"), str):
        raise ValueError("No OCR table")
    return {**decode(raw["otsl"]), "tokens": raw["tokens"], "seconds": raw["seconds"],
            "transformers": raw["transformers"]}


def _cached(cache, item):
    try:
        item.update(_result(json.loads(cache.read_bytes())), cached=True)
        return True
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False


def _infer(run, config, stamp, root, results, missing):
    # A queued request can overlap a previous job by one page.
    todo = [(item, cache, png) for item, cache, png in missing if not _cached(cache, item)]
    if todo:
        if _model_stamp(config) != stamp:
            raise ValueError("Local model changed before recognition")
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as d:
            tmp = Path(d)
            reports = run(config, tmp, [png for _, _, png in todo])
            if _model_stamp(config) != stamp:
                raise ValueError("Local model changed during recognition")
            for (item, cache, _), raw in zip(todo, reports, strict=True):
                item.update(_result(raw), worker_reused=bool(raw.get("worker_reused")))
                target = tmp / "checked.json"
                target.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf8")
                os.replace(target, cache)
    return results


def _verify(index, doc_id, digest, scope):
    from .index import source_state

    with index.connect() as db:
        doc = db.execute("SELECT path,file_sha256,source FROM documents WHERE id=?", (doc_id,)).fetchone()
    if (not doc or scope and doc["source"] not in scope or doc["file_sha256"] != digest
            or source_state(doc) != "same_version"):
        raise ValueError("PDF changed during recognition or source is no longer available")


def recognize(index, doc_id, regions, config, digest, *, scope=(), enqueue=None):
    """Prepare verified crops on the caller thread. Cache hits never enter the GPU queue."""
    if not 1 <= len(regions) <= 2 or len(regions) == 2 and regions[1][0] != regions[0][0]+1:
        raise ValueError("Expected one table or two adjacent parts")
    stamp = _model_stamp(config)
    root = Path(os.getenv("EASYRAG_AUX_HOME") or index.home / "page-assist") / ENGINE
    results, missing, keys = [], [], []
    for page, bbox in regions:
        meta, png = index.render_page(doc_id, page, 160, bbox=bbox)
        if not digest or meta["file_sha256"] != digest:
            raise ValueError("PDF changed before recognition")
        identity = [_REVISION, digest, page, bbox, stamp, config.get("libraries"), sha256(png).hexdigest()]
        key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        keys.append(key)
        cache = root / f"{key}.json"
        item = dict(engine=ENGINE, model=Path(config["model"]).name, physical_page=page, bbox=bbox,
                    status="unverified", cached=False)
        results.append(item)
        if not _cached(cache, item):
            missing.append((item, cache, png))
    if missing:
        def work(run):
            return _infer(run, config, stamp, root, results, missing)

        if enqueue:
            return enqueue((doc_id, config["python"], *keys), work, stamp)
        with page_assist._LOCK:
            work(_run)
    _verify(index, doc_id, digest, scope)
    return results


def _lookup(index, doc_id, regions, config, digest, scope, jobs, request, pending, resolve, fallback):
    """A follow-up only repeats verification, never retrieval or document embedding."""
    def enqueue(key, work, stamp):
        def finish(future):
            _verify(index, doc_id, digest, scope)
            try:
                if settings() != config or _model_stamp(config) != stamp:
                    raise ValueError("Local table reader settings changed")
                return resolve(future.result())
            except (OSError, ValueError, RuntimeError, KeyError, IndexError) as exc:
                return {**fallback, "table_reader": dict(engine=ENGINE, status="unavailable", reason=str(exc)[:260])}

        def run_if_enabled(run):
            if settings() != config:
                raise ValueError("Local table reader settings changed")
            return work(run)

        return jobs.submit(key, request, run_if_enabled, finish, pending)

    result = recognize(index, doc_id, regions, config, digest, scope=scope, enqueue=enqueue if jobs else None)
    return result if isinstance(result, dict) else resolve(result)


def page_region(index, page, bbox, scope, jobs):
    config = settings()
    if not config:
        raise ValueError("No local PaddleOCR-VL configuration")
    doc_id, n = page["document_id"], page["physical_page"]
    report = dict(engine=ENGINE, document_id=doc_id, physical_pages=[n], bbox=bbox, model=Path(config["model"]).name)
    fallback = dict(document_id=doc_id, physical_page=n)
    return _lookup(index, doc_id, [(n, bbox)], config, page["file_sha256"], scope, jobs,
                   ("page", tuple(scope)), {"table_reader": report},
                   lambda parts: {**fallback, "table_reader": parts[0]}, fallback)


def _region(page, key):
    """Find a caption on the full page, or within one independently ruled column."""
    from .pdf_tables import _page_captions, merge_edges, table_caption, table_key

    labels = _page_captions(page)
    matches = [c for c in labels if (m := table_caption(c["text"])) and table_key(m) == key]
    if matches:
        return _bounds(page, labels, matches)
    # Neighboring prose can share a baseline with a caption. Only split at
    # printed boundaries that occur at more than one height on the page.
    groups = {}
    for e in merge_edges(page.horizontal_edges, 2, 2, 4, 4):
        if page.width*.22 <= e["width"] <= page.width*.58:
            groups.setdefault((round(e["x0"]), round(e["x1"])), []).append(e["top"])
    candidates = []
    for (left, right), tops in groups.items():
        if max(tops)-min(tops) < 24:
            continue
        column = page.crop((max(page.bbox[0], left-3), page.bbox[1], min(page.bbox[2], right+3), page.bbox[3]))
        labels = _page_captions(column)
        matches = [c for c in labels if (m := table_caption(c["text"])) and table_key(m) == key]
        if matches:
            candidates.append(_bounds(column, labels, matches))
    if len(candidates) != 1:
        raise ValueError("Table caption is missing or ambiguous")
    return candidates[0]


def _bounds(page, labels, matches):
    from .pdf_tables import is_continuation, merge_edges

    if max(c["top"] for c in matches) - min(c["top"] for c in matches) > 60:
        raise ValueError("Table caption is missing or ambiguous")
    start = max(c["bottom"] for c in matches)
    stop = min((c["top"] for c in labels if c["top"] > start), default=page.height)
    rules = sorted((e for e in merge_edges(page.horizontal_edges, 2, 2, 4, 4)
                    if e["width"] >= page.width*.48 and start-2 <= e["top"] < stop), key=lambda r: r["top"])
    if not rules or rules[0]["top"] > start+50:
        raise ValueError("No clear table boundary below the caption")
    first = rules[0]
    bottom = next((r for r in reversed(rules) if r["top"]-first["top"] > 24
                   and abs(r["x0"]-first["x0"]) < 6 and abs(r["x1"]-first["x1"]) < 6), None)
    if not bottom:
        raise ValueError("No unambiguous lower table boundary")
    box = [max(page.bbox[0], first["x0"]-2), max(page.bbox[1], first["top"]-2),
           min(page.bbox[2], first["x1"]+2), min(page.bbox[3], bottom["top"]+2)]
    return [round(float(x), 2) for x in box], any(is_continuation(c["text"]) for c in matches)


def named_regions(index, doc_id, pages, key, digest, scope):
    import pdfplumber
    from .index import source_state

    if len(pages) not in (1, 2) or len(pages) == 2 and pages[1] != pages[0]+1:
        raise ValueError("Expected one table or two consecutive pages")
    with index.connect() as db:
        doc = db.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
    if (not doc or scope and doc["source"] not in scope or not doc["path"]
            or doc["file_sha256"] != digest or source_state(doc) != "same_version"):
        raise ValueError("Original PDF or source scope changed")
    with pdfplumber.open(doc["path"], pages=pages, unicode_norm="NFKC") as pdf:
        parts = [_region(page, key) for page in pdf.pages]
    if len(parts) != len(pages) or [flag for _, flag in parts] != [False, True][:len(parts)]:
        raise ValueError("Could not match an explicit continuation to its original table")
    return [(n, box) for n, (box, _) in zip(pages, parts, strict=True)]


def _terms(text, heading=False):
    value = re.sub(r"\s+", "", normalize("NFKC", text)).casefold()
    if heading:
        value = re.sub(r"\([^()]+\)$|/[^/]+$", "", value)
    else:
        value = re.sub(r"/°[cf]$", "", value)
    if not value or re.fullmatch(r"\(\d+\)", value):
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return rf"(?<![\d.]){re.escape(value)}(?![\d.])"
    if re.fullmatch(r"\d+(?:\.\d+)?%", value):
        return rf"(?<![\d.]){re.escape(value)}"
    if heading and (m := re.fullmatch(r"([\u3400-\u9fff]{2,})co2(.+)", value)):
        return re.escape(m[1]) + "(?:co2)?" + "(?:" + re.escape(m[2]) + ")?"
    if re.fullmatch(r"[a-z0-9_-]+", value):
        return rf"(?<![a-z0-9_δ]){re.escape(value)}(?![a-z0-9_])"
    return re.escape(value)


def _select(grids, question):
    """Only answer a complete, explicitly named rectangle of the original table."""
    from .pdf_tables import TABLE_REFERENCE

    match = TABLE_REFERENCE.search(question)
    if not match or not all(grids):
        return []
    q = re.sub(r"\s+", "", normalize("NFKC", question[match.end():])).casefold()
    q = re.sub(r"(\d{4})年0?(\d{1,2})月", r"\1.\2", q)
    choices, used, seen = [], set(), set()
    axes = [set(), set()]

    def selected(path, heading=False):
        terms = [term for p in path if (term := _terms(p["text"], heading))]
        if not terms or not all(re.search(term, q) for term in terms):
            return False
        used.update(terms)
        axes[int(heading)].add(tuple(terms))
        return True

    for n, grid in enumerate(grids):
        rows = [(i, path) for i, path in enumerate(grid["row_paths"]) if selected(path)]
        if not rows:
            continue
        cols = [(j, path) for j, path in enumerate(grid["column_paths"]) if selected(path, True)]
        if not cols:
            return []
        for i, row in rows:
            for j, col in cols:
                names = tuple(" › ".join(p["text"] for p in path) for path in (row, col))
                if not grid["rows"][i][j] or names in seen:
                    return []
                choices.append((n, i+1, j+1, *names))
                seen.add(names)
    if not 0 < len(choices) <= 24:
        return []
    # Do not expand paired requests (year A / site X, year B / site Y)
    # into the Cartesian product of all labels mentioned in the question.
    for axis in axes:
        if len({len(labels) for labels in axis}) > 1 or sum(len(set(level)) > 1 for level in zip(*axis)) > 1:
            return []
    if len(choices) != len(axes[0])*len(axes[1]):
        return []
    if all(len(axis) > 1 for axis in axes):
        spans = [[m.span() for labels in axis for term in labels for m in re.finditer(term, q)] for axis in axes]
        if not any(max(end for _, end in a) <= min(start for start, _ in b)
                   for a, b in (spans, spans[::-1])):
            return []
    rest = re.sub("|".join(sorted(used, key=len, reverse=True)), " ", q)
    rest = re.sub(r"分别|各自?|多少|建成|原样|保留|原表|数据|数值|括号内|显著性|字母|两列|[年列中里在的和与及为是请]", "", rest)
    return [] if re.search(r"[\w\u3400-\u9fff]", rest) else choices


def _bound_answer(index, doc_id, path, digest, tables, choices):
    from .table_answer import add_verified, format_answer

    coords = [(tables[n]["physical_page"], tables[n]["table"], r, c) for n, r, c, _, _ in choices]
    proofs = index.read_cells(doc_id, coords)
    records, citations = [], []
    for pos, (_, _, _, entity, metric) in zip(coords, choices, strict=True):
        proof = proofs.get(pos)
        if (not proof or proof["source_state"] != "same_version" or proof["file_sha256"] != digest
                or proof["verification"]["status"] != "located" or proof.get("table_source") != "paddleocr_vl+pdf"):
            return None
        entry = dict(entity=entity, metric=metric)
        add_verified(entry, citations, proof, path)
        records.append(entry)
    return format_answer(records, citations)


def _preview(part, grid):
    # Show which labels exist without flooding the agent with unrelated measurements.
    result = dict(physical_page=part["physical_page"], bbox=part["bbox"], status="unverified",
                  shape=[len(part["rows"]), len(part["rows"][0])])
    if grid:
        for axis in ("row_paths", "column_paths"):
            labels = [" › ".join(p["text"] for p in path)[:90] for path in grid[axis] if path]
            result[axis] = list(dict.fromkeys(labels))[:24]
    return result


def supplement(index, search, answer, scope, mode, jobs=None):
    """Escalate only bounded unresolved lookups. Preserve native disambiguation and evidence."""
    handoff = answer.get("handoff") or {}
    docs = search.get("documents") or []
    if (mode == "native" or not docs or search.get("ambiguous_tables")
            or handoff.get("next_step") in {"clarify_axes", "disambiguate_source"}
            or handoff.get("reason") == "printed_placeholder"
            or mode == "auto" and (answer["complete"] or answer.get("citations") or handoff.get("verified_cells")
                                   or any("review_reason" in r for r in answer["records"]))):
        return answer
    from .table_review import _named_pages
    from .table_alignment import align, save_grid

    try:
        config = settings()
        if not config or mode == "auto" and config.get("auto") is not True:
            if mode == ENGINE:
                raise ValueError("No local PaddleOCR-VL configuration")
            return answer
        target = _named_pages(index, search, docs[0])
        if not target or not target[0]:
            return answer
        pages, key, digest, path = target
        doc_id = docs[0]["document_id"]
        regions = named_regions(index, doc_id, pages, key, digest, scope)
        query = search["query"]
        info = dict(profile=search.get("profile"), warning=search.get("warning"))
        report = dict(engine=ENGINE, model=Path(config["model"]).name, physical_pages=pages,
                      document_id=doc_id, table_label="表 " + key, title=docs[0]["title"])
        links = [dict(physical_page=n, url=f"{Path(path).resolve().as_uri()}#page={n}") for n in pages]
        label = "、".join(f"[第 {r['physical_page']} 页](<{r['url']}>)" for r in links)
        message = f"已定位表 {key}（{label}），正在后台识别并核对行列。"
        if answer.get("citations"):
            message = answer["answer_markdown"] + "\n\n" + message
        pending = {**answer, **info, "answer_markdown": message, "table_reader": {**report, "pages": links}}

        def resolve(parts):
            grids = align(index, doc_id, digest, parts, "表 " + key)
            report = {"engine": ENGINE, "model": parts[0]["model"], "cached": all(p["cached"] for p in parts),
                      "physical_pages": pages, "document_id": doc_id}
            if not report["cached"]:
                report["worker_reused"] = any(p.get("worker_reused") for p in parts)
            choices = _select(grids, query)
            pending = answer["records"]
            if (choices and not answer["citations"] and not any("review_reason" in r for r in pending)
                    and (not pending or len(pending) == len(choices))):
                tables = [dict(physical_page=p["physical_page"],
                               table=save_grid(index.home, digest, p["physical_page"], grid))
                          for p, grid in zip(parts, grids, strict=True)]
                resolved = _bound_answer(index, doc_id, path, digest, tables, choices)
                if resolved:
                    return {**info, **resolved, "table_reader": {**report, "status": "pdf_matched"}}
            # Keep model-only text separate. It must not enter citations or the vector index.
            previews = [_preview(p, grid) for p, grid in zip(parts, grids, strict=True)]
            return {**info, **answer, "table_reader": {**report, "status": "review", "tables": previews,
                                              "review_tool": "easyrag_read_page", "region_parameter": "table_bbox"}}

        answer_key = sha256(json.dumps(answer, sort_keys=True).encode()).digest()
        return _lookup(index, doc_id, regions, config, digest, scope, jobs,
                       ("table", query, tuple(scope), mode, answer_key), pending, resolve, {**answer, **info})
    except (OSError, ValueError, RuntimeError, KeyError, IndexError) as exc:
        return {**answer, "table_reader": dict(engine=ENGINE, status="unavailable", reason=str(exc)[:260])}
