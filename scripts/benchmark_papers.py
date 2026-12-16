"""Score grouped paper recall and evidence-page recall against a fixed PDF fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from easyrag.index import Index, digest_file
from easyrag.retrieval import search, search_interactive


def run(index, questions, manifest, profile, max_spans, path_field="sample", focused_spans=None,
        balance_sources=False, variants_by_question=None, fields_by_question=None, warm=False):
    original_versions = path_field == "original"
    identity = {digest_file(Path(entry["original"])) if original_versions else entry["sample"]: entry["id"]
                for entry in manifest}
    if len(identity) != len(manifest):
        raise ValueError("The reference manifest contains duplicate matching identities")

    def paper(evidence):
        locator = evidence["locator"]
        if original_versions:
            return identity.get(locator.get("file_sha256"))
        path = locator.get("path")
        return identity.get(Path(path).name) if path else None

    if warm:
        start = perf_counter()
        if not index.warm_search():
            raise RuntimeError("The requested benchmark index did not fit in the resident cache")
        warmup = perf_counter() - start
        from easyrag.semantic import query_embedding

        start = perf_counter()
        with index.connect() as db:
            query_embedding(db, "Warm up the local document encoder.")
        encoder_warmup = perf_counter() - start
    runs = []
    for item in questions:
        start = perf_counter()
        variants = (variants_by_question or {}).get(item["id"], ())
        fields = (fields_by_question or {}).get(item["id"], ())
        retrieve = search_interactive if warm else search
        response = retrieve(index, item["query"], profile, 10, evidence_per_document=max_spans,
                            balance_sources=balance_sources, variants=variants, fields=fields)
        if response.get("warning") or response["profile"] != profile:
            raise RuntimeError(f"{item['id']}: requested {profile}, got {response['profile']} {response.get('warning') or ''}")
        results = response["documents"]
        elapsed = perf_counter() - start
        indexed = {}
        first = {}
        for rank, doc in enumerate(results, 1):
            example = doc["evidence"][0]
            if key := paper(example):
                indexed[key] = rank
                first[key] = example["locator"]["physical_page"]
        # Preserve a single first page from each returned PDF before spending the
        # additional span budget, including documents with no reference label.
        extra = 20 - len(results)
        by_id = {}
        for n in range(1, max_spans):
            for doc in results:
                if n >= len(doc["evidence"]) or extra <= 0:
                    continue
                hit = doc["evidence"][n]
                if key := paper(hit):
                    by_id.setdefault(key, []).append(hit["locator"]["physical_page"])
                extra -= 1
        gold = item["gold"]
        row = {
            "question": item["id"], "target_count": len(gold),
            "top5_papers": [key for key, rank in indexed.items() if key in gold and rank <= 5],
            "top10_papers": [key for key in indexed if key in gold],
            "first_gold_page": [key for key, page in first.items() if page in gold.get(key, [])],
            "any_gold_page_20_spans": [key for key in gold if
                                       set(gold[key]).intersection([first.get(key), *by_id.get(key, [])])],
            "first_pages": first, "extra_pages": by_id, "seconds": round(elapsed, 4),
            "actual_profile": response["profile"], "warning": response.get("warning"),
            "first_result_page_hit": any(rank == 1 and first[key] in gold.get(key, ())
                                         for key, rank in indexed.items()),
            "within_one_second": elapsed <= 1,
        }
        if results and (cells := results[0]["evidence"][0].get("table_cells")):
            row["first_result_table_cells"] = cells
        if "evidence_follow_up" in response:
            row["evidence_follow_up"] = response["evidence_follow_up"]
        for key, gold_pages in gold.items():
            status = "paper_missed"
            if key in indexed:
                status = ("first_page_hit" if first[key] in gold_pages else "later_page_hit"
                          if set(gold_pages).intersection(by_id.get(key, [])) else "page_missed")
            row.setdefault("target_details", {})[key] = {
                "rank": indexed.get(key), "first_page": first.get(key), "other_pages": by_id.get(key, []),
                "gold_pages": gold_pages, "status": status,
            }
        if focused_spans:
            focused = {}
            for document in results:
                key = paper(document["evidence"][0])
                if key not in gold:
                    continue
                narrowed = search(index, item["query"], profile, 1, evidence_per_document=focused_spans,
                                  document_ids=[document["document_id"]])
                if narrowed.get("warning") or narrowed["profile"] != response["profile"]:
                    raise RuntimeError(f"Focused search used a different profile for {item['id']}")
                pages = [hit["locator"]["physical_page"] for group in narrowed["documents"]
                         for hit in group["evidence"]]
                focused[key] = pages
            row["focused_pages"] = focused
            row["focused_gold_page"] = [key for key, pages in focused.items() if set(pages) & set(gold[key])]
        if fields:
            row["field_queries"] = response["field_queries"]
            if "field_follow_up" in response:
                row["field_follow_up"] = response["field_follow_up"]
            for document in results:
                key = paper(document["evidence"][0])
                if key in gold:
                    row["target_details"][key]["field_matches"] = document.get("field_matches", [])
        runs.append(row)
    result = {"runs": runs, "profile": profile, "cap": max_spans,
            "target_count": sum(row["target_count"] for row in runs),
            "top5_papers": sum(len(row["top5_papers"]) for row in runs),
            "top10_papers": sum(len(row["top10_papers"]) for row in runs),
            "first_gold_page": sum(len(row["first_gold_page"]) for row in runs),
            "any_gold_page_20_spans": sum(len(row["any_gold_page_20_spans"]) for row in runs),
            "median_seconds": round(median(row["seconds"] for row in runs), 4)}
    if focused_spans:
        result.update(focused_cap=focused_spans,
                      focused_paper_count=sum(len(row["focused_pages"]) for row in runs),
                      focused_gold_page=sum(len(row["focused_gold_page"]) for row in runs))
    if balance_sources:
        result["balance_sources"] = True
    if warm:
        result.update(warmup_seconds=round(warmup, 4),
                      encoder_warmup_seconds=round(encoder_warmup, 4),
                      questions_within_one_second=sum(row["within_one_second"] for row in runs),
                      first_result_page=sum(row["first_result_page_hit"] for row in runs),
                      all_targets_within_one_second=sum(
                          row["within_one_second"] and len(row["any_gold_page_20_spans"]) == row["target_count"]
                          for row in runs),
                      first_result_page_within_one_second=sum(
                          row["within_one_second"] and row["first_result_page_hit"] for row in runs))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--profile", default="balanced")
    parser.add_argument("--spans", type=int, default=3)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--query-field", choices=("query", "question"), default="query")
    parser.add_argument("--path-field", choices=("sample", "original"), default="sample",
                        help="Match sample filenames or match original PDF versions by content hash")
    parser.add_argument("--focused-spans", type=int, choices=range(1, 9),
                        help="Measure conditional evidence recall in reference papers found by corpus search")
    parser.add_argument("--balance-sources", action="store_true")
    parser.add_argument("--questions", type=Path, help="Override the fixture questions.json")
    parser.add_argument("--variants-file", type=Path, help="Per-question search formulations made from the question alone")
    parser.add_argument("--fields-file", type=Path, help="Per-question criteria derived from the question alone")
    parser.add_argument("--warm", action="store_true", help="Measure the interactive search with a resident index")
    args = parser.parse_args()
    load = lambda name: json.loads((args.fixture / name).read_text(encoding="utf-8"))
    questions = json.loads(args.questions.read_text(encoding="utf-8")) if args.questions else load("questions.json")
    queries = [dict(row, query=row[args.query_field]) for row in questions]
    variants = json.loads(args.variants_file.read_text(encoding="utf-8")) if args.variants_file else None
    fields = json.loads(args.fields_file.read_text(encoding="utf-8")) if args.fields_file else None
    result = run(Index(args.home), queries, load("manifest.json"), args.profile, args.spans, args.path_field,
                 args.focused_spans, args.balance_sources, variants, fields, args.warm)
    result["query_field"] = args.query_field
    result["path_field"] = args.path_field
    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
