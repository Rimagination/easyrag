"""Recompute the published aggregate comparison using only Python's standard library."""
import csv
from math import comb, isclose
from pathlib import Path
from statistics import mean, median

RESULTS = Path(__file__).resolve().parents[1] / "docs/comparison-results.csv"


def load():
    groups = {group: {} for group in "ABCDEXY"}
    with RESULTS.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            group = groups[row.pop("group")]
            key = row.pop("q")
            data = {k: float(v) if k.endswith("_s") or k == "seconds" else int(v) for k, v in row.items()}
            assert key not in group and data["total"] == data["input"] + data["output"]
            assert data["uncached"] == data["total"] - data["cached"]
            assert data["primary"] <= data["strict"] <= data["answer"]
            assert data["cited"] <= data["values"] <= data["served"] <= data["n"]
            assert isclose(data["seconds"], data["local_s"] + data["prep_s"] + data["cli_s"], abs_tol=0.000003)
            group[key] = data
    for group in groups.values():
        assert group.keys() == groups["A"].keys() and len(group) == 24
        assert sum(row["n"] for row in group.values()) == 58
        assert sum(row["docs"] == 3 for row in group.values()) == 10
    return groups


def paired(before, after):
    kept = sum(before[k]["strict"] and after[k]["strict"] for k in before)
    wins = sum(not before[k]["strict"] and after[k]["strict"] for k in before)
    lost = sum(before[k]["strict"] and not after[k]["strict"] for k in before)
    n = wins + lost
    p = min(1, 2 * sum(comb(n, i) for i in range(min(wins, lost) + 1)) / 2 ** n)
    print(f"kept {kept}/{kept+lost}, rescued {wins}/{len(before)-kept-lost}, paired exact p={p:.5f}")


def retrieval(groups):
    with RESULTS.with_name("comparison-retrieval.csv").open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    assert len(raw) == 48
    for arm in "BE":
        rows = [r for r in raw if r["arm"] == arm]
        assert len(rows) == 24 and {r["q"] for r in rows} == groups[arm].keys()
        for row in rows:
            result = groups[arm][row["q"]]
            assert result["docs"] == int(row["docs"])
            assert isclose(float(row["local_s"]), result["local_s"], abs_tol=1e-6)
            assert isclose(float(row["sanitize_s"]), result["prep_s"], abs_tol=1e-6)
        print(arm, {key: sum(int(r[key]) for r in rows) for key in (
            "raw_doc", "raw_page", "raw_num", "characters", "embedding_tokens", "rerank_tokens"
        )})
        print("Raw full evidence by paper count", [
            sum(int(r["raw_num"]) for r in rows if int(r["docs"]) == count)
            for count in (1, 2, 3)
        ])


def main():
    groups = load()
    retrieval(groups)
    print("Arm   answer strict three-paper  mean_s  median_s   total  uncached+output")
    for name, group in groups.items():
        rows = list(group.values())
        seconds = [r["seconds"] for r in rows]
        print(name, sum(r["answer"] for r in rows), sum(r["strict"] for r in rows),
              sum(r["strict"] for r in rows if r["docs"] == 3),
              f"{mean(seconds):.2f}", f"{median(seconds):.2f}",
              sum(r["total"] for r in rows), sum(r["uncached"] for r in rows), sep="\t")
    for before, after in ["AE", "BD", "CE", "AY", "BY", "XY", "EY"]:
        print(f"{before} -> {after}", end="  ")
        paired(groups[before], groups[after])
    # X and Y include their C and E base runs.
    for original, extended in ("CX", "EY"):
        for key, row in groups[extended].items():
            base = groups[original][key]
            if not row["recovery"]:
                assert base == row
            else:
                assert row["total"] > base["total"] and row["seconds"] > base["seconds"]
    print("Distinct sessions", 120 + sum(r["recovery"] for g in "XY" for r in groups[g].values()))
    total = sum(r["total"] for g in "ABDXY" for r in groups[g].values())
    print("First pass plus targeted retries, tokens", total)
    with RESULTS.with_name("comparison-replay.csv").open(encoding="utf-8-sig", newline="") as f:
        replay = list(csv.DictReader(f))
    assert len(replay) == 24 and {r["q"] for r in replay} == groups["A"].keys()
    changed = [r for r in replay if int(r["rechecked"])]
    assert all(bool(r["strict"]) == bool(int(r["rechecked"])) for r in replay)
    extra = sum(int(r["input"]) + int(r["output"]) for r in replay)
    print("Local replay", {k: sum(int(r[k]) for r in replay) for k in ("raw", "anonymous", "heading_filter")})
    print("Post-fix regression only", sum(int(r["strict"]) for r in changed), "/", len(changed), "tokens", extra)
    print("Including regression, tokens", total + extra)


if __name__ == "__main__":
    main()
