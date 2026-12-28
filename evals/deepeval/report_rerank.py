"""Summarize per-question timings alongside the three retrieval metrics."""
import argparse
import csv
import json
from collections import Counter
from statistics import mean, quantiles

from depth import BASE, ROOT, coverage, load
from rank_labels import RERANKERS
from report_development import report

RUNS = ROOT / "runs"


def percentiles(ms):
    q = quantiles(ms, n=100, method="inclusive")
    return {"p50":round(q[49],2), "p95":round(q[94],2)}


def reference_hit(golden, passages):
    """Judge-free check: does the result overlap every reference on its cited page?"""
    hits = []
    for p in passages:
        header, text = p.split("]\n", 1)
        source, page = header.split(" | ", 1)[1].rsplit(", page ", 1)
        hits.append(dict(text=text, metadata=dict(source=source, page=int(page))))
    references = golden["additional_metadata"]["references"]
    return all(coverage(text, ref, hits) > 0 for text, ref in zip(golden["context"], references, strict=True))


def summarize(reranker="bge"):
    spec = RERANKERS[reranker]
    goldens = load(BASE / "snapshot.json")["goldens"]
    rows = []
    for i, golden in enumerate(goldens, 1):
        timing = load(RUNS/"search_latency"/f"{i}.json")
        rerank = load(RUNS/spec["timings"]/f"{i}.json")
        assert timing["query"] == golden["input"]
        b1 = load(BASE/f"case_{i}.json")
        live = [x for pair in zip(*(g["k4"] for g in timing["groups"]), strict=True) for x in pair]
        ms = timing["ms"]
        row = dict(case=i, insurers=len(timing["groups"]), same_top4=live == b1["retrieval_context"],
                   embed_ms=ms["embed"], search4_ms=ms["k4"], search8_ms=ms["k8"],
                   baseline_ms=ms["embed"]+ms["k4"])
        if "search" in spec:
            size = next(iter(spec["runs"]))
            ms[f"k{size}"] = row[f"search{size}_ms"] = load(RUNS/spec["search"]/f"{i}.json")["ms"]
        for k,name in spec["runs"].items():
            case = load(RUNS/name/f"case_{i}.json")
            rank = rerank[str(k)]
            assert len(rank["groups"]) == row["insurers"]
            assert len(case["retrieval_context"]) == 4 * row["insurers"]
            if k == 4:
                assert Counter(case["retrieval_context"]) == Counter(b1["retrieval_context"])
                assert case["recall"] == b1["recall"]
            row["timed"] = rank.get("timed", True)
            row[f"rank{k}_ms"] = rank["ms"]
            row[f"total{k}_ms"] = ms["embed"] + ms[f"k{k}"] + rank["ms"]
            row[f"truncated{k}"] = sum(g.get("truncated", 0) for g in rank["groups"]) if reranker == "bge" else None
            if "cost" in rank["groups"][0]:
                for key in ("cost", "tokens", "retries"):
                    row[f"{key}{k}"] = sum(g[key] for g in rank["groups"])
            row[f"changed{k}"] = case["retrieval_context"] != b1["retrieval_context"]
            row[f"fresh{k}"] = case["verdict_source"] == "fresh DeepEval"
            for key in ("precision","recall"):
                row[f"{key}_delta{k}"] = case[key] - b1[key]
        rows.append(row)
    folder = RUNS / spec["timings"]
    with (folder/"timings.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {}
    for name in ("baseline", *spec["runs"].values()):
        path = RUNS / name
        report(path)
        result[name] = {**load(path/"summary.json")["averages"],
                        "product_match_rate":load(path/"product_match.json")["product_match_rate"],
                        "all_references_hit":sum(reference_hit(g, load(path/f"case_{i}.json")["retrieval_context"])
                                                 for i, g in enumerate(goldens, 1))}
    timed = [r for r in rows if r["timed"]]  # leaves out requests sent in parallel
    result["timed_questions"] = len(timed)
    for n, group in [("all", timed), ("single", [r for r in timed if r["insurers"] == 1]),
                     ("comparison", [r for r in timed if r["insurers"] > 1])]:
        result[n] = {key:percentiles([r[key] for r in group]) for key in rows[0] if key.endswith("_ms")}
    for key in rows[0]:
        if key.startswith(("truncated", "fresh", "changed", "cost", "tokens", "retries")):
            result[key] = None if rows[0][key] is None else sum(r[key] for r in rows)
        if "_delta" in key:
            result[key] = {"up":sum(r[key]>0 for r in rows), "down":sum(r[key]<0 for r in rows),
                           "mean_pp": round(100*mean(r[key] for r in rows),3)}
    result["top4_differences"] = [r["case"] for r in rows if not r["same_top4"]]
    (folder/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reranker", choices=RERANKERS, default="bge")
    summarize(parser.parse_args().reranker)
