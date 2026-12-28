"""Capture a single ranking per insurer for offline candidate-depth experiments."""
import argparse
import csv
import re
from difflib import SequenceMatcher
from statistics import mean
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "datasets" / "expanded"
BASE = ROOT / "runs" / "baseline"
OUT = ROOT / "runs" / "depth"
DEPTHS = (4, 10, 20, 40)


def load(path):
    return json.loads(path.read_text())


def capture(goldens, config):
    from ai_security.store import COLLECTION, embeddings, open_store

    model = embeddings()
    if model.model != config["embedding"] or COLLECTION != config["collection"] or config["query"] != "verbatim":
        raise ValueError("Retrieval settings differ from B1")
    store = open_store()
    queries = [row["input"] for row in goldens]
    vectors = model.embed_documents(queries)
    cases = []
    for row, vector in zip(goldens, vectors, strict=True):
        meta = row["additional_metadata"]
        groups = []
        for f in meta["filters"]:
            hits = store.similarity_search_by_vector_with_relevance_scores(
                vector, k=max(DEPTHS), filter={"insurer": f["insurer"]})
            if len(hits) != max(DEPTHS) or any(d.metadata["insurer"] != f["insurer"] for d, _ in hits):
                raise ValueError(meta["id"])
            groups.append([dict(text=d.page_content, metadata=d.metadata, distance=distance)
                           for d, distance in hits])
        cases.append(dict(id=meta["id"], query=row["input"], groups=groups))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "candidates.json").write_text(json.dumps(cases, ensure_ascii=False))
    print(len(cases), "rankings saved")


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def coverage(reference, meta, hits):
    """Fraction of reference token positions in exact runs of at least 12 words."""
    words = tokens(reference)
    if not words:
        raise ValueError("Empty reference")
    covered = set()
    for hit in hits:
        if any(hit["metadata"][k] != meta[k] for k in ("source", "page")):
            continue
        matcher = SequenceMatcher(None, words, tokens(hit["text"]), autojunk=False)
        for start, _, length in matcher.get_matching_blocks():
            if length >= min(12, len(words)):
                covered.update(range(start, start + length))
    return len(covered) / len(words)


def analyze(goldens, cases):
    rows = []
    differences = []
    for i, (row, case) in enumerate(zip(goldens, cases, strict=True), 1):
        meta = row["additional_metadata"]
        groups = case["groups"]
        assert case["id"] == meta["id"] and row["input"] == case["query"]
        for f, group in zip(meta["filters"], groups, strict=True):
            assert len(group) == max(DEPTHS) and all(h["metadata"]["insurer"] == f["insurer"] for h in group)
        baseline = load(BASE / f"case_{i}.json")
        ranked = [h for batch in zip(*groups, strict=True) for h in batch]
        old = baseline["retrieval_context"]
        if [t.split("]\n", 1)[1] for t in old] != [h["text"] for h in ranked[:4*len(groups)]]:
            differences.append(i)
        refs = list(zip(row["context"], meta["references"], strict=True))
        for k in DEPTHS:
            hits = ranked[:k*len(groups)]
            ratios = [coverage(t, r, hits) for t, r in refs]
            rows.append(dict(id=case["id"], category=meta["category"], k=k, candidates=len(hits),
                             references=len(refs), matched=sum(v>0 for v in ratios),
                             all_hit=int(min(ratios)>0), half_each=int(min(ratios)>=0.5),
                             mean_coverage=mean(ratios), full_each=int(min(ratios)==1),
                             b1_recall=baseline["recall"], same_top4=i not in differences))
    with (OUT / "depth.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Different top four:", differences)
    report = {"different_top4": differences}
    for name, subset in [("all", rows), ("B1 zero recall", [r for r in rows if r["b1_recall"]==0]),
                         ("one reference", [r for r in rows if r["references"]==1]),
                         ("two references", [r for r in rows if r["references"]==2])]:
        report[name] = {}
        print(name, "k, cases, references hit, all hit, half each, full each, mean coverage")
        for k in DEPTHS:
            group = [r for r in subset if r["k"]==k]
            if not group:
                continue
            stats = dict(cases=len(group), **{key:sum(r[key] for r in group)
                         for key in ("matched", "all_hit", "half_each", "full_each")},
                         mean_coverage=mean(r["mean_coverage"] for r in group))
            print(k, *stats.values())
            report[name][k] = stats
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true", help="Embed development questions if uncached")
    args = parser.parse_args()
    goldens = load(ROOT / "development" / "goldens.json")
    snapshot = load(BASE / "snapshot.json")
    if goldens != snapshot["goldens"]:
        raise ValueError("Development dataset differs from B1")
    if args.capture and not (OUT / "candidates.json").exists():
        capture(goldens, snapshot["config"])
    analyze(goldens, load(OUT / "candidates.json"))
