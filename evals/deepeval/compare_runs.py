"""Compare completed runs offline, using the same questions and reference answers."""

import argparse
import json
from pathlib import Path
from statistics import mean

DATA = Path(__file__).parent / "datasets"
METRICS = ("recall", "precision")


def read_run(name):
    folder = DATA / name
    snapshot = json.loads((folder / "snapshot.json").read_text())
    scores = []
    for i, golden in enumerate(snapshot["goldens"], 1):
        case = json.loads((folder / f"case_{i}.json").read_text())
        if case["input"] != golden["input"] or case["expected_output"] != golden["expected_output"]:
            raise ValueError(f"{name} case {i} differs from its snapshot")
        scores.append(case)
    return snapshot, scores


def compare(left, right):
    a, before = read_run(left)
    b, after = read_run(right)
    if a["goldens"] != b["goldens"]:
        raise ValueError("Datasets differ")
    for key in sorted(a["config"].keys() | b["config"].keys()):
        x, y = a["config"].get(key), b["config"].get(key)
        if x != y:
            print(f"{key}: {x} → {y}")
    print("| Case | Section | Recall before | Recall after | Precision before | Precision after |")
    print("|---:|---|---:|---:|---:|---:|")
    for x, y in zip(before, after, strict=True):
        cells = [f"{r[m]:.2%}" for m in METRICS for r in (x, y)]
        print(f"| {x['case']} | {x['section']} | " + " | ".join(cells) + " |")
    # Independent of the judge. A paraphrase or split passage will not count.
    for name, cases in ((left, before), (right, after)):
        matches = 0
        for golden, case in zip(a["goldens"], cases, strict=True):
            reference = " ".join(golden["context"][0].split())
            matches += any(reference in " ".join(t.split()) for t in case["retrieval_context"])
        print(f"{name} full reference in one chunk: {matches}/{len(cases)}")
    for m in METRICS:
        start, end = (mean(r[m] for r in group) for group in (before, after))
        deltas = [y[m] - x[m] for x, y in zip(before, after)]
        print(f"{m}: {start:.2%} → {end:.2%} ({100*(end-start):+.2f} pp), "
              f"{sum(d > 0 for d in deltas)} improved, {sum(d < 0 for d in deltas)} declined")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left")
    parser.add_argument("right")
    args = parser.parse_args()
    compare(args.left, args.right)
