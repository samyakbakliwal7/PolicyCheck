"""Audit the completed development run and summarize its raw DeepEval scores offline."""
import argparse
import csv
import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).parent / "datasets" / "expanded"


def load(path):
    return json.loads(path.read_text())


def product_summary(matches):
    total = sum(matches.values())
    if not total:
        raise ValueError("Product Match Rate requires at least one passage")
    return dict(matched=matches[True], passages=total, product_match_rate=matches[True] / total)


def product_matches(references, docs):
    targets = {(r["insurer"], r["product"]) for r in references}
    return [(d["insurer"], d["product"]) in targets for d in docs]


def report(folder):
    snap = load(folder / "snapshot.json")
    summary = load(folder / "summary.json")
    assert snap["goldens"] == load(ROOT / "development/goldens.json")
    assert snap["config"] == summary["config"]
    catalog = {e["file"]: e for e in load(ROOT / "audit.json")}
    rows = []
    totals = Counter()
    by_insurer = {}
    version_conflicts = 0
    unknown_versions = 0
    for i, (gold, scores) in enumerate(zip(snap["goldens"], summary["cases"], strict=True), 1):
        case = load(folder / f"case_{i}.json")
        meta = gold["additional_metadata"]
        assert case["case"] == scores["case"] == i and case["section"] == meta["id"]
        assert case["input"] == gold["input"] and case["expected_output"] == gold["expected_output"]
        assert case["retrieval_query"] == snap.get("queries", [g["input"] for g in snap["goldens"]])[i-1]
        insurers = [f["insurer"] for f in meta["filters"]]
        hits = case["retrieval_context"]
        assert [h.split(" – ", 1)[0].lstrip("[") for h in hits] == insurers * snap["config"]["k"], i
        assert len(hits) == len(case["precision_verdicts"])
        for m in ("recall", "precision"):
            assert case[m] == scores[m] and 0 <= case[m] <= 1
            assert case[m + "_verdicts"]
        docs = [catalog[t.splitlines()[0].split(" | ", 1)[1].rsplit(", page ", 1)[0]] for t in hits]
        matches = product_matches(meta["references"], docs)
        totals.update(matches)
        for insurer, doc, matched in zip(insurers * snap["config"]["k"], docs, matches, strict=True):
            assert doc["insurer"] == insurer
            by_insurer.setdefault(insurer, Counter())[matched] += 1
            if matched:
                versions = {r.get("uin") for r in meta["references"]
                            if (r["insurer"], r["product"]) == (insurer, doc["product"])}
                if not doc.get("uin") or None in versions:
                    unknown_versions += 1
                elif doc["uin"] not in versions:
                    version_conflicts += 1
        rows.append(dict(off_product=matches.count(False), product_match_rate=mean(matches), id=meta["id"], insurers=" / ".join(insurers), category=meta["category"],
                         style=meta["style"], chunks=len(hits), recall=case["recall"],
                         precision=case["precision"]))
    for metric in ("recall", "precision"):
        assert isclose(mean(r[metric] for r in rows), summary["averages"][metric])
    with (folder / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    audit = dict(**product_summary(totals),
                 fully_matched_questions=sum(r["off_product"] == 0 for r in rows),
                 questions=len(rows), matched_with_different_uin=version_conflicts,
                 matched_with_unknown_uin=unknown_versions,
                 by_insurer={k: product_summary(v) for k, v in sorted(by_insurer.items())})
    (folder / "product_match.json").write_text(json.dumps(audit, indent=2) + "\n")

    def show(label, group):
        print(f"{label:22} {len(group):3} {mean(r['recall'] for r in group):7.2%} "
              f"{mean(r['precision'] for r in group):7.2%} "
              f"{1 - sum(r['off_product'] for r in group)/sum(r['chunks'] for r in group):7.2%}")

    print("Group                    N  Recall Precision Product")
    show("All", rows)
    for key in ("chunks", "category", "style"):
        for value in sorted({r[key] for r in rows}):
            show(f"{value} chunks" if key == "chunks" else str(value), [r for r in rows if r[key] == value])
    print("Other product passages:", sum(r["off_product"] for r in rows),
          "across", sum(r["off_product"] > 0 for r in rows), "questions")
    print("Passages:", sum(r["chunks"] for r in rows))
    print("Zero scores:", Counter(m for r in rows for m in ("recall","precision") if r[m] == 0))
    print("Full recall, zero precision:", [r["id"] for r in rows if r["recall"] == 1 and r["precision"] == 0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="baseline")
    report(ROOT / "runs" / parser.parse_args().run)
