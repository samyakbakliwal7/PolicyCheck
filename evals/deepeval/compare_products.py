"""Offline paired audit of the development product-filter experiment."""
import csv
from statistics import mean

from report_development import ROOT, load


def compare():
    base = ROOT / "runs/baseline"
    new = ROOT / "runs/m1_product"
    baseline = load(base / "snapshot.json")
    experiment = load(new / "snapshot.json")
    assert baseline["goldens"] == experiment["goldens"]
    assert dict(experiment["config"], filter=baseline["config"]["filter"]) == baseline["config"]
    with (base / "scores.csv").open() as f, (new / "scores.csv").open() as g:
        pairs = list(zip(csv.DictReader(f), csv.DictReader(g), strict=True))
    assert len(pairs) == len(baseline["goldens"])
    rows = []
    for i, (b, n) in enumerate(pairs, 1):
        assert b["id"] == n["id"] and int(n["off_product"]) == 0
        before = load(base / f"case_{i}.json")
        after = load(new / f"case_{i}.json")
        same = before["retrieval_context"] == after["retrieval_context"]
        assert same == (after.get("verdict_source") == "identical baseline inputs")
        row = dict(id=b["id"], category=b["category"], insurers=b["insurers"],
                   original_off_product=int(b["off_product"]), changed=not same)
        row["before_product_match_rate"] = float(b["product_match_rate"])
        row["after_product_match_rate"] = float(n["product_match_rate"])
        row["delta_product_match_rate"] = float(n["product_match_rate"]) - float(b["product_match_rate"])
        for m in ("recall", "precision"):
            row["before_"+m] = before[m]
            row["after_"+m] = after[m]
            row["delta_"+m] = after[m] - before[m]
            if same:
                assert before[m] == after[m] and before[m+"_verdicts"] == after[m+"_verdicts"]
        rows.append(row)
    with (new / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    left, right = [load(folder / "product_match.json") for folder in (base, new)]
    assert left["passages"] == right["passages"]
    print("Product match:", f"{left['product_match_rate']:.2%} → {right['product_match_rate']:.2%}")
    print("Changed rankings", sum(r["changed"] for r in rows))
    for label, group in [("All", rows), ("Previously off-product", [r for r in rows if r["original_off_product"]]),
                         ("Previously on-product", [r for r in rows if not r["original_off_product"]])]:
        print(label, len(group))
        for m in ("recall", "precision"):
            changes = [r["delta_"+m] for r in group]
            print(m, *(f"{mean(r[k+m] for r in group):.2%}" for k in ("before_", "after_")),
                  f"{mean(changes)*100:+.2f} pp", sum(d>0 for d in changes), "up",
                  sum(d<0 for d in changes), "down")


if __name__ == "__main__":
    compare()
