"""Score H2 with more passages kept per insurer. Reuses saved Cohere scores, so only the judge is called."""
import argparse
import asyncio
import os
from statistics import mean

from baseline import (ContextualPrecisionMetric, ContextualRecallMetric, JUDGE, LLMTestCase,
                      OpenRouterModel, save)
from depth import BASE, ROOT, load
from rank_labels import apply_order, keep
from report_rerank import reference_hit

RUNS = ROOT / "runs"
METRICS = {"recall": ContextualRecallMetric, "precision": ContextualPrecisionMetric}


def passages(i, k):
    pools = load(RUNS / "search_latency40_hybrid" / f"{i}.json")["groups"]
    ranks = load(RUNS / "stripped_timings" / f"{i}.json")["40"]["groups"]
    kept = [keep(pool, rank["scores"], k) for pool, rank in zip(pools, ranks, strict=True)]
    return [doc for row in zip(*kept, strict=True) for doc in row]


async def score_run(name, k, passages, goldens=None, prior=None):
    """Judge every question on passages(i, k) and save the results under runs/name.

    Pass goldens for another question set, and prior(i) to reuse labels when the passages are identical."""
    goldens = goldens or load(BASE / "snapshot.json")["goldens"]
    out = RUNS / name
    out.mkdir(exist_ok=True)
    judge = OpenRouterModel(model=JUDGE, api_key=os.environ["OPENROUTER_PILOT_KEY"], temperature=0,
                            generation_kwargs={"extra_body": {"reasoning": {"enabled": False}}})
    limit = asyncio.Semaphore(24)

    async def measure(label, test):
        for attempt in range(3):
            try:
                async with limit:
                    metric = METRICS[label](model=judge, include_reason=False)
                    await metric.a_measure(test, _show_indicator=False)
                verdicts = [v.model_dump(mode="json") for v in metric.verdicts]
                if not verdicts or (label == "precision" and len(verdicts) != len(test.retrieval_context)):
                    raise ValueError("Invalid verdict count")
                return metric.score, verdicts
            except Exception:
                if attempt == 2:
                    raise
                await asyncio.sleep(2)

    async def score(i, golden):
        path = out / f"case_{i}.json"
        docs = passages(i, k)
        if path.exists():
            case = load(path)
            assert case["retrieval_context"] == docs
            return case
        if prior:
            case = apply_order(prior(i), docs)
            if "recall" in case:
                save(path, case)
                return case
        test = LLMTestCase(input=golden["input"], expected_output=golden["expected_output"], retrieval_context=docs)
        case = dict(case=i, input=golden["input"], expected_output=golden["expected_output"], retrieval_context=docs)
        scores = await asyncio.gather(*(measure(label, test) for label in METRICS))
        for label, (value, verdicts) in zip(METRICS, scores, strict=True):
            case[label], case[label + "_verdicts"] = value, verdicts
        save(path, case)
        return case

    cases = await asyncio.gather(*(score(i, g) for i, g in enumerate(goldens, 1)))
    summary = dict(kept_per_insurer=k, **{m: mean(c[m] for c in cases) for m in METRICS},
                   zero_recall=[c["case"] for c in cases if c["recall"] == 0],
                   all_references_hit=sum(reference_hit(g, c["retrieval_context"]) for g, c in zip(goldens, cases)))
    save(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    asyncio.run(score_run(f"h3_keep{args.k}", args.k, passages))
