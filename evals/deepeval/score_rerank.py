"""Score reranked results with fixed labels, judging only genuinely new sets."""
import argparse
import asyncio
import os
from statistics import mean
from rank_labels import RERANKERS, apply_order
from time import monotonic

from baseline import (ContextualPrecisionMetric, ContextualRecallMetric, JUDGE, LLMTestCase,
                      OpenRouterModel, save)
from depth import BASE, ROOT, load

RUNS = ROOT / 'runs'


async def run(wait, reranker="bge"):
    spec = RERANKERS[reranker]
    TIMINGS = RUNS / spec["timings"]
    snapshot = load(BASE / 'snapshot.json')
    assert snapshot["goldens"] == load(ROOT / "development/goldens.json")
    judge = OpenRouterModel(model=JUDGE, api_key=os.environ["OPENROUTER_PILOT_KEY"], temperature=0,
                            generation_kwargs={"extra_body":{"reasoning":{"enabled":False}}})
    for k, name in spec["runs"].items():
        folder = RUNS / name
        folder.mkdir(exist_ok=True)
        cfg = dict(snapshot["config"], candidates_per_insurer=k, reranker=spec["label"])
        settings = dict(snapshot, config=cfg)
        if (folder/"snapshot.json").exists() and load(folder/"snapshot.json") != settings:
            raise ValueError("Snapshot mismatch")
        save(folder/"snapshot.json", settings)

    async def score(i):
        prior = load(BASE / f"case_{i}.json")
        timings = load(TIMINGS / f"{i}.json")
        for k, name in spec["runs"].items():
            path = RUNS / name / f"case_{i}.json"
            groups = timings[str(k)]["groups"]
            hits = [g["selected"][j] for j in range(4) for g in groups]
            result = load(path) if path.exists() else apply_order(prior, hits)
            for source in spec.get("reuse", []):
                # Same passages an earlier run selected: reuse its labels instead of adding judge noise.
                if "recall" not in result:
                    earlier = apply_order(load(RUNS / source / f"case_{i}.json"), hits)
                    if "recall" in earlier:
                        result = dict(earlier, verdict_source=f"{source} fixed labels; recall reasons refer to its positions")
            assert result["retrieval_context"] == hits
            if k == 4:
                assert "recall" in result
            test = LLMTestCase(input=prior["input"], expected_output=prior["expected_output"],
                               retrieval_context=hits)
            for label, cls in (("recall",ContextualRecallMetric),("precision",ContextualPrecisionMetric)):
                if label in result:
                    continue
                for attempt in range(3):
                    try:
                        metric = cls(model=judge, include_reason=False)
                        await metric.a_measure(test)
                        verdicts = [v.model_dump(mode="json") for v in metric.verdicts]
                        if not verdicts or (label=="precision" and len(verdicts)!=len(hits)):
                            raise ValueError("Invalid verdict count")
                        result[label] = metric.score
                        result[label+"_verdicts"] = verdicts
                        result["verdict_source"] = "fresh DeepEval"
                        save(path, result)
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        await asyncio.sleep(2)
            save(path, result)

    pending = set(range(1, len(snapshot["goldens"])+1))
    deadline = monotonic()+1200
    while pending:
        ready = [i for i in sorted(pending) if (TIMINGS/f"{i}.json").exists()][:16]
        if not ready:
            if not wait or monotonic()>deadline:
                raise SystemExit(f"Waiting for {len(pending)} rankings. Rerun after timing finishes.")
            await asyncio.sleep(2)
            continue
        await asyncio.gather(*(score(i) for i in ready))
        pending.difference_update(ready)
        if len(pending)%10 == 0:
            print(len(pending), "remaining", flush=True)
    for name in spec["runs"].values():
        folder = RUNS/name
        cases = [load(folder/f"case_{i}.json") for i in range(1,len(snapshot["goldens"])+1)]
        averages = {m: mean(c[m] for c in cases) for m in ("recall","precision")}
        save(folder/"summary.json",dict(config=load(folder/"snapshot.json")["config"],
             averages=averages, cases=[{key:c[key] for key in ("case","section","recall","precision")} for c in cases]))
        print(name,averages)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--reranker", choices=RERANKERS, default="bge")
    args = parser.parse_args()
    asyncio.run(run(args.wait, args.reranker))
