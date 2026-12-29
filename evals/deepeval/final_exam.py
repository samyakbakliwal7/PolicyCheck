"""Compare the original search (B1) with the frozen hybrid setup (H1), end to end.

--split test scores the 80 held-out questions. Run it once and do not tune on the results.
--split development --limit N checks this script against the saved development runs.
H1: known plan, vector 20 + BM25 20, Cohere keeps four per insurer.
"""
import argparse
import asyncio
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from time import perf_counter

from baseline import (ContextualPrecisionMetric, ContextualRecallMetric, JUDGE, LLMTestCase,
                      OpenRouterModel, reference_product, save)
from ai_security.bm25 import BM25
from depth import ROOT, load
from rank_labels import apply_order
from report_development import product_matches
from report_rerank import percentiles, reference_hit
from rerank_cohere import rerank

import requests
from ai_security.store import embeddings, format_docs, open_store
from langchain_core.documents import Document

METRICS = {"recall": ContextualRecallMetric, "precision": ContextualPrecisionMetric}


def interleave(groups):
    return [doc for ranked in zip(*groups, strict=True) for doc in ranked]


def retrieve_all(rows, out, systems):
    store, embed = open_store(), embeddings()
    stored = store.get(include=["documents", "metadatas"])
    plans = {}
    for text, meta in zip(stored["documents"], stored["metadatas"], strict=True):
        plans.setdefault((meta["insurer"], meta["product"]), []).append(Document(page_content=text, metadata=meta))
    indexes = {key: BM25([d.page_content for d in docs]) for key, docs in plans.items()}
    local = threading.local()

    def session():
        if not hasattr(local, "session"):
            local.session = requests.Session()
            local.session.headers["Authorization"] = f"Bearer {os.environ['OPENROUTER_PILOT_KEY']}"
        return local.session

    def run(i, timed):
        row = rows[i - 1]
        ms = dict.fromkeys(systems, 0.0)
        kept, cost = {s: [] for s in systems}, 0.0
        pools = []
        for f in row["additional_metadata"]["filters"]:
            insurer = f["insurer"]
            product = reference_product(row["additional_metadata"], insurer)
            start = perf_counter()
            vector = embed.embed_query(row["input"])
            embedded = (perf_counter() - start) * 1000
            start = perf_counter()
            four = store.similarity_search_by_vector(vector, k=4, filter={"insurer": insurer})
            ms["b1"] += embedded + (perf_counter() - start) * 1000
            start = perf_counter()
            twenty = store.similarity_search_by_vector(
                vector, k=20, filter={"$and": [{"insurer": insurer}, {"product": product}]})
            best = indexes[insurer, product].top(row["input"], 20)
            pool = list(dict.fromkeys(format_docs([d]) for d in twenty + [plans[insurer, product][n] for n in best]))
            result = rerank(session(), row["input"], pool)
            ms["h1"] += embedded + (perf_counter() - start) * 1000
            assert len(four) == len(result["selected"]) == 4
            kept["b1"].append([format_docs([d]) for d in four])
            kept["h1"].append(result["selected"])
            pools += pool
            cost += result["cost"]
        save(out / f"search_{i}.json", dict(id=row["additional_metadata"]["id"], timed=timed, ms=ms, cost=cost,
                                            pool=pools, **{s: interleave(kept[s]) for s in systems}))

    todo = [i for i in range(1, len(rows) + 1) if not (out / f"search_{i}.json").exists()]
    if not todo:
        return
    # Unrecorded warm-up with made-up text opens the connections.
    embed.embed_query("warm up")
    rerank(session(), "warm up", [f"[x]\n{w}" for w in ("one", "two", "three", "four")])
    for i in todo:
        if i % 2 == 0:
            run(i, True)
    with ThreadPoolExecutor(6) as workers:
        list(workers.map(lambda i: run(i, False), [i for i in todo if i % 2]))


async def judge_all(rows, out, systems):
    judge = OpenRouterModel(model=JUDGE, api_key=os.environ["OPENROUTER_PILOT_KEY"], temperature=0,
                            generation_kwargs={"extra_body": {"reasoning": {"enabled": False}}})
    limit = asyncio.Semaphore(20)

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

    async def score(i, row):
        search = load(out / f"search_{i}.json")
        done = []
        for system in systems:
            path = out / f"{system}_{i}.json"
            if path.exists():
                done.append(load(path))
                continue
            case = dict(case=i, section=search["id"], input=row["input"], retrieval_query=row["input"],
                        expected_output=row["expected_output"], retrieval_context=search[system])
            for prior in done:  # identical evidence keeps its labels, as in every earlier run
                if "recall" not in case:
                    case = apply_order(prior, search[system])
            if "recall" not in case:
                test = LLMTestCase(input=row["input"], expected_output=row["expected_output"],
                                   retrieval_context=search[system])
                scores = await asyncio.gather(*(measure(label, test) for label in METRICS))
                for label, (value, verdicts) in zip(METRICS, scores, strict=True):
                    case[label], case[label + "_verdicts"] = value, verdicts
            save(path, case)
            done.append(case)

    await asyncio.gather(*(score(i, row) for i, row in enumerate(rows, 1)))


def summarize(rows, out, systems):
    catalog = {e["file"]: e for e in load(ROOT / "audit.json")}
    searches = [load(out / f"search_{i}.json") for i in range(1, len(rows) + 1)]
    cases = {s: [load(out / f"{s}_{i}.json") for i in range(1, len(rows) + 1)] for s in systems}
    timed = [s for s in searches if s["timed"]]
    result = dict(questions=len(rows), timed_questions=len(timed), rerank_cost=sum(s["cost"] for s in searches),
                  references_in_pool=sum(reference_hit(g, s["pool"]) for g, s in zip(rows, searches)))
    for system in systems:
        matches = []
        for row, case in zip(rows, cases[system], strict=True):
            names = [p.splitlines()[0].split(" | ", 1)[1].rsplit(", page ", 1)[0] for p in case["retrieval_context"]]
            matches += product_matches(row["additional_metadata"]["references"], [catalog[n] for n in names])
        result[system] = dict(
            {m: mean(c[m] for c in cases[system]) for m in METRICS},
            zero_recall=[c["case"] for c in cases[system] if c["recall"] == 0],
            passages=len(matches), off_product=matches.count(False),
            all_references_hit=sum(reference_hit(g, c["retrieval_context"]) for g, c in zip(rows, cases[system])),
            latency_ms=percentiles([s["ms"][system] for s in timed]))
    rng = random.Random(0)
    samples = [[rng.randrange(len(rows)) for _ in rows] for _ in range(5000)]
    for before, after in zip(systems, systems[1:]):
        for m in METRICS:
            delta = [new[m] - old[m] for old, new in zip(cases[before], cases[after], strict=True)]
            means = sorted(mean(delta[i] for i in s) for s in samples)
            name = f"{m}_change" if len(systems) == 2 else f"{before}_to_{after}_{m}"
            result[name] = dict(mean_pp=100 * mean(delta), low_pp=100 * means[125], high_pp=100 * means[4874],
                                up=sum(d > 0 for d in delta), down=sum(d < 0 for d in delta))
    save(out / "summary.json", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["development", "test"], required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    systems = ("b1", "h1")
    goldens = load(ROOT / args.split / "goldens.json")[:args.limit]
    folder = ROOT / "runs" / f"final_{args.split}"
    folder.mkdir(exist_ok=True)
    save(folder / "snapshot.json", dict(goldens=goldens, judge=JUDGE, setup=__doc__))
    retrieve_all(goldens, folder, systems)
    asyncio.run(judge_all(goldens, folder, systems))
    summarize(goldens, folder, systems)
