"""Time hosted Cohere reranking on the exact candidate pools BGE received.

Sends each development question and its candidate passages to Cohere via OpenRouter.
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter, sleep

import requests
from dotenv import load_dotenv

from depth import BASE, ROOT, load
from rank_labels import pool, ranking

RUNS = ROOT / "runs"
URL = "https://openrouter.ai/api/v1/rerank"
MODEL = "cohere/rerank-5-fast"
RETRY_STATUS = {408, 429, 500, 502, 503, 504}


def rerank(session, query, candidates):
    """Time the whole round trip as a user would feel it, including any retries."""
    body = dict(model=MODEL, query=query, top_n=len(candidates),
                documents=[c.split("]\n", 1)[1] for c in candidates])
    start = perf_counter()
    for attempt in range(4):
        try:
            response = session.post(URL, json=body, timeout=30)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 3:
                raise
        else:
            if response.status_code not in RETRY_STATUS or attempt == 3:
                break
        sleep(2 ** attempt)
    response.raise_for_status()
    data = response.json()
    ms = (perf_counter() - start) * 1000
    order, scores = ranking(data["results"], len(candidates))
    return dict(ms=ms, order=order, scores=scores, retries=attempt,
                tokens=data["usage"].get("total_tokens"), cost=data["usage"].get("cost"),
                served_model=data.get("model"), selected=[candidates[i] for i in order])


def main(candidates):
    out = RUNS / ("cohere20_timings" if candidates == 20 else "cohere_timings")
    out.mkdir(exist_ok=True)
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {os.environ['OPENROUTER_PILOT_KEY']}"
    # Case 1 runs once as an unrecorded warm-up, which opens the connection.
    for i in [0] + list(range(1, 121)):
        n = i or 1
        dest = out / f"{n}.json"
        if i and dest.exists():
            continue
        baseline = load(BASE / f"case_{n}.json")
        search = load(RUNS / "search_latency" / f"{n}.json")
        assert search["query"] == baseline["input"]
        groups = search["groups"]
        pools = [pool(baseline["retrieval_context"][j::len(groups)], g["k8"]) for j, g in enumerate(groups)]
        if candidates == 20:
            wide = load(RUNS / "search_latency20" / f"{n}.json")
            assert wide["query"] == baseline["input"]
            pools = [pool(p, extra, 20) for p, extra in zip(pools, wide["groups"], strict=True)]
            # Repeat 8 on every fourth case to detect a change in network speed since C1.
            sizes = ([8, 20] if n % 8 else [20, 8]) if n % 4 == 0 else [20]
        else:
            sizes = [4, 8] if n % 2 else [8, 4]
        output = {}
        for k in sizes:
            ranks = [rerank(session, search["query"], p[:k]) for p in pools]
            output[str(k)] = dict(ms=sum(r["ms"] for r in ranks), groups=ranks)
        if i:
            dest.write_text(json.dumps(output))
        if i % 20 == 0:
            print(i, {k: round(v["ms"]) for k, v in output.items()}, flush=True)


def main_product():
    """Rerank 20 same-plan candidates. Reuse C2 wherever the filter leaves its pool unchanged."""
    out = RUNS / "cohere20_product_timings"
    out.mkdir(exist_ok=True)
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {os.environ['OPENROUTER_PILOT_KEY']}"
    warm, sent = False, 0
    for i in range(1, 121):
        dest = out / f"{i}.json"
        if dest.exists():
            continue
        search = load(RUNS / "search_latency20_product" / f"{i}.json")
        wide = load(RUNS / "search_latency20" / f"{i}.json")
        previous = load(RUNS / "cohere20_timings" / f"{i}.json")["20"]["groups"]
        ranks = []
        for filtered, unfiltered, before in zip(search["groups"], wide["groups"], previous, strict=True):
            if set(filtered) == set(unfiltered):
                ranks.append(dict(before, reused="c2"))
                continue
            if not warm:
                rerank(session, search["query"], filtered)
                warm = True
            ranks.append(rerank(session, search["query"], filtered))
            sent += 1
        dest.write_text(json.dumps({"20": dict(ms=sum(r["ms"] for r in ranks), groups=ranks)}))
    print(sent, "new rerank requests")


def main_hybrid():
    """Rerank vector plus keyword candidates. Every third question is timed alone; the rest run in parallel."""
    out = RUNS / "hybrid_timings"
    out.mkdir(exist_ok=True)

    def connect():
        session = requests.Session()
        session.headers["Authorization"] = f"Bearer {os.environ['OPENROUTER_PILOT_KEY']}"
        return session

    def run(i, session, timed):
        search = load(RUNS / "search_latency40_hybrid" / f"{i}.json")
        ranks = [rerank(session, search["query"], group) for group in search["groups"]]
        tmp = out / f"{i}.tmp"
        tmp.write_text(json.dumps({"40": dict(ms=sum(r["ms"] for r in ranks), groups=ranks, timed=timed)}))
        tmp.replace(out / f"{i}.json")

    todo = [i for i in range(1, 121) if not (out / f"{i}.json").exists()]
    session = connect()
    rerank(session, "warm up", ["[x]\nfirst", "[x]\nsecond", "[x]\nthird", "[x]\nfourth"])
    for i in todo:
        if i % 3 == 0:
            run(i, session, True)
    with ThreadPoolExecutor(6) as workers:
        list(workers.map(lambda i: run(i, connect(), False), [i for i in todo if i % 3]))


def main_stripped():
    """H1's pools, reranked without the plan name. Comparisons keep their H1 ranking. Not timed."""
    from baseline import reference_product
    from ai_security.strip_plan import strip_plan

    out = RUNS / "stripped_timings"
    out.mkdir(exist_ok=True)
    goldens = load(BASE / "snapshot.json")["goldens"]
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {os.environ['OPENROUTER_PILOT_KEY']}"

    def run(i):
        dest = out / f"{i}.json"
        if dest.exists():
            return
        search = load(RUNS / "search_latency40_hybrid" / f"{i}.json")
        meta = goldens[i - 1]["additional_metadata"]
        if len(meta["filters"]) > 1:
            result = load(RUNS / "hybrid_timings" / f"{i}.json")["40"]
        else:
            insurer = meta["filters"][0]["insurer"]
            query = strip_plan(search["query"], insurer, reference_product(meta, insurer))
            result = dict(rerank_query=query, groups=[rerank(session, query, search["groups"][0])])
            result["ms"] = result["groups"][0]["ms"]
        dest.write_text(json.dumps({"40": dict(result, timed=False)}))

    with ThreadPoolExecutor(6) as workers:
        list(workers.map(run, range(1, 121)))


if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=int, choices=[8, 20], default=8,
                        help="8 runs both 4 and 8 candidates; 20 runs the wider pool")
    parser.add_argument("--product-filter", action="store_true", help="20 candidates from the known plan only")
    parser.add_argument("--hybrid", action="store_true", help="Same-plan vector 20 plus keyword 20")
    parser.add_argument("--strip-plan", action="store_true", help="H1 pools with the plan name removed from the query")
    args = parser.parse_args()
    if args.strip_plan:
        main_stripped()
    elif args.hybrid:
        main_hybrid()
    elif args.product_filter:
        main_product()
    else:
        main(args.candidates)
