"""Reuse fixed relevance judgments for permutations of the same passages."""
from collections import Counter
from math import isfinite
from statistics import mean

# Label, timings folder, run folder per candidate count, and runs whose labels can be reused.
RERANKERS = {
    "bge": dict(label="BGE v2 m3 quantized ONNX", timings="bge_timings",
                runs={4: "r0_bge4", 8: "r1_bge8"}),
    "cohere": dict(label="cohere/rerank-5-fast via OpenRouter", timings="cohere_timings",
                   runs={4: "c0_cohere4", 8: "c1_cohere8"}, reuse=["r1_bge8"]),
    "cohere20": dict(label="cohere/rerank-5-fast via OpenRouter", timings="cohere20_timings",
                     runs={20: "c2_cohere20"}, reuse=["c1_cohere8", "r1_bge8"], search="search_latency20"),
    "cohere20_product": dict(label="cohere/rerank-5-fast via OpenRouter, known product filter",
                             timings="cohere20_product_timings", runs={20: "c3_product20"},
                             reuse=["c2_cohere20", "m1_product", "c1_cohere8", "r1_bge8"],
                             search="search_latency20_product"),
    "hybrid": dict(label="cohere/rerank-5-fast via OpenRouter, known product filter, vector 20 + BM25 20",
                   timings="hybrid_timings", runs={40: "h1_hybrid40"},
                   reuse=["c3_product20", "c2_cohere20", "m1_product", "c1_cohere8", "r1_bge8"],
                   search="search_latency40_hybrid"),
    "stripped": dict(label="H1 with the plan name removed from the reranker query",
                     timings="stripped_timings", runs={40: "h2_stripped"},
                     reuse=["h1_hybrid40", "c3_product20", "c2_cohere20", "m1_product", "c1_cohere8", "r1_bge8"],
                     search="search_latency40_hybrid"),
}


def average_precision(verdicts):
    hits = 0
    precisions = []
    for rank, v in enumerate(verdicts, 1):
        if v["verdict"].lower() == "yes":
            hits += 1
            precisions.append(hits / rank)
    return mean(precisions) if precisions else 0.0


def apply_order(prior, ranked):
    """Keep labels fixed when the candidate set is unchanged."""
    result = {k: prior[k] for k in ("case", "section", "input", "retrieval_query", "expected_output")}
    docs = prior["retrieval_context"]
    result["retrieval_context"] = ranked
    if Counter(docs) == Counter(ranked):
        labels = list(zip(docs, prior["precision_verdicts"], strict=True))
        assert abs(average_precision(prior["precision_verdicts"]) - prior["precision"]) < 1e-8
        ordered = []
        for doc in ranked:
            index = next(i for i, (text, _) in enumerate(labels) if text == doc)
            ordered.append(labels.pop(index)[1])
        result.update(precision_verdicts=ordered, precision=average_precision(ordered),
                      recall=prior["recall"], recall_verdicts=prior["recall_verdicts"],
                      verdict_source="B1 fixed labels; recall reasons refer to baseline positions")
    return result


def pool(base, extra, size=8):
    candidates = list(base)
    for d in extra:
        if len(candidates) == size:
            break
        if d not in candidates:
            candidates.append(d)
    assert len(candidates) == size
    return candidates


def ranking(results, count):
    """Return the top four indices plus scores in candidate order."""
    scores = {r["index"]: r["relevance_score"] for r in results}
    if len(results) != count or set(scores) != set(range(count)):
        raise ValueError("Expected one score per candidate")
    if not all(isfinite(s) for s in scores.values()):
        raise ValueError("Invalid scores")
    return sorted(scores, key=lambda i: (-scores[i], i))[:4], [scores[i] for i in range(count)]


def keep(pool, scores, k):
    """The k best-scored passages, best first."""
    return [pool[i] for i in sorted(range(len(pool)), key=lambda i: (-scores[i], i))[:k]]
