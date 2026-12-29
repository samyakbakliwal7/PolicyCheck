"""
Policy search used by the agent, one plan at a time:

    20 closest chunks by meaning + 20 best by keywords  →  Cohere reranks them  →  best 4

This is the setup called H2 in evals/deepeval/EXPERIMENTS.md.
"""

import logging
import os
import threading
import time
from functools import lru_cache

import requests

from .bm25 import BM25
from .llm import BASE_URL, KEY_NAME
from .store import format_docs, open_store
from .strip_plan import strip_plan

CANDIDATES = 20  # from each of the two searches
KEEP = 4
RERANKER = "cohere/rerank-5-fast"
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
log = logging.getLogger("search")


_opening = threading.Lock()


@lru_cache
def _store():
    return open_store()


def policy_store():
    with _opening:  # searches run in parallel, and Chroma fails if two threads open it at once
        return _store()


def plan_filter(insurer, product):
    return {"$and": [{"insurer": insurer}, {"product": product}]}


@lru_cache(maxsize=None)
def keyword_index(insurer, product):
    """The plan's chunks with their labels, and a keyword index over them. Built on first use."""
    from langchain_core.documents import Document
    found = policy_store().get(where=plan_filter(insurer, product), include=["documents", "metadatas"])
    docs = [Document(page_content=t, metadata=m) for t, m in zip(found["documents"], found["metadatas"], strict=True)]
    return [format_docs([d]) for d in docs], BM25([d.page_content for d in docs])


def rerank(query, passages):
    """Indices of the passages, best first. Only the text is sent, without its label."""
    body = dict(model=RERANKER, query=query, top_n=len(passages), documents=[p.split("]\n", 1)[1] for p in passages])
    for attempt in range(3):
        try:
            response = requests.post(f"{BASE_URL}/rerank", json=body, timeout=15,
                                     headers={"Authorization": f"Bearer {os.environ[KEY_NAME]}"})
            if response.status_code not in RETRY_STATUS or attempt == 2:
                break
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)
    response.raise_for_status()
    scores = {r["index"]: r["relevance_score"] for r in response.json()["results"]}
    return sorted(scores, key=lambda i: (-scores[i], i))


def search_plan(query, insurer, product):
    """The best passages from one plan, each labelled with insurer, plan, file and page."""
    by_meaning = policy_store().similarity_search(query, k=CANDIDATES, filter=plan_filter(insurer, product))
    labelled, keywords = keyword_index(insurer, product)
    pool = list(dict.fromkeys([format_docs([d]) for d in by_meaning]
                              + [labelled[n] for n in keywords.top(query, CANDIDATES)]))
    if not pool:
        return []
    try:
        # The filter already guarantees the plan, and its name only distracts the reranker.
        order = rerank(strip_plan(query, insurer, product), pool)
    except (requests.RequestException, KeyError, ValueError) as error:
        log.warning("reranker unavailable (%s), using search order", type(error).__name__)
        order = range(len(pool))
    return [pool[i] for i in order[:KEEP]]
