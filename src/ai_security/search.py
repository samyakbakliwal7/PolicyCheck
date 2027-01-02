"""
Policy search used by the agent, one plan at a time:

    20 closest chunks by meaning + 20 best by keywords  →  Cohere reranks them  →  best 4

This is the setup called H2 in evals/deepeval/EXPERIMENTS.md.
"""

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import requests

from . import usage_log
from .bm25 import BM25
from .llm import BASE_URL, KEY_NAME
from .store import COLLECTION, format_docs, matching, open_collection, read_all
from .strip_plan import strip_plan

CANDIDATES = 20  # from each of the two searches
KEEP = 4
RERANKER = "cohere/rerank-5-fast"
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
log = logging.getLogger("search")


_opening = threading.Lock()


@lru_cache
def _store():
    return open_collection(COLLECTION)


def policy_store():
    with _opening:  # searches run in parallel, and Chroma fails if two threads open it at once
        return _store()


@lru_cache(maxsize=None)
def keyword_index(insurer, product):
    """The plan's chunks with their labels, and a keyword index over them. Built on first use."""
    from langchain_core.documents import Document
    with usage_log.step("keyword index (first use)"):
        rows = read_all(policy_store(), matching(insurer=insurer, product=product))
        docs = [Document(page_content=text, metadata=meta) for text, meta in rows]
        return [format_docs([d]) for d in docs], BM25([d.page_content for d in docs])


def build_keyword_indexes(products):
    """Build every plan's keyword index when the app starts, so that no user waits for one."""
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda plan: keyword_index(*plan), [(i, p) for i, plans in products.items() for p in plans]))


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
    with usage_log.step("vector search"):
        by_meaning = policy_store().similarity_search(query, k=CANDIDATES,
                                                      filter=matching(insurer=insurer, product=product))
    labelled, keywords = keyword_index(insurer, product)
    pool = list(dict.fromkeys([format_docs([d]) for d in by_meaning]
                              + [labelled[n] for n in keywords.top(query, CANDIDATES)]))
    if not pool:
        return []
    try:
        # The filter already guarantees the plan, and its name only distracts the reranker.
        with usage_log.step("rerank"):
            order = rerank(strip_plan(query, insurer, product), pool)
    except (requests.RequestException, KeyError, ValueError) as error:
        log.warning("reranker unavailable (%s), using search order", type(error).__name__)
        usage_log.add(rerank_failures=1)
        order = range(len(pool))
    return [pool[i] for i in order[:KEEP]]
