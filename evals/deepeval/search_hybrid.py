"""Combine the saved same-plan vector top 20 with a local BM25 keyword top 20. No API calls."""
import json
from time import perf_counter

from baseline import reference_product
from ai_security.bm25 import BM25
from depth import BASE, ROOT, load

RUNS = ROOT / "runs"
OUT = RUNS / "search_latency40_hybrid"

if __name__ == "__main__":
    from ai_security.store import format_docs, open_store
    from langchain_core.documents import Document

    OUT.mkdir(exist_ok=True)
    stored = open_store().get(include=["documents", "metadatas"])
    plans = {}
    for text, meta in zip(stored["documents"], stored["metadatas"], strict=True):
        plans.setdefault((meta["insurer"], meta["product"]), []).append(Document(page_content=text, metadata=meta))
    indexes = {key: BM25([d.page_content for d in docs]) for key, docs in plans.items()}
    for i, row in enumerate(load(BASE / "snapshot.json")["goldens"], 1):
        vector = load(RUNS / "search_latency20_product" / f"{i}.json")
        assert vector["query"] == row["input"]
        groups, ms = [], vector["ms"]
        for f, by_meaning in zip(row["additional_metadata"]["filters"], vector["groups"], strict=True):
            key = f["insurer"], reference_product(row["additional_metadata"], f["insurer"])
            start = perf_counter()
            best = indexes[key].top(row["input"], 20)
            ms += (perf_counter() - start) * 1000
            by_keyword = [format_docs([plans[key][n]]) for n in best]
            groups.append(list(dict.fromkeys(by_meaning + by_keyword)))
        (OUT / f"{i}.json").write_text(json.dumps(dict(query=row["input"], groups=groups, ms=ms)))
