"""Save and time local top-20 searches. Embeds the 120 development questions once via OpenAI.

--product-filter also restricts each search to the plan named in the reference metadata.
"""
import argparse
import json
from time import perf_counter

from ai_security.store import embeddings, format_docs, open_store
from baseline import reference_product
from depth import BASE, ROOT, load

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product-filter", action="store_true")
    by_product = parser.parse_args().product_filter
    out = ROOT / "runs" / ("search_latency20_product" if by_product else "search_latency20")
    out.mkdir(exist_ok=True)
    rows = load(BASE / "snapshot.json")["goldens"]
    vectors = embeddings().embed_documents([r["input"] for r in rows])
    store = open_store()
    # The first question runs once as an unrecorded warm-up.
    for i, (row, vector) in enumerate(zip([rows[0]] + rows, [vectors[0]] + vectors, strict=True)):
        groups, ms = [], 0.0
        for f in row["additional_metadata"]["filters"]:
            if by_product:
                product = reference_product(row["additional_metadata"], f["insurer"])
                f = {"$and": [{"insurer": f["insurer"]}, {"product": product}]}
            start = perf_counter()
            docs = store.similarity_search_by_vector(vector, k=20, filter=f)
            ms += (perf_counter() - start) * 1000
            assert len(docs) == 20
            assert not by_product or all(d.metadata["product"] == product for d in docs)
            groups.append([format_docs([d]) for d in docs])
        if i:
            (out / f"{i}.json").write_text(json.dumps(dict(query=row["input"], groups=groups, ms=ms)))
