"""Warm, sequential retrieval timings. Capture each embedding once per insurer lookup."""
import json
from time import perf_counter
from depth import BASE, ROOT, load
from ai_security.store import embeddings, open_store, format_docs

OUT = ROOT / "runs/search_latency"
if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows = load(BASE/"snapshot.json")["goldens"]
    assert rows == load(ROOT/"development/goldens.json")
    embed = embeddings()
    store = open_store()
    for i, row in enumerate([rows[0]]+rows):
        path = OUT/f"{i}.json"
        if i and path.exists():
            continue
        timings = dict(embed=0., k4=0., k8=0.)
        groups = []
        for f in row["additional_metadata"]["filters"]:
            start = perf_counter()
            v = embed.embed_query(row["input"])
            timings["embed"] += 1000 * (perf_counter()-start)
            group = {}
            for k in ([4,8] if i%2 else [8,4]):
                start = perf_counter()
                docs = store.similarity_search_by_vector(v, k=k, filter=f)
                timings[f"k{k}"] += 1000 * (perf_counter()-start)
                assert len(docs)==k
                group[f"k{k}"] = [format_docs([d]) for d in docs]
            groups.append(group)
        if i:
            path.write_text(json.dumps(dict(query=row["input"], groups=groups, ms=timings)))
        if i%20==0:
            print(i,timings,flush=True)
