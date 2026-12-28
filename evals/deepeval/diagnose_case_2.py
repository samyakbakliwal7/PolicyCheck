"""Compare case 2 queries against the same insurer-filtered Chroma index."""
import json
from pathlib import Path

from ai_security.store import embeddings, format_docs, open_store

DATA = Path(__file__).parent / "datasets"
baseline = json.loads((DATA / "baseline/case_2.json").read_text())
queries = [
    baseline["input"],
    "What are the conditions for domiciliary treatment coverage?",
    "domiciliary treatment coverage conditions",
]
store = open_store()
filters = {"insurer": "Acko"}
count = len(store.get(where=filters, include=[])["ids"])
report = []
for query, vector in zip(queries, embeddings().embed_documents(queries), strict=True):
    hits = store.similarity_search_by_vector_with_relevance_scores(vector, k=count, filter=filters)
    rows = []
    for rank, (doc, distance) in enumerate(hits, 1):
        rows.append(dict(rank=rank, distance=distance, type=doc.metadata["doc_type"],
                         page=doc.metadata["page"], text=format_docs([doc])))
    if query == baseline["input"]:
        print("Matches saved top four:", [r["text"] for r in rows[:4]] == baseline["retrieval_context"])
    print(query, len(rows))
    for r in rows:
        if r["rank"] <= 4 or (r["page"] in (2, 3) and "domiciliary" in r["text"].lower()):
            print(r["rank"], round(r["distance"], 5), r["type"], r["page"], " ".join(r["text"].split("]\n")[1].split())[:65])
    report.append(dict(query=query, results=rows))
(DATA / "case_2_rankings.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
