"""Test parent-child retrieval in its own index. The app's index is never opened or changed.

--split test uses the 80 held-out questions, their own insurers and a second separate index.
--build   extract PDFs of the split's insurers, embed child chunks, save a separate Chroma index
--search  same plan filter, hybrid search and shortened reranker query as H2, but Cohere ranks parents
--score   judge the best 3 parents (main comparison) and, on development, the best 4.
          On test it also ranks and judges H2, reusing the candidate pools saved by final_exam.py.
"""
import argparse
import asyncio
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from time import perf_counter

from baseline import reference_product
from depth import ROOT, load
from parents import first_parents, make_children, make_parents

FOLDER = ROOT / "parent_child"
RUNS = ROOT / "runs"
OUT = RUNS / "parent_child_search"
GOLDENS = ROOT / "development/goldens.json"


def use_test_split():
    global FOLDER, OUT, GOLDENS
    FOLDER, OUT = ROOT / "parent_child_test", RUNS / "parent_child_search_test"
    GOLDENS = ROOT / "test/goldens.json"


def extract(entry):
    from pypdf import PdfReader
    from ai_security.ingest import DOCS_DIR, remove_repeated_lines
    texts = remove_repeated_lines([p.extract_text() or "" for p in PdfReader(DOCS_DIR / entry["file"]).pages])
    parents = make_parents([(n, t) for n, t in enumerate(texts, 1) if t.strip()])
    return [dict(insurer=entry["insurer"], product=entry["product"], source=entry["file"], page=page, text=text)
            for page, text in parents]


def open_index():
    import chromadb
    return chromadb.PersistentClient(path=str(FOLDER / "chroma")).get_or_create_collection(
        "children", metadata={"hnsw:space": "l2"}, embedding_function=None)


def build():
    from ai_security.store import embeddings
    FOLDER.mkdir(exist_ok=True)
    insurers = {f["insurer"] for g in load(GOLDENS) for f in g["additional_metadata"]["filters"]}
    path = FOLDER / "parents.json"
    if not path.exists():
        entries = [e for e in load(ROOT / "audit.json") if e["insurer"] in insurers]
        with ProcessPoolExecutor(4) as workers:
            parents = [p for group in workers.map(extract, entries) for p in group]
        path.write_text(json.dumps(parents, ensure_ascii=False))
    parents = load(path)
    children = [(n, c) for n, p in enumerate(parents) for c in make_children(p["text"])]
    index = open_index()
    done = index.count()
    sizes = sorted(len(p["text"]) for p in parents)
    print(len(parents), "parents, median", sizes[len(sizes) // 2], "characters;", len(children), "children;", done, "stored", flush=True)
    if done == len(children):
        return
    model = embeddings()
    model = model.model_copy(update=dict(client=model.client._client.with_options(max_retries=12).embeddings))
    batches = [range(i, min(i + 500, len(children))) for i in range(done, len(children), 500)]
    with ThreadPoolExecutor(4) as workers:
        vectors = workers.map(lambda b: model.embed_documents([children[i][1] for i in b]), batches)
        for batch, found in zip(batches, vectors):  # stored in order, so an interrupted build can resume
            index.add(ids=[str(i) for i in batch], embeddings=found, documents=[children[i][1] for i in batch],
                      metadatas=[dict(parent=children[i][0], insurer=parents[children[i][0]]["insurer"],
                                      product=parents[children[i][0]]["product"]) for i in batch])
    assert index.count() == len(children)


def search():
    import requests
    from ai_security.store import embeddings
    from ai_security.bm25 import BM25
    from rerank_cohere import rerank
    from ai_security.strip_plan import strip_plan
    OUT.mkdir(exist_ok=True)
    parents, index = load(FOLDER / "parents.json"), open_index()
    goldens = load(GOLDENS)
    vectors = embeddings().embed_documents([g["input"] for g in goldens])
    plans = defaultdict(list)
    for n, p in enumerate(parents):
        plans[p["insurer"], p["product"]] += [(n, c) for c in make_children(p["text"])]
    keywords = {key: BM25([c for _, c in rows]) for key, rows in plans.items()}
    pools = {}
    for i, (g, vector) in enumerate(zip(goldens, vectors, strict=True), 1):
        meta = g["additional_metadata"]
        pools[i] = []
        for f in meta["filters"]:
            key = f["insurer"], reference_product(meta, f["insurer"])
            hits = index.query(query_embeddings=[vector], n_results=min(150, len(plans[key])), include=["metadatas"],
                               where={"$and": [{"insurer": key[0]}, {"product": key[1]}]})["metadatas"][0]
            by_meaning = first_parents([h["parent"] for h in hits], 20)
            by_keyword = first_parents([plans[key][n][0] for n in keywords[key].top(g["input"], 150)], 20)
            query = g["input"] if len(meta["filters"]) > 1 else strip_plan(g["input"], *key)
            docs = [f"[{p['insurer']} – {p['product']} | {p['source']}, page {p['page']}]\n{p['text']}"
                    for p in (parents[n] for n in dict.fromkeys(by_meaning + by_keyword))]
            pools[i].append((query, list(dict.fromkeys(docs))))

    def run(i, session, timed):
        ranks = [dict(rerank(session, query, docs), pool=docs) for query, docs in pools[i]]
        (OUT / f"{i}.json").write_text(json.dumps(dict(timed=timed, groups=ranks)))

    def connect():
        session = requests.Session()
        session.headers["Authorization"] = f"Bearer {os.environ['OPENROUTER_PILOT_KEY']}"
        return session

    todo = [i for i in pools if not (OUT / f"{i}.json").exists()]
    session = connect()
    rerank(session, "warm up", [f"[x]\n{w}" for w in ("one", "two", "three", "four")])
    for i in todo:
        if i % 5 == 0:
            run(i, session, True)
    with ThreadPoolExecutor(6) as workers:
        list(workers.map(lambda i: run(i, connect(), False), [i for i in todo if i % 5]))


def best_parents(i, k):
    from rank_labels import keep
    kept = [keep(g["pool"], g["scores"], k) for g in load(OUT / f"{i}.json")["groups"]]
    return [doc for row in zip(*kept, strict=True) for doc in row]


def rank_h2_test():
    """H2 on the pools H1 received. Comparisons keep their H1 result, as on development."""
    import requests
    from rerank_cohere import rerank
    from ai_security.strip_plan import strip_plan
    out = RUNS / "h2_search_test"
    out.mkdir(exist_ok=True)

    def run(row):
        i, g = row
        path = out / f"{i}.json"
        if path.exists():
            return
        saved, meta = load(RUNS / f"final_test/search_{i}.json"), g["additional_metadata"]
        assert saved["id"] == meta["id"]
        kept, cost, query = saved["h1"], 0, g["input"]
        if len(meta["filters"]) == 1:
            insurer = meta["filters"][0]["insurer"]
            query = strip_plan(g["input"], insurer, reference_product(meta, insurer))
            session = requests.Session()
            session.headers["Authorization"] = f"Bearer {os.environ['OPENROUTER_PILOT_KEY']}"
            result = rerank(session, query, saved["pool"])
            kept, cost = result["selected"], result["cost"]
        path.write_text(json.dumps(dict(query=query, selected=kept, cost=cost)))

    with ThreadPoolExecutor(6) as workers:
        list(workers.map(run, enumerate(load(GOLDENS), 1)))


async def score(split):
    from keep_k import score_run
    if split == "development":
        await asyncio.gather(*(score_run(f"p1_parents{k}", k, best_parents) for k in (3, 4)))
        return
    rank_h2_test()
    goldens = load(GOLDENS)
    await asyncio.gather(
        score_run("h2_test", 4, lambda i, k: load(RUNS / f"h2_search_test/{i}.json")["selected"], goldens,
                  prior=lambda i: load(RUNS / f"final_test/h1_{i}.json")),
        score_run("p1_parents3_test", 3, best_parents, goldens))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for step in ("build", "search", "score"):
        parser.add_argument(f"--{step}", action="store_true")
    parser.add_argument("--split", choices=["development", "test"], default="development")
    args = parser.parse_args()
    if args.split == "test":
        use_test_split()
    for step, action in (("build", build), ("search", search), ("score", lambda: asyncio.run(score(args.split)))):
        if getattr(args, step):
            start = perf_counter()
            action()
            print(step, "finished in", round(perf_counter() - start), "s", flush=True)
