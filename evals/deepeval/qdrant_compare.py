"""Does Qdrant, or a larger embedding model, find better passages? All 200 questions, app search pipeline (H2).

chroma_small: today's app. Local Chroma, text-embedding-3-small
qdrant_small: the same vectors copied to Qdrant, so only the database changes
qdrant_large: Qdrant with text-embedding-3-large, so only the embedding model changes

    python qdrant_compare.py --upload small    # copies the vectors already in Chroma
    python qdrant_compare.py --upload large    # embeds every chunk again (paid)
    python qdrant_compare.py --run             # search and judge, resumes if interrupted
    python qdrant_compare.py --speed           # vector search time, one request at a time
"""
import argparse
import asyncio
import os
import random
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, median
from time import perf_counter, sleep

from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient, models

from ai_security.llm import BASE_URL, KEY_NAME
from ai_security.search import CANDIDATES, KEEP, keyword_index, plan_filter, policy_store, rerank
from ai_security.store import format_docs
from ai_security.strip_plan import strip_plan
from baseline import reference_product, save
from depth import ROOT, load
from final_exam import interleave, judge_all
from report_rerank import reference_hit

MODELS = dict(small=("openai/text-embedding-3-small", 1536), large=("openai/text-embedding-3-large", 3072))
SYSTEMS = ("chroma_small", "qdrant_small", "qdrant_large")
OUT = ROOT / "runs/qdrant"


def client():
    return QdrantClient(url=os.environ["QDRANT_URL"].strip(), api_key=os.environ["QDRANT_API_KEY"].strip(),
                        prefer_grpc=True, timeout=120, check_compatibility=False)


def collection(size):
    return f"insurance_policies_{size}"


def embedder(size):
    return OpenAIEmbeddings(model=MODELS[size][0], base_url=BASE_URL, api_key=os.environ[KEY_NAME],
                            check_embedding_ctx_length=False, max_retries=5)


def upload(size):
    db, name = client(), collection(size)
    if not db.collection_exists(name):
        db.create_collection(name, vectors_config=models.VectorParams(size=MODELS[size][1],
                                                                      distance=models.Distance.COSINE))
        for field in ("insurer", "product"):
            db.create_payload_index(name, f"metadata.{field}", models.PayloadSchemaType.KEYWORD)
    fields = ["documents", "metadatas"] + (["embeddings"] if size == "small" else [])
    chunks = policy_store().get(include=fields)
    texts, metas = chunks["documents"], chunks["metadatas"]
    model = embedder(size)

    def batch(start):
        ids = list(range(start, min(start + 100, len(texts))))
        if len(db.retrieve(name, ids, with_payload=False)) == len(ids):
            return
        vectors = ([chunks["embeddings"][i].tolist() for i in ids] if size == "small"
                   else model.embed_documents([texts[i] for i in ids]))
        points = [models.PointStruct(id=i, vector=v, payload=dict(page_content=texts[i], metadata=metas[i]))
                  for i, v in zip(ids, vectors, strict=True)]
        for attempt in range(4):
            try:
                db.upsert(name, points, wait=True)
                return
            except Exception:
                if attempt == 3:
                    raise
                sleep(2 ** attempt)

    with ThreadPoolExecutor(3) as pool:  # more at once timed out on the free cluster
        list(pool.map(batch, range(0, len(texts), 100)))
    print(name, db.count(name, exact=True).count, "of", len(texts), db.get_collection(name).status)


def qdrant_search(db, size, vector, insurer, product, k=CANDIDATES):
    must = [models.FieldCondition(key=f"metadata.{f}", match=models.MatchValue(value=v))
            for f, v in (("insurer", insurer), ("product", product))]
    hits = db.query_points(collection(size), query=vector, query_filter=models.Filter(must=must), limit=k).points
    return [label(h.payload["page_content"], h.payload["metadata"]) for h in hits]


def chroma_search(vector, insurer, product, k=CANDIDATES):
    hits = policy_store().similarity_search_by_vector(vector, k=k, filter=plan_filter(insurer, product))
    return [format_docs([d]) for d in hits]


def label(text, meta):
    return f"[{meta['insurer']} – {meta['product']} | {meta['source']}, page {meta['page']}]\n{text}"


def retrieve(goldens):
    db = client()
    queries = [g["input"] for g in goldens]
    vectors = {size: embedder(size).embed_documents(queries) for size in MODELS}
    policy_store()

    def one(i):
        path = OUT / f"search_{i + 1}.json"
        if path.exists():
            return
        meta, query = goldens[i]["additional_metadata"], queries[i]
        found = {s: [] for s in SYSTEMS}
        close = {s: [] for s in SYSTEMS}
        pools = {s: [] for s in SYSTEMS}
        for f in meta["filters"]:
            insurer, product = f["insurer"], reference_product(meta, f["insurer"])
            labelled, keywords = keyword_index(insurer, product)
            by_keyword = [labelled[n] for n in keywords.top(query, CANDIDATES)]
            by_meaning = dict(chroma_small=chroma_search(vectors["small"][i], insurer, product),
                              qdrant_small=qdrant_search(db, "small", vectors["small"][i], insurer, product),
                              qdrant_large=qdrant_search(db, "large", vectors["large"][i], insurer, product))
            ranked = {}  # the same candidates get the same ranking
            for s in SYSTEMS:
                pool = list(dict.fromkeys(by_meaning[s] + by_keyword))
                key = tuple(pool)
                if key not in ranked:
                    ranked[key] = [pool[n] for n in rerank(strip_plan(query, insurer, product), pool)[:KEEP]]
                found[s].append(ranked[key])
                close[s].append(by_meaning[s])
                pools[s] += pool
        save(path, dict(id=meta["id"], timed=False, ms=dict.fromkeys(SYSTEMS, 0), cost=0, pool=pools["chroma_small"],
                        pools=pools, close=close, **{s: interleave(found[s]) for s in SYSTEMS}))

    keys = {(f["insurer"], reference_product(g["additional_metadata"], f["insurer"]))
            for g in goldens for f in g["additional_metadata"]["filters"]}
    for key in keys:
        keyword_index(*key)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, range(len(goldens))))


def report(goldens):
    searches = [load(OUT / f"search_{i}.json") for i in range(1, len(goldens) + 1)]
    cases = {s: [load(OUT / f"{s}_{i}.json") for i in range(1, len(goldens) + 1)] for s in SYSTEMS}
    print("\nQuestions where the reference text was found (script check, no judge)")
    result = {}
    for s in SYSTEMS:
        def hits(pick):
            return sum(reference_hit(g, pick(x)) for g, x in zip(goldens, searches, strict=True))
        result[s] = dict(meaning_only_top4=hits(lambda x: [p for g in x["close"][s] for p in g[:4]]),
                         meaning_only_top20=hits(lambda x: [p for g in x["close"][s] for p in g]),
                         with_keywords=hits(lambda x: x["pools"][s]), final_4=hits(lambda x: x[s]),
                         recall=mean(c["recall"] for c in cases[s]),
                         precision=mean(c["precision"] for c in cases[s]),
                         recall_dev=mean(c["recall"] for c in cases[s][:120]),
                         recall_test=mean(c["recall"] for c in cases[s][120:]),
                         precision_dev=mean(c["precision"] for c in cases[s][:120]),
                         precision_test=mean(c["precision"] for c in cases[s][120:]))
        print(s, result[s])
    for s in SYSTEMS[1:]:
        print(s, "same candidates by meaning as chroma_small:", sum(set(map(tuple, x["close"][s])) == set(
            map(tuple, x["close"]["chroma_small"])) for x in searches),
            "same final passages:", sum(x[s] == x["chroma_small"] for x in searches))
    print("\nChange per question, with a 95% range")
    for old, new in (("chroma_small", "qdrant_small"), ("qdrant_small", "qdrant_large")):
        for metric in ("recall", "precision"):
            change = [b[metric] - a[metric] for a, b in zip(cases[old], cases[new], strict=True)]
            rng = random.Random(0)
            means = sorted(mean(rng.choices(change, k=len(change))) for _ in range(5000))
            row = dict(points=100 * mean(change), low=100 * means[125], high=100 * means[4874],
                       up=sum(c > 0 for c in change), down=sum(c < 0 for c in change))
            result[f"{old} to {new} {metric}"] = row
            print(f"{old} to {new} {metric}", row)
    save(OUT / "comparison.json", result)


def speed(goldens):
    db = client()
    some = goldens[::7]
    vectors = {}
    for size in MODELS:
        model, times = embedder(size), []
        model.embed_query("warm up")
        vectors[size] = []
        for g in some:
            start = perf_counter()
            vectors[size].append(model.embed_query(g["input"]))
            times.append((perf_counter() - start) * 1000)
        print(f"embed the question, {size}: median {median(times):.0f} ms")
    for s in SYSTEMS:
        size, times = s.split("_")[1], []
        for n, g in enumerate([some[0]] + some):
            f = g["additional_metadata"]["filters"][0]["insurer"]
            args = vectors[size][max(n - 1, 0)], f, reference_product(g["additional_metadata"], f)
            start = perf_counter()
            chroma_search(*args) if s == "chroma_small" else qdrant_search(db, size, *args)
            times.append((perf_counter() - start) * 1000)
        print(f"{s}: median {median(times[1:]):.0f} ms, slowest {max(times[1:]):.0f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upload", choices=list(MODELS))
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--speed", action="store_true")
    args = parser.parse_args()
    goldens = load(ROOT / "development/goldens.json") + load(ROOT / "test/goldens.json")
    if args.upload:
        upload(args.upload)
    if args.run:
        OUT.mkdir(exist_ok=True)
        retrieve(goldens)
        asyncio.run(judge_all(goldens, OUT, SYSTEMS))
        report(goldens)
    if args.speed:
        speed(goldens)
