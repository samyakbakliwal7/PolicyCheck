"""
Copy the local ChromaDB collections (policies and claim cases) to Qdrant Cloud, which the app searches.

Chroma stays as the local copy. The vectors are copied as they are, so nothing is embedded again.
Run this after ingest.py or build_claim_index.py. Running it again replaces what is there.

Usage:
    python -m ai_security.copy_to_qdrant
"""

from concurrent.futures import ThreadPoolExecutor

from qdrant_client import models

from .build_claim_index import CLAIMS_COLLECTION
from .store import COLLECTION, open_chroma, qdrant_client

BATCH = 100
FILTER_FIELDS = {COLLECTION: ("insurer", "product"), CLAIMS_COLLECTION: ("insurer", "outcome")}


def copy(name):
    db = qdrant_client()
    rows = open_chroma(name).get(include=["documents", "metadatas", "embeddings"])
    total = len(rows["documents"])
    if not total:
        raise SystemExit(f"The local collection '{name}' is empty. Build it first.")
    if not db.collection_exists(name):
        db.create_collection(name, vectors_config=models.VectorParams(size=len(rows["embeddings"][0]),
                                                                      distance=models.Distance.COSINE))
    for field in FILTER_FIELDS[name]:
        db.create_payload_index(name, f"metadata.{field}", models.PayloadSchemaType.KEYWORD)

    def send(start):
        db.upsert(name, wait=True, points=[
            models.PointStruct(id=i, vector=rows["embeddings"][i].tolist(),
                               payload={"page_content": rows["documents"][i], "metadata": rows["metadatas"][i]})
            for i in range(start, min(start + BATCH, total))])

    with ThreadPoolExecutor(3) as pool:  # more at once timed out on the free cluster
        list(pool.map(send, range(0, total, BATCH)))
    # Rows left over from an earlier, longer copy
    extra = db.count(name, exact=True).count - total
    if extra > 0:
        db.delete(name, models.PointIdsList(points=list(range(total, total + extra))), wait=True)
    stored = db.count(name, exact=True).count
    if stored != total:
        raise SystemExit(f"'{name}': {stored} rows in Qdrant, expected {total}")
    print(f"Copied {total} rows to Qdrant collection '{name}'")


if __name__ == "__main__":
    for collection in FILTER_FIELDS:
        copy(collection)
