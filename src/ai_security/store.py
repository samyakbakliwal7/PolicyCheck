"""
Shared pieces for the vector database: where it lives, how to open it, and how to label chunks.

ingest.py and build_claim_index.py build a local ChromaDB. copy_to_qdrant.py copies it to Qdrant Cloud,
which the app searches. Set VECTOR_DB=chroma to search the local copy instead.
"""

import os
import sys

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from .llm import embedding_model
from .paths import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

CHUNKS_PER_SEARCH = 4
COLLECTION = "insurance_policies"  # same name in ChromaDB and Qdrant
CHROMA_DIR = PROJECT_ROOT / "chroma_db"    # ChromaDB stores everything in this local folder


def embeddings():
    return embedding_model()


def using_qdrant():
    choice = os.environ.get("VECTOR_DB", "qdrant").strip().lower()
    if choice not in ("qdrant", "chroma"):
        sys.exit(f"VECTOR_DB must be qdrant or chroma, not {choice!r}")
    return choice == "qdrant"


def qdrant_client():
    missing = [name for name in ("QDRANT_URL", "QDRANT_API_KEY") if not os.environ.get(name, "").strip()]
    if missing:
        sys.exit(f"Add {' and '.join(missing)} to .env, or set VECTOR_DB=chroma to use the local copy.")
    # The server is newer than the client that langchain-qdrant was tested with, so skip the version warning
    return QdrantClient(url=os.environ["QDRANT_URL"].strip(), api_key=os.environ["QDRANT_API_KEY"].strip(),
                        prefer_grpc=True, timeout=60, check_compatibility=False)


def open_chroma(collection):
    if not CHROMA_DIR.exists():
        sys.exit("No local vector database found. Run `python -m ai_security.ingest` first.")
    return Chroma(collection_name=collection, embedding_function=embeddings(), persist_directory=str(CHROMA_DIR))


def open_store():
    """The local ChromaDB policies. The evaluations use this."""
    return open_chroma(COLLECTION)


def open_collection(collection):
    """The collection in the database the app uses."""
    if not using_qdrant():
        return open_chroma(collection)
    return QdrantVectorStore(client=qdrant_client(), collection_name=collection, embedding=embeddings())


def matching(**fields):
    """A filter for the database the app uses: every field must equal its value. None if there are no fields."""
    if not fields:
        return None
    if using_qdrant():
        return models.Filter(must=[models.FieldCondition(key=f"metadata.{k}", match=models.MatchValue(value=v))
                                   for k, v in fields.items()])
    conditions = [{k: v} for k, v in fields.items()]
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def read_all(store, where):
    """Every (text, metadata) that matches the filter, without a search."""
    if isinstance(store, Chroma):
        found = store.get(where=where, include=["documents", "metadatas"])
        return list(zip(found["documents"], found["metadatas"], strict=True))
    rows, offset = [], None
    while True:
        points, offset = store.client.scroll(store.collection_name, scroll_filter=where, limit=500, offset=offset)
        rows += [(p.payload["page_content"], p.payload["metadata"]) for p in points]
        if offset is None:
            return rows


def search_policy_chunks(store, query: str, insurer: str, *, doc_type: str | None = None,
                         product: str | None = None):
    """The original search by meaning only. The agent now uses search.py; the evaluations compare against this."""
    conditions = [{"insurer": insurer}]
    if product:
        conditions.append({"product": product})
    if doc_type:
        conditions.append({"doc_type": doc_type})
    where = conditions[0] if len(conditions) == 1 else {"$and": conditions}
    return store.similarity_search(query, k=CHUNKS_PER_SEARCH, filter=where)


def format_docs(docs):
    """Turn retrieved chunks into one text block, each labelled with insurer, product, file + page."""
    return "\n\n".join(
        f"[{d.metadata.get('insurer')} – {d.metadata.get('product')} | "
        f"{d.metadata['source']}, page {d.metadata['page']}]\n{d.page_content}"
        for d in docs
    )
