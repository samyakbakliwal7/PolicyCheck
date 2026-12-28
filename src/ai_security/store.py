"""
Shared pieces for the vector database: where it lives, how to open it, and how to label chunks.

Used by ingest.py (builds it), build_claim_index.py (adds the claim cases) and agent_app.py (searches it).
"""

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from .paths import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

CHUNKS_PER_SEARCH = 4
COLLECTION = "insurance_policies"  # name of the collection inside ChromaDB
CHROMA_DIR = PROJECT_ROOT / "chroma_db"    # ChromaDB stores everything in this local folder


def embeddings():
    return OpenAIEmbeddings(model="text-embedding-3-small")


def open_store():
    """Open the local ChromaDB collection that ingest.py filled."""
    return Chroma(collection_name=COLLECTION, embedding_function=embeddings(), persist_directory=str(CHROMA_DIR))


def search_policy_chunks(store, query: str, insurer: str, *, doc_type: str | None = None,
                         product: str | None = None):
    """Return ranked policy chunks before tool-result guardrails."""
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
