import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from ai_security.store import matching, read_all


def test_chroma_filters(monkeypatch):
    monkeypatch.setenv("VECTOR_DB", "chroma")
    assert matching() is None
    assert matching(insurer="A") == {"insurer": "A"}
    assert matching(insurer="A", product="Gold") == {"$and": [{"insurer": "A"}, {"product": "Gold"}]}


def test_unknown_database_is_refused(monkeypatch):
    monkeypatch.setenv("VECTOR_DB", "other")
    with pytest.raises(SystemExit):
        matching(insurer="A")


def test_qdrant_filter_and_read_all(monkeypatch):
    monkeypatch.setenv("VECTOR_DB", "qdrant")
    client = QdrantClient(":memory:")
    client.create_collection("c", vectors_config=models.VectorParams(size=8, distance=models.Distance.COSINE))
    store = QdrantVectorStore(client=client, collection_name="c", embedding=DeterministicFakeEmbedding(size=8))
    # More than one page of 500
    store.add_documents([Document(page_content=str(n), metadata=dict(insurer="A" if n % 2 else "B", product="Gold"))
                         for n in range(1100)], ids=list(range(1100)))
    where = matching(insurer="A", product="Gold")
    assert [text for text, _ in read_all(store, where)] == [str(n) for n in range(1, 1100, 2)]
    assert {d.metadata["insurer"] for d in store.similarity_search("x", k=20, filter=where)} == {"A"}
