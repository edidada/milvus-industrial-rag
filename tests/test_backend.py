from __future__ import annotations

import pytest

from milvus_industrial_rag.backend import validate_filters
from milvus_industrial_rag.chunking import chunk_document
from milvus_industrial_rag.embedding import HashingEmbedder
from milvus_industrial_rag.milvus_backend import MilvusBackend


def test_dense_search_ranks_relevant_document_first(populated_backend) -> None:
    backend, embedder = populated_backend
    hits = backend.dense_search(embedder.embed("瓦斯浓度超限撤出人员"), top_k=3)
    assert hits
    assert hits[0].doc_id == "coal_1"
    assert hits[0].chunk_id.startswith("coal_1#")
    assert hits[0].title == "瓦斯规程"
    assert hits[0].score >= hits[-1].score


def test_dense_search_applies_metadata_filters(populated_backend) -> None:
    backend, embedder = populated_backend
    query = embedder.embed("主变压器油温")
    hits = backend.dense_search(query, top_k=3, filters={"domain": "power_grid"})
    assert hits
    assert {hit.doc_id for hit in hits} == {"grid_1"}
    wind_hits = backend.dense_search(query, top_k=3, filters={"domain": "wind_power"})
    assert [hit.doc_id for hit in wind_hits] == ["wind_1"]
    assert backend.dense_search(query, top_k=3, filters={"doc_id": "missing"}) == []


def test_milvus_backend_supports_bm25_lexical_search(populated_backend) -> None:
    backend, _ = populated_backend
    assert backend.supports_lexical is True
    hits = backend.lexical_search("瓦斯浓度超限撤出人员", top_k=3)
    assert hits
    assert hits[0].doc_id == "coal_1"
    assert hits[0].chunk_id.startswith("coal_1#")
    filtered = backend.lexical_search(
        "主变压器油温", top_k=3, filters={"domain": "power_grid"}
    )
    assert {hit.doc_id for hit in filtered} == {"grid_1"}
    assert backend.lexical_search("瓦斯", top_k=0) == []


def test_filters_validation() -> None:
    assert validate_filters(None) == {}
    assert validate_filters({"domain": "coal_mine"}) == {"domain": "coal_mine"}
    with pytest.raises(ValueError):
        validate_filters({"unknown": "x"})
    with pytest.raises(ValueError):
        validate_filters({"domain": ""})
    with pytest.raises(ValueError):
        validate_filters({"domain": 123})  # type: ignore[dict-item]


def test_upsert_is_idempotent_by_chunk_id(populated_backend, sample_documents) -> None:
    backend, embedder = populated_backend
    initial = backend.count()
    assert initial > 0
    chunks = chunk_document(sample_documents[0], chunk_size=80, overlap=10)
    vectors = embedder.embed_many([chunk.text for chunk in chunks])
    assert backend.upsert(chunks, vectors) == len(chunks)
    assert backend.count() == initial


def test_upsert_validates_inputs(populated_backend, sample_documents) -> None:
    backend, embedder = populated_backend
    chunks = chunk_document(sample_documents[0], chunk_size=80, overlap=10)
    with pytest.raises(ValueError):
        backend.upsert(chunks, [])
    with pytest.raises(ValueError):
        backend.upsert(chunks[:1], [[]])
    with pytest.raises(ValueError):
        backend.upsert(chunks[:1], [[1.0, 2.0]])
    with pytest.raises(ValueError):
        backend.dense_search([1.0, 2.0], top_k=1)


def test_dense_search_edge_cases(populated_backend) -> None:
    backend, embedder = populated_backend
    assert backend.dense_search(embedder.embed("瓦斯"), top_k=0) == []
    assert backend.dense_search(embedder.embed("瓦斯"), top_k=2, filters={"doc_id": "missing"}) == []
    with pytest.raises(ValueError):
        backend.dense_search(embedder.embed("瓦斯"), top_k=2, filters={"unknown": "x"})


def test_clear_recreates_empty_collection(populated_backend) -> None:
    backend, _ = populated_backend
    backend.clear()
    assert backend.count() == 0
    assert backend.dense_search(HashingEmbedder(dim=64).embed("瓦斯"), top_k=3) == []


def test_empty_backend_returns_no_hits(tmp_path) -> None:
    backend = MilvusBackend(
        uri=str(tmp_path / "empty.db"), collection_name="empty_kb", embed_dim=16
    )
    assert backend.dense_search(HashingEmbedder(dim=16).embed("瓦斯"), top_k=3) == []
    assert backend.count() == 0