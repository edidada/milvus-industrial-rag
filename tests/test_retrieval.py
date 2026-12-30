from __future__ import annotations

import pytest

from milvus_industrial_rag.embedding import HashingEmbedder
from milvus_industrial_rag.milvus_backend import MilvusBackend
from milvus_industrial_rag.models import SearchHit
from milvus_industrial_rag.retrieval import (
    HybridRetriever,
    RetrievalConfig,
    fuse_rrf,
)


def _hit(chunk_id: str, score: float = 1.0) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("#")[0],
        title="标题",
        source="来源",
        domain="general",
        text="内容",
        score=score,
    )


def test_retrieval_config_validation() -> None:
    with pytest.raises(ValueError):
        RetrievalConfig(mode="unknown")
    with pytest.raises(ValueError):
        RetrievalConfig(top_k=0)
    with pytest.raises(ValueError):
        RetrievalConfig(top_k=5, candidate_k=3)
    with pytest.raises(ValueError):
        RetrievalConfig(rrf_k=0)


def test_fuse_rrf_orders_by_reciprocal_rank() -> None:
    fused = fuse_rrf(
        [[_hit("a#000"), _hit("b#000")], [_hit("b#000"), _hit("c#000")]],
        rrf_k=60,
        limit=3,
    )
    assert [hit.chunk_id for hit in fused] == ["b#000", "a#000", "c#000"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)
    assert fused[2].score == pytest.approx(1 / 62)
    assert fuse_rrf([[_hit("a#000")]], rrf_k=60, limit=0) == []


def test_hybrid_retriever_uses_milvus_dense_results(populated_backend) -> None:
    backend, embedder = populated_backend
    retriever = HybridRetriever(
        backend,
        embedder,
        RetrievalConfig(mode="hybrid", top_k=3, candidate_k=6),
    )
    hits = retriever.retrieve("主变压器油温超过多少需要报告")
    assert hits
    assert len(hits) <= 3
    assert hits[0].doc_id == "grid_1"
    dense_hits = retriever.retrieve("主变压器油温", mode="dense")
    assert dense_hits
    assert dense_hits[0].doc_id == "grid_1"
    lexical_hits = retriever.retrieve("主变压器油温", mode="lexical")
    assert lexical_hits
    assert lexical_hits[0].doc_id == "grid_1"


def test_hybrid_retriever_respects_filters_and_top_k(populated_backend) -> None:
    backend, embedder = populated_backend
    retriever = HybridRetriever(backend, embedder, RetrievalConfig(mode="hybrid", top_k=2))
    hits = retriever.retrieve("温度超过多少", filters={"domain": "wind_power"}, top_k=1)
    assert len(hits) == 1
    assert hits[0].doc_id == "wind_1"
    assert retriever.retrieve("   ") == []
    assert retriever.retrieve("瓦斯", top_k=0) == []
    with pytest.raises(ValueError):
        retriever.retrieve("瓦斯", mode="bogus")


def test_retriever_with_empty_milvus_collection_returns_empty(tmp_path) -> None:
    backend = MilvusBackend(
        uri=str(tmp_path / "empty.db"), collection_name="empty_kb", embed_dim=16
    )
    retriever = HybridRetriever(backend, HashingEmbedder(dim=16), RetrievalConfig(top_k=2))
    assert retriever.retrieve("瓦斯") == []