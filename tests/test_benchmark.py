from __future__ import annotations

import pytest

from milvus_industrial_rag.benchmark import BenchmarkConfig, percentile, run_benchmark
from milvus_industrial_rag.embedding import HashingEmbedder
from milvus_industrial_rag.milvus_backend import MilvusBackend


def test_percentile_linear_interpolation() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile([], 50) == 0.0
    assert percentile(values, 0) == 1.0
    assert percentile(values, 50) == pytest.approx(2.5)
    assert percentile(values, 95) == pytest.approx(3.85)
    assert percentile(values, 100) == 4.0


def test_run_benchmark_against_real_milvus_engine(tmp_path) -> None:
    backend = MilvusBackend(
        uri=str(tmp_path / "bench_milvus_lite.db"),
        collection_name="bench_kb",
        embed_dim=64,
    )
    config = BenchmarkConfig(
        chunks=20, queries=5, concurrency=2, top_k=2, batch_size=8, seed=7
    )
    result = run_benchmark(backend, HashingEmbedder(dim=64), config, cleanup=True)
    assert result["ingest"]["chunks"] == 20
    assert result["ingest"]["chunks_per_second"] > 0
    assert result["query"]["total"] == 5
    assert result["query"]["errors"] == 0
    assert result["query"]["latency_ms"]["p95"] >= 0.0
    assert backend.count() == 0


def test_benchmark_refuses_production_collection(tmp_path) -> None:
    backend = MilvusBackend(
        uri=str(tmp_path / "prod.db"),
        collection_name="industrial_kb",
        embed_dim=16,
    )
    with pytest.raises(ValueError, match="production collection"):
        run_benchmark(
            backend,
            HashingEmbedder(dim=16),
            BenchmarkConfig(chunks=1, queries=1),
        )