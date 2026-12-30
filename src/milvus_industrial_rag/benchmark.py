"""Synthetic load benchmark for a real Milvus collection.

This is a baseline tool for capacity planning: it writes deterministic synthetic
chunks and measures ingest throughput plus query latency/error rate under
concurrency. It refuses to target the default ``industrial_kb`` collection.
"""

from __future__ import annotations

import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .backend import VectorBackend
from .embedding import HashingEmbedder
from .models import Chunk

BENCH_DOMAINS = (
    "coal_mine",
    "power_grid",
    "wind_power",
    "steel",
    "chemical",
    "maintenance",
)
_VOCAB = (
    "设备",
    "巡检",
    "温度",
    "压力",
    "振动",
    "轴承",
    "阀门",
    "泵体",
    "电机",
    "开关柜",
    "变压器",
    "风机",
    "齿轮箱",
    "高炉",
    "瓦斯",
    "煤尘",
    "转速",
    "流量",
    "报警",
    "阈值",
)


@dataclass(frozen=True)
class BenchmarkConfig:
    chunks: int = 1000
    queries: int = 100
    concurrency: int = 8
    top_k: int = 4
    batch_size: int = 128
    seed: int = 42
    domain_filter: bool = False

    def __post_init__(self) -> None:
        if self.chunks <= 0:
            raise ValueError("chunks must be positive")
        if self.queries <= 0:
            raise ValueError("queries must be positive")
        if self.concurrency <= 0:
            raise ValueError("concurrency must be positive")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (same definition as numpy's default)."""
    if not values:
        return 0.0
    if p <= 0:
        return min(values)
    if p >= 100:
        return max(values)
    ordered = sorted(values)
    rank = (p / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def _synthetic_text(index: int, rng: random.Random) -> str:
    words = [rng.choice(_VOCAB) for _ in range(12)]
    return f"合成基准文档 {index}：" + "、".join(words) + "。"


def run_benchmark(
    backend: VectorBackend,
    embedder: HashingEmbedder,
    config: BenchmarkConfig | None = None,
    cleanup: bool = True,
) -> dict[str, Any]:
    """Create a fresh benchmark collection, ingest, then measure queries."""
    cfg = config or BenchmarkConfig()
    if getattr(backend, "collection_name", "") == "industrial_kb":
        raise ValueError("benchmark refuses to use the production collection name 'industrial_kb'")

    rng = random.Random(cfg.seed)
    chunks: list[Chunk] = []
    for index in range(cfg.chunks):
        doc_id = f"bench_{index:06d}"
        domain = BENCH_DOMAINS[index % len(BENCH_DOMAINS)]
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}#000",
                doc_id=doc_id,
                seq=0,
                title=f"合成基准文档 {index}",
                source="benchmark",
                domain=domain,
                text=_synthetic_text(index, rng),
            )
        )
    query_texts = [_synthetic_text(cfg.chunks + index + 1, rng) for index in range(cfg.queries)]

    backend.clear()  # type: ignore[attr-defined]
    try:
        embed_start = time.perf_counter()
        write_start = 0.0
        write_seconds = 0.0
        for offset in range(0, len(chunks), cfg.batch_size):
            batch = chunks[offset : offset + cfg.batch_size]
            batch_start = time.perf_counter()
            vectors = embedder.embed_many([chunk.text for chunk in batch])
            if write_start == 0.0:
                embed_start = batch_start
            write_start = time.perf_counter()
            backend.upsert(batch, vectors)
            write_seconds += time.perf_counter() - write_start
        ingest_seconds = time.perf_counter() - embed_start
        embed_seconds = max(0.0, ingest_seconds - write_seconds)
        stored = backend.count()
        if stored != cfg.chunks:
            raise RuntimeError(
                f"benchmark ingestion count mismatch: expected {cfg.chunks}, got {stored}"
            )

        query_embed_start = time.perf_counter()
        query_vectors = embedder.embed_many(query_texts)
        query_embed_seconds = time.perf_counter() - query_embed_start

        def run_one(index: int) -> tuple[float, str | None]:
            filters = (
                {"domain": BENCH_DOMAINS[index % len(BENCH_DOMAINS)]}
                if cfg.domain_filter
                else None
            )
            start = time.perf_counter()
            try:
                backend.dense_search(
                    query_vectors[index % len(query_vectors)],
                    top_k=cfg.top_k,
                    filters=filters,
                )
                return (time.perf_counter() - start) * 1000.0, None
            except Exception as exc:  # noqa: BLE001 - benchmark reports error samples
                return (time.perf_counter() - start) * 1000.0, f"{type(exc).__name__}: {exc}"

        wall_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
            outcomes = list(pool.map(run_one, range(cfg.queries)))
        query_wall_seconds = time.perf_counter() - wall_start

        latencies = [latency for latency, _ in outcomes]
        errors = [error for _, error in outcomes if error]
        return {
            "config": {
                "chunks": cfg.chunks,
                "queries": cfg.queries,
                "concurrency": cfg.concurrency,
                "top_k": cfg.top_k,
                "batch_size": cfg.batch_size,
                "seed": cfg.seed,
                "domain_filter": cfg.domain_filter,
                "embed_dim": embedder.dim,
            },
            "ingest": {
                "chunks": stored,
                "total_seconds": round(ingest_seconds, 4),
                "embed_seconds": round(embed_seconds, 4),
                "write_seconds": round(write_seconds, 4),
                "chunks_per_second": round(stored / ingest_seconds, 2) if ingest_seconds else 0.0,
            },
            "query": {
                "total": cfg.queries,
                "errors": len(errors),
                "error_rate": len(errors) / cfg.queries,
                "wall_seconds": round(query_wall_seconds, 4),
                "qps": round(cfg.queries / query_wall_seconds, 2) if query_wall_seconds else 0.0,
                "query_embed_seconds": round(query_embed_seconds, 4),
                "latency_ms": {
                    "mean": round(sum(latencies) / len(latencies), 2),
                    "p50": round(percentile(latencies, 50), 2),
                    "p95": round(percentile(latencies, 95), 2),
                    "p99": round(percentile(latencies, 99), 2),
                    "max": round(max(latencies), 2),
                },
                "sample_errors": errors[:3],
            },
        }
    finally:
        if cleanup:
            backend.clear()  # type: ignore[attr-defined]