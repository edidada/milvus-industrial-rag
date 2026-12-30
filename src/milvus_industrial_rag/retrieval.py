"""Dense, lexical and hybrid (RRF) retrieval over a VectorBackend."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from .backend import VectorBackend
from .embedding import HashingEmbedder
from .models import SearchHit
from .rerank import Reranker

VALID_MODES = ("dense", "lexical", "hybrid")


@dataclass(frozen=True)
class RetrievalConfig:
    mode: str = "hybrid"
    top_k: int = 4
    candidate_k: int = 12
    rrf_k: int = 60

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"unsupported retrieval mode: {self.mode!r}")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be >= top_k")
        if self.rrf_k <= 0:
            raise ValueError("rrf_k must be positive")


def fuse_rrf(
    result_lists: Sequence[Sequence[SearchHit]],
    rrf_k: int = 60,
    limit: int = 4,
) -> list[SearchHit]:
    """Reciprocal Rank Fusion: score(d) = sum(1 / (rrf_k + rank_i(d)))."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    scores: dict[str, float] = {}
    hits: dict[str, SearchHit] = {}
    for results in result_lists:
        for rank, hit in enumerate(results, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            hits.setdefault(hit.chunk_id, hit)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [replace(hits[chunk_id], score=score) for chunk_id, score in ranked[:limit]]


class HybridRetriever:
    """Retrieval facade that keeps dense and lexical ranking decoupled."""

    def __init__(
        self,
        backend: VectorBackend,
        embedder: HashingEmbedder,
        config: RetrievalConfig | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.backend = backend
        self.embedder = embedder
        self.config = config or RetrievalConfig()
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: Mapping[str, str] | None = None,
        mode: str | None = None,
    ) -> list[SearchHit]:
        query = query.strip()
        limit = self.config.top_k if top_k is None else top_k
        if not query or limit <= 0:
            return []
        effective_mode = mode or self.config.mode
        if effective_mode not in VALID_MODES:
            raise ValueError(f"unsupported retrieval mode: {effective_mode!r}")
        self.backend.ensure_ready()
        candidates = max(self.config.candidate_k, limit)

        dense_hits: list[SearchHit] = []
        lexical_hits: list[SearchHit] = []
        if effective_mode in ("dense", "hybrid"):
            query_vector = self.embedder.embed(query)
            dense_hits = self.backend.dense_search(query_vector, candidates, filters)
        if effective_mode in ("lexical", "hybrid"):
            if self.backend.supports_lexical:
                lexical_hits = self.backend.lexical_search(query, candidates, filters)
            elif effective_mode == "lexical":
                raise RuntimeError("current backend does not support lexical search")

        if effective_mode == "dense":
            ranked = dense_hits
        elif effective_mode == "lexical":
            ranked = lexical_hits
        elif not lexical_hits:
            ranked = dense_hits
        else:
            ranked = fuse_rrf([dense_hits, lexical_hits], rrf_k=self.config.rrf_k, limit=candidates)
        if self.reranker is not None:
            return self.reranker.rerank(query, ranked, limit)
        return ranked[:limit]