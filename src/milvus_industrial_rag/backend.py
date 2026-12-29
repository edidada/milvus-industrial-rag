"""Vector backend protocol and an offline in-memory implementation."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Protocol

from .embedding import tokenize
from .models import Chunk, SearchHit
from .schema import ALLOWED_FILTER_FIELDS


def validate_filters(filters: Mapping[str, str] | None) -> dict[str, str]:
    """Validate and copy filter constraints (only scalar fields are filterable)."""
    if not filters:
        return {}
    validated: dict[str, str] = {}
    for key, value in filters.items():
        if key not in ALLOWED_FILTER_FIELDS:
            raise ValueError(f"unsupported filter field: {key!r}")
        if not isinstance(value, str) or not value:
            raise ValueError(f"filter value for {key!r} must be a non-empty string")
        validated[key] = value
    return validated


def _matches(chunk: Chunk, filters: Mapping[str, str]) -> bool:
    return all(getattr(chunk, key) == expected for key, expected in filters.items())


def _hit(chunk: Chunk, score: float) -> SearchHit:
    return SearchHit(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        title=chunk.title,
        source=chunk.source,
        domain=chunk.domain,
        text=chunk.text,
        score=score,
    )


class VectorBackend(Protocol):
    """Minimal contract required by ingestion and retrieval."""

    @property
    def supports_lexical(self) -> bool: ...

    def ensure_ready(self) -> None: ...

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> int: ...

    def count(self) -> int: ...

    def dense_search(
        self,
        query_vector: Sequence[float],
        top_k: int,
        filters: Mapping[str, str] | None = None,
    ) -> list[SearchHit]: ...

    def lexical_search(
        self,
        query: str,
        top_k: int,
        filters: Mapping[str, str] | None = None,
    ) -> list[SearchHit]: ...

    def clear(self) -> None: ...


class InMemoryBackend:
    """Offline backend: cosine dense search + BM25 lexical search, no server needed."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, list[float]] = {}
        self._term_freqs: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}
        self._doc_freq: Counter[str] = Counter()

    @property
    def supports_lexical(self) -> bool:
        return True

    def ensure_ready(self) -> None:
        return None

    def _remove_lexical(self, chunk_id: str) -> None:
        terms = self._term_freqs.pop(chunk_id, None)
        self._doc_lengths.pop(chunk_id, None)
        if terms is None:
            return
        for term in terms:
            self._doc_freq[term] -= 1
            if self._doc_freq[term] <= 0:
                del self._doc_freq[term]

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        for chunk, vector in zip(chunks, embeddings):
            if len(vector) == 0:
                raise ValueError(f"empty embedding for chunk {chunk.chunk_id!r}")
            if self._vectors:
                existing_dim = len(next(iter(self._vectors.values())))
                if len(vector) != existing_dim:
                    raise ValueError(
                        f"embedding dim mismatch for chunk {chunk.chunk_id!r}: "
                        f"expected {existing_dim}, got {len(vector)}"
                    )
            if chunk.chunk_id in self._chunks:
                self._remove_lexical(chunk.chunk_id)
            self._chunks[chunk.chunk_id] = chunk
            self._vectors[chunk.chunk_id] = [float(v) for v in vector]
            tokens = tokenize(chunk.text)
            terms = Counter(tokens)
            self._term_freqs[chunk.chunk_id] = terms
            self._doc_lengths[chunk.chunk_id] = len(tokens)
            for term in terms:
                self._doc_freq[term] += 1
        return len(chunks)

    def count(self) -> int:
        return len(self._chunks)

    def dense_search(
        self,
        query_vector: Sequence[float],
        top_k: int,
        filters: Mapping[str, str] | None = None,
    ) -> list[SearchHit]:
        validated = validate_filters(filters)
        if top_k <= 0 or not self._chunks:
            return []
        query = list(query_vector)
        scored: list[tuple[float, Chunk]] = []
        for chunk_id in sorted(self._chunks):
            chunk = self._chunks[chunk_id]
            if not _matches(chunk, validated):
                continue
            vector = self._vectors[chunk_id]
            if len(vector) != len(query):
                raise ValueError(
                    f"query dim {len(query)} does not match vector dim {len(vector)}"
                )
            score = sum(a * b for a, b in zip(vector, query))
            scored.append((score, chunk))
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [_hit(chunk, score) for score, chunk in scored[:top_k]]

    def lexical_search(
        self,
        query: str,
        top_k: int,
        filters: Mapping[str, str] | None = None,
    ) -> list[SearchHit]:
        validated = validate_filters(filters)
        query_terms = Counter(tokenize(query))
        if not query_terms or top_k <= 0 or not self._chunks:
            return []
        total_docs = len(self._chunks)
        avgdl = sum(self._doc_lengths.values()) / total_docs or 1.0
        k1, b = 1.5, 0.75
        scored: list[tuple[float, Chunk]] = []
        for chunk_id in sorted(self._chunks):
            chunk = self._chunks[chunk_id]
            if not _matches(chunk, validated):
                continue
            terms = self._term_freqs[chunk_id]
            doc_len = self._doc_lengths[chunk_id]
            score = 0.0
            for term, query_tf in query_terms.items():
                tf = terms.get(term, 0)
                if tf == 0:
                    continue
                df = self._doc_freq.get(term, 0)
                idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * doc_len / avgdl)
                score += query_tf * idf * (tf * (k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((score, chunk))
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [_hit(chunk, score) for score, chunk in scored[:top_k]]

    def clear(self) -> None:
        self._chunks.clear()
        self._vectors.clear()
        self._term_freqs.clear()
        self._doc_lengths.clear()
        self._doc_freq.clear()