"""Vector backend protocol and filter validation.

The application uses ``MilvusBackend`` exclusively; retrieval and ingestion
depend only on this small protocol so they stay easy to test.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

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


class VectorBackend(Protocol):
    """Minimal contract required by ingestion and retrieval."""

    @property
    def supports_lexical(self) -> bool: ...

    def ensure_ready(self) -> None: ...

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> int: ...

    def chunk_ids_for_doc(self, doc_id: str) -> list[str]: ...

    def delete_by_ids(self, chunk_ids: Sequence[str]) -> int: ...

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