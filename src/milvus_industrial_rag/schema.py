"""Collection schema description shared by the real and fake Milvus backends."""

from __future__ import annotations

from dataclasses import dataclass

# Scalar fields allowed in metadata filters; sorted for deterministic expressions.
ALLOWED_FILTER_FIELDS: tuple[str, ...] = ("doc_id", "domain", "source")

# Backend dtype names mapped to pymilvus ``DataType`` members in milvus_backend.
DTYPE_VARCHAR = "varchar"
DTYPE_INT64 = "int64"
DTYPE_FLOAT_VECTOR = "float_vector"
DTYPE_SPARSE_FLOAT_VECTOR = "sparse_float_vector"

MAX_TEXT_LENGTH = 65535


@dataclass(frozen=True)
class FieldSpec:
    name: str
    dtype: str
    is_primary: bool = False
    max_length: int | None = None
    dim: int | None = None


def collection_fields(dim: int) -> tuple[FieldSpec, ...]:
    """Return the Milvus collection fields for industrial knowledge chunks."""
    if dim <= 0:
        raise ValueError("embedding dim must be positive")
    return (
        FieldSpec("chunk_id", DTYPE_VARCHAR, is_primary=True, max_length=64),
        FieldSpec("doc_id", DTYPE_VARCHAR, max_length=64),
        FieldSpec("title", DTYPE_VARCHAR, max_length=512),
        FieldSpec("source", DTYPE_VARCHAR, max_length=128),
        FieldSpec("domain", DTYPE_VARCHAR, max_length=128),
        FieldSpec("seq", DTYPE_INT64),
        FieldSpec("text", DTYPE_VARCHAR, max_length=MAX_TEXT_LENGTH),
        FieldSpec("dense_vector", DTYPE_FLOAT_VECTOR, dim=dim),
        FieldSpec("sparse_vector", DTYPE_SPARSE_FLOAT_VECTOR),
    )