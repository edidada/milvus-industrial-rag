"""Milvus-backed vector store using pymilvus ``MilvusClient``.

Only this module needs pymilvus (optional extra ``milvus`` for a Milvus
standalone server, or ``milvus-lite`` for the embedded Milvus engine used by
tests and CI). No in-memory backend is involved.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .models import Chunk, SearchHit
from .schema import (
    ALLOWED_FILTER_FIELDS,
    DTYPE_FLOAT_VECTOR,
    DTYPE_INT64,
    DTYPE_SPARSE_FLOAT_VECTOR,
    DTYPE_VARCHAR,
    collection_fields,
)

_QUOTE_UNSAFE_CHARS = ('"', "\\", "\n", "\r")


def _quote_filter_value(value: str) -> str:
    if any(char in value for char in _QUOTE_UNSAFE_CHARS):
        raise ValueError(f"unsupported character in filter value: {value!r}")
    return f'"{value}"'


def build_filter_expression(filters: Mapping[str, str] | None) -> str:
    """Translate validated filters into a Milvus boolean expression.

    Only ``doc_id``/``domain``/``source`` equality clauses are emitted, in
    sorted field order, so the expression is deterministic and injection-safe.
    """
    if not filters:
        return ""
    clauses: list[str] = []
    for key in sorted(filters):
        if key not in ALLOWED_FILTER_FIELDS:
            raise ValueError(f"unsupported filter field: {key!r}")
        value = filters[key]
        if not isinstance(value, str) or not value:
            raise ValueError(f"filter value for {key!r} must be a non-empty string")
        clauses.append(f"{key} == {_quote_filter_value(value)}")
    return " and ".join(clauses)


def _milvus_datatype(dtype_name: str) -> Any:
    try:
        from pymilvus import DataType
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise RuntimeError(
            "pymilvus is not installed; install the Milvus extra: "
            "poetry install --extras milvus"
        ) from exc
    mapping = {
        DTYPE_VARCHAR: DataType.VARCHAR,
        DTYPE_INT64: DataType.INT64,
        DTYPE_FLOAT_VECTOR: DataType.FLOAT_VECTOR,
        DTYPE_SPARSE_FLOAT_VECTOR: DataType.SPARSE_FLOAT_VECTOR,
    }
    if dtype_name not in mapping:
        raise ValueError(f"unsupported Milvus field dtype: {dtype_name!r}")
    return mapping[dtype_name]


class MilvusBackend:
    """Milvus dense-vector backend with scalar metadata filtering."""

    def __init__(
        self,
        uri: str = "http://localhost:19530",
        collection_name: str = "industrial_kb",
        embed_dim: int = 256,
        token: str | None = None,
        username: str | None = None,
        password: str | None = None,
        database: str = "default",
        analyzer_type: str | None = None,
        client: Any | None = None,
        datatype_resolver: Callable[[str], Any] | None = None,
    ) -> None:
        if not uri:
            raise ValueError("uri must not be empty")
        if not collection_name:
            raise ValueError("collection_name must not be empty")
        if embed_dim <= 0:
            raise ValueError("embed_dim must be positive")
        self.uri = uri
        self.collection_name = collection_name
        self.embed_dim = embed_dim
        self.token = token or None
        self._username = username or ""
        self._password = password or ""
        if bool(self._username) != bool(self._password):
            raise ValueError("username and password must be provided together")
        self.database = database or ""
        self.analyzer_type = (analyzer_type or "").strip() or None
        self._client = client
        self._datatype_resolver = datatype_resolver or _milvus_datatype
        self._ready = False
        self._lexical_enabled = False

    def _effective_analyzer_type(self) -> str:
        if self.analyzer_type:
            return self.analyzer_type
        # Milvus standalone 3.x accepts the "chinese" analyzer name, while
        # Milvus Lite exposes the same Chinese analyzer as "jieba".
        return "jieba" if "://" not in self.uri else "chinese"

    @property
    def supports_lexical(self) -> bool:
        if not self._ready:
            self.ensure_ready()
        return self._lexical_enabled

    def _connection_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"uri": self.uri}
        if self.token:
            kwargs["token"] = self.token
        elif self._username:
            kwargs["user"] = self._username
            kwargs["password"] = self._password
        if self.database:
            kwargs["db_name"] = self.database
        return kwargs

    def _connection(self) -> Any:
        if self._client is None:
            try:
                from pymilvus import MilvusClient
            except ImportError as exc:
                raise RuntimeError(
                    "pymilvus is not installed; install the Milvus extra: "
                    "poetry install --extras milvus"
                ) from exc
            self._client = MilvusClient(**self._connection_kwargs())
        return self._client

    def ensure_ready(self) -> None:
        if self._ready:
            return
        client = self._connection()
        if not client.has_collection(self.collection_name):
            schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
            for spec in collection_fields(self.embed_dim):
                field_kwargs: dict[str, Any] = {
                    "field_name": spec.name,
                    "datatype": self._datatype_resolver(spec.dtype),
                }
                if spec.is_primary:
                    field_kwargs["is_primary"] = True
                if spec.max_length is not None:
                    field_kwargs["max_length"] = spec.max_length
                if spec.dim is not None:
                    field_kwargs["dim"] = spec.dim
                if spec.name == "text":
                    field_kwargs["enable_analyzer"] = True
                    field_kwargs["analyzer_params"] = {"type": self._effective_analyzer_type()}
                schema.add_field(**field_kwargs)
            try:
                from pymilvus import Function, FunctionType
            except ImportError as exc:  # pragma: no cover - pymilvus checked above
                raise RuntimeError("pymilvus is required for BM25 schema functions") from exc
            schema.add_function(
                Function(
                    name="bm25",
                    function_type=FunctionType.BM25,
                    input_field_names=["text"],
                    output_field_names=["sparse_vector"],
                )
            )
            index_params = client.prepare_index_params()
            index_params.add_index(
                field_name="dense_vector",
                index_type="AUTOINDEX",
                metric_type="COSINE",
            )
            index_params.add_index(
                field_name="sparse_vector",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="BM25",
            )
            client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params,
                consistency_level="Strong",
            )
            self._lexical_enabled = True
        else:
            description = client.describe_collection(self.collection_name)
            fields = description.get("fields", []) if isinstance(description, dict) else []
            field_names = {
                str(field.get("name")) for field in fields if isinstance(field, dict)
            }
            # Legacy collections created before BM25 support only have dense_vector;
            # they keep working with dense retrieval until rebuilt/re-ingested.
            self._lexical_enabled = "sparse_vector" in field_names
        # Collections may be released after a Milvus restart or between
        # processes (Milvus Lite opens a fresh connection per CLI invocation).
        client.load_collection(collection_name=self.collection_name)
        self._ready = True

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return 0
        self.ensure_ready()
        client = self._connection()
        rows: list[dict[str, Any]] = []
        for chunk, vector in zip(chunks, embeddings):
            if len(vector) != self.embed_dim:
                raise ValueError(
                    f"embedding dim mismatch for chunk {chunk.chunk_id!r}: "
                    f"expected {self.embed_dim}, got {len(vector)}"
                )
            rows.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "source": chunk.source,
                    "domain": chunk.domain,
                    "seq": chunk.seq,
                    "text": chunk.text,
                    "dense_vector": [float(v) for v in vector],
                }
            )
        client.upsert(collection_name=self.collection_name, data=rows)
        return len(rows)

    def chunk_ids_for_doc(self, doc_id: str) -> list[str]:
        """Return all stored chunk ids belonging to ``doc_id``."""
        if not doc_id:
            raise ValueError("doc_id must not be empty")
        self.ensure_ready()
        client = self._connection()
        rows = client.query(
            collection_name=self.collection_name,
            filter=f"doc_id == {_quote_filter_value(doc_id)}",
            output_fields=["chunk_id"],
            limit=16384,
            consistency_level="Strong",
        )
        return [str(row["chunk_id"]) for row in rows if row.get("chunk_id")]

    def delete_by_ids(self, chunk_ids: Sequence[str]) -> int:
        """Delete chunks by primary key; returns the number requested."""
        ids = [chunk_id for chunk_id in chunk_ids if chunk_id]
        if not ids:
            return 0
        self.ensure_ready()
        client = self._connection()
        quoted = ", ".join(_quote_filter_value(chunk_id) for chunk_id in ids)
        client.delete(
            collection_name=self.collection_name,
            filter=f"chunk_id in [{quoted}]",
        )
        return len(ids)

    def count(self) -> int:
        self.ensure_ready()
        client = self._connection()
        rows = client.query(
            collection_name=self.collection_name,
            filter="",
            output_fields=["count(*)"],
            consistency_level="Strong",
        )
        if not rows:
            return 0
        return int(rows[0].get("count(*)", 0))

    def dense_search(
        self,
        query_vector: Sequence[float],
        top_k: int,
        filters: Mapping[str, str] | None = None,
    ) -> list[SearchHit]:
        if top_k <= 0:
            return []
        if len(query_vector) != self.embed_dim:
            raise ValueError(
                f"query dim {len(query_vector)} does not match embed_dim {self.embed_dim}"
            )
        self.ensure_ready()
        client = self._connection()
        expression = build_filter_expression(filters)
        search_kwargs: dict[str, Any] = {
            "collection_name": self.collection_name,
            "data": [[float(v) for v in query_vector]],
            "anns_field": "dense_vector",
            "limit": top_k,
            "output_fields": ["chunk_id", "doc_id", "title", "source", "domain", "text"],
            "search_params": {"metric_type": "COSINE"},
            "consistency_level": "Strong",
        }
        if expression:
            search_kwargs["filter"] = expression
        raw_results = client.search(**search_kwargs)
        rows = raw_results[0] if raw_results else []
        hits: list[SearchHit] = []
        for row in rows:
            entity = row.get("entity") if isinstance(row.get("entity"), dict) else {}
            chunk_id = str(entity.get("chunk_id") or row.get("id") or "")
            if not chunk_id:
                continue
            hits.append(
                SearchHit(
                    chunk_id=chunk_id,
                    doc_id=str(entity.get("doc_id", "")),
                    title=str(entity.get("title", "")),
                    source=str(entity.get("source", "")),
                    domain=str(entity.get("domain", "")),
                    text=str(entity.get("text", "")),
                    score=float(row.get("distance", 0.0)),
                )
            )
        return hits

    def lexical_search(
        self,
        query: str,
        top_k: int,
        filters: Mapping[str, str] | None = None,
    ) -> list[SearchHit]:
        if top_k <= 0 or not query.strip():
            return []
        self.ensure_ready()
        if not self._lexical_enabled:
            raise NotImplementedError(
                "collection has no sparse_vector BM25 field; rebuild/ingest into a new "
                "collection to enable lexical search"
            )
        client = self._connection()
        expression = build_filter_expression(filters)
        search_kwargs: dict[str, Any] = {
            "collection_name": self.collection_name,
            "data": [query],
            "anns_field": "sparse_vector",
            "limit": top_k,
            "output_fields": ["chunk_id", "doc_id", "title", "source", "domain", "text"],
            "search_params": {"metric_type": "BM25"},
            "consistency_level": "Strong",
        }
        if expression:
            search_kwargs["filter"] = expression
        raw_results = client.search(**search_kwargs)
        rows = raw_results[0] if raw_results else []
        hits: list[SearchHit] = []
        for row in rows:
            entity = row.get("entity") if isinstance(row.get("entity"), dict) else {}
            chunk_id = str(entity.get("chunk_id") or row.get("id") or "")
            if not chunk_id:
                continue
            hits.append(
                SearchHit(
                    chunk_id=chunk_id,
                    doc_id=str(entity.get("doc_id", "")),
                    title=str(entity.get("title", "")),
                    source=str(entity.get("source", "")),
                    domain=str(entity.get("domain", "")),
                    text=str(entity.get("text", "")),
                    score=float(row.get("distance", 0.0)),
                )
            )
        return hits

    def clear(self) -> None:
        client = self._connection()
        if client.has_collection(self.collection_name):
            client.drop_collection(self.collection_name)
        self._ready = False
        self._lexical_enabled = False