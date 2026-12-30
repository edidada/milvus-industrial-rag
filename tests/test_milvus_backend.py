from __future__ import annotations

import re
import sys
import types
from typing import Any

import pytest

from milvus_industrial_rag.backend import validate_filters
from milvus_industrial_rag.milvus_backend import (
    MilvusBackend,
    build_filter_expression,
)
from milvus_industrial_rag.models import Chunk

COLLECTION = "industrial_kb"


class FakeFunction:
    def __init__(
        self,
        name: str,
        function_type: str,
        input_field_names: list[str],
        output_field_names: list[str],
    ) -> None:
        self.name = name
        self.function_type = function_type
        self.input_field_names = input_field_names
        self.output_field_names = output_field_names


def _fake_pymilvus_module(client: FakeMilvusClient) -> types.ModuleType:
    module = types.ModuleType("pymilvus")

    def factory(**kwargs: Any) -> FakeMilvusClient:
        client.connect_kwargs = kwargs
        return client

    module.MilvusClient = factory  # type: ignore[attr-defined]
    module.Function = FakeFunction  # type: ignore[attr-defined]
    module.FunctionType = types.SimpleNamespace(BM25="BM25")  # type: ignore[attr-defined]
    return module


class FakeSchema:
    def __init__(self) -> None:
        self.fields: list[dict[str, Any]] = []
        self.functions: list[Any] = []

    def add_field(self, **kwargs: Any) -> None:
        self.fields.append(kwargs)

    def add_function(self, function: Any) -> None:
        self.functions.append(function)


class FakeIndexParams:
    def __init__(self) -> None:
        self.indexes: list[dict[str, Any]] = []

    def add_index(self, **kwargs: Any) -> None:
        self.indexes.append(kwargs)


class FakeMilvusClient:
    """Mimics the subset of pymilvus.MilvusClient used by MilvusBackend."""

    def __init__(self) -> None:
        self.collections: set[str] = set()
        self.schema_options: list[dict[str, Any]] = []
        self.created: list[dict[str, Any]] = []
        self.loaded: list[str] = []
        self.rows: dict[str, dict[str, dict[str, Any]]] = {}
        self.search_calls: list[dict[str, Any]] = []
        self.search_result: list[list[dict[str, Any]]] = []
        self.query_calls: list[tuple[str, str, list[str]]] = []
        self.deleted: list[tuple[str, str]] = []
        self.dropped: list[str] = []
        self.created_fields: dict[str, list[str]] = {}
        self.connect_kwargs: dict[str, Any] = {}
        self.legacy_fields = [
            "chunk_id",
            "doc_id",
            "title",
            "source",
            "domain",
            "seq",
            "text",
            "dense_vector",
        ]

    def has_collection(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_schema(self, **kwargs: Any) -> FakeSchema:
        self.schema_options.append(kwargs)
        return FakeSchema()

    def prepare_index_params(self) -> FakeIndexParams:
        return FakeIndexParams()

    def create_collection(
        self, collection_name: str, schema: Any, index_params: Any, **kwargs: Any
    ) -> None:
        self.collections.add(collection_name)
        self.created_fields[collection_name] = [field["field_name"] for field in schema.fields]
        self.created.append(
            {
                "name": collection_name,
                "schema": schema,
                "index_params": index_params,
                "options": kwargs,
            }
        )

    def describe_collection(self, collection_name: str) -> dict[str, Any]:
        names = self.created_fields.get(collection_name, self.legacy_fields)
        return {"fields": [{"name": name} for name in names]}

    def load_collection(self, collection_name: str) -> None:
        self.loaded.append(collection_name)

    def upsert(self, collection_name: str, data: list[dict[str, Any]]) -> dict[str, int]:
        bucket = self.rows.setdefault(collection_name, {})
        for row in data:
            bucket[row["chunk_id"]] = row
        return {"upsert_count": len(data)}

    def search(self, **kwargs: Any) -> list[list[dict[str, Any]]]:
        self.search_calls.append(kwargs)
        return self.search_result

    def query(
        self,
        collection_name: str,
        filter: str,
        output_fields: list[str],
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        self.query_calls.append((collection_name, filter, output_fields))
        bucket = self.rows.get(collection_name, {})
        if output_fields == ["chunk_id"]:
            match = re.search(r'doc_id == "([^"]+)"', filter)
            doc_id = match.group(1) if match else ""
            return [
                {"chunk_id": chunk_id}
                for chunk_id, row in bucket.items()
                if row.get("doc_id") == doc_id
            ]
        return [{"count(*)": len(bucket)}]

    def delete(self, collection_name: str, filter: str) -> dict[str, int]:
        self.deleted.append((collection_name, filter))
        bucket = self.rows.get(collection_name, {})
        ids = re.findall(r'"([^"]+)"', filter)
        for chunk_id in ids:
            bucket.pop(chunk_id, None)
        return {"delete_count": len(ids)}

    def drop_collection(self, collection_name: str) -> None:
        self.dropped.append(collection_name)
        self.collections.discard(collection_name)


def _make_backend(client: FakeMilvusClient, embed_dim: int = 4) -> MilvusBackend:
    return MilvusBackend(
        collection_name=COLLECTION,
        embed_dim=embed_dim,
        client=client,
        datatype_resolver=lambda dtype_name: f"DT_{dtype_name.upper()}",
    )


def _sample_chunk(chunk_id: str = "coal_1#000") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="coal_1",
        seq=0,
        title="瓦斯规程",
        source="规程",
        domain="coal_mine",
        text="当瓦斯浓度达到1.0%时，必须停止工作并撤出人员。",
    )


def test_ensure_ready_creates_collection_schema_and_loads_it() -> None:
    client = FakeMilvusClient()
    backend = _make_backend(client)
    backend.ensure_ready()
    assert len(client.created) == 1
    created = client.created[0]
    assert created["name"] == COLLECTION
    assert created["options"] == {"consistency_level": "Strong"}
    assert client.schema_options == [{"auto_id": False, "enable_dynamic_field": True}]
    fields = created["schema"].fields
    assert [field["field_name"] for field in fields] == [
        "chunk_id",
        "doc_id",
        "title",
        "source",
        "domain",
        "seq",
        "text",
        "dense_vector",
        "sparse_vector",
    ]
    primary = fields[0]
    assert primary["is_primary"] is True
    assert primary["datatype"] == "DT_VARCHAR"
    assert primary["max_length"] == 64
    text_field = fields[6]
    assert text_field["enable_analyzer"] is True
    assert text_field["analyzer_params"] == {"type": "chinese"}
    dense = fields[-2]
    assert dense["datatype"] == "DT_FLOAT_VECTOR"
    assert dense["dim"] == 4
    sparse = fields[-1]
    assert sparse["datatype"] == "DT_SPARSE_FLOAT_VECTOR"
    functions = created["schema"].functions
    assert len(functions) == 1
    assert functions[0].name == "bm25"
    assert list(functions[0].input_field_names) == ["text"]
    assert list(functions[0].output_field_names) == ["sparse_vector"]
    indexes = created["index_params"].indexes
    assert indexes == [
        {"field_name": "dense_vector", "index_type": "AUTOINDEX", "metric_type": "COSINE"},
        {
            "field_name": "sparse_vector",
            "index_type": "SPARSE_INVERTED_INDEX",
            "metric_type": "BM25",
        },
    ]
    assert client.loaded == [COLLECTION]
    assert backend.supports_lexical is True
    backend.ensure_ready()
    assert len(client.created) == 1
    assert client.loaded == [COLLECTION]


def test_ensure_ready_loads_existing_collection_without_recreating() -> None:
    client = FakeMilvusClient()
    client.collections.add(COLLECTION)
    backend = _make_backend(client)
    backend.ensure_ready()
    assert client.created == []
    assert client.schema_options == []
    assert client.loaded == [COLLECTION]
    assert backend.supports_lexical is False


def test_existing_collection_with_sparse_field_enables_lexical() -> None:
    client = FakeMilvusClient()
    client.collections.add(COLLECTION)
    client.created_fields[COLLECTION] = client.legacy_fields + ["sparse_vector"]
    backend = _make_backend(client)
    assert backend.supports_lexical is True
    assert client.created == []
    assert client.loaded == [COLLECTION]


def test_connection_passes_username_password_and_database(monkeypatch) -> None:
    client = FakeMilvusClient()
    monkeypatch.setitem(sys.modules, "pymilvus", _fake_pymilvus_module(client))

    backend = MilvusBackend(
        uri="http://localhost:19530",
        collection_name=COLLECTION,
        embed_dim=4,
        username="root",
        password="test-password",
        database="default",
        datatype_resolver=lambda dtype_name: f"DT_{dtype_name.upper()}",
    )
    backend.ensure_ready()
    assert client.connect_kwargs == {
        "uri": "http://localhost:19530",
        "user": "root",
        "password": "test-password",
        "db_name": "default",
    }
    assert client.created


def test_token_takes_precedence_over_password_auth(monkeypatch) -> None:
    client = FakeMilvusClient()
    monkeypatch.setitem(sys.modules, "pymilvus", _fake_pymilvus_module(client))

    backend = MilvusBackend(
        uri="http://localhost:19530",
        collection_name=COLLECTION,
        embed_dim=4,
        token="api-token",
        username="root",
        password="test-password",
        database="default",
        datatype_resolver=lambda dtype_name: f"DT_{dtype_name.upper()}",
    )
    backend.ensure_ready()
    assert client.connect_kwargs == {
        "uri": "http://localhost:19530",
        "token": "api-token",
        "db_name": "default",
    }


def test_constructor_validates_auth_and_arguments() -> None:
    with pytest.raises(ValueError, match="username and password"):
        MilvusBackend(username="root")
    with pytest.raises(ValueError, match="username and password"):
        MilvusBackend(password="secret")
    with pytest.raises(ValueError):
        MilvusBackend(collection_name="")
    with pytest.raises(ValueError):
        MilvusBackend(embed_dim=0)
    with pytest.raises(ValueError):
        MilvusBackend(uri="")


def test_upsert_rows_and_validation() -> None:
    client = FakeMilvusClient()
    backend = _make_backend(client)
    chunk = _sample_chunk()
    assert backend.upsert([], []) == 0
    assert client.created == []
    with pytest.raises(ValueError):
        backend.upsert([chunk], [])
    with pytest.raises(ValueError):
        backend.upsert([chunk], [[0.1, 0.2]])
    assert backend.upsert([chunk], [[0.1, 0.2, 0.3, 0.4]]) == 1
    row = client.rows[COLLECTION]["coal_1#000"]
    assert row["doc_id"] == "coal_1"
    assert row["text"].startswith("当瓦斯浓度")
    assert row["dense_vector"] == [0.1, 0.2, 0.3, 0.4]
    assert backend.count() == 1
    assert client.query_calls[-1] == (COLLECTION, "", ["count(*)"])


def test_dense_search_builds_milvus_request_and_maps_hits() -> None:
    client = FakeMilvusClient()
    client.collections.add(COLLECTION)
    client.search_result = [
        [
            {
                "id": "coal_1#000",
                "distance": 0.91,
                "entity": {
                    "chunk_id": "coal_1#000",
                    "doc_id": "coal_1",
                    "title": "瓦斯规程",
                    "source": "规程",
                    "domain": "coal_mine",
                    "text": "必须撤出人员",
                },
            },
            {"id": "coal_1#001", "distance": 0.5, "entity": {}},
        ]
    ]
    backend = _make_backend(client)
    hits = backend.dense_search([0.1, 0.2, 0.3, 0.4], top_k=2, filters={"domain": "coal_mine"})
    assert len(hits) == 2
    assert hits[0].chunk_id == "coal_1#000"
    assert hits[0].title == "瓦斯规程"
    assert hits[0].score == pytest.approx(0.91)
    assert hits[1].chunk_id == "coal_1#001"
    call = client.search_calls[0]
    assert call["collection_name"] == COLLECTION
    assert call["anns_field"] == "dense_vector"
    assert call["limit"] == 2
    assert call["filter"] == 'domain == "coal_mine"'
    assert call["data"] == [[0.1, 0.2, 0.3, 0.4]]
    assert call["search_params"] == {"metric_type": "COSINE"}
    assert call["consistency_level"] == "Strong"
    assert "text" in call["output_fields"]


def test_lexical_search_builds_bm25_request_and_maps_hits() -> None:
    client = FakeMilvusClient()
    client.collections.add(COLLECTION)
    client.created_fields[COLLECTION] = client.legacy_fields + ["sparse_vector"]
    client.search_result = [
        [
            {
                "id": "coal_1#000",
                "distance": 2.5,
                "entity": {
                    "chunk_id": "coal_1#000",
                    "doc_id": "coal_1",
                    "title": "瓦斯规程",
                    "source": "规程",
                    "domain": "coal_mine",
                    "text": "必须撤出人员",
                },
            }
        ]
    ]
    backend = _make_backend(client)
    hits = backend.lexical_search("瓦斯浓度超限撤出人员", top_k=2, filters={"domain": "coal_mine"})
    assert len(hits) == 1
    assert hits[0].doc_id == "coal_1"
    assert hits[0].score == pytest.approx(2.5)
    call = client.search_calls[0]
    assert call["collection_name"] == COLLECTION
    assert call["anns_field"] == "sparse_vector"
    assert call["data"] == ["瓦斯浓度超限撤出人员"]
    assert call["limit"] == 2
    assert call["filter"] == 'domain == "coal_mine"'
    assert call["search_params"] == {"metric_type": "BM25"}
    assert call["consistency_level"] == "Strong"
    assert backend.lexical_search("瓦斯", top_k=0) == []
    assert backend.lexical_search("   ", top_k=2) == []


def test_legacy_collection_rejects_lexical_search() -> None:
    client = FakeMilvusClient()
    client.collections.add(COLLECTION)
    backend = _make_backend(client)
    assert backend.supports_lexical is False
    with pytest.raises(NotImplementedError, match="no sparse_vector BM25 field"):
        backend.lexical_search("瓦斯", top_k=2)


def test_dense_search_without_filter_and_argument_validation() -> None:
    client = FakeMilvusClient()
    client.collections.add(COLLECTION)
    backend = _make_backend(client)
    assert backend.dense_search([0.0, 0.0, 0.0, 0.0], top_k=0) == []
    assert client.search_calls == []
    assert backend.dense_search([0.0, 0.0, 0.0, 0.0], top_k=1) == []
    assert "filter" not in client.search_calls[0]
    with pytest.raises(ValueError):
        backend.dense_search([0.0, 0.0], top_k=1)
    with pytest.raises(ValueError):
        backend.dense_search([0.0, 0.0, 0.0, 0.0], top_k=1, filters={"unknown": "x"})


def test_build_filter_expression_is_sorted_and_injection_safe() -> None:
    assert build_filter_expression(None) == ""
    assert build_filter_expression({}) == ""
    expression = build_filter_expression({"source": "规程", "domain": "coal_mine"})
    assert expression == 'domain == "coal_mine" and source == "规程"'
    for bad in ('a"b', "a\\b", "a\nb"):
        with pytest.raises(ValueError):
            build_filter_expression({"domain": bad})
    with pytest.raises(ValueError):
        build_filter_expression({"domain": ""})
    with pytest.raises(ValueError):
        build_filter_expression({"unknown": "x"})
    assert validate_filters({"doc_id": "coal_1"}) == {"doc_id": "coal_1"}


def test_clear_drops_collection_and_allows_recreation() -> None:
    client = FakeMilvusClient()
    backend = _make_backend(client)
    backend.ensure_ready()
    backend.clear()
    assert client.dropped == [COLLECTION]
    assert backend.ensure_ready() is None
    assert len(client.created) == 2


def test_chunk_ids_for_doc_and_delete_by_ids() -> None:
    client = FakeMilvusClient()
    backend = _make_backend(client)
    chunk = Chunk("doc_1#000", "doc_1", 0, "t", "s", "g", "text")
    chunk2 = Chunk("doc_1#001", "doc_1", 1, "t", "s", "g", "text")
    other = Chunk("doc_2#000", "doc_2", 0, "t", "s", "g", "text")
    backend.upsert(
        [chunk, chunk2, other],
        [[0.1, 0.2, 0.3, 0.4]] * 3,
    )
    assert sorted(backend.chunk_ids_for_doc("doc_1")) == ["doc_1#000", "doc_1#001"]
    assert backend.chunk_ids_for_doc("missing") == []
    assert backend.delete_by_ids([]) == 0
    assert backend.delete_by_ids(["doc_1#001"]) == 1
    assert client.deleted[-1] == (COLLECTION, 'chunk_id in ["doc_1#001"]')
    assert backend.chunk_ids_for_doc("doc_1") == ["doc_1#000"]
    with pytest.raises(ValueError):
        backend.chunk_ids_for_doc("")
    with pytest.raises(ValueError):
        backend.delete_by_ids(['bad"id'])


def test_missing_pymilvus_raises_helpful_error(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "pymilvus", None)
    backend = MilvusBackend(collection_name=COLLECTION, embed_dim=4)
    with pytest.raises(RuntimeError, match="pymilvus is not installed"):
        backend.ensure_ready()