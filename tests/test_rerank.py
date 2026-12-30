from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from milvus_industrial_rag.cli import _make_reranker, build_parser
from milvus_industrial_rag.models import SearchHit
from milvus_industrial_rag.rerank import HTTPReranker
from milvus_industrial_rag.retrieval import HybridRetriever, RetrievalConfig


def _hit(chunk_id: str, text: str = "内容", score: float = 1.0) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("#")[0],
        title="标题",
        source="来源",
        domain="general",
        text=text,
        score=score,
    )


def test_http_reranker_sends_request_and_reorders_hits() -> None:
    captured: dict[str, Any] = {}

    def fake_transport(url, headers, payload, timeout):
        captured.update(url=url, headers=headers, payload=payload, timeout=timeout)
        return {
            "results": [
                {"index": 2, "relevance_score": 0.95},
                {"index": 0, "relevance_score": 0.40},
            ]
        }

    hits = [_hit("a#000", "甲", 0.8), _hit("b#000", "乙", 0.7), _hit("c#000", "丙", 0.6)]
    reranker = HTTPReranker(
        base_url="https://rerank.example/v1/",
        model="bge-reranker",
        api_key="secret",
        timeout=9.0,
        transport=fake_transport,
    )
    ranked = reranker.rerank("查询", hits, top_k=2)
    assert [hit.chunk_id for hit in ranked] == ["c#000", "a#000"]
    assert [hit.score for hit in ranked] == [0.95, 0.40]
    assert captured["url"] == "https://rerank.example/v1/rerank"
    assert captured["headers"]["Authorization"] == "Bearer secret"
    assert captured["timeout"] == 9.0
    assert captured["payload"] == {
        "model": "bge-reranker",
        "query": "查询",
        "documents": ["甲", "乙", "丙"],
        "top_n": 2,
    }
    assert reranker.rerank("查询", [], top_k=2) == []
    with pytest.raises(ValueError):
        reranker.rerank("查询", hits, top_k=0)


def test_http_reranker_accepts_endpoint_with_rerank_suffix() -> None:
    captured: dict[str, Any] = {}

    def fake_transport(url, headers, payload, timeout):
        captured["url"] = url
        return {"results": [{"index": 0, "relevance_score": 1.0}]}

    reranker = HTTPReranker(
        base_url="https://rerank.example/v1/rerank",
        model="m",
        transport=fake_transport,
    )
    assert reranker.endpoint == "https://rerank.example/v1/rerank"
    reranker.rerank("q", [_hit("a#000")], top_k=1)
    assert captured["url"] == "https://rerank.example/v1/rerank"


def test_http_reranker_fail_open_and_strict_modes() -> None:
    def failing_transport(url, headers, payload, timeout):
        raise RuntimeError("boom")

    hits = [_hit("a#000", score=0.8), _hit("b#000", score=0.7)]
    fail_open = HTTPReranker(
        base_url="https://rerank.example/v1",
        model="m",
        transport=failing_transport,
        fail_open=True,
    )
    fallback = fail_open.rerank("q", hits, top_k=1)
    assert [hit.chunk_id for hit in fallback] == ["a#000"]
    strict = HTTPReranker(
        base_url="https://rerank.example/v1",
        model="m",
        transport=failing_transport,
        fail_open=False,
    )
    with pytest.raises(RuntimeError, match="boom"):
        strict.rerank("q", hits, top_k=1)


@pytest.mark.parametrize(
    "response",
    [
        {},
        {"results": []},
        {"results": [{"index": 5, "relevance_score": 0.5}]},
        {"results": [{"index": 0, "relevance_score": "high"}]},
        {"results": [{"index": 0, "relevance_score": 0.5}, {"index": 0, "relevance_score": 0.4}]},
    ],
)
def test_http_reranker_rejects_malformed_response(response) -> None:
    reranker = HTTPReranker(
        base_url="https://rerank.example/v1",
        model="m",
        fail_open=False,
        transport=lambda url, headers, payload, timeout: response,
    )
    with pytest.raises(RuntimeError):
        reranker.rerank("q", [_hit("a#000"), _hit("b#000")], top_k=2)


def test_http_reranker_validates_constructor() -> None:
    with pytest.raises(ValueError):
        HTTPReranker(base_url="", model="m")
    with pytest.raises(ValueError):
        HTTPReranker(base_url="https://x", model="")
    with pytest.raises(ValueError):
        HTTPReranker(base_url="https://x", model="m", timeout=0)


def test_hybrid_retriever_applies_reranker(populated_backend) -> None:
    backend, embedder = populated_backend
    seen: list[tuple[str, list[str], int]] = []

    class ReversingReranker:
        def rerank(self, query, hits, top_k):
            seen.append((query, [hit.chunk_id for hit in hits], top_k))
            return [replace(hit, score=0.99) for hit in list(hits)[::-1][:top_k]]

    retriever = HybridRetriever(
        backend,
        embedder,
        RetrievalConfig(mode="hybrid", top_k=2, candidate_k=4),
        reranker=ReversingReranker(),
    )
    hits = retriever.retrieve("主变压器油温", filters={"domain": "power_grid"})
    assert hits
    assert len(hits) <= 2
    assert seen
    assert seen[0][2] == 2
    assert len(seen[0][1]) <= 4
    assert [hit.chunk_id for hit in hits] == list(reversed(seen[0][1]))[:2]
    assert all(hit.score == 0.99 for hit in hits)


def test_cli_rerank_arguments_require_url_and_model_pair() -> None:
    parser = build_parser()
    args = parser.parse_args(["search", "瓦斯", "--rerank-model", "m"])
    with pytest.raises(ValueError, match="--rerank-base-url and --rerank-model"):
        _make_reranker(args)
    args = parser.parse_args(
        ["search", "瓦斯", "--rerank-base-url", "https://r.example/v1", "--rerank-model", "m"]
    )
    reranker = _make_reranker(args)
    assert reranker is not None
    assert reranker.fail_open is True
    args = parser.parse_args(
        [
            "search",
            "瓦斯",
            "--rerank-base-url",
            "https://r.example/v1",
            "--rerank-model",
            "m",
            "--rerank-strict",
        ]
    )
    reranker = _make_reranker(args)
    assert reranker is not None
    assert reranker.fail_open is False