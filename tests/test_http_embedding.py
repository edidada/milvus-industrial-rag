from __future__ import annotations

from typing import Any

import pytest

from milvus_industrial_rag.cli import _make_embedder, build_parser
from milvus_industrial_rag.embedding import HashingEmbedder
from milvus_industrial_rag.http_embedding import (
    EmbeddingError,
    EmbeddingHTTPError,
    EmbeddingTransportError,
    OpenAICompatibleEmbedder,
)


def _embedding_response(vectors: list[list[float]]) -> dict[str, Any]:
    return {
        "data": [
            {"object": "embedding", "index": index, "embedding": vector}
            for index, vector in enumerate(vectors)
        ]
    }


def test_http_embedder_batches_orders_and_normalizes() -> None:
    calls: list[dict[str, Any]] = []

    def fake_transport(url, headers, payload, timeout):
        calls.append(
            {
                "url": url,
                "headers": headers,
                "payload": payload,
                "timeout": timeout,
            }
        )
        # Return out of order and unnormalized to verify index ordering + L2 norm.
        vectors = {"甲": [3.0, 4.0], "乙": [0.0, 2.0], "丙": [1.0, 0.0]}
        inputs = payload["input"]
        return {
            "data": [
                {"object": "embedding", "index": index, "embedding": vectors[text]}
                for index, text in reversed(list(enumerate(inputs)))
            ]
        }

    embedder = OpenAICompatibleEmbedder(
        base_url="https://embed.example/v1/",
        model="bge-m3",
        dim=2,
        api_key="secret",
        timeout=7.0,
        batch_size=2,
        transport=fake_transport,
    )
    vectors = embedder.embed_many(["甲", "乙", "丙"])
    assert len(vectors) == 3
    assert vectors[0] == pytest.approx([0.6, 0.8])
    assert vectors[1] == pytest.approx([0.0, 1.0])
    assert vectors[2] == pytest.approx([1.0, 0.0])
    assert len(calls) == 2
    assert calls[0]["url"] == "https://embed.example/v1/embeddings"
    assert calls[0]["headers"]["Authorization"] == "Bearer secret"
    assert calls[0]["timeout"] == 7.0
    assert calls[0]["payload"] == {"model": "bge-m3", "input": ["甲", "乙"]}
    assert calls[1]["payload"]["input"] == ["丙"]
    assert embedder.embed_many([]) == []
    assert embedder.embed("甲") == pytest.approx([0.6, 0.8])


def test_http_embedder_accepts_embeddings_endpoint_suffix() -> None:
    captured: dict[str, Any] = {}

    def fake_transport(url, headers, payload, timeout):
        captured["url"] = url
        return _embedding_response([[1.0]])

    embedder = OpenAICompatibleEmbedder(
        base_url="https://embed.example/v1/embeddings",
        model="m",
        dim=1,
        transport=fake_transport,
    )
    assert embedder.endpoint == "https://embed.example/v1/embeddings"
    embedder.embed("文本")
    assert captured["url"] == "https://embed.example/v1/embeddings"


def test_http_embedder_retries_transient_errors_with_backoff() -> None:
    sleeps: list[float] = []
    attempts = {"count": 0}

    def flaky_transport(url, headers, payload, timeout):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise EmbeddingTransportError("timeout")
        return _embedding_response([[1.0, 0.0]])

    embedder = OpenAICompatibleEmbedder(
        base_url="https://embed.example/v1",
        model="m",
        dim=2,
        max_retries=1,
        backoff_base=0.25,
        transport=flaky_transport,
        sleep=sleeps.append,
    )
    assert embedder.embed("文本") == pytest.approx([1.0, 0.0])
    assert attempts["count"] == 2
    assert sleeps == [0.25]


def test_http_embedder_retries_429_and_5xx_but_not_401() -> None:
    for status, should_retry in ((429, True), (503, True), (401, False), (400, False)):
        calls = {"count": 0}
        sleeps: list[float] = []

        def transport(url, headers, payload, timeout, status=status, calls=calls):
            calls["count"] += 1
            if calls["count"] == 1:
                raise EmbeddingHTTPError(status, f"http {status}")
            return _embedding_response([[1.0]])

        embedder = OpenAICompatibleEmbedder(
            base_url="https://embed.example/v1",
            model="m",
            dim=1,
            max_retries=2,
            backoff_base=0.1,
            transport=transport,
            sleep=sleeps.append,
        )
        if should_retry:
            assert embedder.embed("文本") == pytest.approx([1.0])
            assert calls["count"] == 2
            assert sleeps == [0.1]
        else:
            with pytest.raises(EmbeddingHTTPError):
                embedder.embed("文本")
            assert calls["count"] == 1
            assert sleeps == []


@pytest.mark.parametrize(
    "response",
    [
        {},
        {"data": []},
        {"data": [{"index": 0, "embedding": [1.0]}]},
        {"data": [{"index": 0, "embedding": [1.0, 0.0]}, {"index": 0, "embedding": [0.0, 1.0]}]},
        {"data": [{"index": 0, "embedding": [1.0, "x"]}, {"index": 1, "embedding": [0.0, 1.0]}]},
        {"data": [{"index": 0, "embedding": [float("nan"), 0.0]}, {"index": 1, "embedding": [0.0, 1.0]}]},
        {"data": [{"index": 0, "embedding": [0.0, 0.0]}, {"index": 1, "embedding": [0.0, 1.0]}]},
        {"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}, {"index": 1, "embedding": [0.0, 1.0, 0.0]}]},
    ],
)
def test_http_embedder_rejects_malformed_responses(response) -> None:
    embedder = OpenAICompatibleEmbedder(
        base_url="https://embed.example/v1",
        model="m",
        dim=2,
        transport=lambda url, headers, payload, timeout: response,
    )
    with pytest.raises(EmbeddingError):
        embedder.embed_many(["甲", "乙"])


def test_http_embedder_can_disable_normalization() -> None:
    embedder = OpenAICompatibleEmbedder(
        base_url="https://embed.example/v1",
        model="m",
        dim=2,
        normalize=False,
        transport=lambda url, headers, payload, timeout: _embedding_response([[3.0, 4.0]]),
    )
    assert embedder.embed("文本") == [3.0, 4.0]


def test_http_embedder_validates_constructor() -> None:
    with pytest.raises(ValueError):
        OpenAICompatibleEmbedder(base_url="", model="m", dim=2)
    with pytest.raises(ValueError):
        OpenAICompatibleEmbedder(base_url="https://x", model="", dim=2)
    with pytest.raises(ValueError):
        OpenAICompatibleEmbedder(base_url="https://x", model="m", dim=0)
    with pytest.raises(ValueError):
        OpenAICompatibleEmbedder(base_url="https://x", model="m", dim=2, timeout=0)
    with pytest.raises(ValueError):
        OpenAICompatibleEmbedder(base_url="https://x", model="m", dim=2, batch_size=0)
    with pytest.raises(ValueError):
        OpenAICompatibleEmbedder(base_url="https://x", model="m", dim=2, max_retries=-1)
    with pytest.raises(ValueError):
        OpenAICompatibleEmbedder(base_url="https://x", model="m", dim=2, backoff_base=-0.1)


def test_cli_embedding_arguments_require_url_and_model_pair() -> None:
    parser = build_parser()
    args = parser.parse_args(["search", "瓦斯", "--embedding-model", "m"])
    with pytest.raises(ValueError, match="--embedding-base-url and --embedding-model"):
        _make_embedder(args)
    args = parser.parse_args(
        [
            "search",
            "瓦斯",
            "--embedding-base-url",
            "https://embed.example/v1",
            "--embedding-model",
            "m",
            "--embed-dim",
            "1024",
            "--embedding-batch-size",
            "16",
            "--embedding-retries",
            "1",
        ]
    )
    embedder = _make_embedder(args)
    assert isinstance(embedder, OpenAICompatibleEmbedder)
    assert embedder.dim == 1024
    assert embedder.batch_size == 16
    assert embedder.max_retries == 1
    fallback = _make_embedder(parser.parse_args(["search", "瓦斯"]))
    assert isinstance(fallback, HashingEmbedder)
    assert fallback.dim == 256