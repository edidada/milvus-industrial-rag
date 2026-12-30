"""OpenAI-compatible HTTP embedding adapter for production deployments."""

from __future__ import annotations

import json
import logging
import math
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

logger = logging.getLogger(__name__)

Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class EmbeddingError(RuntimeError):
    """Base error raised by the HTTP embedding adapter."""


class EmbeddingHTTPError(EmbeddingError):
    """HTTP non-2xx response with status code for retry classification."""

    def __init__(self, status: int, message: str) -> None:
        self.status = status
        super().__init__(message)


class EmbeddingTransportError(EmbeddingError):
    """Network/timeout error before receiving an HTTP response."""


def _post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        raise EmbeddingHTTPError(exc.code, f"embedding HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise EmbeddingTransportError(f"embedding request failed: {reason}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise EmbeddingError("embedding response is not valid JSON") from exc
    if not isinstance(data, dict):
        raise EmbeddingError("embedding response must be a JSON object")
    return data


class OpenAICompatibleEmbedder:
    """Call ``POST {base_url}/embeddings`` with batching, retry and validation.

    Responses must contain ``data[].embedding`` vectors whose length equals
    ``dim``. Vectors are validated as finite numeric lists and optionally
    L2-normalized so Milvus COSINE similarity behaves as expected. Transient
    transport errors and HTTP 429/5xx are retried with exponential backoff;
    non-retryable HTTP 4xx and malformed responses fail fast.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        dim: int,
        api_key: str | None = None,
        timeout: float = 30.0,
        batch_size: int = 64,
        max_retries: int = 2,
        backoff_base: float = 0.5,
        normalize: bool = True,
        transport: Transport | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must not be empty")
        if not model.strip():
            raise ValueError("model must not be empty")
        if dim <= 0:
            raise ValueError("embedding dim must be positive")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if backoff_base < 0:
            raise ValueError("backoff_base must be >= 0")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dim = dim
        self.api_key = api_key or ""
        self.timeout = timeout
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.normalize = normalize
        self._transport = transport or _post_json
        self._sleep = sleep or time.sleep

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/embeddings"):
            return self.base_url
        return f"{self.base_url}/embeddings"

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            results.extend(self._embed_batch_with_retry(batch))
        return results

    def _embed_batch_with_retry(self, batch: list[str]) -> list[list[float]]:
        attempts = self.max_retries + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                return self._request_batch(batch)
            except Exception as exc:  # noqa: BLE001 - classified below
                last_error = exc
                if attempt >= attempts - 1 or not self._is_retryable(exc):
                    raise
                delay = self.backoff_base * (2**attempt)
                logger.warning(
                    "embedding request failed (attempt %d/%d), retrying in %.2fs: %s",
                    attempt + 1,
                    attempts,
                    delay,
                    exc,
                )
                if delay > 0:
                    self._sleep(delay)
        raise EmbeddingError(f"embedding request failed: {last_error}") from last_error

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        if isinstance(exc, EmbeddingHTTPError):
            return exc.status == 429 or 500 <= exc.status < 600
        return isinstance(exc, EmbeddingTransportError)

    def _request_batch(self, batch: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {"model": self.model, "input": batch}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = self._transport(self.endpoint, headers, payload, self.timeout)
        if not isinstance(data, dict):
            raise EmbeddingError("embedding response must be a JSON object")
        items = data.get("data")
        if not isinstance(items, list) or len(items) != len(batch):
            raise EmbeddingError(
                f"embedding response data length mismatch: expected {len(batch)}"
            )
        by_index: dict[int, list[float]] = {}
        for position, item in enumerate(items):
            if not isinstance(item, dict):
                raise EmbeddingError("embedding data item must be a JSON object")
            index = item.get("index", position)
            if isinstance(index, bool) or not isinstance(index, int):
                raise EmbeddingError("embedding data index must be an integer")
            if not 0 <= index < len(batch) or index in by_index:
                raise EmbeddingError(f"invalid or duplicate embedding index: {index}")
            vector = item.get("embedding")
            if not isinstance(vector, list) or len(vector) != self.dim:
                actual = len(vector) if isinstance(vector, list) else type(vector).__name__
                raise EmbeddingError(
                    f"embedding dimension mismatch: expected {self.dim}, got {actual}"
                )
            parsed: list[float] = []
            for value in vector:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise EmbeddingError("embedding values must be numeric")
                number = float(value)
                if not math.isfinite(number):
                    raise EmbeddingError("embedding values must be finite")
                parsed.append(number)
            if self.normalize:
                norm = math.sqrt(sum(value * value for value in parsed))
                if norm == 0.0:
                    raise EmbeddingError("embedding vector has zero norm")
                parsed = [value / norm for value in parsed]
            by_index[index] = parsed
        if len(by_index) != len(batch):
            raise EmbeddingError("embedding response is missing vectors")
        return [by_index[index] for index in range(len(batch))]