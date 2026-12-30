"""Pluggable reranking stage for retrieval results."""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, Protocol

from .models import SearchHit

logger = logging.getLogger(__name__)

Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class Reranker(Protocol):
    """Rerank candidate hits for a query and return the best ``top_k``."""

    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]: ...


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
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"rerank HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"rerank request failed: {exc.reason}") from exc


class HTTPReranker:
    """Production adapter for Cohere/Jina/vLLM compatible ``/rerank`` APIs.

    Request payload follows the common ``/rerank`` shape::

        {"model": ..., "query": ..., "documents": [...], "top_n": N}

    and parses ``results[].index`` / ``results[].relevance_score``. With
    ``fail_open=True`` (default), transport or response errors retain the
    original retrieval order so a rerank outage degrades quality rather than
    taking the whole query path down; set ``fail_open=False`` to fail closed.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 15.0,
        fail_open: bool = True,
        transport: Transport | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must not be empty")
        if not model.strip():
            raise ValueError("model must not be empty")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or ""
        self.timeout = timeout
        self.fail_open = fail_open
        self._transport = transport or _post_json

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/rerank"):
            return self.base_url
        return f"{self.base_url}/rerank"

    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not hits:
            return []
        candidates = list(hits)
        try:
            ranked = self._call(query, candidates, min(top_k, len(candidates)))
            if not ranked:
                raise RuntimeError("rerank response returned no usable results")
            return ranked
        except Exception as exc:  # noqa: BLE001 - explicit fail-open policy
            if not self.fail_open:
                raise
            logger.warning("rerank failed, falling back to retrieval order: %s", exc)
            return candidates[:top_k]

    def _call(self, query: str, hits: list[SearchHit], top_n: int) -> list[SearchHit]:
        payload: dict[str, Any] = {
            "model": self.model,
            "query": query,
            "documents": [hit.text for hit in hits],
            "top_n": top_n,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = self._transport(self.endpoint, headers, payload, self.timeout)
        if not isinstance(data, dict):
            raise RuntimeError("rerank response must be a JSON object")
        raw_results = data.get("results")
        if not isinstance(raw_results, list):
            raise RuntimeError("rerank response missing results list")
        scored: list[tuple[float, int]] = []
        seen: set[int] = set()
        for item in raw_results:
            if not isinstance(item, dict):
                raise RuntimeError("rerank result must be a JSON object")
            index = item.get("index")
            score = item.get("relevance_score")
            if isinstance(index, bool) or not isinstance(index, int):
                raise RuntimeError("rerank result index must be an integer")
            if not 0 <= index < len(hits):
                raise RuntimeError(f"rerank result index out of range: {index}")
            if index in seen:
                raise RuntimeError(f"duplicate rerank result index: {index}")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise RuntimeError("rerank result relevance_score must be numeric")
            seen.add(index)
            scored.append((float(score), index))
        if not scored:
            raise RuntimeError("rerank response returned no usable results")
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [
            replace(hits[index], score=score)
            for score, index in scored[:top_n]
        ]