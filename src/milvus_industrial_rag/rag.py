"""Retrieval-augmented generation service with a pluggable generator."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from .embedding import tokenize
from .models import Answer, SearchHit
from .retrieval import HybridRetriever

_SENTENCE_SPLIT = re.compile(r"(?<=[。！？；!?;])|\n+")
# Rank prior used by the extractive fallback so dense cosine scores and
# RRF-fused hybrid scores (which have very different magnitudes) rank
# evidence consistently. The top hit gets 0.2, second 0.1, third 0.067, ...
_RANK_PRIOR = 0.2
NO_EVIDENCE_ANSWER = "未在知识库中检索到与问题相关的资料，请补充文档或调整问题描述。"

_LLM_SYSTEM_PROMPT = (
    "你是工业知识库问答助手。只能依据用户提供的资料回答问题；"
    "如果资料不足、与问题无关或无法支撑结论，必须只回答："
    f"“{NO_EVIDENCE_ANSWER}”"
    "不要编造。每个事实性结论后必须用 [n] 标注所依据的资料编号，n 从 1 开始。"
)

Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class Generator(Protocol):
    """Any LLM adapter that turns retrieved context into an answer."""

    def generate(self, question: str, contexts: Sequence[SearchHit]) -> str: ...


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT.split(text) if part and part.strip()]


def _term_overlap(question: str, sentence: str) -> float:
    query_terms = set(tokenize(question))
    sentence_terms = set(tokenize(sentence))
    if not query_terms or not sentence_terms:
        return 0.0
    return len(query_terms & sentence_terms) / len(query_terms)


class ExtractiveGenerator:
    """Offline fallback: selects question-relevant sentences and attaches citations.

    It keeps the whole pipeline runnable without an LLM API; production
    deployments can inject any ``Generator`` (see README). A sentence whose
    query-term overlap is below ``min_overlap`` is treated as insufficient
    evidence and triggers an explicit refusal.
    """

    def __init__(self, max_sentences: int = 3, min_overlap: float = 0.2) -> None:
        if max_sentences <= 0:
            raise ValueError("max_sentences must be positive")
        if not 0.0 <= min_overlap <= 1.0:
            raise ValueError("min_overlap must be between 0 and 1")
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap

    def generate(self, question: str, contexts: Sequence[SearchHit]) -> str:
        if not contexts:
            return NO_EVIDENCE_ANSWER
        candidates: list[tuple[float, float, int, str]] = []
        for index, hit in enumerate(contexts):
            for sentence in split_sentences(hit.text):
                overlap = _term_overlap(question, sentence)
                relevance = overlap + _RANK_PRIOR / (index + 1)
                candidates.append((relevance, overlap, index, sentence))
        if not candidates:
            return "检索到相关文档，但文档内容为空。"
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        best_overlap = max(item[1] for item in candidates)
        if best_overlap < self.min_overlap:
            return NO_EVIDENCE_ANSWER
        chosen = candidates[: self.max_sentences]
        chosen.sort(key=lambda item: item[2])
        body = " ".join(f"{sentence} [{index + 1}]" for _, _, index, sentence in chosen)
        return f"根据工业知识库检索结果：{body}"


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
        raise RuntimeError(f"LLM HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM request failed: {exc.reason}") from exc


class OpenAICompatibleGenerator:
    """Production LLM adapter for OpenAI-compatible ``/chat/completions`` APIs."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 30.0,
        temperature: float = 0.0,
        transport: Transport | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must not be empty")
        if not model.strip():
            raise ValueError("model must not be empty")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or ""
        self.timeout = timeout
        self.temperature = temperature
        self._transport = transport or _post_json

    def generate(self, question: str, contexts: Sequence[SearchHit]) -> str:
        if not contexts:
            return NO_EVIDENCE_ANSWER
        context_lines = [
            f"[{index}] 《{hit.title}》({hit.doc_id}): {hit.text}"
            for index, hit in enumerate(contexts, start=1)
        ]
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"问题：{question}\n\n资料：\n" + "\n\n".join(context_lines),
                },
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = self._transport(
            f"{self.base_url}/chat/completions",
            headers,
            payload,
            self.timeout,
        )
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("LLM response missing choices[0].message.content") from exc
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("LLM response content is empty")
        return content.strip()


class RAGService:
    """Retrieve evidence, then generate a grounded answer."""

    def __init__(self, retriever: HybridRetriever, generator: Generator | None = None) -> None:
        self.retriever = retriever
        self.generator = generator or ExtractiveGenerator()

    def answer(
        self,
        question: str,
        top_k: int | None = None,
        filters: Mapping[str, str] | None = None,
        mode: str | None = None,
    ) -> Answer:
        hits = self.retriever.retrieve(question, top_k=top_k, filters=filters, mode=mode)
        text = self.generator.generate(question, hits)
        return Answer(question=question, text=text, hits=tuple(hits))