"""Retrieval-augmented generation service with a pluggable generator."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Protocol

from .embedding import tokenize
from .models import Answer, SearchHit
from .retrieval import HybridRetriever

_SENTENCE_SPLIT = re.compile(r"(?<=[。！？；!?;])|\n+")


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
    deployments can inject any ``Generator`` (see README).
    """

    def __init__(self, max_sentences: int = 3) -> None:
        if max_sentences <= 0:
            raise ValueError("max_sentences must be positive")
        self.max_sentences = max_sentences

    def generate(self, question: str, contexts: Sequence[SearchHit]) -> str:
        if not contexts:
            return "未在知识库中检索到与问题相关的资料，请补充文档或调整问题描述。"
        candidates: list[tuple[float, int, str]] = []
        for index, hit in enumerate(contexts):
            for sentence in split_sentences(hit.text):
                relevance = _term_overlap(question, sentence) + hit.score
                candidates.append((relevance, index, sentence))
        if not candidates:
            return "检索到相关文档，但文档内容为空。"
        candidates.sort(key=lambda item: (-item[0], item[1]))
        chosen = candidates[: self.max_sentences]
        chosen.sort(key=lambda item: item[1])
        body = " ".join(f"{sentence} [{index + 1}]" for _, index, sentence in chosen)
        return f"根据工业知识库检索结果：{body}"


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