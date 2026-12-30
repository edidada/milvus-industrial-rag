"""Golden QA loading and deterministic retrieval/answer evaluation."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from .models import SearchHit
from .rag import RAGService

_QA_DATA_PACKAGE = "milvus_industrial_rag"
_QA_DATA_FILE = "data/golden_qa.jsonl"
_CITATION_RE = re.compile(r"\[(\d+)\]")
_REFUSAL_MARKERS = ("未在知识库中检索到", "未检索到与问题相关")


@dataclass(frozen=True)
class EvalQuestion:
    """One golden question with optional evidence and answer expectations."""

    question_id: str
    question: str
    expected_doc_ids: tuple[str, ...]
    expected_keywords: tuple[str, ...]
    answerable: bool = True
    domain: str | None = None
    mode: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.question_id.strip():
            raise ValueError("question id must not be empty")
        if not self.question.strip():
            raise ValueError(f"question {self.question_id!r} has empty text")
        if self.answerable and not self.expected_doc_ids:
            raise ValueError(f"answerable question {self.question_id!r} needs expected_doc_ids")
        if any(not doc_id.strip() for doc_id in self.expected_doc_ids):
            raise ValueError(f"question {self.question_id!r} has empty expected doc id")
        if any(not keyword.strip() for keyword in self.expected_keywords):
            raise ValueError(f"question {self.question_id!r} has empty expected keyword")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EvalQuestion":
        required = ("id", "question", "answerable")
        for field in required:
            if field not in raw:
                raise ValueError(f"golden question missing required field: {field}")
        answerable = raw["answerable"]
        if not isinstance(answerable, bool):
            raise ValueError(f"question {raw.get('id')!r}: answerable must be a boolean")
        domain_raw = raw.get("domain")
        domain = str(domain_raw) if domain_raw else None
        return cls(
            question_id=str(raw["id"]),
            question=str(raw["question"]),
            expected_doc_ids=tuple(str(value) for value in (raw.get("expected_doc_ids") or [])),
            expected_keywords=tuple(str(value) for value in (raw.get("expected_keywords") or [])),
            answerable=answerable,
            domain=domain,
            mode=str(raw["mode"]) if raw.get("mode") else None,
            notes=str(raw.get("notes") or ""),
        )


def load_golden_questions(path: str | Path) -> list[EvalQuestion]:
    """Load a golden QA JSONL file and reject duplicate ids."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"golden QA file not found: {file_path}")
    return _parse_golden_lines(file_path.read_text(encoding="utf-8").splitlines(), str(file_path))


def load_bundled_golden_questions() -> list[EvalQuestion]:
    """Load the golden QA set shipped with the package."""
    resource = resources.files(_QA_DATA_PACKAGE).joinpath(_QA_DATA_FILE)
    try:
        text = resource.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise RuntimeError("bundled golden QA dataset is missing from the installation") from exc
    return _parse_golden_lines(text.splitlines(), f"package:{_QA_DATA_FILE}")


def _parse_golden_lines(lines: Iterable[str], origin: str) -> list[EvalQuestion]:
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {line_no} of {origin}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"line {line_no} of {origin} must be a JSON object")
        try:
            question = EvalQuestion.from_dict(payload)
        except ValueError as exc:
            raise ValueError(f"line {line_no} of {origin}: {exc}") from exc
        if question.question_id in seen:
            raise ValueError(f"duplicate question id {question.question_id!r} in {origin}")
        seen.add(question.question_id)
        questions.append(question)
    if not questions:
        raise ValueError(f"no golden questions found in {origin}")
    return questions


def _unique_doc_ids(hits: Sequence[SearchHit], k: int) -> list[str]:
    unique: list[str] = []
    for hit in hits[:k]:
        if hit.doc_id not in unique:
            unique.append(hit.doc_id)
    return unique


def retrieval_metrics(
    hits: Sequence[SearchHit],
    expected_doc_ids: Sequence[str],
    k: int,
) -> dict[str, float]:
    """Compute doc-level recall/hit-rate/MRR/nDCG at ``k``.

    Relevance is binary on ``doc_id``; duplicate chunks from the same document
    are collapsed at the first (best) rank.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    expected = set(expected_doc_ids)
    if not expected:
        return {"recall_at_k": 0.0, "hit_rate_at_k": 0.0, "mrr_at_k": 0.0, "ndcg_at_k": 0.0}
    ranked_docs = _unique_doc_ids(hits, k)
    relevant_ranks = [rank for rank, doc_id in enumerate(ranked_docs, start=1) if doc_id in expected]
    recall = len({doc_id for doc_id in ranked_docs if doc_id in expected}) / len(expected)
    hit_rate = 1.0 if relevant_ranks else 0.0
    mrr = 1.0 / relevant_ranks[0] if relevant_ranks else 0.0
    dcg = sum(1.0 / math.log2(rank + 1) for rank in relevant_ranks)
    ideal_count = min(len(expected), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    ndcg = dcg / idcg if idcg else 0.0
    return {
        "recall_at_k": recall,
        "hit_rate_at_k": hit_rate,
        "mrr_at_k": mrr,
        "ndcg_at_k": ndcg,
    }


def citation_metrics(
    answer_text: str,
    hits: Sequence[SearchHit],
    expected_doc_ids: Sequence[str],
) -> dict[str, float | None]:
    """Measure whether citation markers ``[n]`` point to expected documents."""
    cited = sorted({int(match.group(1)) for match in _CITATION_RE.finditer(answer_text)})
    if not cited:
        return {
            "cited_count": 0.0,
            "citation_support_precision": 0.0,
            "citation_doc_coverage": 0.0,
        }
    valid = [index for index in cited if 1 <= index <= len(hits)]
    supported = 0
    cited_docs: set[str] = set()
    expected = set(expected_doc_ids)
    for index in valid:
        hit = hits[index - 1]
        cited_docs.add(hit.doc_id)
        if hit.doc_id in expected:
            supported += 1
    precision = supported / len(cited)
    coverage = len(cited_docs & expected) / len(expected) if expected else None
    return {
        "cited_count": float(len(cited)),
        "citation_support_precision": precision,
        "citation_doc_coverage": coverage,
    }


def keyword_metrics(answer_text: str, expected_keywords: Sequence[str]) -> dict[str, float]:
    if not expected_keywords:
        return {"keyword_coverage": 0.0, "keyword_exact": 0.0}
    lowered = answer_text.lower()
    covered = [keyword for keyword in expected_keywords if keyword.lower() in lowered]
    coverage = len(covered) / len(expected_keywords)
    return {
        "keyword_coverage": coverage,
        "keyword_exact": 1.0 if len(covered) == len(expected_keywords) else 0.0,
    }


def is_refusal(answer_text: str) -> bool:
    return any(marker in answer_text for marker in _REFUSAL_MARKERS)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _aggregate(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    answerable = [record for record in records if record["answerable"]]
    unanswerable = [record for record in records if not record["answerable"]]

    def retrieval_mean(metric: str) -> float:
        return _mean([record["retrieval"][metric] for record in answerable if record["retrieval"]])

    def answer_mean(metric: str) -> float:
        values = [
            float(record["answer_metrics"][metric])
            for record in answerable
            if record["answer_metrics"].get(metric) is not None
        ]
        return _mean(values)

    retrieval = {
        "recall_at_k": retrieval_mean("recall_at_k"),
        "hit_rate_at_k": retrieval_mean("hit_rate_at_k"),
        "mrr_at_k": retrieval_mean("mrr_at_k"),
        "ndcg_at_k": retrieval_mean("ndcg_at_k"),
    }
    answer = {
        "keyword_exact_match": answer_mean("keyword_exact"),
        "keyword_coverage": answer_mean("keyword_coverage"),
        "citation_support_precision": answer_mean("citation_support_precision"),
        "citation_doc_coverage": answer_mean("citation_doc_coverage"),
        "false_refusal_rate": _mean(
            [1.0 if record["answer_metrics"]["is_refusal"] else 0.0 for record in answerable]
        ),
    }
    abstention = {
        "unanswerable_total": len(unanswerable),
        "unanswerable_refusal_rate": _mean(
            [1.0 if record["answer_metrics"]["is_refusal"] else 0.0 for record in unanswerable]
        ),
    }
    return {
        "total": len(records),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "retrieval": retrieval,
        "answer": answer,
        "abstention": abstention,
    }


@dataclass(frozen=True)
class EvaluationReport:
    top_k: int
    mode: str
    summary: dict[str, Any]
    by_domain: dict[str, dict[str, Any]]
    results: tuple[dict[str, Any], ...]
    apply_domain_filter: bool = True
    rerank_model: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "top_k": self.top_k,
                "mode": self.mode,
                "apply_domain_filter": self.apply_domain_filter,
                "rerank_model": self.rerank_model,
            },
            "summary": self.summary,
            "by_domain": self.by_domain,
            "results": list(self.results),
        }


def evaluate_questions(
    service: RAGService,
    questions: Sequence[EvalQuestion],
    top_k: int = 3,
    mode: str | None = None,
    apply_domain_filter: bool = True,
    rerank_model: str | None = None,
) -> EvaluationReport:
    """Run retrieval + answer generation for every golden question."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not questions:
        raise ValueError("questions must not be empty")
    effective_mode = mode or service.retriever.config.mode
    records: list[dict[str, Any]] = []
    for question in questions:
        filters = (
            {"domain": question.domain}
            if apply_domain_filter and question.domain
            else None
        )
        answer = service.answer(
            question.question,
            top_k=top_k,
            filters=filters,
            mode=question.mode or effective_mode,
        )
        hits = answer.hits
        refused = is_refusal(answer.text)
        record: dict[str, Any] = {
            "id": question.question_id,
            "question": question.question,
            "domain": question.domain,
            "answerable": question.answerable,
            "expected_doc_ids": list(question.expected_doc_ids),
            "expected_keywords": list(question.expected_keywords),
            "hits": [
                {
                    "rank": rank,
                    "chunk_id": hit.chunk_id,
                    "doc_id": hit.doc_id,
                    "title": hit.title,
                    "score": hit.score,
                }
                for rank, hit in enumerate(hits, start=1)
            ],
            "answer": answer.text,
            "retrieval": None,
            "answer_metrics": {"is_refusal": refused},
        }
        if question.answerable:
            record["retrieval"] = retrieval_metrics(hits, question.expected_doc_ids, top_k)
            record["answer_metrics"].update(
                keyword_metrics(answer.text, question.expected_keywords)
            )
            record["answer_metrics"].update(
                citation_metrics(answer.text, hits, question.expected_doc_ids)
            )
        else:
            record["answer_metrics"]["refusal_success"] = refused
        records.append(record)

    summary = _aggregate(records)
    domain_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        domain_groups[record["domain"] or "unscoped"].append(record)
    by_domain = {domain: _aggregate(group) for domain, group in sorted(domain_groups.items())}
    return EvaluationReport(
        top_k=top_k,
        mode=effective_mode,
        summary=summary,
        by_domain=by_domain,
        results=tuple(records),
        apply_domain_filter=apply_domain_filter,
        rerank_model=rerank_model,
    )