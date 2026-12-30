from __future__ import annotations

import json

import pytest

from milvus_industrial_rag.dataset import load_bundled_documents
from milvus_industrial_rag.embedding import HashingEmbedder
from milvus_industrial_rag.evaluation import (
    EvalQuestion,
    citation_metrics,
    evaluate_questions,
    keyword_metrics,
    load_bundled_golden_questions,
    load_golden_questions,
    retrieval_metrics,
)
from milvus_industrial_rag.ingest import Ingestor
from milvus_industrial_rag.milvus_backend import MilvusBackend
from milvus_industrial_rag.models import SearchHit
from milvus_industrial_rag.rag import RAGService
from milvus_industrial_rag.retrieval import HybridRetriever, RetrievalConfig


def _hit(chunk_id: str, doc_id: str, text: str = "文本", score: float = 1.0) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id=doc_id,
        title=doc_id,
        source="test",
        domain="test",
        text=text,
        score=score,
    )


def test_retrieval_metrics_collapse_duplicate_docs() -> None:
    hits = [_hit("a#0", "A"), _hit("a#1", "A"), _hit("b#0", "B"), _hit("c#0", "C")]
    metrics = retrieval_metrics(hits, ["A", "B"], k=3)
    assert metrics["recall_at_k"] == pytest.approx(1.0)
    assert metrics["hit_rate_at_k"] == 1.0
    assert metrics["mrr_at_k"] == 1.0
    assert metrics["ndcg_at_k"] == pytest.approx(1.0)

    shifted = retrieval_metrics(hits, ["B"], k=3)
    assert shifted["recall_at_k"] == 1.0
    assert shifted["mrr_at_k"] == pytest.approx(0.5)
    assert shifted["ndcg_at_k"] == pytest.approx(1 / 1.5849625, rel=1e-4)


def test_citation_and_keyword_metrics() -> None:
    hits = [_hit("a#0", "A"), _hit("b#0", "B")]
    citations = citation_metrics("结论一[1]；结论二[2]；结论三[9]", hits, ["A"])
    assert citations["cited_count"] == 3.0
    assert citations["citation_support_precision"] == pytest.approx(1 / 3)
    assert citations["citation_doc_coverage"] == pytest.approx(1.0)
    assert citation_metrics("没有引用", hits, ["A"])["citation_support_precision"] == 0.0
    assert keyword_metrics("当瓦斯达到1.0%时撤出人员", ["1.0%", "撤出人员"]) == {
        "keyword_coverage": 1.0,
        "keyword_exact": 1.0,
    }
    assert keyword_metrics("只有部分", ["部分", "缺失"])["keyword_exact"] == 0.0


def test_bundled_golden_questions_are_valid() -> None:
    questions = load_bundled_golden_questions()
    assert len(questions) == 23
    assert len({question.question_id for question in questions}) == 23
    assert sum(1 for question in questions if not question.answerable) == 4
    assert any(question.domain == "coal_mine" for question in questions)


def test_golden_loader_rejects_duplicates_and_bad_questions(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_golden_questions(tmp_path / "missing.jsonl")
    path = tmp_path / "dup.jsonl"
    row = {
        "id": "q1",
        "question": "问题",
        "answerable": True,
        "expected_doc_ids": ["d1"],
        "expected_keywords": ["关键词"],
    }
    path.write_text(
        json.dumps(row, ensure_ascii=False) + "\n" + json.dumps(row, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate question id"):
        load_golden_questions(path)
    with pytest.raises(ValueError, match="needs expected_doc_ids"):
        EvalQuestion("q2", "问题", (), (), True)


def test_evaluate_full_golden_set_against_real_milvus_engine(tmp_path) -> None:
    embedder = HashingEmbedder(dim=256)
    backend = MilvusBackend(
        uri=str(tmp_path / "eval_milvus_lite.db"),
        collection_name="eval_kb",
        embed_dim=256,
    )
    Ingestor(backend, embedder).ingest(load_bundled_documents())
    service = RAGService(
        HybridRetriever(backend, embedder, RetrievalConfig(mode="hybrid", top_k=3))
    )
    report = evaluate_questions(service, load_bundled_golden_questions(), top_k=3)
    assert report.summary["total"] == 23
    assert report.summary["answerable"] == 19
    assert report.summary["unanswerable"] == 4
    assert report.summary["retrieval"]["recall_at_k"] >= 0.7
    assert "coal_mine" in report.by_domain
    assert len(report.results) == 23
    payload = json.dumps(report.to_dict(), ensure_ascii=False)
    assert "citation_support_precision" in payload