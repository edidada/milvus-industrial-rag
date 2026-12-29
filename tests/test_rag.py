from __future__ import annotations

import pytest

from milvus_industrial_rag.embedding import HashingEmbedder
from milvus_industrial_rag.milvus_backend import MilvusBackend
from milvus_industrial_rag.models import SearchHit
from milvus_industrial_rag.rag import ExtractiveGenerator, RAGService, split_sentences
from milvus_industrial_rag.retrieval import HybridRetriever, RetrievalConfig


def test_answer_contains_citations_and_relevant_evidence(populated_backend) -> None:
    backend, embedder = populated_backend
    service = RAGService(
        HybridRetriever(backend, embedder, RetrievalConfig(mode="hybrid", top_k=2))
    )
    answer = service.answer("瓦斯浓度达到多少必须撤出人员？")
    assert answer.text.startswith("根据工业知识库检索结果：")
    assert "撤出人员" in answer.text
    assert "[1]" in answer.text
    assert len(answer.citations) == len(answer.hits)
    assert answer.citations[0].startswith("[1] ")
    assert answer.hits[0].doc_id == "coal_1"


def test_answer_without_hits_returns_fallback(tmp_path) -> None:
    backend = MilvusBackend(
        uri=str(tmp_path / "empty.db"), collection_name="empty_kb", embed_dim=16
    )
    service = RAGService(
        HybridRetriever(backend, HashingEmbedder(dim=16), RetrievalConfig(top_k=2))
    )
    answer = service.answer("知识库为空时会返回什么？")
    assert "未在知识库中检索到" in answer.text
    assert answer.hits == ()
    assert answer.citations == ()


def test_service_uses_injected_generator(populated_backend) -> None:
    backend, embedder = populated_backend

    class RecordingGenerator:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int]] = []

        def generate(self, question, contexts):
            self.calls.append((question, len(contexts)))
            return "自定义回答"

    generator = RecordingGenerator()
    service = RAGService(
        HybridRetriever(backend, embedder, RetrievalConfig(top_k=3)),
        generator=generator,
    )
    answer = service.answer("主变压器油温", filters={"domain": "power_grid"})
    assert answer.text == "自定义回答"
    assert generator.calls == [("主变压器油温", len(answer.hits))]
    assert answer.hits
    assert all(hit.domain == "power_grid" for hit in answer.hits)


def test_extractive_generator_splits_sentences_and_validates() -> None:
    assert split_sentences("第一句。第二句；第三句!") == ["第一句。", "第二句；", "第三句!"]
    with pytest.raises(ValueError):
        ExtractiveGenerator(max_sentences=0)
    hit = SearchHit(
        chunk_id="d#000",
        doc_id="d",
        title="标题",
        source="来源",
        domain="general",
        text="无关内容。轴承温度超过70℃时应切换备用泵。",
        score=0.01,
    )
    text = ExtractiveGenerator(max_sentences=1).generate("轴承温度超过多少切换备用泵", [hit])
    assert "70℃" in text
    assert "[1]" in text
    empty_hit = SearchHit("d#001", "d", "t", "s", "g", "", 0.0)
    assert "文档内容为空" in ExtractiveGenerator().generate("问题", [empty_hit])