from __future__ import annotations

import pytest

from milvus_industrial_rag.embedding import HashingEmbedder
from milvus_industrial_rag.milvus_backend import MilvusBackend
from milvus_industrial_rag.models import SearchHit
from milvus_industrial_rag.rag import (
    NO_EVIDENCE_ANSWER,
    ExtractiveGenerator,
    OpenAICompatibleGenerator,
    RAGService,
    split_sentences,
)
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
    unrelated = SearchHit(
        "d#002", "d", "t", "s", "g", "高炉炉缸温度稳定在1450℃至1500℃之间。", 0.95
    )
    assert ExtractiveGenerator().generate("今天合肥天气怎么样？", [unrelated]) == NO_EVIDENCE_ANSWER
    with pytest.raises(ValueError):
        ExtractiveGenerator(min_overlap=1.5)


def test_openai_compatible_generator_sends_grounded_request() -> None:
    captured: dict[str, object] = {}

    def fake_transport(url, headers, payload, timeout):
        captured.update(url=url, headers=headers, payload=payload, timeout=timeout)
        return {"choices": [{"message": {"content": "瓦斯浓度达到1.0%必须撤出人员 [1]"}}]}

    generator = OpenAICompatibleGenerator(
        base_url="https://llm.example/v1/",
        model="qwen-industrial",
        api_key="test-key",
        timeout=12.0,
        transport=fake_transport,
    )
    hit = SearchHit(
        chunk_id="coal_1#000",
        doc_id="coal_1",
        title="瓦斯规程",
        source="规程",
        domain="coal_mine",
        text="当瓦斯浓度达到1.0%时，必须停止工作并撤出人员。",
        score=0.8,
    )
    answer = generator.generate("瓦斯达到多少必须撤人？", [hit])
    assert answer == "瓦斯浓度达到1.0%必须撤出人员 [1]"
    assert captured["url"] == "https://llm.example/v1/chat/completions"
    assert captured["timeout"] == 12.0
    headers = captured["headers"]
    assert headers["Authorization"] == "Bearer test-key"
    payload = captured["payload"]
    assert payload["model"] == "qwen-industrial"
    assert payload["temperature"] == 0.0
    system_prompt = payload["messages"][0]["content"]
    user_prompt = payload["messages"][1]["content"]
    assert "未在知识库中检索到" in system_prompt
    assert "不要编造" in system_prompt
    assert "瓦斯达到多少必须撤人？" in user_prompt
    assert "[1] 《瓦斯规程》(coal_1): 当瓦斯浓度达到1.0%时，必须停止工作并撤出人员。" in user_prompt


def test_openai_compatible_generator_refusal_and_errors() -> None:
    calls = []

    def fake_transport(url, headers, payload, timeout):
        calls.append(url)
        return {"choices": [{"message": {"content": " "}}]}

    generator = OpenAICompatibleGenerator(
        base_url="https://llm.example/v1",
        model="m",
        transport=fake_transport,
    )
    assert generator.generate("问题", []) == NO_EVIDENCE_ANSWER
    assert calls == []
    hit = SearchHit("d#0", "d", "t", "s", "g", "资料内容", 0.5)
    with pytest.raises(RuntimeError, match="content is empty"):
        generator.generate("问题", [hit])
    with pytest.raises(RuntimeError, match="missing choices"):
        OpenAICompatibleGenerator(
            base_url="https://llm.example/v1",
            model="m",
            transport=lambda *args: {},
        ).generate("问题", [hit])
    with pytest.raises(ValueError):
        OpenAICompatibleGenerator(base_url="", model="m")
    with pytest.raises(ValueError):
        OpenAICompatibleGenerator(base_url="https://x", model="")
    with pytest.raises(ValueError):
        OpenAICompatibleGenerator(base_url="https://x", model="m", timeout=0)
    with pytest.raises(ValueError):
        OpenAICompatibleGenerator(base_url="https://x", model="m", temperature=-1)