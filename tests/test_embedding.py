from __future__ import annotations

import math

import pytest

from milvus_industrial_rag.embedding import (
    HashingEmbedder,
    cosine_similarity,
    tokenize,
)


def test_tokenize_mixed_chinese_and_latin() -> None:
    assert tokenize("瓦斯浓度") == ["瓦斯", "斯浓", "浓度"]
    tokens = tokenize("SF6 油温 1.5%")
    assert tokens == ["sf6", "1", "5", "油温"]


def test_embedding_is_deterministic_and_normalized() -> None:
    embedder = HashingEmbedder(dim=32)
    first = embedder.embed("瓦斯浓度超限必须撤出人员")
    second = embedder.embed("瓦斯浓度超限必须撤出人员")
    assert first == second
    assert len(first) == 32
    assert math.isclose(math.hypot(*first), 1.0, rel_tol=1e-9)


def test_embedding_empty_text_and_invalid_dim() -> None:
    embedder = HashingEmbedder(dim=16)
    assert embedder.embed("") == [0.0] * 16
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)


def test_similar_text_scores_higher_than_unrelated_text() -> None:
    embedder = HashingEmbedder(dim=128)
    query = embedder.embed("瓦斯超限时必须撤出人员")
    similar = embedder.embed("瓦斯浓度超限，必须停止工作并撤出人员")
    unrelated = embedder.embed("主变压器顶层油温超过85℃应报告值班长")
    assert cosine_similarity(query, similar) > cosine_similarity(query, unrelated)


def test_cosine_similarity_validation() -> None:
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 2.0])