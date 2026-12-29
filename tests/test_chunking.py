from __future__ import annotations

import pytest

from milvus_industrial_rag.chunking import chunk_document, split_text
from milvus_industrial_rag.models import Document


def test_split_text_respects_chunk_size() -> None:
    text = "\n\n".join(["段落一" + "内容" * 30, "段落二" + "说明" * 25])
    chunks = split_text(text, chunk_size=40, overlap=8)
    assert chunks
    assert all(len(chunk) <= 40 for chunk in chunks)


def test_split_text_merges_short_paragraphs() -> None:
    chunks = split_text("第一段。\n\n第二段。", chunk_size=30, overlap=5)
    assert chunks == ["第一段。 第二段。"]


def test_split_text_carries_overlap_when_it_fits() -> None:
    text = "A" * 30 + "\n\n" + "B" * 15
    chunks = split_text(text, chunk_size=40, overlap=10)
    assert chunks[0] == "A" * 30
    assert chunks[1] == "A" * 10 + " " + "B" * 15
    assert all(len(chunk) <= 40 for chunk in chunks)


def test_split_text_normalizes_inline_newlines_and_crlf() -> None:
    chunks = split_text("第一行\r\n第二行\n\n第二段", chunk_size=30, overlap=5)
    assert chunks == ["第一行 第二行 第二段"]


def test_split_text_rejects_invalid_sizes() -> None:
    with pytest.raises(ValueError):
        split_text("内容", chunk_size=0)
    with pytest.raises(ValueError):
        split_text("内容", chunk_size=10, overlap=-1)
    with pytest.raises(ValueError):
        split_text("内容", chunk_size=10, overlap=10)


def test_chunk_document_ids_and_metadata_are_deterministic() -> None:
    document = Document(
        doc_id="doc_7",
        title="点检标准",
        domain="chemical",
        source="标准",
        text="第一段。\n\n" + "长内容" * 20,
    )
    first = chunk_document(document, chunk_size=30, overlap=5)
    second = chunk_document(document, chunk_size=30, overlap=5)
    assert first == second
    assert [chunk.chunk_id for chunk in first] == [
        f"doc_7#{seq:03d}" for seq in range(len(first))
    ]
    assert all(chunk.doc_id == "doc_7" for chunk in first)
    assert all(chunk.domain == "chemical" for chunk in first)
    assert all(chunk.source == "标准" for chunk in first)
    assert all(chunk.title == "点检标准" for chunk in first)
    assert all(len(chunk.text) <= 30 for chunk in first)