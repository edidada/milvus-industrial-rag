from __future__ import annotations

import json

import pytest

from milvus_industrial_rag.dataset import load_bundled_documents, load_jsonl


def test_bundled_documents_cover_industrial_domains() -> None:
    documents = load_bundled_documents()
    assert len(documents) == 8
    assert len({doc.doc_id for doc in documents}) == len(documents)
    assert {doc.domain for doc in documents} >= {
        "coal_mine",
        "power_grid",
        "wind_power",
        "steel",
        "chemical",
    }
    assert all(doc.text.strip() for doc in documents)


def test_load_jsonl_reads_documents(tmp_path) -> None:
    path = tmp_path / "docs.jsonl"
    lines = [
        json.dumps({"doc_id": "d1", "title": "标题1", "text": "内容1", "domain": "steel"}),
        "",
        json.dumps({"doc_id": "d2", "text": "内容2"}),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    documents = load_jsonl(path)
    assert [doc.doc_id for doc in documents] == ["d1", "d2"]
    assert documents[0].domain == "steel"
    assert documents[1].source == "manual"


def test_load_jsonl_reports_errors(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_jsonl(tmp_path / "missing.jsonl")

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no documents"):
        load_jsonl(empty)

    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"doc_id": "d1", "text": "内容"}\n{not json}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_jsonl(broken)

    non_object = tmp_path / "list.jsonl"
    non_object.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_jsonl(non_object)

    missing_field = tmp_path / "missing_field.jsonl"
    missing_field.write_text('{"doc_id": "d1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_jsonl(missing_field)