from __future__ import annotations

import pytest

from milvus_industrial_rag.embedding import HashingEmbedder
from milvus_industrial_rag.ingest import Ingestor
from milvus_industrial_rag.milvus_backend import MilvusBackend
from milvus_industrial_rag.models import Document


def test_ingestor_reports_counts_and_writes_chunks(sample_documents, tmp_path) -> None:
    backend = MilvusBackend(
        uri=str(tmp_path / "ingest.db"), collection_name="ingest_kb", embed_dim=32
    )
    embedder = HashingEmbedder(dim=32)
    ingestor = Ingestor(backend, embedder, chunk_size=80, overlap=10)
    report = ingestor.ingest(sample_documents)
    assert report.documents == len(sample_documents)
    assert report.chunks == 3
    assert backend.count() == report.chunks


def test_ingestor_rejects_duplicate_doc_ids(sample_documents, tmp_path) -> None:
    backend = MilvusBackend(
        uri=str(tmp_path / "dup.db"), collection_name="dup_kb", embed_dim=16
    )
    ingestor = Ingestor(backend, HashingEmbedder(dim=16))
    duplicated = [sample_documents[0], sample_documents[0]]
    with pytest.raises(ValueError, match="duplicate doc_id"):
        ingestor.ingest(duplicated)


def test_ingestor_empty_and_invalid_configuration(tmp_path) -> None:
    backend = MilvusBackend(
        uri=str(tmp_path / "empty_ingest.db"), collection_name="empty_kb", embed_dim=16
    )
    report = Ingestor(backend, HashingEmbedder(dim=16)).ingest([])
    assert report.documents == 0
    assert report.chunks == 0
    assert backend.count() == 0
    with pytest.raises(ValueError):
        Ingestor(backend, HashingEmbedder(dim=16), chunk_size=0)
    with pytest.raises(ValueError):
        Ingestor(backend, HashingEmbedder(dim=16), chunk_size=10, overlap=10)


def test_document_validates_fields() -> None:
    with pytest.raises(ValueError):
        Document(doc_id="", title="t", text="内容")
    with pytest.raises(ValueError):
        Document(doc_id="d", title="t", text="   ")
    document = Document.from_dict({"doc_id": "d", "text": "内容"})
    assert document.title == "d"
    assert document.domain == "general"
    assert document.source == "manual"
    with pytest.raises(ValueError, match="missing required field: text"):
        Document.from_dict({"doc_id": "d"})