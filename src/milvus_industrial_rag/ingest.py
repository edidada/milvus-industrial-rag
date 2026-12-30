"""Ingestion pipeline: documents -> chunks -> embeddings -> backend upsert."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .backend import VectorBackend
from .chunking import chunk_document
from .embedding import HashingEmbedder
from .models import Chunk, Document


@dataclass(frozen=True)
class IngestReport:
    documents: int
    chunks: int
    stale_chunks_removed: int = 0


class Ingestor:
    """Chunks and embeds documents, then writes them to the vector backend."""

    def __init__(
        self,
        backend: VectorBackend,
        embedder: HashingEmbedder,
        chunk_size: int = 320,
        overlap: int = 64,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and < chunk_size")
        self.backend = backend
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.overlap = overlap

    def ingest(self, documents: Iterable[Document]) -> IngestReport:
        docs = list(documents)
        seen: set[str] = set()
        chunks: list[Chunk] = []
        new_ids_by_doc: dict[str, set[str]] = {}
        for document in docs:
            if document.doc_id in seen:
                raise ValueError(f"duplicate doc_id in batch: {document.doc_id!r}")
            seen.add(document.doc_id)
            doc_chunks = chunk_document(document, self.chunk_size, self.overlap)
            chunks.extend(doc_chunks)
            new_ids_by_doc[document.doc_id] = {chunk.chunk_id for chunk in doc_chunks}
        if not chunks:
            return IngestReport(documents=len(docs), chunks=0)

        self.backend.ensure_ready()
        stale_ids: list[str] = []
        for document in docs:
            existing_ids = self.backend.chunk_ids_for_doc(document.doc_id)
            stale_ids.extend(
                chunk_id
                for chunk_id in existing_ids
                if chunk_id not in new_ids_by_doc[document.doc_id]
            )

        embeddings = self.embedder.embed_many([chunk.text for chunk in chunks])
        written = self.backend.upsert(chunks, embeddings)
        removed = self.backend.delete_by_ids(stale_ids) if stale_ids else 0
        return IngestReport(documents=len(docs), chunks=written, stale_chunks_removed=removed)