"""Core data models shared by ingestion, retrieval and generation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    """A source document from an industrial knowledge base."""

    doc_id: str
    title: str
    text: str
    domain: str = "general"
    source: str = "manual"

    def __post_init__(self) -> None:
        if not self.doc_id.strip():
            raise ValueError("doc_id must not be empty")
        if not self.text.strip():
            raise ValueError(f"document {self.doc_id!r} has empty text")

    @classmethod
    def from_dict(cls, raw: dict[str, str]) -> "Document":
        """Build a document from a JSON object, reporting the missing field."""
        try:
            doc_id = str(raw["doc_id"])
            text = str(raw["text"])
        except KeyError as exc:
            raise ValueError(f"document missing required field: {exc.args[0]}") from exc
        return cls(
            doc_id=doc_id,
            title=str(raw.get("title") or doc_id),
            text=text,
            domain=str(raw.get("domain") or "general"),
            source=str(raw.get("source") or "manual"),
        )


@dataclass(frozen=True)
class Chunk:
    """A retrievable slice of a document; ``chunk_id`` is the vector-store key."""

    chunk_id: str
    doc_id: str
    seq: int
    title: str
    source: str
    domain: str
    text: str


@dataclass(frozen=True)
class SearchHit:
    """A scored retrieval result."""

    chunk_id: str
    doc_id: str
    title: str
    source: str
    domain: str
    text: str
    score: float


@dataclass(frozen=True)
class Answer:
    """Final RAG answer together with the evidence used to produce it."""

    question: str
    text: str
    hits: tuple[SearchHit, ...]

    @property
    def citations(self) -> tuple[str, ...]:
        """Human-readable source labels in hit order."""
        return tuple(f"[{i}] {hit.title} ({hit.doc_id})" for i, hit in enumerate(self.hits, start=1))
