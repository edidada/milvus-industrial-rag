"""Paragraph-aware chunking for industrial manuals and procedures."""

from __future__ import annotations

import re

from .models import Chunk, Document

_PARAGRAPH_SEP = re.compile(r"\n\s*\n")
_INLINE_NEWLINE = re.compile(r"\s*\n\s*")


def _split_paragraphs(text: str) -> list[str]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = []
    for raw in _PARAGRAPH_SEP.split(normalized):
        cleaned = _INLINE_NEWLINE.sub(" ", raw).strip()
        if cleaned:
            paragraphs.append(cleaned)
    return paragraphs


def _hard_split(paragraph: str, chunk_size: int, overlap: int) -> list[str]:
    if len(paragraph) <= chunk_size:
        return [paragraph]
    step = chunk_size - overlap
    pieces: list[str] = []
    start = 0
    while start < len(paragraph):
        piece = paragraph[start : start + chunk_size].strip()
        if piece:
            pieces.append(piece)
        if start + chunk_size >= len(paragraph):
            break
        start += step
    return pieces


def split_text(text: str, chunk_size: int = 320, overlap: int = 64) -> list[str]:
    """Split text into chunks no longer than ``chunk_size`` characters.

    Paragraphs are kept intact when they fit, merged greedily while they fit,
    and long paragraphs are sliced with a sliding ``overlap`` window. When a
    paragraph does not fit in the current chunk, the trailing ``overlap``
    characters are carried into the next chunk only if the combined chunk
    still respects ``chunk_size``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    units: list[str] = []
    for paragraph in _split_paragraphs(text):
        if len(paragraph) <= chunk_size:
            units.append(paragraph)
        else:
            units.extend(_hard_split(paragraph, chunk_size, overlap))

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= chunk_size:
            current = f"{current} {unit}"
        else:
            chunks.append(current)
            carry = current[-overlap:] if overlap else ""
            if carry and len(carry) + 1 + len(unit) <= chunk_size:
                current = f"{carry} {unit}"
            else:
                current = unit
    if current:
        chunks.append(current)
    return chunks


def chunk_document(document: Document, chunk_size: int = 320, overlap: int = 64) -> list[Chunk]:
    """Chunk one document; chunk ids are deterministic (``doc_id#seq``)."""
    pieces = split_text(document.text, chunk_size=chunk_size, overlap=overlap)
    return [
        Chunk(
            chunk_id=f"{document.doc_id}#{seq:03d}",
            doc_id=document.doc_id,
            seq=seq,
            title=document.title,
            source=document.source,
            domain=document.domain,
            text=piece,
        )
        for seq, piece in enumerate(pieces)
    ]