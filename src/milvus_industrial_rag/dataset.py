"""Dataset loading for bundled sample docs and user-provided JSONL files."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

from .models import Document

_DATA_PACKAGE = "milvus_industrial_rag"
_DATA_FILE = "data/industrial_docs.jsonl"


def _parse_jsonl_lines(lines: list[str], origin: str) -> list[Document]:
    documents: list[Document] = []
    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {line_no} of {origin}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"line {line_no} of {origin} must be a JSON object")
        try:
            documents.append(Document.from_dict(payload))
        except ValueError as exc:
            raise ValueError(f"line {line_no} of {origin}: {exc}") from exc
    if not documents:
        raise ValueError(f"no documents found in {origin}")
    return documents


def load_jsonl(path: str | Path) -> list[Document]:
    """Load documents from a JSONL file (one ``Document`` JSON object per line)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"document file not found: {file_path}")
    return _parse_jsonl_lines(file_path.read_text(encoding="utf-8").splitlines(), str(file_path))


def load_bundled_documents() -> list[Document]:
    """Load the industrial sample dataset shipped inside the package."""
    resource = resources.files(_DATA_PACKAGE).joinpath(_DATA_FILE)
    try:
        text = resource.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise RuntimeError("bundled sample dataset is missing from the installation") from exc
    return _parse_jsonl_lines(text.splitlines(), f"package:{_DATA_FILE}")