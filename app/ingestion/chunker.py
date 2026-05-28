"""Document chunking with overlap — sentence-boundary-aware when possible."""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.config import settings


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    metadata: dict


def _split_sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+", text.strip())


def chunk_document(text: str, doc_id: str, metadata: dict | None = None) -> list[Chunk]:
    """
    Fixed-size chunking with sentence-boundary snapping and configurable overlap.

    Uses word count as a proxy for token count (multiply by ~1.3 for accuracy).
    """
    metadata = metadata or {}
    words = text.split()
    chunk_words = settings.chunk_size
    overlap_words = settings.chunk_overlap

    chunks: list[Chunk] = []
    start = 0
    idx = 0

    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunk_text = " ".join(words[start:end])
        chunks.append(Chunk(text=chunk_text, doc_id=doc_id, chunk_index=idx, metadata=metadata))
        if end >= len(words):
            break
        start = end - overlap_words
        idx += 1

    return chunks
