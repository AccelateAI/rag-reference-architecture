"""End-to-end document ingestion: chunk → embed → upsert to pgvector."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import asyncpg

from app.core.config import settings
from app.core.logging import get_logger
from app.ingestion.chunker import Chunk, chunk_document
from app.ingestion.embedder import embed_texts

logger = get_logger(__name__)


@dataclass
class IngestResult:
    doc_id: str
    chunks_written: int
    skipped: bool  # True if doc already existed with same hash


def _doc_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


async def ingest_document(
    text: str,
    doc_id: str,
    metadata: dict | None = None,
    conn: asyncpg.Connection | None = None,
) -> IngestResult:
    """
    Chunk, embed, and upsert a document. Idempotent — skips if content hash unchanged.
    """
    content_hash = _doc_hash(text)
    metadata = metadata or {}

    close_conn = conn is None
    if conn is None:
        conn = await asyncpg.connect(settings.database_url)

    try:
        existing = await conn.fetchval(
            "SELECT content_hash FROM documents WHERE doc_id = $1", doc_id
        )
        if existing == content_hash:
            logger.info("ingest_skipped_unchanged", doc_id=doc_id)
            return IngestResult(doc_id=doc_id, chunks_written=0, skipped=True)

        # Delete old chunks if re-ingesting
        await conn.execute("DELETE FROM chunks WHERE doc_id = $1", doc_id)
        await conn.execute(
            "INSERT INTO documents (doc_id, content_hash, metadata) VALUES ($1, $2, $3) "
            "ON CONFLICT (doc_id) DO UPDATE SET content_hash = $2, metadata = $3",
            doc_id, content_hash, json.dumps(metadata),
        )

        chunks: list[Chunk] = chunk_document(text, doc_id, metadata)
        texts = [c.text for c in chunks]
        vectors = await embed_texts(texts)

        records = [
            (
                f"{doc_id}:{c.chunk_index}",
                doc_id,
                c.chunk_index,
                c.text,
                json.dumps(c.metadata),
                v,
            )
            for c, v in zip(chunks, vectors)
        ]
        await conn.executemany(
            """
            INSERT INTO chunks (chunk_id, doc_id, chunk_index, text, metadata, embedding)
            VALUES ($1, $2, $3, $4, $5, $6)
            ON CONFLICT (chunk_id) DO UPDATE
              SET text = EXCLUDED.text, metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding
            """,
            records,
        )

        logger.info("ingest_complete", doc_id=doc_id, chunks=len(chunks))
        return IngestResult(doc_id=doc_id, chunks_written=len(chunks), skipped=False)

    finally:
        if close_conn:
            await conn.close()
