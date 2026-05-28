"""
Hybrid retrieval: BM25 (sparse) + pgvector cosine (dense), fused with RRF.

Reciprocal Rank Fusion (RRF) is used instead of linear combination because
it's robust to score distribution differences between BM25 and cosine similarity
— no per-dataset calibration needed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import asyncpg

from app.core.config import settings
from app.core.logging import get_logger
from app.ingestion.embedder import embed_query

logger = get_logger(__name__)

RRF_K = 60  # standard RRF constant — scores ~1/61 to ~1/62 for top results


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict
    score: float          # fused RRF score
    dense_rank: int | None = None
    bm25_rank: int | None = None


async def hybrid_search(
    query: str,
    top_k: int | None = None,
    conn: asyncpg.Connection | None = None,
) -> list[RetrievedChunk]:
    """
    Retrieve top-k chunks using hybrid BM25 + dense vector search with RRF fusion.
    """
    top_k = top_k or settings.top_k_retrieve
    query_vector = await embed_query(query)

    close_conn = conn is None
    if conn is None:
        conn = await asyncpg.connect(settings.database_url)

    try:
        # Dense retrieval via pgvector cosine distance
        dense_rows = await conn.fetch(
            """
            SELECT chunk_id, doc_id, text, metadata,
                   ROW_NUMBER() OVER (ORDER BY embedding <=> $1::vector) AS rank
            FROM chunks
            ORDER BY embedding <=> $1::vector
            LIMIT $2
            """,
            query_vector,
            top_k * 2,  # over-fetch for fusion
        )

        # Sparse BM25 via PostgreSQL full-text search
        bm25_rows = await conn.fetch(
            """
            SELECT chunk_id, doc_id, text, metadata,
                   ROW_NUMBER() OVER (ORDER BY ts_rank_cd(to_tsvector('english', text),
                                                           plainto_tsquery('english', $1)) DESC) AS rank
            FROM chunks
            WHERE to_tsvector('english', text) @@ plainto_tsquery('english', $1)
            LIMIT $2
            """,
            query,
            top_k * 2,
        )

        # RRF fusion
        scores: dict[str, float] = {}
        meta: dict[str, dict] = {}

        dense_rank_map: dict[str, int] = {}
        bm25_rank_map: dict[str, int] = {}

        for row in dense_rows:
            cid = row["chunk_id"]
            r = int(row["rank"])
            scores[cid] = scores.get(cid, 0) + settings.dense_weight * (1 / (RRF_K + r))
            dense_rank_map[cid] = r
            meta[cid] = {
                "doc_id": row["doc_id"],
                "text": row["text"],
                "metadata": json.loads(row["metadata"] or "{}"),
            }

        for row in bm25_rows:
            cid = row["chunk_id"]
            r = int(row["rank"])
            scores[cid] = scores.get(cid, 0) + settings.bm25_weight * (1 / (RRF_K + r))
            bm25_rank_map[cid] = r
            if cid not in meta:
                meta[cid] = {
                    "doc_id": row["doc_id"],
                    "text": row["text"],
                    "metadata": json.loads(row["metadata"] or "{}"),
                }

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = [
            RetrievedChunk(
                chunk_id=cid,
                doc_id=meta[cid]["doc_id"],
                text=meta[cid]["text"],
                metadata=meta[cid]["metadata"],
                score=score,
                dense_rank=dense_rank_map.get(cid),
                bm25_rank=bm25_rank_map.get(cid),
            )
            for cid, score in ranked
        ]

        logger.info(
            "hybrid_search_complete",
            query_preview=query[:80],
            dense_hits=len(dense_rows),
            bm25_hits=len(bm25_rows),
            fused_results=len(results),
        )
        return results

    finally:
        if close_conn:
            await conn.close()
