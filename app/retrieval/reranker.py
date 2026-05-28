"""Cross-encoder reranking via Cohere Rerank API."""
from __future__ import annotations

import cohere

from app.core.config import settings
from app.core.logging import get_logger
from app.retrieval.hybrid_search import RetrievedChunk

logger = get_logger(__name__)

_cohere = cohere.AsyncClientV2(api_key=settings.cohere_api_key)


async def rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_n: int | None = None,
) -> list[RetrievedChunk]:
    """
    Rerank chunks using Cohere's cross-encoder model.

    Falls back to original RRF order if reranking is disabled or Cohere key is missing.
    """
    top_n = top_n or settings.top_k_final

    if not settings.enable_reranking or not settings.cohere_api_key:
        logger.info("reranking_skipped", reason="disabled_or_no_key")
        return chunks[:top_n]

    documents = [c.text for c in chunks]

    response = await _cohere.rerank(
        model=settings.reranker_model,
        query=query,
        documents=documents,
        top_n=top_n,
    )

    reranked: list[RetrievedChunk] = []
    for result in response.results:
        chunk = chunks[result.index]
        chunk.score = result.relevance_score
        reranked.append(chunk)

    logger.info(
        "reranking_complete",
        input_chunks=len(chunks),
        output_chunks=len(reranked),
    )
    return reranked
