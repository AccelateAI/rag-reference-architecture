"""Batch embedding with OpenAI — handles rate limits and large document sets."""
from __future__ import annotations

import asyncio
from typing import Sequence

import openai

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_client = openai.AsyncOpenAI(api_key=settings.openai_api_key)

BATCH_SIZE = 100  # OpenAI allows up to 2048 inputs but smaller batches are safer


async def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """Embed texts in batches, returning one vector per input."""
    all_vectors: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = list(texts[i : i + BATCH_SIZE])
        logger.debug("embedding_batch", batch_num=i // BATCH_SIZE + 1, size=len(batch))

        response = await _client.embeddings.create(
            model=settings.embedding_model,
            input=batch,
            dimensions=settings.embedding_dimensions,
        )
        all_vectors.extend(item.embedding for item in response.data)

    return all_vectors


async def embed_query(text: str) -> list[float]:
    """Embed a single query string."""
    vectors = await embed_texts([text])
    return vectors[0]
