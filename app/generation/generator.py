"""RAG generation: build context from chunks, call LLM, extract citations."""
from __future__ import annotations

from dataclasses import dataclass

import openai

from app.core.config import settings
from app.core.logging import get_logger
from app.retrieval.hybrid_search import RetrievedChunk

logger = get_logger(__name__)

_client = openai.AsyncOpenAI(api_key=settings.openai_api_key)

SYSTEM_PROMPT = """You are a precise research assistant. Answer questions using ONLY the provided context chunks.
Cite your sources inline using [Doc N] notation where N matches the chunk number in the context.
If the answer cannot be derived from the context, say "I don't have enough information to answer this."
Never fabricate facts or cite sources that weren't provided."""


@dataclass
class GenerationResult:
    answer: str
    citations: list[dict]   # [{chunk_id, doc_id, text_preview}]
    input_tokens: int
    output_tokens: int
    model: str


def _build_context(chunks: list[RetrievedChunk]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.metadata.get("source", chunk.doc_id)
        parts.append(f"[Doc {i}] (source: {source})\n{chunk.text}")
    return "\n\n---\n\n".join(parts)


async def generate_answer(
    query: str,
    chunks: list[RetrievedChunk],
) -> GenerationResult:
    context = _build_context(chunks)

    user_message = f"""Context:
{context}

Question: {query}

Answer (cite sources inline using [Doc N]):"""

    logger.info(
        "generation_started",
        query_preview=query[:80],
        context_chunks=len(chunks),
    )

    response = await _client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        max_tokens=settings.max_output_tokens,
        temperature=settings.temperature,
    )

    answer = response.choices[0].message.content or ""
    citations = [
        {
            "doc_num": i + 1,
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "text_preview": chunk.text[:200],
            "score": round(chunk.score, 4),
        }
        for i, chunk in enumerate(chunks)
    ]

    logger.info(
        "generation_complete",
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
    )

    return GenerationResult(
        answer=answer,
        citations=citations,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
        model=settings.llm_model,
    )
