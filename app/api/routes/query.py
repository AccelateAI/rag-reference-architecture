from fastapi import APIRouter, HTTPException, Depends
import asyncpg
from pydantic import BaseModel

from app.core.config import settings
from app.core.logging import get_logger
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.reranker import rerank
from app.generation.generator import generate_answer

router = APIRouter()
logger = get_logger(__name__)


class QueryRequest(BaseModel):
    query: str
    top_k: int | None = None
    enable_reranking: bool | None = None


class QueryResponse(BaseModel):
    answer: str
    citations: list[dict]
    retrieval_stats: dict
    cost: dict


@router.post("/query", response_model=QueryResponse, tags=["rag"])
async def query(request: QueryRequest) -> QueryResponse:
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        conn = await asyncpg.connect(settings.database_url)
    except Exception as exc:
        logger.error("db_connect_failed", error=str(exc))
        raise HTTPException(status_code=503, detail="Database unavailable")

    try:
        chunks = await hybrid_search(request.query, top_k=request.top_k, conn=conn)

        if not chunks:
            return QueryResponse(
                answer="No relevant documents found for this query.",
                citations=[],
                retrieval_stats={"retrieved": 0, "reranked": 0},
                cost={"input_tokens": 0, "output_tokens": 0},
            )

        final_chunks = await rerank(request.query, chunks)
        result = await generate_answer(request.query, final_chunks)

        return QueryResponse(
            answer=result.answer,
            citations=result.citations,
            retrieval_stats={
                "retrieved": len(chunks),
                "reranked": len(final_chunks),
            },
            cost={
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "model": result.model,
            },
        )
    finally:
        await conn.close()
