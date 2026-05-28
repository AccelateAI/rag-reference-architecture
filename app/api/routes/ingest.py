from fastapi import APIRouter, HTTPException
import asyncpg
from pydantic import BaseModel

from app.core.config import settings
from app.core.logging import get_logger
from app.ingestion.pipeline import ingest_document

router = APIRouter()
logger = get_logger(__name__)


class IngestRequest(BaseModel):
    doc_id: str
    text: str
    metadata: dict | None = None


class IngestResponse(BaseModel):
    doc_id: str
    chunks_written: int
    skipped: bool


@router.post("/ingest", response_model=IngestResponse, tags=["ingestion"])
async def ingest(request: IngestRequest) -> IngestResponse:
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Document text cannot be empty")

    try:
        conn = await asyncpg.connect(settings.database_url)
    except Exception as exc:
        logger.error("db_connect_failed", error=str(exc))
        raise HTTPException(status_code=503, detail="Database unavailable")

    try:
        result = await ingest_document(
            text=request.text,
            doc_id=request.doc_id,
            metadata=request.metadata,
            conn=conn,
        )
        return IngestResponse(
            doc_id=result.doc_id,
            chunks_written=result.chunks_written,
            skipped=result.skipped,
        )
    except Exception as exc:
        logger.error("ingest_failed", doc_id=request.doc_id, error=str(exc))
        raise HTTPException(status_code=500, detail="Ingestion failed")
    finally:
        await conn.close()
