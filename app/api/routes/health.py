from fastapi import APIRouter
import asyncpg
from pydantic import BaseModel

from app.core.config import settings

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    database: str
    version: str = "0.1.0"


@router.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    try:
        conn = await asyncpg.connect(settings.database_url)
        await conn.fetchval("SELECT 1")
        await conn.close()
        db_status = "ok"
    except Exception:
        db_status = "unavailable"

    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        database=db_status,
    )
