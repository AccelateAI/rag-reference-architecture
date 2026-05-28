from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # LLM
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    # Vector store — pgvector via PostgreSQL
    database_url: str = "postgresql://rag:rag@localhost:5432/ragdb"

    # Reranker
    cohere_api_key: str = ""
    reranker_model: str = "rerank-english-v3.0"
    enable_reranking: bool = True

    # Retrieval tuning
    bm25_weight: float = 0.4          # weight for sparse BM25 score
    dense_weight: float = 0.6         # weight for dense vector score
    top_k_retrieve: int = 20          # candidates before rerank
    top_k_final: int = 5              # chunks passed to LLM

    # Chunking
    chunk_size: int = 512             # tokens per chunk
    chunk_overlap: int = 64

    # Generation
    max_output_tokens: int = 1024
    temperature: float = 0.1          # low temp for factual RAG answers
    citation_mode: Literal["inline", "footnote"] = "inline"

    # Observability
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000


settings = Settings()
