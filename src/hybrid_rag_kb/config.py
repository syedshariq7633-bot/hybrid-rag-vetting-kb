"""Application settings loaded from environment variables with safe defaults."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the Hybrid RAG Knowledge Base service."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)
    seed_on_startup: bool = True

    # Storage backend
    store_backend: Literal["memory", "pgvector"] = "memory"
    database_url: str | None = None
    pg_pool_min_size: int = Field(default=1, ge=1, le=20)
    pg_pool_max_size: int = Field(default=8, ge=1, le=50)
    hnsw_ef_search: int = Field(default=64, ge=10, le=400)

    # Embeddings
    embedding_provider: Literal["deterministic", "openai", "gemini"] = "deterministic"
    embedding_dim: int = Field(default=384, ge=64, le=3072)
    embedding_model: str = "text-embedding-3-small"

    # LLM Synthesis
    llm_provider: Literal["deterministic", "openai", "gemini"] = "deterministic"
    llm_model: str = "gpt-4o-mini"

    # Hybrid retrieval hyperparameters
    default_top_k: int = Field(default=6, ge=1, le=30)
    default_alpha: float = Field(default=0.55, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=200)
    candidate_multiplier: int = Field(default=4, ge=2, le=10)
    max_chunk_chars: int = Field(default=900, ge=200, le=4000)
    chunk_overlap_chars: int = Field(default=120, ge=0, le=600)

    # Optional API key auth for deployed FastAPI instances
    api_key: str | None = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()
