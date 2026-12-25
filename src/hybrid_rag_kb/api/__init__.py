"""FastAPI application exposing Hybrid RAG search, ingestion, citation resolution, and vetting."""

from hybrid_rag_kb.api.app import app, create_app, run_server

__all__ = ["app", "create_app", "run_server"]
