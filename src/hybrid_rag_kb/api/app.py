"""Production FastAPI application for the Hybrid RAG Knowledge Base.

Cloud Run / AWS App Runner ready:
- Clean lifespan management (initializes pgvector connection pool or memory store, graceful shutdown)
- Liveness (`/health`) and readiness (`/ready`) probes
- Optional Bearer API key guard (`RAG_API_KEY`)
- Built-in interactive Explorer UI at `/` + OpenAPI Swagger UI at `/docs`
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from hybrid_rag_kb import __version__
from hybrid_rag_kb.config import Settings, get_settings
from hybrid_rag_kb.ingestion.seed_corpus import seed_sample_corpus
from hybrid_rag_kb.models.schemas import (
    CitationDetail,
    DocumentDetail,
    DocumentIngestRequest,
    DocumentIngestResponse,
    DocumentSummary,
    DocumentType,
    DomainTrack,
    HybridSearchRequest,
    HybridSearchResponse,
    MetadataFilter,
    SeniorityLevel,
    VettingOutcome,
    VettingQueryRequest,
    VettingQueryResponse,
)
from hybrid_rag_kb.pipeline.rag_pipeline import HybridVettingRAGPipeline
from hybrid_rag_kb.retrieval.embeddings import build_embeddings
from hybrid_rag_kb.storage.base import HybridVectorStore
from hybrid_rag_kb.storage.memory_store import InMemoryHybridStore
from hybrid_rag_kb.storage.pgvector_store import PGVectorHybridStore

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


def build_store(settings: Settings) -> HybridVectorStore:
    """Instantiate either the PostgreSQL + pgvector store or the in-memory hybrid store."""
    if settings.store_backend == "pgvector":
        if not settings.database_url:
            raise RuntimeError(
                "RAG_STORE_BACKEND=pgvector requires RAG_DATABASE_URL to be configured."
            )
        return PGVectorHybridStore(
            database_url=settings.database_url,
            pool_min_size=settings.pg_pool_min_size,
            pool_max_size=settings.pg_pool_max_size,
            hnsw_ef_search=settings.hnsw_ef_search,
            rrf_k=settings.rrf_k,
        )
    return InMemoryHybridStore(rrf_k=settings.rrf_k)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory enabling isolated test instances and clean dependency injection."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        store = build_store(cfg)
        store.initialize()
        embeddings = build_embeddings(cfg)
        pipeline = HybridVettingRAGPipeline(settings=cfg, store=store, embeddings=embeddings)

        application.state.settings = cfg
        application.state.store = store
        application.state.pipeline = pipeline

        if cfg.seed_on_startup:
            health = store.health_check()
            if health.get("documents_indexed", 0) == 0:
                seed_sample_corpus(pipeline)

        try:
            yield
        finally:
            store.close()

    application = FastAPI(
        title="Hybrid RAG Knowledge Base (LangChain + pgvector)",
        description=(
            "Production Hybrid RAG Knowledge Base indexing domain-specific interview rubrics, "
            "past evaluation notes, and candidate transcripts with dense vector + keyword + "
            "metadata RRF search and deterministic verbatim citation verification."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _require_api_key(authorization: str | None = Header(default=None)) -> None:
        if not cfg.api_key:
            return
        if not authorization or authorization.strip() != f"Bearer {cfg.api_key}":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing Bearer API key.",
            )

    def _get_pipeline() -> HybridVettingRAGPipeline:
        return application.state.pipeline

    def _get_store() -> HybridVectorStore:
        return application.state.store

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def explorer_ui() -> HTMLResponse:
        if STATIC_INDEX.exists():
            return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))
        return HTMLResponse(
            "<h1>Hybrid RAG Knowledge Base API</h1><p>Visit <a href='/docs'>/docs</a>.</p>"
        )

    @application.get("/health", tags=["Operations"])
    async def health() -> dict[str, object]:
        """Liveness & corpus telemetry probe for Cloud Run / AWS App Runner / Docker."""
        store = _get_store()
        return {
            **store.health_check(),
            "version": __version__,
            "embedding_provider": cfg.embedding_provider,
            "llm_provider": cfg.llm_provider,
        }

    @application.get("/ready", tags=["Operations"])
    async def readiness() -> dict[str, object]:
        """Readiness probe confirming storage connectivity."""
        info = _get_store().health_check()
        if info.get("status") != "ok":
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=info)
        return {"ready": True, "backend": info.get("backend")}

    @application.post("/v1/seed", tags=["Ingestion"], dependencies=[Depends(_require_api_key)])
    async def seed_corpus() -> dict[str, object]:
        """Seed or refresh the curated domain rubrics, candidate transcripts, and evaluation notes."""
        results = seed_sample_corpus(_get_pipeline())
        return {
            "seeded_documents": len(results),
            "total_chunks_indexed": sum(r.chunks_indexed for r in results),
            "documents": [
                {
                    "document_id": r.document_id,
                    "title": r.title,
                    "doc_type": r.doc_type.value,
                    "chunks_indexed": r.chunks_indexed,
                }
                for r in results
            ],
        }

    @application.post(
        "/v1/documents/ingest",
        response_model=DocumentIngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Ingestion"],
        dependencies=[Depends(_require_api_key)],
    )
    async def ingest_document(payload: DocumentIngestRequest) -> DocumentIngestResponse:
        """Chunk, embed, and upsert a rubric, candidate transcript, or past evaluation note."""
        return _get_pipeline().ingest_document(payload)

    @application.get(
        "/v1/documents",
        response_model=list[DocumentSummary],
        tags=["Documents"],
        dependencies=[Depends(_require_api_key)],
    )
    async def list_documents(
        doc_type: Annotated[DocumentType | None, Query()] = None,
        domain_track: Annotated[DomainTrack | None, Query()] = None,
        seniority: Annotated[SeniorityLevel | None, Query()] = None,
        candidate_id: Annotated[str | None, Query()] = None,
        outcome: Annotated[VettingOutcome | None, Query()] = None,
    ) -> list[DocumentSummary]:
        """List indexed documents with optional structured metadata filtering."""
        filters = MetadataFilter(
            doc_types=[doc_type] if doc_type else None,
            domain_track=domain_track,
            seniority=seniority,
            candidate_id=candidate_id,
            outcome=outcome,
        )
        return _get_store().list_documents(filters=filters)

    @application.get(
        "/v1/documents/{document_id}",
        response_model=DocumentDetail,
        tags=["Documents"],
        dependencies=[Depends(_require_api_key)],
    )
    async def get_document(document_id: str) -> DocumentDetail:
        """Retrieve a full indexed source document and its citation-anchored chunks."""
        doc = _get_store().get_document(document_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document `{document_id}` not found.",
            )
        return doc

    @application.delete(
        "/v1/documents/{document_id}",
        tags=["Documents"],
        dependencies=[Depends(_require_api_key)],
    )
    async def delete_document(document_id: str) -> dict[str, object]:
        """Delete a document and cascade-remove its indexed chunks."""
        deleted = _get_store().delete_document(document_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document `{document_id}` not found.",
            )
        return {"deleted": True, "document_id": document_id}

    @application.post(
        "/v1/search/hybrid",
        response_model=HybridSearchResponse,
        tags=["Retrieval"],
        dependencies=[Depends(_require_api_key)],
    )
    async def hybrid_search(payload: HybridSearchRequest) -> HybridSearchResponse:
        """Run hybrid vector + keyword + metadata-filtered retrieval with RRF score breakdown."""
        return _get_pipeline().search(payload)

    @application.post(
        "/v1/vetting/query",
        response_model=VettingQueryResponse,
        tags=["Vetting & Citations"],
        dependencies=[Depends(_require_api_key)],
    )
    async def query_vetting(payload: VettingQueryRequest) -> VettingQueryResponse:
        """Evaluate a candidate or answer a vetting query with verbatim verified citations."""
        return _get_pipeline().query_vetting(payload)

    @application.get(
        "/v1/citations/{citation_id:path}",
        response_model=CitationDetail,
        tags=["Vetting & Citations"],
        dependencies=[Depends(_require_api_key)],
    )
    async def get_citation(citation_id: str) -> CitationDetail:
        """Resolve any canonical citation handle (e.g., RUB-AI-2.1 or TRN-CAND-101:04:12)."""
        detail = _get_store().get_citation(citation_id)
        if detail is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Citation `{citation_id}` not found.",
            )
        return detail

    @application.get(
        "/v1/audit/logs",
        tags=["Vetting & Citations"],
        dependencies=[Depends(_require_api_key)],
    )
    async def list_audit_logs(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, object]:
        """Inspect recent citation-verified vetting decision audit logs."""
        logs = _get_store().list_audit_logs(limit=limit)
        return {"count": len(logs), "logs": logs}

    return application


app = create_app()


def run_server() -> None:
    """CLI entrypoint (`rag-kb-api`) respecting Cloud Run / AWS `$PORT` environment variable."""
    cfg = get_settings()
    uvicorn.run(
        "hybrid_rag_kb.api.app:app",
        host=cfg.host,
        port=cfg.port,
        log_level=cfg.log_level.lower(),
    )
