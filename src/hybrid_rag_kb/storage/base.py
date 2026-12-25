"""Abstract interface shared by PostgreSQL + pgvector and in-memory hybrid stores."""

from __future__ import annotations

from abc import ABC, abstractmethod

from hybrid_rag_kb.models.schemas import (
    CitationDetail,
    DocumentDetail,
    DocumentIngestRequest,
    DocumentSummary,
    IndexedChunk,
    MetadataFilter,
    RetrievalHit,
    RetrievalMode,
    VettingQueryResponse,
)


class HybridVectorStore(ABC):
    """Unified contract for document indexing, hybrid search, citation resolution, and audit logs."""

    backend_name: str

    @abstractmethod
    def initialize(self) -> None:
        """Ensure schema/indexes exist and connection pool is ready."""

    @abstractmethod
    def close(self) -> None:
        """Release resources cleanly on application shutdown."""

    @abstractmethod
    def health_check(self) -> dict[str, object]:
        """Return backend connectivity status and indexed corpus statistics."""

    @abstractmethod
    def upsert_document(
        self,
        req: DocumentIngestRequest,
        document_id: str,
        content_hash: str,
        chunks: list[IndexedChunk],
    ) -> None:
        """Atomically upsert a source document and replace its indexed chunks."""

    @abstractmethod
    def list_documents(self, filters: MetadataFilter | None = None) -> list[DocumentSummary]:
        """List indexed documents, optionally filtered by metadata."""

    @abstractmethod
    def get_document(self, document_id: str) -> DocumentDetail | None:
        """Fetch full source document and all its indexed chunks."""

    @abstractmethod
    def delete_document(self, document_id: str) -> bool:
        """Delete a document and cascade-remove all its indexed chunks."""

    @abstractmethod
    def get_citation(self, citation_id: str) -> CitationDetail | None:
        """Resolve a canonical citation handle to its verbatim text and surrounding context."""

    @abstractmethod
    def hybrid_search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 6,
        alpha: float = 0.55,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        filters: MetadataFilter | None = None,
        enable_rerank: bool = True,
        rrf_k: int = 60,
    ) -> list[RetrievalHit]:
        """Execute hybrid vector + keyword + metadata-filtered search with RRF fusion."""

    @abstractmethod
    def record_audit_log(self, response: VettingQueryResponse) -> None:
        """Persist an immutable vetting decision and citation verification record."""

    @abstractmethod
    def list_audit_logs(self, limit: int = 20) -> list[dict[str, object]]:
        """Return recent vetting audit logs for observability."""
