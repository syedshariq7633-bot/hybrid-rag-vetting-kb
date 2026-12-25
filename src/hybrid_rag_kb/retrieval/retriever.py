"""LangChain LCEL-compatible HybridPGVectorRetriever wrapping our hybrid storage engine."""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

from hybrid_rag_kb.models.schemas import MetadataFilter, RetrievalHit, RetrievalMode
from hybrid_rag_kb.storage.base import HybridVectorStore


class HybridPGVectorRetriever(BaseRetriever):
    """LangChain BaseRetriever executing dense pgvector + sparse keyword + metadata RRF fusion.

    Supports both:
    - Standard LangChain LCEL invocation (`retriever.invoke("query")` -> `list[Document]`)
    - Typed retrieval (`retriever.retrieve_hits(...)` -> `list[RetrievalHit]`)
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: HybridVectorStore
    embeddings: Embeddings
    top_k: int = Field(default=6, ge=1, le=30)
    alpha: float = Field(default=0.55, ge=0.0, le=1.0)
    mode: RetrievalMode = RetrievalMode.HYBRID
    filters: MetadataFilter | None = None
    enable_rerank: bool = True
    rrf_k: int = 60

    def retrieve_hits(
        self,
        query: str,
        *,
        top_k: int | None = None,
        alpha: float | None = None,
        mode: RetrievalMode | None = None,
        filters: MetadataFilter | None = None,
        enable_rerank: bool | None = None,
    ) -> list[RetrievalHit]:
        """Execute hybrid retrieval and return strongly typed RetrievalHit objects."""
        query_embedding = self.embeddings.embed_query(query)
        return self.store.hybrid_search(
            query=query,
            query_embedding=query_embedding,
            top_k=top_k if top_k is not None else self.top_k,
            alpha=alpha if alpha is not None else self.alpha,
            mode=mode if mode is not None else self.mode,
            filters=filters if filters is not None else self.filters,
            enable_rerank=enable_rerank if enable_rerank is not None else self.enable_rerank,
            rrf_k=self.rrf_k,
        )

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> list[Document]:
        hits = self.retrieve_hits(
            query,
            top_k=kwargs.get("top_k"),
            alpha=kwargs.get("alpha"),
            mode=kwargs.get("mode"),
            filters=kwargs.get("filters"),
            enable_rerank=kwargs.get("enable_rerank"),
        )
        return [self.hit_to_document(hit) for hit in hits]

    @staticmethod
    def hit_to_document(hit: RetrievalHit) -> Document:
        """Convert a typed RetrievalHit into a LangChain Document with citation metadata."""
        return Document(
            page_content=hit.content,
            metadata={
                "rank": hit.rank,
                "chunk_id": hit.chunk_id,
                "document_id": hit.document_id,
                "citation_id": hit.citation_id,
                "doc_type": hit.doc_type.value,
                "domain_track": hit.domain_track.value,
                "seniority": hit.seniority.value,
                "title": hit.title,
                "source_locator": hit.source_locator,
                "candidate_id": hit.candidate_id,
                "rubric_clause_id": hit.rubric_clause_id,
                "rubric_weight": hit.rubric_weight,
                "timestamp": hit.timestamp,
                "outcome": hit.outcome.value if hit.outcome else None,
                "tags": hit.tags,
                "vector_score": hit.vector_score,
                "keyword_score": hit.keyword_score,
                "rrf_score": hit.rrf_score,
                "vector_rank": hit.vector_rank,
                "keyword_rank": hit.keyword_rank,
                "matched_terms": hit.matched_terms,
            },
        )
