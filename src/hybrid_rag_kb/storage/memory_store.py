"""Zero-dependency in-memory Hybrid Store with cosine vector, BM25 lexical, metadata filtering, and RRF.

Used for fast local development, deterministic golden evaluations, and CI testing
without requiring a live PostgreSQL instance, while sharing the exact same retrieval
contract and RRF fusion math as PGVectorHybridStore.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime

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
from hybrid_rag_kb.retrieval.embeddings import cosine_similarity, tokenize_text
from hybrid_rag_kb.storage.base import HybridVectorStore

CLAUSE_ID_RE = re.compile(r"\b(?:RUB|EVAL|TRN|CAND)-[A-Z0-9.:-]+\b", re.IGNORECASE)


@dataclass
class _StoredDocument:
    summary: DocumentSummary
    content: str
    content_hash: str
    chunk_ids: list[str]


class InMemoryHybridStore(HybridVectorStore):
    """In-memory hybrid vector + BM25 + metadata-filter store implementing exact RRF fusion."""

    backend_name = "memory"

    def __init__(self, rrf_k: int = 60) -> None:
        self._rrf_k = rrf_k
        self._documents: dict[str, _StoredDocument] = {}
        self._chunks: dict[str, IndexedChunk] = {}
        self._citation_index: dict[str, str] = {}  # citation_id.upper() -> chunk_id
        self._chunk_tokens: dict[str, Counter[str]] = {}
        self._chunk_lengths: dict[str, int] = {}
        self._audit_logs: list[dict[str, object]] = []

    def initialize(self) -> None:
        return None

    def close(self) -> None:
        return None

    def health_check(self) -> dict[str, object]:
        by_type: dict[str, int] = {}
        for doc in self._documents.values():
            key = doc.summary.doc_type.value
            by_type[key] = by_type.get(key, 0) + 1
        return {
            "status": "ok",
            "backend": self.backend_name,
            "documents_indexed": len(self._documents),
            "chunks_indexed": len(self._chunks),
            "documents_by_type": by_type,
            "audit_logs_recorded": len(self._audit_logs),
        }

    def upsert_document(
        self,
        req: DocumentIngestRequest,
        document_id: str,
        content_hash: str,
        chunks: list[IndexedChunk],
    ) -> None:
        if document_id in self._documents:
            self.delete_document(document_id)

        now = datetime.now(UTC)
        chunk_ids: list[str] = []
        citation_ids: list[str] = []

        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
            self._citation_index[chunk.citation_id.upper()] = chunk.chunk_id
            # Weight clause IDs, citation handles, titles, and locators into lexical representation
            searchable = " ".join(
                filter(
                    None,
                    [
                        chunk.rubric_clause_id,
                        chunk.rubric_clause_id,
                        chunk.citation_id,
                        chunk.candidate_id,
                        chunk.title,
                        chunk.source_locator,
                        " ".join(chunk.tags),
                        chunk.content,
                    ],
                )
            )
            tokens = tokenize_text(searchable)
            self._chunk_tokens[chunk.chunk_id] = Counter(tokens)
            self._chunk_lengths[chunk.chunk_id] = max(len(tokens), 1)
            chunk_ids.append(chunk.chunk_id)
            citation_ids.append(chunk.citation_id)

        summary = DocumentSummary(
            document_id=document_id,
            title=req.title,
            doc_type=req.doc_type,
            domain_track=req.domain_track,
            seniority=req.seniority,
            candidate_id=req.candidate_id,
            candidate_name=req.candidate_name,
            outcome=req.outcome,
            chunk_count=len(chunks),
            citation_ids=citation_ids,
            tags=list(req.tags),
            created_at=now,
        )
        self._documents[document_id] = _StoredDocument(
            summary=summary,
            content=req.content,
            content_hash=content_hash,
            chunk_ids=chunk_ids,
        )

    def list_documents(self, filters: MetadataFilter | None = None) -> list[DocumentSummary]:
        results: list[DocumentSummary] = []
        for stored in self._documents.values():
            s = stored.summary
            if filters:
                if filters.doc_types and s.doc_type not in filters.doc_types:
                    continue
                if filters.domain_track and s.domain_track != filters.domain_track:
                    continue
                if filters.seniority and s.seniority != filters.seniority:
                    continue
                if (
                    filters.candidate_id
                    and (s.candidate_id or "").upper() != filters.candidate_id.upper()
                ):
                    continue
                if filters.outcome and s.outcome != filters.outcome:
                    continue
                if filters.tags and not set(t.lower() for t in filters.tags).issubset(
                    set(t.lower() for t in s.tags)
                ):
                    continue
            results.append(s)
        results.sort(key=lambda d: (d.doc_type.value, d.document_id))
        return results

    def get_document(self, document_id: str) -> DocumentDetail | None:
        stored = self._documents.get(document_id)
        if not stored:
            return None
        chunks = [self._chunks[cid] for cid in stored.chunk_ids if cid in self._chunks]
        return DocumentDetail(
            **stored.summary.model_dump(),
            content=stored.content,
            chunks=chunks,
        )

    def delete_document(self, document_id: str) -> bool:
        stored = self._documents.pop(document_id, None)
        if not stored:
            return False
        for cid in stored.chunk_ids:
            chunk = self._chunks.pop(cid, None)
            self._chunk_tokens.pop(cid, None)
            self._chunk_lengths.pop(cid, None)
            if chunk:
                self._citation_index.pop(chunk.citation_id.upper(), None)
        return True

    def get_citation(self, citation_id: str) -> CitationDetail | None:
        chunk_id = self._citation_index.get(citation_id.strip().upper())
        if not chunk_id:
            return None
        chunk = self._chunks.get(chunk_id)
        if not chunk:
            return None
        stored_doc = self._documents.get(chunk.document_id)
        if not stored_doc:
            return None
        full = stored_doc.content
        ctx_start = max(0, chunk.char_start - 180)
        ctx_end = min(len(full), chunk.char_end + 180)
        return CitationDetail(
            citation_id=chunk.citation_id,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            document_title=chunk.title,
            doc_type=chunk.doc_type,
            domain_track=chunk.domain_track,
            seniority=chunk.seniority,
            source_locator=chunk.source_locator,
            candidate_id=chunk.candidate_id,
            rubric_clause_id=chunk.rubric_clause_id,
            timestamp=chunk.timestamp,
            verbatim_text=chunk.content,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            surrounding_context=full[ctx_start:ctx_end],
        )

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
        candidates = [c for c in self._chunks.values() if self._matches_filters(c, filters)]
        if not candidates:
            return []

        effective_rrf_k = rrf_k or self._rrf_k
        query_tokens = tokenize_text(query)
        unique_query_tokens = list(dict.fromkeys(query_tokens))
        explicit_ids = {m.group(0).upper() for m in CLAUSE_ID_RE.finditer(query)}

        # 1. Dense vector cosine scoring
        vector_scores: dict[str, float] = {}
        for chunk in candidates:
            vector_scores[chunk.chunk_id] = cosine_similarity(query_embedding, chunk.embedding)

        vector_ranked = sorted(
            candidates,
            key=lambda c: (-vector_scores[c.chunk_id], c.chunk_id),
        )
        vector_rank_map = {c.chunk_id: idx + 1 for idx, c in enumerate(vector_ranked)}

        # 2. Sparse BM25 lexical scoring (plus exact identifier match boost)
        bm25_raw: dict[str, float] = {}
        matched_terms_map: dict[str, list[str]] = {}

        n_docs = len(candidates)
        avg_dl = sum(self._chunk_lengths.get(c.chunk_id, 1) for c in candidates) / max(n_docs, 1)
        doc_freq: dict[str, int] = {}
        for tok in unique_query_tokens:
            df = sum(
                1
                for c in candidates
                if self._chunk_tokens.get(c.chunk_id, Counter()).get(tok, 0) > 0
            )
            doc_freq[tok] = df

        k1 = 1.5
        b = 0.75
        for chunk in candidates:
            tf_counter = self._chunk_tokens.get(chunk.chunk_id, Counter())
            dl = self._chunk_lengths.get(chunk.chunk_id, 1)
            score = 0.0
            matched: list[str] = []
            for tok in unique_query_tokens:
                tf = tf_counter.get(tok, 0)
                if tf > 0:
                    matched.append(tok)
                    df = doc_freq[tok]
                    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                    denom = tf + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
                    score += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-9))

            # Exact rubric clause ID / citation handle / candidate ID lexical boost
            if explicit_ids:
                chunk_handles = {
                    (chunk.rubric_clause_id or "").upper(),
                    chunk.citation_id.upper(),
                    (chunk.candidate_id or "").upper(),
                }
                if explicit_ids & chunk_handles:
                    score += 8.0
                    for eid in sorted(explicit_ids & chunk_handles):
                        if eid.lower() not in matched:
                            matched.append(eid.lower())

            bm25_raw[chunk.chunk_id] = score
            matched_terms_map[chunk.chunk_id] = matched

        max_bm25 = max(bm25_raw.values(), default=0.0)
        keyword_scores: dict[str, float] = {
            cid: (raw / max_bm25 if max_bm25 > 0 else 0.0) for cid, raw in bm25_raw.items()
        }

        keyword_ranked = [
            c
            for c in sorted(candidates, key=lambda c: (-bm25_raw[c.chunk_id], c.chunk_id))
            if bm25_raw[c.chunk_id] > 0.0
        ]
        keyword_rank_map = {c.chunk_id: idx + 1 for idx, c in enumerate(keyword_ranked)}

        # 3. Mode-aware fusion (Vector-only, Keyword-only, or Weighted Reciprocal Rank Fusion)
        fused_scores: dict[str, float] = {}
        for chunk in candidates:
            cid = chunk.chunk_id
            v_rank = vector_rank_map.get(cid)
            k_rank = keyword_rank_map.get(cid)

            if mode == RetrievalMode.VECTOR:
                fused = vector_scores[cid]
            elif mode == RetrievalMode.KEYWORD:
                fused = keyword_scores[cid]
            else:
                v_rrf = (alpha / (effective_rrf_k + v_rank)) if v_rank is not None else 0.0
                k_rrf = ((1.0 - alpha) / (effective_rrf_k + k_rank)) if k_rank is not None else 0.0
                fused = v_rrf + k_rrf

                if enable_rerank:
                    # Lightweight deterministic reranker: exact handle match + dual-signal agreement
                    if explicit_ids and (
                        (chunk.rubric_clause_id or "").upper() in explicit_ids
                        or chunk.citation_id.upper() in explicit_ids
                    ):
                        fused *= 1.35
                    if v_rank is not None and k_rank is not None and v_rank <= 10 and k_rank <= 10:
                        fused *= 1.08
                    # Query phrase bonus
                    q_norm = " ".join(query_tokens)
                    if len(q_norm) >= 8 and q_norm in chunk.content.lower():
                        fused *= 1.12

            fused_scores[cid] = fused

        if mode == RetrievalMode.KEYWORD:
            ranked_candidates = [c for c in candidates if bm25_raw[c.chunk_id] > 0.0]
            ranked_candidates.sort(key=lambda c: (-fused_scores[c.chunk_id], c.chunk_id))
        else:
            ranked_candidates = sorted(
                candidates,
                key=lambda c: (-fused_scores[c.chunk_id], -vector_scores[c.chunk_id], c.chunk_id),
            )

        hits: list[RetrievalHit] = []
        for idx, chunk in enumerate(ranked_candidates[:top_k], start=1):
            cid = chunk.chunk_id
            hits.append(
                RetrievalHit(
                    rank=idx,
                    chunk_id=cid,
                    document_id=chunk.document_id,
                    citation_id=chunk.citation_id,
                    doc_type=chunk.doc_type,
                    domain_track=chunk.domain_track,
                    seniority=chunk.seniority,
                    title=chunk.title,
                    source_locator=chunk.source_locator,
                    content=chunk.content,
                    verbatim_excerpt=self._extract_excerpt(chunk.content, matched_terms_map[cid]),
                    candidate_id=chunk.candidate_id,
                    rubric_clause_id=chunk.rubric_clause_id,
                    rubric_weight=chunk.rubric_weight,
                    timestamp=chunk.timestamp,
                    outcome=chunk.outcome,
                    tags=list(chunk.tags),
                    vector_score=round(vector_scores[cid], 4),
                    keyword_score=round(keyword_scores[cid], 4),
                    rrf_score=round(fused_scores[cid], 6),
                    vector_rank=vector_rank_map.get(cid),
                    keyword_rank=keyword_rank_map.get(cid),
                    matched_terms=matched_terms_map[cid][:12],
                )
            )
        return hits

    def record_audit_log(self, response: VettingQueryResponse) -> None:
        self._audit_logs.append(
            {
                "query_id": response.query_id,
                "question": response.question,
                "candidate_id": response.candidate_id,
                "verdict": response.decision.verdict.value,
                "overall_score": response.decision.overall_score,
                "confidence": response.decision.confidence,
                "citation_ids": [c.citation_id for c in response.citations],
                "verbatim_verification_rate": response.citation_audit.verbatim_verification_rate,
                "audit_passed": response.citation_audit.passed,
                "latency_ms": response.telemetry.total_ms,
                "created_at": datetime.now(UTC).isoformat(),
            }
        )

    def list_audit_logs(self, limit: int = 20) -> list[dict[str, object]]:
        return list(reversed(self._audit_logs[-limit:]))

    @staticmethod
    def _matches_filters(chunk: IndexedChunk, filters: MetadataFilter | None) -> bool:
        if filters is None:
            return True
        if filters.doc_types and chunk.doc_type not in filters.doc_types:
            return False
        if filters.domain_track and chunk.domain_track != filters.domain_track:
            return False
        if filters.seniority and chunk.seniority != filters.seniority:
            return False
        if (
            filters.candidate_id
            and (chunk.candidate_id or "").upper() != filters.candidate_id.upper()
        ):
            return False
        if filters.rubric_clause_id:
            target = filters.rubric_clause_id.upper()
            actual = (chunk.rubric_clause_id or "").upper()
            if not (actual == target or actual.startswith(target)):
                return False
        if filters.outcome and chunk.outcome != filters.outcome:
            return False
        if filters.tags:
            required = {t.lower() for t in filters.tags}
            present = {t.lower() for t in chunk.tags}
            if not required.issubset(present):
                return False
        return not (
            filters.min_rubric_weight is not None
            and (chunk.rubric_weight is None or chunk.rubric_weight < filters.min_rubric_weight)
        )

    @staticmethod
    def _extract_excerpt(content: str, matched_terms: list[str], max_len: int = 240) -> str:
        clean = " ".join(content.split())
        if len(clean) <= max_len:
            return clean
        lower = clean.lower()
        for term in matched_terms:
            pos = lower.find(term)
            if pos != -1:
                start = max(0, pos - 60)
                end = min(len(clean), start + max_len)
                prefix = "..." if start > 0 else ""
                suffix = "..." if end < len(clean) else ""
                return f"{prefix}{clean[start:end].strip()}{suffix}"
        return f"{clean[:max_len].strip()}..."
