"""PostgreSQL + pgvector Hybrid Store using HNSW cosine distance + GIN FTS + SQL-side RRF.

Reuses the PostgreSQL + pgvector stack from the GeM intelligence platform and pushes
metadata filters directly into SQL WHERE clauses before computing vector and lexical ranks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hybrid_rag_kb.models.schemas import (
    CitationDetail,
    DocumentDetail,
    DocumentIngestRequest,
    DocumentSummary,
    DocumentType,
    DomainTrack,
    IndexedChunk,
    MetadataFilter,
    RetrievalHit,
    RetrievalMode,
    SeniorityLevel,
    VettingOutcome,
    VettingQueryResponse,
)
from hybrid_rag_kb.retrieval.embeddings import tokenize_text
from hybrid_rag_kb.storage.base import HybridVectorStore


def build_metadata_where_clause(
    filters: MetadataFilter | None,
) -> tuple[str, list[Any]]:
    """Build parameterized SQL WHERE clause for metadata pre-filtering (SQL-injection safe)."""
    if filters is None:
        return "TRUE", []

    clauses: list[str] = []
    params: list[Any] = []

    if filters.doc_types:
        clauses.append("doc_type = ANY(%s)")
        params.append([dt.value for dt in filters.doc_types])
    if filters.domain_track:
        clauses.append("domain_track = %s")
        params.append(filters.domain_track.value)
    if filters.seniority:
        clauses.append("seniority = %s")
        params.append(filters.seniority.value)
    if filters.candidate_id:
        clauses.append("UPPER(candidate_id) = UPPER(%s)")
        params.append(filters.candidate_id)
    if filters.rubric_clause_id:
        clauses.append("UPPER(rubric_clause_id) LIKE UPPER(%s)")
        params.append(f"{filters.rubric_clause_id}%")
    if filters.outcome:
        clauses.append("outcome = %s")
        params.append(filters.outcome.value)
    if filters.tags:
        clauses.append("tags @> %s::text[]")
        params.append([t.lower() for t in filters.tags])
    if filters.min_rubric_weight is not None:
        clauses.append("rubric_weight >= %s")
        params.append(filters.min_rubric_weight)

    if not clauses:
        return "TRUE", []
    return " AND ".join(clauses), params


def build_hybrid_search_sql(
    query: str,
    query_embedding: list[float],
    top_k: int = 6,
    alpha: float = 0.55,
    mode: RetrievalMode = RetrievalMode.HYBRID,
    filters: MetadataFilter | None = None,
    rrf_k: int = 60,
    candidate_limit: int = 30,
) -> tuple[str, list[Any]]:
    """Construct parameterized PostgreSQL + pgvector hybrid RRF SQL query.

    Combines:
    - `filtered`: metadata pre-filtered rows from `kb_chunks`
    - `vector_ranked`: dense cosine similarity via pgvector `<=>` operator (HNSW accelerated)
    - `keyword_ranked`: PostgreSQL Full-Text Search (`ts_rank_cd` + GIN `tsv`) + clause ID ILIKE
    - `fused`: weighted Reciprocal Rank Fusion (`alpha / (k + v_rank) + (1 - alpha) / (k + k_rank)`)
    """
    where_sql, where_params = build_metadata_where_clause(filters)
    vec_literal = "[" + ",".join(f"{v:.6f}" for v in query_embedding) + "]"
    exact_pattern = f"%{query.strip()}%"

    if mode == RetrievalMode.VECTOR:
        sql = f"""
        SELECT
            chunk_id, document_id, citation_id, doc_type, domain_track, seniority,
            title, source_locator, content, candidate_id, rubric_clause_id,
            rubric_weight, timestamp_label, outcome, tags,
            GREATEST(0.0, 1.0 - (embedding <=> %s::vector)) AS vector_score,
            0.0::double precision AS keyword_score,
            GREATEST(0.0, 1.0 - (embedding <=> %s::vector)) AS rrf_score,
            ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS vector_rank,
            NULL::bigint AS keyword_rank
        FROM kb_chunks
        WHERE {where_sql}
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
        """
        params: list[Any] = [
            vec_literal,
            vec_literal,
            vec_literal,
            *where_params,
            vec_literal,
            top_k,
        ]
        return sql.strip(), params

    if mode == RetrievalMode.KEYWORD:
        sql = f"""
        WITH scored AS (
            SELECT
                chunk_id, document_id, citation_id, doc_type, domain_track, seniority,
                title, source_locator, content, candidate_id, rubric_clause_id,
                rubric_weight, timestamp_label, outcome, tags,
                (
                    ts_rank_cd(tsv, websearch_to_tsquery('english', %s))
                    + CASE WHEN rubric_clause_id ILIKE %s OR citation_id ILIKE %s THEN 2.0 ELSE 0.0 END
                ) AS raw_kw
            FROM kb_chunks
            WHERE ({where_sql})
              AND (
                  tsv @@ websearch_to_tsquery('english', %s)
                  OR rubric_clause_id ILIKE %s
                  OR citation_id ILIKE %s
              )
        )
        SELECT
            chunk_id, document_id, citation_id, doc_type, domain_track, seniority,
            title, source_locator, content, candidate_id, rubric_clause_id,
            rubric_weight, timestamp_label, outcome, tags,
            0.0::double precision AS vector_score,
            LEAST(1.0, raw_kw / NULLIF(MAX(raw_kw) OVER (), 0.0)) AS keyword_score,
            LEAST(1.0, raw_kw / NULLIF(MAX(raw_kw) OVER (), 0.0)) AS rrf_score,
            NULL::bigint AS vector_rank,
            ROW_NUMBER() OVER (ORDER BY raw_kw DESC, chunk_id) AS keyword_rank
        FROM scored
        ORDER BY raw_kw DESC, chunk_id
        LIMIT %s;
        """
        params = [
            query,
            exact_pattern,
            exact_pattern,
            *where_params,
            query,
            exact_pattern,
            exact_pattern,
            top_k,
        ]
        return sql.strip(), params

    # Full Hybrid RRF CTE
    sql = f"""
    WITH filtered AS (
        SELECT *
        FROM kb_chunks
        WHERE {where_sql}
    ),
    vector_ranked AS (
        SELECT
            chunk_id,
            GREATEST(0.0, 1.0 - (embedding <=> %s::vector)) AS vector_score,
            ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector, chunk_id) AS vector_rank
        FROM filtered
        ORDER BY embedding <=> %s::vector, chunk_id
        LIMIT %s
    ),
    keyword_scored AS (
        SELECT
            chunk_id,
            (
                ts_rank_cd(tsv, websearch_to_tsquery('english', %s))
                + CASE WHEN rubric_clause_id ILIKE %s OR citation_id ILIKE %s THEN 2.0 ELSE 0.0 END
            ) AS raw_kw
        FROM filtered
        WHERE tsv @@ websearch_to_tsquery('english', %s)
           OR rubric_clause_id ILIKE %s
           OR citation_id ILIKE %s
    ),
    keyword_ranked AS (
        SELECT
            chunk_id,
            LEAST(1.0, raw_kw / NULLIF(MAX(raw_kw) OVER (), 0.0)) AS keyword_score,
            ROW_NUMBER() OVER (ORDER BY raw_kw DESC, chunk_id) AS keyword_rank
        FROM keyword_scored
        ORDER BY raw_kw DESC, chunk_id
        LIMIT %s
    ),
    fused AS (
        SELECT
            COALESCE(v.chunk_id, k.chunk_id) AS chunk_id,
            COALESCE(v.vector_score, 0.0) AS vector_score,
            COALESCE(k.keyword_score, 0.0) AS keyword_score,
            v.vector_rank,
            k.keyword_rank,
            (
                COALESCE(%s / (%s + v.vector_rank), 0.0)
                + COALESCE((1.0 - %s) / (%s + k.keyword_rank), 0.0)
            ) AS rrf_score
        FROM vector_ranked v
        FULL OUTER JOIN keyword_ranked k ON v.chunk_id = k.chunk_id
    )
    SELECT
        c.chunk_id, c.document_id, c.citation_id, c.doc_type, c.domain_track, c.seniority,
        c.title, c.source_locator, c.content, c.candidate_id, c.rubric_clause_id,
        c.rubric_weight, c.timestamp_label, c.outcome, c.tags,
        f.vector_score,
        f.keyword_score,
        f.rrf_score,
        f.vector_rank,
        f.keyword_rank
    FROM fused f
    JOIN kb_chunks c ON c.chunk_id = f.chunk_id
    ORDER BY f.rrf_score DESC, f.vector_score DESC, c.chunk_id
    LIMIT %s;
    """
    params = [
        *where_params,
        vec_literal,
        vec_literal,
        vec_literal,
        candidate_limit,
        query,
        exact_pattern,
        exact_pattern,
        query,
        exact_pattern,
        exact_pattern,
        candidate_limit,
        alpha,
        rrf_k,
        alpha,
        rrf_k,
        top_k,
    ]
    return sql.strip(), params


class PGVectorHybridStore(HybridVectorStore):
    """Production PostgreSQL + pgvector store with HNSW cosine + GIN FTS + SQL RRF."""

    backend_name = "pgvector"

    def __init__(
        self,
        database_url: str,
        pool_min_size: int = 1,
        pool_max_size: int = 8,
        hnsw_ef_search: int = 64,
        rrf_k: int = 60,
        schema_path: Path | None = None,
    ) -> None:
        self._database_url = database_url
        self._pool_min_size = pool_min_size
        self._pool_max_size = pool_max_size
        self._hnsw_ef_search = hnsw_ef_search
        self._rrf_k = rrf_k
        self._schema_path = schema_path or (
            Path(__file__).resolve().parents[3] / "sql" / "001_init_pgvector.sql"
        )
        self._pool: Any = None

    def initialize(self) -> None:
        try:
            from psycopg_pool import ConnectionPool
        except ImportError as exc:
            raise RuntimeError(
                "RAG_STORE_BACKEND=pgvector requires `pip install -e '.[pgvector]'`."
            ) from exc

        self._pool = ConnectionPool(
            conninfo=self._database_url,
            min_size=self._pool_min_size,
            max_size=self._pool_max_size,
            open=True,
        )
        if self._schema_path.exists():
            ddl = self._schema_path.read_text(encoding="utf-8")
            with self._pool.connection() as conn:
                conn.execute(ddl)
                conn.commit()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def health_check(self) -> dict[str, object]:
        if self._pool is None:
            return {
                "status": "degraded",
                "backend": self.backend_name,
                "error": "Pool not initialized",
            }
        with self._pool.connection() as conn:
            doc_count = conn.execute("SELECT COUNT(*) FROM kb_documents").fetchone()[0]
            chunk_count = conn.execute("SELECT COUNT(*) FROM kb_chunks").fetchone()[0]
            audit_count = conn.execute("SELECT COUNT(*) FROM vetting_audit_logs").fetchone()[0]
            rows = conn.execute(
                "SELECT doc_type, COUNT(*) FROM kb_documents GROUP BY doc_type"
            ).fetchall()
        return {
            "status": "ok",
            "backend": self.backend_name,
            "documents_indexed": int(doc_count),
            "chunks_indexed": int(chunk_count),
            "documents_by_type": {r[0]: int(r[1]) for r in rows},
            "audit_logs_recorded": int(audit_count),
        }

    def upsert_document(
        self,
        req: DocumentIngestRequest,
        document_id: str,
        content_hash: str,
        chunks: list[IndexedChunk],
    ) -> None:
        assert self._pool is not None, "PGVectorHybridStore must be initialized before use."
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO kb_documents (
                    document_id, title, doc_type, domain_track, seniority,
                    candidate_id, candidate_name, outcome, rubric_version,
                    content, content_hash, tags, metadata, updated_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, NOW()
                )
                ON CONFLICT (document_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    doc_type = EXCLUDED.doc_type,
                    domain_track = EXCLUDED.domain_track,
                    seniority = EXCLUDED.seniority,
                    candidate_id = EXCLUDED.candidate_id,
                    candidate_name = EXCLUDED.candidate_name,
                    outcome = EXCLUDED.outcome,
                    rubric_version = EXCLUDED.rubric_version,
                    content = EXCLUDED.content,
                    content_hash = EXCLUDED.content_hash,
                    tags = EXCLUDED.tags,
                    metadata = EXCLUDED.metadata,
                    updated_at = NOW();
                """,
                (
                    document_id,
                    req.title,
                    req.doc_type.value,
                    req.domain_track.value,
                    req.seniority.value,
                    req.candidate_id,
                    req.candidate_name,
                    req.outcome.value if req.outcome else None,
                    req.rubric_version,
                    req.content,
                    content_hash,
                    list(req.tags),
                    json.dumps(req.extra_metadata),
                ),
            )
            conn.execute("DELETE FROM kb_chunks WHERE document_id = %s;", (document_id,))
            for chunk in chunks:
                vec_literal = "[" + ",".join(f"{v:.6f}" for v in chunk.embedding) + "]"
                conn.execute(
                    """
                    INSERT INTO kb_chunks (
                        chunk_id, document_id, citation_id, chunk_index, doc_type,
                        domain_track, seniority, title, source_locator, content,
                        char_start, char_end, candidate_id, candidate_name,
                        rubric_clause_id, rubric_weight, speaker, timestamp_label,
                        question_id, outcome, tags, metadata, content_hash, embedding
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s::jsonb, %s, %s::vector
                    );
                    """,
                    (
                        chunk.chunk_id,
                        chunk.document_id,
                        chunk.citation_id,
                        chunk.chunk_index,
                        chunk.doc_type.value,
                        chunk.domain_track.value,
                        chunk.seniority.value,
                        chunk.title,
                        chunk.source_locator,
                        chunk.content,
                        chunk.char_start,
                        chunk.char_end,
                        chunk.candidate_id,
                        chunk.candidate_name,
                        chunk.rubric_clause_id,
                        chunk.rubric_weight,
                        chunk.speaker,
                        chunk.timestamp,
                        chunk.question_id,
                        chunk.outcome.value if chunk.outcome else None,
                        list(chunk.tags),
                        json.dumps(chunk.metadata),
                        chunk.content_hash,
                        vec_literal,
                    ),
                )
            conn.commit()

    def list_documents(self, filters: MetadataFilter | None = None) -> list[DocumentSummary]:
        assert self._pool is not None
        where_sql, params = build_metadata_where_clause(filters)
        sql = f"""
        SELECT
            d.document_id, d.title, d.doc_type, d.domain_track, d.seniority,
            d.candidate_id, d.candidate_name, d.outcome, d.tags, d.created_at,
            COUNT(c.chunk_id) AS chunk_count,
            COALESCE(ARRAY_AGG(c.citation_id ORDER BY c.chunk_index) FILTER (WHERE c.citation_id IS NOT NULL), '{{}}') AS citation_ids
        FROM kb_documents d
        LEFT JOIN kb_chunks c ON c.document_id = d.document_id
        WHERE {where_sql}
        GROUP BY d.document_id
        ORDER BY d.doc_type, d.document_id;
        """
        with self._pool.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            DocumentSummary(
                document_id=r[0],
                title=r[1],
                doc_type=DocumentType(r[2]),
                domain_track=DomainTrack(r[3]),
                seniority=SeniorityLevel(r[4]),
                candidate_id=r[5],
                candidate_name=r[6],
                outcome=VettingOutcome(r[7]) if r[7] else None,
                tags=list(r[8] or []),
                created_at=r[9],
                chunk_count=int(r[10]),
                citation_ids=list(r[11] or []),
            )
            for r in rows
        ]

    def get_document(self, document_id: str) -> DocumentDetail | None:
        assert self._pool is not None
        with self._pool.connection() as conn:
            doc_row = conn.execute(
                """
                SELECT document_id, title, doc_type, domain_track, seniority,
                       candidate_id, candidate_name, outcome, tags, created_at, content
                FROM kb_documents WHERE document_id = %s;
                """,
                (document_id,),
            ).fetchone()
            if not doc_row:
                return None
            chunk_rows = conn.execute(
                """
                SELECT chunk_id, document_id, citation_id, chunk_index, doc_type,
                       domain_track, seniority, title, content, source_locator,
                       char_start, char_end, candidate_id, candidate_name,
                       rubric_clause_id, rubric_weight, speaker, timestamp_label,
                       question_id, outcome, tags, metadata, content_hash, created_at
                FROM kb_chunks
                WHERE document_id = %s
                ORDER BY chunk_index;
                """,
                (document_id,),
            ).fetchall()

        chunks = [
            IndexedChunk(
                chunk_id=r[0],
                document_id=r[1],
                citation_id=r[2],
                chunk_index=r[3],
                doc_type=DocumentType(r[4]),
                domain_track=DomainTrack(r[5]),
                seniority=SeniorityLevel(r[6]),
                title=r[7],
                content=r[8],
                source_locator=r[9],
                char_start=r[10],
                char_end=r[11],
                candidate_id=r[12],
                candidate_name=r[13],
                rubric_clause_id=r[14],
                rubric_weight=r[15],
                speaker=r[16],
                timestamp=r[17],
                question_id=r[18],
                outcome=VettingOutcome(r[19]) if r[19] else None,
                tags=list(r[20] or []),
                metadata=dict(r[21] or {}),
                content_hash=r[22],
                created_at=r[23],
            )
            for r in chunk_rows
        ]
        return DocumentDetail(
            document_id=doc_row[0],
            title=doc_row[1],
            doc_type=DocumentType(doc_row[2]),
            domain_track=DomainTrack(doc_row[3]),
            seniority=SeniorityLevel(doc_row[4]),
            candidate_id=doc_row[5],
            candidate_name=doc_row[6],
            outcome=VettingOutcome(doc_row[7]) if doc_row[7] else None,
            tags=list(doc_row[8] or []),
            created_at=doc_row[9],
            chunk_count=len(chunks),
            citation_ids=[c.citation_id for c in chunks],
            content=doc_row[10],
            chunks=chunks,
        )

    def delete_document(self, document_id: str) -> bool:
        assert self._pool is not None
        with self._pool.connection() as conn:
            cur = conn.execute(
                "DELETE FROM kb_documents WHERE document_id = %s;",
                (document_id,),
            )
            conn.commit()
            return cur.rowcount > 0

    def get_citation(self, citation_id: str) -> CitationDetail | None:
        assert self._pool is not None
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT c.citation_id, c.chunk_id, c.document_id, c.title, c.doc_type,
                       c.domain_track, c.seniority, c.source_locator, c.candidate_id,
                       c.rubric_clause_id, c.timestamp_label, c.content,
                       c.char_start, c.char_end, d.content
                FROM kb_chunks c
                JOIN kb_documents d ON d.document_id = c.document_id
                WHERE UPPER(c.citation_id) = UPPER(%s);
                """,
                (citation_id.strip(),),
            ).fetchone()
        if not row:
            return None
        full = row[14]
        ctx_start = max(0, int(row[12]) - 180)
        ctx_end = min(len(full), int(row[13]) + 180)
        return CitationDetail(
            citation_id=row[0],
            chunk_id=row[1],
            document_id=row[2],
            document_title=row[3],
            doc_type=DocumentType(row[4]),
            domain_track=DomainTrack(row[5]),
            seniority=SeniorityLevel(row[6]),
            source_locator=row[7],
            candidate_id=row[8],
            rubric_clause_id=row[9],
            timestamp=row[10],
            verbatim_text=row[11],
            char_start=int(row[12]),
            char_end=int(row[13]),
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
        assert self._pool is not None
        sql, params = build_hybrid_search_sql(
            query=query,
            query_embedding=query_embedding,
            top_k=top_k,
            alpha=alpha,
            mode=mode,
            filters=filters,
            rrf_k=rrf_k or self._rrf_k,
            candidate_limit=max(top_k * 4, 24),
        )
        with self._pool.connection() as conn:
            conn.execute(f"SET LOCAL hnsw.ef_search = {int(self._hnsw_ef_search)};")
            rows = conn.execute(sql, params).fetchall()

        q_tokens = set(tokenize_text(query))
        hits: list[RetrievalHit] = []
        for rank_idx, r in enumerate(rows, start=1):
            content = r[8]
            matched = sorted(q_tokens & set(tokenize_text(content)))[:12]
            excerpt = " ".join(content.split())
            if len(excerpt) > 240:
                excerpt = excerpt[:240].strip() + "..."
            hits.append(
                RetrievalHit(
                    rank=rank_idx,
                    chunk_id=r[0],
                    document_id=r[1],
                    citation_id=r[2],
                    doc_type=DocumentType(r[3]),
                    domain_track=DomainTrack(r[4]),
                    seniority=SeniorityLevel(r[5]),
                    title=r[6],
                    source_locator=r[7],
                    content=content,
                    verbatim_excerpt=excerpt,
                    candidate_id=r[9],
                    rubric_clause_id=r[10],
                    rubric_weight=r[11],
                    timestamp=r[12],
                    outcome=VettingOutcome(r[13]) if r[13] else None,
                    tags=list(r[14] or []),
                    vector_score=round(float(r[15] or 0.0), 4),
                    keyword_score=round(float(r[16] or 0.0), 4),
                    rrf_score=round(float(r[17] or 0.0), 6),
                    vector_rank=int(r[18]) if r[18] is not None else None,
                    keyword_rank=int(r[19]) if r[19] is not None else None,
                    matched_terms=matched,
                )
            )
        return hits

    def record_audit_log(self, response: VettingQueryResponse) -> None:
        assert self._pool is not None
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO vetting_audit_logs (
                    query_id, question, candidate_id, verdict, overall_score,
                    confidence, citation_ids, verbatim_verification_rate,
                    audit_passed, latency_ms, payload
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (query_id) DO NOTHING;
                """,
                (
                    response.query_id,
                    response.question,
                    response.candidate_id,
                    response.decision.verdict.value,
                    response.decision.overall_score,
                    response.decision.confidence,
                    [c.citation_id for c in response.citations],
                    response.citation_audit.verbatim_verification_rate,
                    response.citation_audit.passed,
                    response.telemetry.total_ms,
                    response.model_dump_json(),
                ),
            )
            conn.commit()

    def list_audit_logs(self, limit: int = 20) -> list[dict[str, object]]:
        assert self._pool is not None
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT query_id, question, candidate_id, verdict, overall_score,
                       confidence, citation_ids, verbatim_verification_rate,
                       audit_passed, latency_ms, created_at
                FROM vetting_audit_logs
                ORDER BY created_at DESC
                LIMIT %s;
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "query_id": r[0],
                "question": r[1],
                "candidate_id": r[2],
                "verdict": r[3],
                "overall_score": r[4],
                "confidence": r[5],
                "citation_ids": list(r[6] or []),
                "verbatim_verification_rate": r[7],
                "audit_passed": r[8],
                "latency_ms": r[9],
                "created_at": r[10].isoformat() if r[10] else None,
            }
            for r in rows
        ]
