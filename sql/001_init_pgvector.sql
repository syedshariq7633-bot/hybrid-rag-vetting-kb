-- =============================================================================
-- Hybrid RAG Knowledge Base — PostgreSQL + pgvector Schema
-- Reuses the PostgreSQL + pgvector HNSW + Full-Text Search pattern from GeM.
-- Compatible with PostgreSQL 15/16+, Cloud SQL for PostgreSQL, and Amazon RDS.
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- -----------------------------------------------------------------------------
-- 1. Source Documents Registry
-- Stores full original rubrics, candidate transcripts, and past evaluation notes
-- so every citation offset can be verified verbatim against its canonical source.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS kb_documents (
    document_id     TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    doc_type        TEXT NOT NULL CHECK (doc_type IN ('rubric', 'evaluation_note', 'transcript')),
    domain_track    TEXT NOT NULL CHECK (domain_track IN ('applied_ai', 'backend_distributed', 'ml_systems', 'frontend_platform')),
    seniority       TEXT NOT NULL CHECK (seniority IN ('mid', 'senior', 'staff')),
    candidate_id    TEXT,
    candidate_name  TEXT,
    outcome         TEXT CHECK (outcome IS NULL OR outcome IN ('strong_hire', 'hire', 'borderline', 'no_hire', 'insufficient_evidence')),
    rubric_version  TEXT,
    content         TEXT NOT NULL,
    content_hash    TEXT NOT NULL,
    tags            TEXT[] NOT NULL DEFAULT '{}',
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_kb_documents_type_track
    ON kb_documents (doc_type, domain_track, seniority);

CREATE INDEX IF NOT EXISTS idx_kb_documents_candidate
    ON kb_documents (candidate_id)
    WHERE candidate_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_kb_documents_tags_gin
    ON kb_documents USING GIN (tags);

-- -----------------------------------------------------------------------------
-- 2. Indexed Chunks with Dense Vector (pgvector) + Sparse Full-Text (tsvector)
-- Supports sub-50ms Hybrid Search via HNSW cosine similarity + GIN FTS + RRF.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS kb_chunks (
    chunk_id          TEXT PRIMARY KEY,
    document_id       TEXT NOT NULL REFERENCES kb_documents(document_id) ON DELETE CASCADE,
    citation_id       TEXT NOT NULL UNIQUE,
    chunk_index       INTEGER NOT NULL CHECK (chunk_index >= 0),
    doc_type          TEXT NOT NULL CHECK (doc_type IN ('rubric', 'evaluation_note', 'transcript')),
    domain_track      TEXT NOT NULL,
    seniority         TEXT NOT NULL,
    title             TEXT NOT NULL,
    source_locator    TEXT NOT NULL,
    content           TEXT NOT NULL,
    char_start        INTEGER NOT NULL CHECK (char_start >= 0),
    char_end          INTEGER NOT NULL CHECK (char_end >= char_start),
    candidate_id      TEXT,
    candidate_name    TEXT,
    rubric_clause_id  TEXT,
    rubric_weight     DOUBLE PRECISION CHECK (rubric_weight IS NULL OR (rubric_weight >= 0.0 AND rubric_weight <= 1.0)),
    speaker           TEXT,
    timestamp_label   TEXT,
    question_id       TEXT,
    outcome           TEXT,
    tags              TEXT[] NOT NULL DEFAULT '{}',
    metadata          JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_hash      TEXT NOT NULL,

    -- Dense semantic embedding (default 384 dims; alter to 1536 for text-embedding-3-small)
    embedding         vector(384) NOT NULL,

    -- Generated weighted full-text search vector combining clause ID, locator, title, and body
    tsv               tsvector GENERATED ALWAYS AS (
                          setweight(to_tsvector('english', coalesce(rubric_clause_id, '') || ' ' || coalesce(citation_id, '')), 'A') ||
                          setweight(to_tsvector('english', coalesce(title, '') || ' ' || coalesce(source_locator, '')), 'B') ||
                          setweight(to_tsvector('english', coalesce(content, '')), 'C')
                      ) STORED,

    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Dense HNSW vector index (cosine distance <=> operator)
CREATE INDEX IF NOT EXISTS idx_kb_chunks_embedding_hnsw
    ON kb_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);

-- Sparse Full-Text Search GIN index
CREATE INDEX IF NOT EXISTS idx_kb_chunks_tsv_gin
    ON kb_chunks USING GIN (tsv);

-- Trigram index for exact clause ID / identifier fuzzy & substring matching
CREATE INDEX IF NOT EXISTS idx_kb_chunks_clause_trgm
    ON kb_chunks USING GIN (rubric_clause_id gin_trgm_ops)
    WHERE rubric_clause_id IS NOT NULL;

-- Metadata pre-filter indexes
CREATE INDEX IF NOT EXISTS idx_kb_chunks_filter_composite
    ON kb_chunks (doc_type, domain_track, seniority);

CREATE INDEX IF NOT EXISTS idx_kb_chunks_candidate
    ON kb_chunks (candidate_id)
    WHERE candidate_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_kb_chunks_clause_exact
    ON kb_chunks (rubric_clause_id)
    WHERE rubric_clause_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_kb_chunks_tags_gin
    ON kb_chunks USING GIN (tags);

CREATE INDEX IF NOT EXISTS idx_kb_chunks_metadata_gin
    ON kb_chunks USING GIN (metadata jsonb_path_ops);

-- -----------------------------------------------------------------------------
-- 3. Immutable Vetting Decision & Citation Audit Trail
-- Every vetting query records the exact citation links and verification status.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS vetting_audit_logs (
    query_id                    TEXT PRIMARY KEY,
    question                    TEXT NOT NULL,
    candidate_id                TEXT,
    verdict                     TEXT NOT NULL,
    overall_score               DOUBLE PRECISION NOT NULL,
    confidence                  DOUBLE PRECISION NOT NULL,
    citation_ids                TEXT[] NOT NULL DEFAULT '{}',
    verbatim_verification_rate  DOUBLE PRECISION NOT NULL,
    audit_passed                BOOLEAN NOT NULL,
    latency_ms                  DOUBLE PRECISION NOT NULL,
    payload                     JSONB NOT NULL,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_vetting_audit_candidate
    ON vetting_audit_logs (candidate_id, created_at DESC);
