# Architecture — Hybrid RAG Knowledge Base (LangChain + pgvector)

This document details the architecture, PostgreSQL + `pgvector` schema design, hybrid Reciprocal Rank Fusion (RRF) query pipeline, and deterministic verbatim citation verification engine powering `hybrid-rag-vetting-kb`.

---

## 1. System Overview

```mermaid
flowchart TB
    subgraph Ingestion["1. Structure-Aware Ingestion"]
        RAW["Rubrics / Transcripts / Eval Notes"] --> CHUNK["DocumentChunker<br/>Clause, Turn & Section Anchors<br/>(Exact char_start / char_end)"]
        CHUNK --> EMB["LangChain Embeddings<br/>(Deterministic 384d / OpenAI / Gemini)"]
        EMB --> UPSERT["Atomic Upsert"]
    end

    subgraph Storage["2. PostgreSQL 16 + pgvector (Reused from GeM Stack)"]
        DOCS[("kb_documents<br/>Canonical Source Text")]
        CHUNKS[("kb_chunks<br/>embedding vector(384) [HNSW]<br/>tsv tsvector [GIN]<br/>metadata JSONB + B-Tree")]
        AUDIT[("vetting_audit_logs<br/>Immutable Decision Provenance")]
        UPSERT --> DOCS
        UPSERT --> CHUNKS
    end

    subgraph Retrieval["3. LangChain HybridPGVectorRetriever (BaseRetriever)"]
        Q["Vetting Query + Metadata Filters"] --> META["SQL Metadata Pre-Filter<br/>(doc_type, track, seniority, candidate_id, tags)"]
        META --> VEC["Dense Vector Search<br/>HNSW cosine (<=>)"]
        META --> KW["Sparse Lexical Search<br/>ts_rank_cd(tsv) + Clause ILIKE"]
        VEC --> RRF["Weighted Reciprocal Rank Fusion<br/>alpha / (k + r_v) + (1 - alpha) / (k + r_k)"]
        KW --> RRF
    end

    subgraph Synthesis["4. Citation-Tracked LCEL Pipeline & Verifier"]
        RRF --> SYNTH["Vetting Synthesizer<br/>(Clause Matrix + Inline [CIT-N])"]
        SYNTH --> VERIFY["CitationVerifier<br/>1. Inline Marker Resolution<br/>2. Verbatim Substring Check<br/>3. Dual Rubric + Transcript Grounding"]
        VERIFY --> AUDIT
        VERIFY --> API["FastAPI Response + Telemetry"]
    end
```

---

## 2. Reusing the GeM Platform's PostgreSQL + `pgvector` Pattern

Rather than introducing a separate managed vector database (which complicates transactional consistency, RBAC filtering, and backup/restore), this system reuses the unified **PostgreSQL 16 + `pgvector`** architecture proven on the GeM platform:

- **Single transactional source of truth**: `kb_documents` stores canonical full texts while `kb_chunks` holds vector embeddings (`vector(384)`), weighted full-text vectors (`tsv tsvector GENERATED ALWAYS AS (...) STORED`), and structured metadata (`doc_type`, `domain_track`, `seniority`, `candidate_id`, `rubric_clause_id`, `tags[]`, `metadata JSONB`).
- **Cascading referential integrity**: Updating or deleting a rubric or transcript (`ON DELETE CASCADE`) atomically replaces its chunks with zero orphaned vectors.
- **Composite Index Strategy** (`sql/001_init_pgvector.sql`):
  - `idx_kb_chunks_embedding_hnsw`: HNSW cosine index (`m = 16`, `ef_construction = 128`, runtime `SET LOCAL hnsw.ef_search = 64`).
  - `idx_kb_chunks_tsv_gin`: Weighted `tsvector` GIN index prioritizing `rubric_clause_id` & `citation_id` (`A`), `title` & `source_locator` (`B`), and `content` (`C`).
  - `idx_kb_chunks_clause_trgm`: `pg_trgm` GIN index accelerating exact and prefix rubric clause lookups.
  - `idx_kb_chunks_filter_composite` + `idx_kb_chunks_candidate` + `idx_kb_chunks_tags_gin`: Fast metadata pre-filtering prior to ranking.

---

## 3. Structure-Aware Chunking & Canonical Citation Anchors

Naive fixed-size character splitting frequently cuts rubric scoring anchors in half or detaches a candidate's answer from the interviewer's question. `DocumentChunker` applies artifact-specific boundary rules while recording exact `[char_start, char_end]` offsets into `kb_documents.content`:

| Artifact Type | Boundary Detector | Canonical `citation_id` | Extracted Metadata |
| :--- | :--- | :--- | :--- |
| **Interview Rubric** | `## [RUB-AI-1.1] ... (Weight: 0.25)` | `RUB-AI-1.1` | `rubric_clause_id`, `rubric_weight`, `source_locator` |
| **Candidate Transcript** | Paired `[MM:SS] [Q#] Interviewer:` + `Candidate:` turns | `TRN-CAND-101:02:34` | `candidate_id`, `timestamp`, `question_id`, `speaker` |
| **Evaluation Note** | Markdown section headings (`## ...` / `### ...`) | `EVAL-<SLUG>#S1` | `outcome`, `source_locator`, `tags` |

Oversized sections fall back to paragraph/sentence-aligned splitting with overlap while preserving exact source character offsets.

---

## 4. Hybrid Retrieval Math (Weighted Reciprocal Rank Fusion)

Both `PGVectorHybridStore` (inside a single PostgreSQL CTE) and `InMemoryHybridStore` compute the same weighted Reciprocal Rank Fusion formula after applying structured metadata filters:

$$\text{RRF}(d) = \frac{\alpha}{k + r_{\text{vector}}(d)} + \frac{1 - \alpha}{k + r_{\text{keyword}}(d)}$$

- Default parameters: `alpha = 0.55`, `k = 60`.
- **Why Hybrid outperforms single-modal baselines**:
  - **Dense vector search** resolves semantic paraphrases (e.g., *"stop fabricated references"* → `RUB-AI-1.2` Citation Grounding).
  - **Sparse keyword / FTS search** nails exact identifiers (`RUB-AI-2.2`, `CAND-101`, `ef_search=64`, `p99 78ms`) where dense embeddings often dilute rare codes.
  - **Metadata pre-filtering** guarantees zero cross-candidate or cross-track leakage.

---

## 5. Deterministic Citation Verification Invariants

Every `POST /v1/vetting/query` call executes a 3-stage LangChain LCEL chain:

1. **Multi-Bucket Evidence Retrieval**: For candidate-scoped queries, retrieves separate top-k slots for matching **rubric clauses**, **candidate transcript turns**, and **historical calibration notes** so the decision is never skewed by a single document class.
2. **Citation-Linked Synthesis**: Produces a `VettingDecision` with inline `[CIT-N]` markers and structured `ClauseAssessment` rows.
3. **Deterministic Post-Generation Audit (`CitationVerifier`)**:
   - **Invariant 1 (Referential Completeness)**: Every inline `[CIT-N]` marker in `executive_summary`, `key_strengths`, `identified_risks`, and `clause_assessments` must resolve to a valid `CitationLink`.
   - **Invariant 2 (Verbatim Provenance)**: Every `CitationLink.verbatim_quote` must match verbatim (whitespace-normalized substring) inside the canonical indexed chunk fetched from the store.
   - **Invariant 3 (Dual Grounding)**: Candidate vetting verdicts (other than `insufficient_evidence`) must cite at least one verified **rubric clause** AND at least one verified **candidate transcript quote**.
   - **Invariant 4 (Audit Persistence)**: Every response is appended to `vetting_audit_logs` with `verbatim_verification_rate` and `audit_passed`.
