# Changelog

All notable changes to `hybrid-rag-vetting-kb` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-25

### Added
- Structure-aware `DocumentChunker` with exact `[char_start, char_end]` citation anchors for interview rubrics (`RUB-*`), timestamped candidate transcripts (`TRN-*`), and past evaluation notes (`EVAL-*`).
- Unified PostgreSQL 16 + `pgvector` schema (`sql/001_init_pgvector.sql`) reusing the GeM platform's HNSW cosine + weighted `tsvector` GIN + JSONB metadata pre-filtering architecture.
- LangChain `BaseRetriever` (`HybridPGVectorRetriever`) and `Embeddings` (`DeterministicDomainEmbeddings`, plus OpenAI and Gemini adapters) implementing weighted Reciprocal Rank Fusion (RRF).
- End-to-end LangChain LCEL vetting pipeline (`HybridVettingRAGPipeline`) with deterministic post-generation `CitationVerifier` enforcing 100% verbatim quote verification and dual rubric + transcript grounding.
- Production FastAPI service with interactive Explorer UI (`/`), OpenAPI Swagger docs (`/docs`), liveness/readiness probes, optional Bearer API key auth, and immutable citation audit logs.
- Golden evaluation harness (`evals/golden_queries.json`, `rag-kb-eval`) comparing Vector-only vs. Keyword-only vs. Hybrid RRF retrieval on `Recall@3`, `Recall@5`, `MRR@5`, and `nDCG@5`.
- Deployment manifests and production documentation for Docker Compose (`pgvector:pg16`), Google Cloud Run + Cloud SQL, and AWS App Runner / ECS Fargate + RDS.
