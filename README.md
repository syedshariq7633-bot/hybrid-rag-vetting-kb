# Hybrid RAG Knowledge Base for Candidate & Rubric Retrieval (LangChain + pgvector)

[![CI](https://github.com/syedshariq7633-bot/hybrid-rag-vetting-kb/actions/workflows/ci.yml/badge.svg)](https://github.com/syedshariq7633-bot/hybrid-rag-vetting-kb/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/framework-LangChain-1C3C3C.svg)](https://python.langchain.com/)
[![PostgreSQL + pgvector](https://img.shields.io/badge/vector_db-PostgreSQL_%2B_pgvector-336791.svg?logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-grade **Hybrid RAG Knowledge Base** built with **LangChain**, **PostgreSQL + `pgvector`**, and **FastAPI** for indexing and retrieving domain-specific **interview rubrics**, **past evaluation notes**, and **candidate interview transcripts**.

Reusing the unified **PostgreSQL 16 + `pgvector`** architecture from the GeM platform, the pipeline combines **dense HNSW vector similarity** with **PostgreSQL full-text keyword search (`tsvector` GIN)** and **structured metadata pre-filtering** via weighted **Reciprocal Rank Fusion (RRF)**—and enforces **deterministic verbatim citation tracking** so every vetting claim links directly back to an exact rubric clause (`RUB-AI-1.2`) or timestamped candidate quote (`TRN-CAND-101:08:28`).

---

## Key Capabilities

- **Structure-Aware Chunking with Canonical Citation Anchors (`DocumentChunker`)**:
  - **Interview Rubrics**: Splits on numbered clauses (`## [RUB-AI-1.1] ... (Weight: 0.25)`), extracting `rubric_clause_id`, `rubric_weight`, and exact `[char_start, char_end]` offsets.
  - **Candidate Transcripts**: Pairs `[MM:SS] [Q#]` Interviewer/Candidate turns so every retrieved quote retains question context, timestamp, speaker, and canonical handle (`TRN-CAND-101:02:34`).
  - **Past Evaluation Notes**: Splits on calibration sections (`EVAL-2026Q4-APPLIED-AI#S1`) for panel precedent grounding.
- **Hybrid Dense + Sparse + Metadata Retrieval (`HybridPGVectorRetriever`, LangChain `BaseRetriever`)**:
  - **PostgreSQL + `pgvector` Backend (`PGVectorHybridStore`)**: Single parameterized SQL CTE combining metadata `WHERE` pushdown, HNSW cosine distance (`<=>`, `m=16`, `ef_construction=128`, `hnsw.ef_search=64`), weighted `tsvector` GIN full-text ranking (`ts_rank_cd`), trigram clause matching, and SQL-side weighted RRF.
  - **Zero-Dependency Local/CI Backend (`InMemoryHybridStore`)**: Implements the exact same cosine + BM25 + metadata-filter + weighted RRF contract for instant local demos and reproducible CI.
- **Deterministic Verbatim Citation Verification (`CitationVerifier`)**:
  - Every `POST /v1/vetting/query` call executes a 3-stage **LangChain LCEL** pipeline (Multi-Bucket Retrieval → Citation-Linked Decision Synthesis → Deterministic Audit).
  - Verifies that every inline `[CIT-N]` marker resolves, every quoted span exists **verbatim** inside the canonical indexed chunk, and every candidate hiring verdict has **dual grounding** (at least one rubric clause + at least one candidate transcript quote).
  - Persists immutable audit entries to `vetting_audit_logs`.
- **Built-In Interactive Explorer UI & Production FastAPI Service**:
  - Visual web workbench at `http://localhost:8080/` with **Cited Vetting Decision**, **Hybrid Search Lab (Vector vs. Keyword vs. RRF)**, **Live Artifact Ingestion**, and a click-to-inspect **Citation Provenance Modal**, alongside OpenAPI Swagger docs at `/docs`.
- **Cloud-Ready Deployment (Google Cloud Run & AWS)**:
  - Multi-stage non-root `Dockerfile`, `docker-compose.yml` (`pgvector/pgvector:pg16` + FastAPI), Google Cloud Run + Cloud SQL (`deploy/cloudrun/`), and AWS App Runner / ECS Fargate + RDS (`deploy/aws/`).

---

## Architecture

```mermaid
flowchart LR
    DOCS["Interview Rubrics<br/>Candidate Transcripts<br/>Past Eval Notes"] --> CHUNK["Structure-Aware<br/>DocumentChunker<br/>(Exact Offsets)"]
    CHUNK --> EMB["LangChain Embeddings<br/>(Deterministic / OpenAI / Gemini)"]
    EMB --> PG[("PostgreSQL 16 + pgvector<br/>HNSW Cosine + GIN tsvector<br/>+ JSONB/B-Tree Metadata")]

    Q["FastAPI Query<br/>+ Metadata Filters"] --> RET["HybridPGVectorRetriever<br/>(LangChain BaseRetriever)<br/>Weighted RRF Fusion"]
    PG --> RET
    RET --> SYNTH["LCEL Vetting Synthesizer<br/>(Clause Matrix + [CIT-N])"]
    SYNTH --> AUDIT["CitationVerifier<br/>100% Verbatim Check<br/>+ Dual Grounding"]
    AUDIT --> OUT["Grounded VettingDecision<br/>+ Audit Log"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the SQL CTE breakdown, index strategy, and citation verification invariants.

---

## Retrieval & Citation Benchmark Results

Measured across **14 golden retrieval queries** (exact rubric clause IDs, semantic zero-overlap paraphrases, metadata-filtered candidate lookups, and calibration precedents) and **4 end-to-end candidate vetting profiles** via `python -m hybrid_rag_kb.evals.runner`:

| Retrieval Mode | Queries | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | P50 Latency | P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vector Only (Cosine)** | 14 | 0.7857 | 0.9643 | 0.8500 | 0.8579 | 0.82 ms | 1.81 ms |
| **Keyword Only (BM25 / FTS)** | 14 | 0.9286 | 0.9286 | 0.9286 | 0.9286 | 0.81 ms | 1.72 ms |
| **Hybrid RRF (Vector + Keyword)** | 14 | **0.9643** | **1.0000** | 0.9167 | **0.9292** | 0.89 ms | 1.56 ms |

### End-to-End Vetting & Citation Grounding Gates

| Metric | Result | Target Gate |
| :--- | :---: | :---: |
| **Candidate Verdict Accuracy** (`CAND-101`, `102`, `103`, `201`) | **100.0%** | 100% |
| **Verbatim Citation Verification Rate** | **100.0%** | 100% |
| **Dual Grounding & Audit Pass Rate** | **100.0%** | 100% |

---

## Quickstart

### 1. Local Zero-Key Mode (Instant Demo & Testing)

```bash
git clone https://github.com/syedshariq7633-bot/hybrid-rag-vetting-kb.git
cd hybrid-rag-vetting-kb

python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
uvicorn hybrid_rag_kb.api.app:app --reload --port 8080
```

- **Interactive Explorer UI:** http://127.0.0.1:8080/
- **OpenAPI / Swagger Docs:** http://127.0.0.1:8080/docs
- **Health Check:** http://127.0.0.1:8080/health

### 2. Full PostgreSQL 16 + `pgvector` Stack via Docker Compose

```bash
docker compose up --build
```

This boots `pgvector/pgvector:pg16`, applies [sql/001_init_pgvector.sql](sql/001_init_pgvector.sql) automatically, starts the FastAPI service with `RAG_STORE_BACKEND=pgvector`, and seeds the sample rubrics, transcripts, and evaluation notes.

---

## API Reference & Usage Examples

### Endpoint Summary

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Built-in Interactive Hybrid RAG Vetting Explorer UI |
| `GET` | `/health` & `/ready` | Cloud Run / AWS App Runner liveness & readiness probes |
| `POST` | `/v1/documents/ingest` | Structure-aware chunking, embedding, and atomic upsert |
| `GET` / `DELETE` | `/v1/documents` / `/{id}` | List, inspect, or cascade-delete indexed documents |
| `POST` | `/v1/search/hybrid` | Hybrid RRF / Vector / Keyword search with metadata filters |
| `POST` | `/v1/vetting/query` | Citation-tracked vetting decision with verbatim audit report |
| `GET` | `/v1/citations/{citation_id}` | Resolve any clause (`RUB-AI-1.2`) or transcript (`TRN-CAND-101:08:28`) with context |
| `GET` | `/v1/audit/logs` | Inspect immutable citation-verified decision audit trail |

### Example 1 — Hybrid Search with Metadata Filtering

```bash
curl -X POST http://127.0.0.1:8080/v1/search/hybrid \
  -H "Content-Type: application/json" \
  -d '{
    "query": "RUB-AI-1.2 verbatim citation verification anti-hallucination",
    "mode": "hybrid",
    "top_k": 5,
    "alpha": 0.55,
    "filters": {
      "doc_types": ["rubric", "transcript"],
      "domain_track": "applied_ai"
    }
  }'
```

### Example 2 — Citation-Tracked Vetting Decision

```bash
curl -X POST http://127.0.0.1:8080/v1/vetting/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Does candidate CAND-101 meet the Staff Applied AI bar for hybrid pgvector retrieval, citation verification, and prompt-injection guardrails?",
    "candidate_id": "CAND-101",
    "domain_track": "applied_ai",
    "top_k": 8
  }'
```

### Example 3 — Inspect Exact Source Provenance

```bash
curl http://127.0.0.1:8080/v1/citations/TRN-CAND-101:08:28
```

---

## Cloud Deployment (Google Cloud Run & AWS)

Full step-by-step instructions—including Cloud SQL `pgvector` Unix socket setup, Google Secret Manager, Amazon RDS `pgvector`, ECR, App Runner, ECS Fargate, and live OpenAI/Gemini configuration—are documented in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

**Google Cloud Run Quick Deploy:**

```bash
gcloud run deploy hybrid-rag-vetting-kb \
  --source . \
  --region us-central1 \
  --port 8080 \
  --cpu 2 --memory 1Gi --min-instances 1 --cpu-boost \
  --add-cloudsql-instances "PROJECT_ID:us-central1:vetting-pgvector-db" \
  --set-env-vars "RAG_APP_ENV=production,RAG_STORE_BACKEND=pgvector,RAG_SEED_ON_STARTUP=true" \
  --update-secrets "RAG_DATABASE_URL=vetting-kb-db-url:latest,RAG_API_KEY=vetting-kb-api-key:latest"
```

---

## Testing & Quality Gates

```bash
# Lint & format verification
ruff check src tests
ruff format --check src tests

# Unit, integration, and golden evaluation suites
pytest -m "unit or integration"
pytest -m eval

# Generate JSON + Markdown benchmark report
python -m hybrid_rag_kb.evals.runner --output-dir evals/reports
```

---

## Project Structure

```text
hybrid-rag-vetting-kb/
├── .github/
│   ├── ISSUE_TEMPLATE/             # Bug report & feature request templates
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── workflows/ci.yml            # Python 3.11-3.13 CI + live pgvector:pg16 E2E job
├── deploy/
│   ├── aws/
│   │   ├── apprunner.yaml          # AWS App Runner deployment config
│   │   └── ecs-task-definition.json # AWS ECS Fargate + RDS pgvector + Secrets Manager
│   └── cloudrun/
│       ├── cloudbuild.yaml         # Google Cloud Build -> Artifact Registry -> Cloud Run
│       └── service.yaml            # Knative / Cloud Run declarative manifest
├── docs/
│   ├── ARCHITECTURE.md             # Deep architecture, SQL CTEs, RRF math & citation invariants
│   └── DEPLOYMENT.md               # Step-by-step Google Cloud Run & AWS deployment guides
├── evals/
│   └── golden_queries.json         # 14 golden retrieval & paraphrase evaluation cases
├── sql/
│   └── 001_init_pgvector.sql       # PostgreSQL 16 + pgvector HNSW, GIN FTS & audit schema
├── src/hybrid_rag_kb/
│   ├── api/
│   │   ├── app.py                  # FastAPI endpoints, probes, Bearer auth & lifespan
│   │   └── static/index.html       # Built-in Interactive Hybrid RAG Explorer UI
│   ├── citations/
│   │   └── verifier.py             # Deterministic verbatim quote & dual-grounding auditor
│   ├── evals/
│   │   └── runner.py               # Vector vs. Keyword vs. Hybrid RRF benchmark runner
│   ├── ingestion/
│   │   ├── chunker.py              # Clause-, turn-, and section-aware offset chunker
│   │   └── seed_corpus.py          # Curated rubrics, transcripts & calibration eval notes
│   ├── models/
│   │   └── schemas.py              # Strictly typed Pydantic v2 contracts
│   ├── pipeline/
│   │   └── rag_pipeline.py         # LangChain LCEL hybrid retrieval & cited vetting pipeline
│   ├── retrieval/
│   │   ├── embeddings.py           # LangChain Embeddings (Deterministic / OpenAI / Gemini)
│   │   └── retriever.py            # LangChain BaseRetriever (HybridPGVectorRetriever)
│   ├── storage/
│   │   ├── base.py                 # Storage protocol
│   │   ├── memory_store.py         # Zero-dependency hybrid RRF store
│   │   └── pgvector_store.py       # Production PostgreSQL + pgvector HNSW + GIN FTS store
│   └── config.py                   # pydantic-settings runtime configuration
├── tests/
│   ├── test_unit_core.py           # Chunking, embeddings, SQL builder & verifier unit tests
│   ├── test_integration_api.py     # FastAPI & LangChain retriever integration tests
│   └── test_eval_benchmark.py      # Golden Recall@5, MRR@5 & 100% citation quality gates
├── Dockerfile                      # Multi-stage production container (non-root, $PORT)
├── docker-compose.yml              # Local PostgreSQL 16 (pgvector) + FastAPI stack
├── Makefile
├── pyproject.toml
├── CHANGELOG.md
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
└── LICENSE                         # MIT License
```

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
