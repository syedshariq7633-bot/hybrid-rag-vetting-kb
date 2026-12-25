# Deployment Guide — Google Cloud Run & AWS (App Runner / ECS Fargate)

`hybrid-rag-vetting-kb` ships with a production multi-stage `Dockerfile` (non-root user, dynamic `$PORT` binding via Gunicorn + Uvicorn workers, `/health` & `/ready` probes) and declarative deployment configs for both **Google Cloud Run** and **AWS**.

---

## Option A: Local Full Stack with Docker Compose (`pgvector/pgvector:pg16`)

Run the complete PostgreSQL 16 + `pgvector` + FastAPI stack locally in one command:

```bash
docker compose up --build
```

- Postgres boots with `sql/001_init_pgvector.sql` automatically applied (creating `vector`, `pg_trgm`, HNSW, and GIN indexes).
- FastAPI binds to `http://localhost:8080`, seeds the curated rubric/transcript/eval corpus, and serves:
  - Interactive Explorer UI: `http://localhost:8080/`
  - OpenAPI Swagger Docs: `http://localhost:8080/docs`
  - Health Check: `http://localhost:8080/health`

---

## Option B: Google Cloud Run + Cloud SQL for PostgreSQL (`pgvector`) — Recommended

This mirrors the serverless deployment topology used across the GeM platform: **Cloud Run** for stateless FastAPI scaling + **Cloud SQL for PostgreSQL 16** with `pgvector` over the managed Unix socket connector.

### 1. Provision Cloud SQL PostgreSQL 16 & Enable `pgvector`

```bash
export PROJECT_ID="your-gcp-project-id"
export REGION="us-central1"
export INSTANCE_NAME="vetting-pgvector-db"
export DB_NAME="vetting_kb"
export DB_USER="vetting"
export DB_PASS="REPLACE_WITH_STRONG_PASSWORD"

gcloud config set project "$PROJECT_ID"
gcloud services enable run.googleapis.com sqladmin.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com

gcloud sql instances create "$INSTANCE_NAME" \
  --database-version=POSTGRES_16 \
  --tier=db-custom-2-4096 \
  --region="$REGION" \
  --storage-type=SSD \
  --storage-size=20GB

gcloud sql databases create "$DB_NAME" --instance="$INSTANCE_NAME"
gcloud sql users create "$DB_USER" --instance="$INSTANCE_NAME" --password="$DB_PASS"
```

### 2. Store Secrets in Google Secret Manager

```bash
# Cloud SQL Unix socket connection string used by psycopg inside Cloud Run
echo -n "postgresql://${DB_USER}:${DB_PASS}@/${DB_NAME}?host=/cloudsql/${PROJECT_ID}:${REGION}:${INSTANCE_NAME}" \
  | gcloud secrets create vetting-kb-db-url --data-file=-

# Optional API key to protect deployed endpoints
echo -n "REPLACE_WITH_BEARER_TOKEN" \
  | gcloud secrets create vetting-kb-api-key --data-file=-
```

Grant the Cloud Run service account `roles/cloudsql.client` and `roles/secretmanager.secretAccessor`.

### 3. Build & Deploy via Cloud Build (or Direct `gcloud run deploy`)

**Using `deploy/cloudrun/cloudbuild.yaml`:**

```bash
gcloud artifacts repositories create vetting-platform \
  --repository-format=docker \
  --location="$REGION"

gcloud builds submit --config=deploy/cloudrun/cloudbuild.yaml \
  --substitutions="_REGION=${REGION},_CLOUDSQL_INSTANCE=${PROJECT_ID}:${REGION}:${INSTANCE_NAME}"
```

**Or direct source deployment:**

```bash
gcloud run deploy hybrid-rag-vetting-kb \
  --source . \
  --region "$REGION" \
  --allow-unauthenticated \
  --port 8080 \
  --cpu 2 \
  --memory 1Gi \
  --min-instances 1 \
  --max-instances 20 \
  --concurrency 40 \
  --cpu-boost \
  --add-cloudsql-instances "${PROJECT_ID}:${REGION}:${INSTANCE_NAME}" \
  --set-env-vars "RAG_APP_ENV=production,RAG_STORE_BACKEND=pgvector,RAG_SEED_ON_STARTUP=true" \
  --update-secrets "RAG_DATABASE_URL=vetting-kb-db-url:latest,RAG_API_KEY=vetting-kb-api-key:latest"
```

### 4. Verify the Cloud Run Endpoint

```bash
SERVICE_URL=$(gcloud run services describe hybrid-rag-vetting-kb --region "$REGION" --format='value(status.url)')
curl -s "${SERVICE_URL}/health" | jq .
```

> **Cloud Run Production Notes:**
> - `--cpu-boost` reduces cold-start latency during Gunicorn worker boot.
> - `--min-instances 1` keeps the `psycopg_pool` connection pool warm and eliminates cold starts for interactive vetting queries.
> - `RAG_PG_POOL_MAX_SIZE=8` keeps per-container PostgreSQL connections bounded so horizontal autoscaling does not exhaust Cloud SQL `max_connections`.

---

## Option C: AWS Deployment (App Runner or ECS Fargate + Amazon RDS PostgreSQL `pgvector`)

### 1. Provision Amazon RDS for PostgreSQL 16 (with `pgvector` Extension)

Amazon RDS for PostgreSQL 15.2+ and 16+ ship with `pgvector` pre-installed. Create an RDS PostgreSQL 16 instance in your private VPC subnets, then store the connection URL in **AWS Secrets Manager** under `vetting-kb/database-url`:

```text
postgresql://vetting:STRONG_PASSWORD@vetting-pgvector.xxxxxxxx.us-east-1.rds.amazonaws.com:5432/vetting_kb?sslmode=require
```

### 2. Push Image to Amazon ECR

```bash
export AWS_REGION="us-east-1"
export ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export ECR_URI="${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/hybrid-rag-vetting-kb"

aws ecr create-repository --repository-name hybrid-rag-vetting-kb --region "$AWS_REGION"
aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

docker build -t "${ECR_URI}:latest" .
docker push "${ECR_URI}:latest"
```

### 3a. Deploy via AWS App Runner

- Use `deploy/aws/apprunner.yaml` for source-based builds, OR point App Runner directly at `${ECR_URI}:latest` on port `8080`.
- Attach a **VPC Connector** pointing to the RDS private subnets and configure `RAG_DATABASE_URL` and `RAG_API_KEY` from AWS Secrets Manager.
- Configure Health Check path to `/health`.

### 3b. Deploy via AWS ECS Fargate

Register and deploy `deploy/aws/ecs-task-definition.json` behind an Application Load Balancer (ALB) with target group health check set to `GET /health` (200 OK):

```bash
aws ecs register-task-definition --cli-input-json file://deploy/aws/ecs-task-definition.json
```

---

## Enabling Live OpenAI or Gemini Embeddings & Synthesis

By default, the service runs with `RAG_EMBEDDING_PROVIDER=deterministic` and `RAG_LLM_PROVIDER=deterministic` for zero-key reproducibility and predictable CI. To enable live models in production:

1. Install extras in your image or environment: `pip install ".[prod,openai]"` (or `.[prod,gemini]`).
2. Set environment variables:
   - `RAG_EMBEDDING_PROVIDER=openai`
   - `RAG_EMBEDDING_MODEL=text-embedding-3-small`
   - `RAG_EMBEDDING_DIM=1536` (and update `vector(384)` → `vector(1536)` in `sql/001_init_pgvector.sql` before initializing)
   - `RAG_LLM_PROVIDER=openai`
   - `RAG_LLM_MODEL=gpt-4o-mini`
   - `OPENAI_API_KEY` (via Secret Manager / AWS Secrets Manager)
