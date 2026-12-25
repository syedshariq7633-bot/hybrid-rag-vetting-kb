# =============================================================================
# Production Multi-Stage Dockerfile (Google Cloud Run & AWS App Runner / ECS)
# =============================================================================
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

COPY pyproject.toml LICENSE README.md ./
COPY src ./src

RUN python -m pip install --upgrade pip \
    && python -m pip wheel --wheel-dir /wheels ".[prod]"

# -----------------------------------------------------------------------------
# Final minimal runtime image (non-root user, dynamic $PORT support)
# -----------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    RAG_HOST=0.0.0.0 \
    RAG_PORT=8080 \
    RAG_APP_ENV=production

WORKDIR /app

COPY --from=builder /wheels /wheels
RUN python -m pip install --no-cache-dir --no-index --find-links=/wheels /wheels/*.whl \
    && rm -rf /wheels

COPY sql ./sql
COPY evals ./evals

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", 8080)}/health')" || exit 1

# Cloud Run & AWS App Runner inject $PORT at runtime; Gunicorn + UvicornWorker handles SIGTERM cleanly
CMD ["sh", "-c", "exec gunicorn hybrid_rag_kb.api.app:app --worker-class uvicorn.workers.UvicornWorker --workers 2 --bind 0.0.0.0:${PORT:-8080} --timeout 120 --graceful-timeout 30"]
