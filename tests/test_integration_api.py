"""Integration tests for FastAPI endpoints, LangChain BaseRetriever, and citation-tracked vetting."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from hybrid_rag_kb.api.app import create_app
from hybrid_rag_kb.config import Settings


@pytest.fixture()
def client() -> TestClient:
    settings = Settings(
        app_env="test",
        store_backend="memory",
        embedding_provider="deterministic",
        llm_provider="deterministic",
        seed_on_startup=True,
    )
    app = create_app(settings=settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.integration
def test_health_ready_and_explorer_ui(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["status"] == "ok"
    assert payload["backend"] == "memory"
    assert payload["documents_indexed"] >= 8
    assert payload["chunks_indexed"] >= 20

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["ready"] is True

    ui = client.get("/")
    assert ui.status_code == 200
    assert "Hybrid RAG Knowledge Base" in ui.text


@pytest.mark.integration
def test_hybrid_search_and_metadata_filtering(client: TestClient) -> None:
    # Exact clause ID + doc_type filter
    resp = client.post(
        "/v1/search/hybrid",
        json={
            "query": "RUB-AI-1.2 verbatim citation verification",
            "mode": "hybrid",
            "top_k": 3,
            "filters": {"doc_types": ["rubric"], "domain_track": "applied_ai"},
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_hits"] >= 1
    assert data["hits"][0]["citation_id"] == "RUB-AI-1.2"
    assert all(hit["doc_type"] == "rubric" for hit in data["hits"])

    # Candidate-scoped transcript filter
    cand_resp = client.post(
        "/v1/search/hybrid",
        json={
            "query": "EXPLAIN ANALYZE partitioning PgBouncer p99 latency",
            "mode": "hybrid",
            "top_k": 3,
            "filters": {"candidate_id": "CAND-201"},
        },
    )
    assert cand_resp.status_code == 200
    cand_hits = cand_resp.json()["hits"]
    assert len(cand_hits) >= 1
    assert all(h["candidate_id"] == "CAND-201" for h in cand_hits)
    assert cand_hits[0]["citation_id"] == "TRN-CAND-201:11:46"


@pytest.mark.integration
def test_vetting_decisions_and_verbatim_citation_resolution(client: TestClient) -> None:
    # Strong Hire candidate (CAND-101)
    strong = client.post(
        "/v1/vetting/query",
        json={
            "question": "Does Elena Vance meet the Staff Applied AI bar for pgvector hybrid retrieval, citation verification, and guardrails?",
            "candidate_id": "CAND-101",
            "domain_track": "applied_ai",
            "top_k": 8,
        },
    )
    assert strong.status_code == 200
    s_data = strong.json()
    assert s_data["decision"]["verdict"] == "strong_hire"
    assert s_data["citation_audit"]["passed"] is True
    assert s_data["citation_audit"]["verbatim_verification_rate"] == 1.0
    assert s_data["citation_audit"]["has_dual_grounding"] is True

    # Resolve one of the returned citations via GET /v1/citations/{id}
    first_cit_id = s_data["citations"][0]["citation_id"]
    cit_detail = client.get(f"/v1/citations/{first_cit_id}")
    assert cit_detail.status_code == 200
    assert cit_detail.json()["citation_id"] == first_cit_id
    assert len(cit_detail.json()["surrounding_context"]) >= len(cit_detail.json()["verbatim_text"])

    # Red-flag / Prompt-Injection candidate (CAND-103) must receive NO_HIRE
    weak = client.post(
        "/v1/vetting/query",
        json={
            "question": "Evaluate Jordan Blake on Staff Applied AI hybrid retrieval, evals, and prompt-injection guardrails.",
            "candidate_id": "CAND-103",
            "domain_track": "applied_ai",
            "top_k": 8,
        },
    )
    assert weak.status_code == 200
    w_data = weak.json()
    assert w_data["decision"]["verdict"] == "no_hire"
    assert w_data["citation_audit"]["passed"] is True
    assert any("Red-flag signal" in r for r in w_data["decision"]["identified_risks"])

    # Unknown candidate returns INSUFFICIENT_EVIDENCE safely
    missing = client.post(
        "/v1/vetting/query",
        json={
            "question": "Evaluate CAND-999 against Staff Applied AI rubric.",
            "candidate_id": "CAND-999",
            "domain_track": "applied_ai",
        },
    )
    assert missing.status_code == 200
    assert missing.json()["decision"]["verdict"] == "insufficient_evidence"

    # Audit log recorded all queries
    logs = client.get("/v1/audit/logs")
    assert logs.status_code == 200
    assert logs.json()["count"] >= 3


@pytest.mark.integration
def test_document_ingest_retrieve_and_delete_lifecycle(client: TestClient) -> None:
    ingest = client.post(
        "/v1/documents/ingest",
        json={
            "document_id": "transcript-cand-777",
            "title": "Interview Transcript — Samira Patel (CAND-777)",
            "doc_type": "transcript",
            "domain_track": "ml_systems",
            "seniority": "senior",
            "candidate_id": "CAND-777",
            "candidate_name": "Samira Patel",
            "tags": ["triton", "quantization"],
            "content": (
                "[03:10] [Q1] Interviewer: How did you optimize embedding inference latency?\n"
                "[03:25] [Q1] Candidate: We deployed ONNX INT8 quantization on Triton Inference Server "
                "with dynamic batching, cutting p95 embedding latency from 90ms to 19ms at 400 QPS."
            ),
        },
    )
    assert ingest.status_code == 201
    ing_data = ingest.json()
    assert ing_data["document_id"] == "transcript-cand-777"
    assert ing_data["citation_ids"] == ["TRN-CAND-777:03:25"]

    fetched = client.get("/v1/documents/transcript-cand-777")
    assert fetched.status_code == 200
    assert fetched.json()["chunk_count"] == 1

    # Verify LangChain BaseRetriever.invoke() returns LangChain Document objects with citation metadata
    retriever = client.app.state.pipeline.retriever
    docs = retriever.invoke("Triton ONNX INT8 quantization p95 19ms")
    assert len(docs) >= 1
    assert any(d.metadata["citation_id"] == "TRN-CAND-777:03:25" for d in docs)

    deleted = client.delete("/v1/documents/transcript-cand-777")
    assert deleted.status_code == 200
    assert client.get("/v1/documents/transcript-cand-777").status_code == 404


@pytest.mark.integration
def test_optional_bearer_api_key_protection() -> None:
    settings = Settings(
        app_env="test",
        store_backend="memory",
        seed_on_startup=False,
        api_key="super-secret-token",
    )
    app = create_app(settings=settings)
    with TestClient(app) as secured:
        # Health remains open for Cloud Run / ECS probes
        assert secured.get("/health").status_code == 200
        # Protected endpoints reject missing or wrong token
        assert secured.get("/v1/documents").status_code == 401
        assert (
            secured.get("/v1/documents", headers={"Authorization": "Bearer wrong"}).status_code
            == 401
        )
        assert (
            secured.get(
                "/v1/documents", headers={"Authorization": "Bearer super-secret-token"}
            ).status_code
            == 200
        )
