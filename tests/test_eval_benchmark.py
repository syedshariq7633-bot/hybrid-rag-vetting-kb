"""Golden evaluation tests enforcing retrieval quality and 100% citation grounding gates."""

from __future__ import annotations

import pytest

from hybrid_rag_kb.evals.runner import run_benchmark


@pytest.mark.eval
def test_hybrid_rrf_meets_quality_gates_and_beats_single_modal_baselines() -> None:
    report = run_benchmark()
    comp = report["retrieval_comparison"]
    vet = report["vetting_evaluation"]

    hybrid = comp["hybrid"]
    vector = comp["vector"]
    keyword = comp["keyword"]

    # Hybrid RRF quality gates
    assert hybrid["recall_at_5"] >= 0.90, f"Hybrid Recall@5 too low: {hybrid}"
    assert hybrid["mrr_at_5"] >= 0.85, f"Hybrid MRR@5 too low: {hybrid}"
    assert hybrid["ndcg_at_5"] >= 0.85, f"Hybrid nDCG@5 too low: {hybrid}"

    # Hybrid must match or outperform pure vector and pure keyword baselines on Recall@5
    assert hybrid["recall_at_5"] >= vector["recall_at_5"]
    assert hybrid["recall_at_5"] >= keyword["recall_at_5"]

    # Strict zero-hallucination citation grounding & vetting alignment gates
    assert vet["mean_verbatim_citation_rate"] == 1.0
    assert vet["audit_pass_rate"] == 1.0
    assert vet["verdict_accuracy"] == 1.0
