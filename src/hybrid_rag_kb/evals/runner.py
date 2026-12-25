"""Golden Evaluation Runner comparing Vector-Only, Keyword-Only, and Hybrid RRF retrieval.

Measures:
- Recall@3 and Recall@5
- Mean Reciprocal Rank (MRR@5)
- Normalized Discounted Cumulative Gain (nDCG@5)
- End-to-end Citation Verbatim Verification Rate (must equal 100%)
- Candidate Vetting Verdict Accuracy across Strong Hire, Borderline, and No-Hire profiles
- P50 and P95 retrieval latency
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from hybrid_rag_kb.config import Settings
from hybrid_rag_kb.ingestion.seed_corpus import seed_sample_corpus
from hybrid_rag_kb.models.schemas import (
    DomainTrack,
    HybridSearchRequest,
    MetadataFilter,
    RetrievalMode,
    VettingOutcome,
    VettingQueryRequest,
)
from hybrid_rag_kb.pipeline.rag_pipeline import HybridVettingRAGPipeline
from hybrid_rag_kb.retrieval.embeddings import DeterministicDomainEmbeddings
from hybrid_rag_kb.storage.memory_store import InMemoryHybridStore

DEFAULT_GOLDEN_PATH = Path(__file__).resolve().parents[3] / "evals" / "golden_queries.json"


def _compute_ndcg(retrieved_ids: list[str], expected_ids: set[str], k: int = 5) -> float:
    dcg = 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in expected_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(expected_ids), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def run_benchmark(golden_path: Path | None = None) -> dict[str, Any]:
    """Execute full retrieval ablation + citation-grounding vetting benchmark."""
    path = golden_path or DEFAULT_GOLDEN_PATH
    cases: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))

    settings = Settings(
        store_backend="memory", embedding_provider="deterministic", llm_provider="deterministic"
    )
    store = InMemoryHybridStore(rrf_k=settings.rrf_k)
    store.initialize()
    embeddings = DeterministicDomainEmbeddings(dim=settings.embedding_dim)
    pipeline = HybridVettingRAGPipeline(settings=settings, store=store, embeddings=embeddings)
    seed_sample_corpus(pipeline)

    mode_results: dict[str, dict[str, Any]] = {}
    for mode in (RetrievalMode.VECTOR, RetrievalMode.KEYWORD, RetrievalMode.HYBRID):
        recall3_vals: list[float] = []
        recall5_vals: list[float] = []
        mrr5_vals: list[float] = []
        ndcg5_vals: list[float] = []
        latencies: list[float] = []

        for case in cases:
            expected = {cid.upper() for cid in case["expected_citation_ids"]}
            filters = MetadataFilter(**case.get("filters", {}))
            t0 = time.perf_counter()
            res = pipeline.search(
                HybridSearchRequest(
                    query=case["query"],
                    mode=mode,
                    top_k=5,
                    alpha=0.55,
                    filters=filters,
                )
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)
            retrieved = [h.citation_id.upper() for h in res.hits]

            hit3 = len(expected & set(retrieved[:3])) / len(expected)
            hit5 = len(expected & set(retrieved[:5])) / len(expected)
            rr = 0.0
            for idx, cid in enumerate(retrieved[:5], start=1):
                if cid in expected:
                    rr = 1.0 / idx
                    break
            ndcg = _compute_ndcg(retrieved, expected, k=5)

            recall3_vals.append(hit3)
            recall5_vals.append(hit5)
            mrr5_vals.append(rr)
            ndcg5_vals.append(ndcg)

        latencies_sorted = sorted(latencies)
        p95_idx = min(len(latencies_sorted) - 1, int(math.ceil(0.95 * len(latencies_sorted))) - 1)
        mode_results[mode.value] = {
            "queries": len(cases),
            "recall_at_3": round(statistics.mean(recall3_vals), 4),
            "recall_at_5": round(statistics.mean(recall5_vals), 4),
            "mrr_at_5": round(statistics.mean(mrr5_vals), 4),
            "ndcg_at_5": round(statistics.mean(ndcg5_vals), 4),
            "p50_latency_ms": round(statistics.median(latencies_sorted), 2),
            "p95_latency_ms": round(latencies_sorted[p95_idx], 2),
        }

    # End-to-end citation-tracked vetting verification across 4 reference candidates
    vetting_cases = [
        (
            "CAND-101",
            DomainTrack.APPLIED_AI,
            "Evaluate candidate for Staff Applied AI hybrid pgvector retrieval, citation verification, and guardrails.",
            {VettingOutcome.STRONG_HIRE},
        ),
        (
            "CAND-102",
            DomainTrack.APPLIED_AI,
            "Evaluate candidate for Staff Applied AI hybrid retrieval, automated evals, and citation verification.",
            {VettingOutcome.BORDERLINE, VettingOutcome.HIRE},
        ),
        (
            "CAND-103",
            DomainTrack.APPLIED_AI,
            "Evaluate candidate for Staff Applied AI hybrid pgvector retrieval, evals, and prompt-injection guardrails.",
            {VettingOutcome.NO_HIRE},
        ),
        (
            "CAND-201",
            DomainTrack.BACKEND_DISTRIBUTED,
            "Evaluate candidate for Senior Backend PostgreSQL indexing, transactional outbox idempotency, and postmortems.",
            {VettingOutcome.STRONG_HIRE},
        ),
    ]

    vetting_records: list[dict[str, Any]] = []
    for cand_id, track, question, accepted_verdicts in vetting_cases:
        resp = pipeline.query_vetting(
            VettingQueryRequest(
                question=question,
                candidate_id=cand_id,
                domain_track=track,
                top_k=8,
            )
        )
        verdict_ok = resp.decision.verdict in accepted_verdicts
        vetting_records.append(
            {
                "candidate_id": cand_id,
                "verdict": resp.decision.verdict.value,
                "expected": sorted(v.value for v in accepted_verdicts),
                "verdict_matched": verdict_ok,
                "overall_score": resp.decision.overall_score,
                "audit_passed": resp.citation_audit.passed,
                "verbatim_verification_rate": resp.citation_audit.verbatim_verification_rate,
                "dual_grounding": resp.citation_audit.has_dual_grounding,
                "total_ms": resp.telemetry.total_ms,
            }
        )

    verdict_accuracy = round(
        sum(1 for r in vetting_records if r["verdict_matched"]) / len(vetting_records), 4
    )
    citation_rate = round(
        statistics.mean(r["verbatim_verification_rate"] for r in vetting_records), 4
    )
    audit_pass_rate = round(
        sum(1 for r in vetting_records if r["audit_passed"]) / len(vetting_records), 4
    )

    return {
        "retrieval_comparison": mode_results,
        "vetting_evaluation": {
            "cases": vetting_records,
            "verdict_accuracy": verdict_accuracy,
            "mean_verbatim_citation_rate": citation_rate,
            "audit_pass_rate": audit_pass_rate,
        },
    }


def _render_markdown(report: dict[str, Any]) -> str:
    comp = report["retrieval_comparison"]
    vet = report["vetting_evaluation"]
    lines = [
        "# Hybrid RAG Knowledge Base — Golden Evaluation Report",
        "",
        "## 1. Retrieval Ablation (Vector-Only vs. Keyword-Only vs. Hybrid RRF)",
        "",
        "| Mode | Queries | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | P50 (ms) | P95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode in ("vector", "keyword", "hybrid"):
        m = comp[mode]
        lines.append(
            f"| **{mode.upper()}** | {m['queries']} | {m['recall_at_3']:.4f} | "
            f"{m['recall_at_5']:.4f} | {m['mrr_at_5']:.4f} | {m['ndcg_at_5']:.4f} | "
            f"{m['p50_latency_ms']:.2f} | {m['p95_latency_ms']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## 2. End-to-End Citation-Tracked Vetting Verification",
            "",
            f"- **Verdict Accuracy:** {vet['verdict_accuracy'] * 100:.1f}%",
            f"- **Verbatim Citation Verification Rate:** {vet['mean_verbatim_citation_rate'] * 100:.1f}%",
            f"- **Citation Audit Pass Rate:** {vet['audit_pass_rate'] * 100:.1f}%",
            "",
            "| Candidate | Verdict | Score | Verbatim Rate | Dual Grounding | Audit Passed | Latency (ms) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in vet["cases"]:
        lines.append(
            f"| `{row['candidate_id']}` | `{row['verdict']}` | {row['overall_score']:.2f} | "
            f"{row['verbatim_verification_rate'] * 100:.1f}% | {row['dual_grounding']} | "
            f"{row['audit_passed']} | {row['total_ms']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hybrid RAG golden evaluation benchmark.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write JSON and Markdown benchmark reports.",
    )
    args = parser.parse_args()

    report = run_benchmark()
    md = _render_markdown(report)
    print(md)

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "benchmark_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        (args.output_dir / "benchmark_report.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
