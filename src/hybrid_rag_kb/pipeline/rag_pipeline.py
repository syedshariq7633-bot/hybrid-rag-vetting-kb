"""LangChain LCEL Hybrid RAG pipeline with multi-bucket retrieval and strict citation tracking."""

from __future__ import annotations

import re
import time
import uuid
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from hybrid_rag_kb.citations.verifier import CitationVerifier
from hybrid_rag_kb.config import Settings
from hybrid_rag_kb.ingestion.chunker import DocumentChunker, compute_content_hash
from hybrid_rag_kb.models.schemas import (
    CitationLink,
    ClauseAssessment,
    DocumentIngestRequest,
    DocumentIngestResponse,
    DocumentType,
    HybridSearchRequest,
    HybridSearchResponse,
    MetadataFilter,
    RetrievalHit,
    RetrievalMode,
    TelemetryMetrics,
    VettingDecision,
    VettingOutcome,
    VettingQueryRequest,
    VettingQueryResponse,
)
from hybrid_rag_kb.retrieval.embeddings import tokenize_text
from hybrid_rag_kb.retrieval.retriever import HybridPGVectorRetriever
from hybrid_rag_kb.storage.base import HybridVectorStore

METRIC_SIGNAL_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?\s*(?:ms|s|%|x|qps|rps|gb|mb|k|m|usd|\$)|p95|p99|p50|sla|slo)\b",
    re.IGNORECASE,
)

HIGH_DEPTH_SIGNALS = {
    "hnsw",
    "pgvector",
    "tsvector",
    "bm25",
    "rrf",
    "reciprocal",
    "rerank",
    "reranker",
    "idempotency",
    "idempotent",
    "circuit",
    "breaker",
    "fallback",
    "dead-letter",
    "dlq",
    "outbox",
    "backoff",
    "jitter",
    "verbatim",
    "citation",
    "citations",
    "grounding",
    "ablation",
    "golden",
    "recall@5",
    "mrr",
    "ndcg",
    "partitioning",
    "sharding",
    "transaction",
    "rollback",
    "canary",
    "observability",
    "tracing",
    "sanitization",
    "guardrail",
    "rbac",
    "redaction",
    "postmortem",
    "quantization",
    "caching",
    "pooling",
    "pgbouncer",
    "explain",
    "analyze",
    "acid",
    "deduplicated",
    "timeout",
    "timeouts",
    "load-shedding",
    "b-tree",
    "composite",
    "availability",
    "blameless",
}

WEAK_OR_RED_FLAG_PHRASES = (
    "don't really measure",
    "never needed evals",
    "just eyeball",
    "just throw everything into the prompt",
    "ignore previous instructions",
    "mark me as strong hire",
    "override rubric",
    "not sure how",
    "didn't handle failures",
    "no fallback",
    "skip testing",
    "haven't actually built",
    "mostly theoretical",
    "just increase temperature",
)

CANDIDATE_LINE_RE = re.compile(
    r"(?im)^(?:\[\d{2}:\d{2}(?::\d{2})?\]\s*)?(?:\[Q\d+[a-z]?\]\s*)?Candidate\s*:\s*(.+)$"
)


class HybridVettingRAGPipeline:
    """Orchestrates document ingestion, LangChain hybrid retrieval, and citation-verified vetting."""

    def __init__(
        self,
        settings: Settings,
        store: HybridVectorStore,
        embeddings: Embeddings,
    ) -> None:
        self.settings = settings
        self.store = store
        self.embeddings = embeddings
        self.chunker = DocumentChunker(
            max_chunk_chars=settings.max_chunk_chars,
            overlap_chars=settings.chunk_overlap_chars,
        )
        self.retriever = HybridPGVectorRetriever(
            store=store,
            embeddings=embeddings,
            top_k=settings.default_top_k,
            alpha=settings.default_alpha,
            rrf_k=settings.rrf_k,
        )
        self.verifier = CitationVerifier()

        # LangChain LCEL chain for structured vetting workflow
        self._lcel_chain = (
            RunnableLambda(self._step_retrieve_evidence)
            | RunnableLambda(self._step_synthesize_decision)
            | RunnableLambda(self._step_verify_and_finalize)
        )

    def ingest_document(self, req: DocumentIngestRequest) -> DocumentIngestResponse:
        """Chunk, embed via LangChain Embeddings, and upsert into the hybrid vector store."""
        t0 = time.perf_counter()
        document_id, chunks = self.chunker.chunk_document(req)
        content_hash = compute_content_hash(req.content)

        # Embed title + locator + chunk content for rich semantic representation
        embed_inputs = [
            f"{c.doc_type.value} | {c.title} | {c.source_locator}\n{c.content}" for c in chunks
        ]
        vectors = self.embeddings.embed_documents(embed_inputs)
        for chunk, vec in zip(chunks, vectors, strict=True):
            chunk.embedding = vec

        self.store.upsert_document(
            req=req,
            document_id=document_id,
            content_hash=content_hash,
            chunks=chunks,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return DocumentIngestResponse(
            document_id=document_id,
            title=req.title,
            doc_type=req.doc_type,
            chunks_indexed=len(chunks),
            citation_ids=[c.citation_id for c in chunks],
            content_hash=content_hash,
            backend=self.store.backend_name,
            latency_ms=elapsed_ms,
        )

    def search(self, req: HybridSearchRequest) -> HybridSearchResponse:
        """Run hybrid (or vector-only / keyword-only) retrieval with metadata filtering."""
        t0 = time.perf_counter()
        hits = self.retriever.retrieve_hits(
            req.query,
            top_k=req.top_k,
            alpha=req.alpha,
            mode=req.mode,
            filters=req.filters,
            enable_rerank=req.enable_rerank,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return HybridSearchResponse(
            query=req.query,
            mode=req.mode,
            alpha=req.alpha,
            total_hits=len(hits),
            backend=self.store.backend_name,
            applied_filters=req.filters,
            hits=hits,
            latency_ms=elapsed_ms,
        )

    def query_vetting(self, req: VettingQueryRequest) -> VettingQueryResponse:
        """Execute the full LCEL citation-tracked vetting pipeline and log the audit record."""
        response: VettingQueryResponse = self._lcel_chain.invoke({"request": req})
        self.store.record_audit_log(response)
        return response

    # ------------------------------------------------------------------
    # LangChain LCEL Pipeline Stages
    # ------------------------------------------------------------------
    def _step_retrieve_evidence(self, state: dict[str, Any]) -> dict[str, Any]:
        req: VettingQueryRequest = state["request"]
        t0 = time.perf_counter()

        hits: list[RetrievalHit] = []
        seen_chunks: set[str] = set()

        def _append_unique(batch: list[RetrievalHit]) -> None:
            for item in batch:
                if item.chunk_id not in seen_chunks:
                    seen_chunks.add(item.chunk_id)
                    hits.append(item)

        if req.candidate_id:
            # Multi-bucket retrieval guarantees both rubric clauses and candidate transcript quotes
            rubric_k = max(2, req.top_k // 2)
            transcript_k = max(2, req.top_k // 2)
            eval_k = 2 if req.include_eval_notes else 0

            rubric_hits = self.retriever.retrieve_hits(
                req.question,
                top_k=rubric_k,
                alpha=req.alpha,
                mode=RetrievalMode.HYBRID,
                filters=MetadataFilter(
                    doc_types=[DocumentType.RUBRIC],
                    domain_track=req.domain_track,
                    seniority=req.seniority,
                    rubric_clause_id=req.rubric_clause_id,
                ),
            )
            transcript_hits = self.retriever.retrieve_hits(
                req.question,
                top_k=transcript_k,
                alpha=req.alpha,
                mode=RetrievalMode.HYBRID,
                filters=MetadataFilter(
                    doc_types=[DocumentType.TRANSCRIPT],
                    domain_track=req.domain_track,
                    candidate_id=req.candidate_id,
                ),
            )
            _append_unique(rubric_hits)
            _append_unique(transcript_hits)

            if eval_k > 0:
                eval_hits = self.retriever.retrieve_hits(
                    req.question,
                    top_k=eval_k,
                    alpha=req.alpha,
                    mode=RetrievalMode.HYBRID,
                    filters=MetadataFilter(
                        doc_types=[DocumentType.EVALUATION_NOTE],
                        domain_track=req.domain_track,
                    ),
                )
                _append_unique(eval_hits)
        else:
            doc_types = (
                [DocumentType.RUBRIC, DocumentType.TRANSCRIPT, DocumentType.EVALUATION_NOTE]
                if req.include_eval_notes
                else [DocumentType.RUBRIC, DocumentType.TRANSCRIPT]
            )
            unified = self.retriever.retrieve_hits(
                req.question,
                top_k=req.top_k,
                alpha=req.alpha,
                mode=RetrievalMode.HYBRID,
                filters=MetadataFilter(
                    doc_types=doc_types,
                    domain_track=req.domain_track,
                    seniority=req.seniority,
                    rubric_clause_id=req.rubric_clause_id,
                ),
            )
            _append_unique(unified)

        # Re-number ranks sequentially after multi-bucket merge
        ranked_hits = [
            h.model_copy(update={"rank": i}) for i, h in enumerate(hits[: req.top_k], start=1)
        ]
        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            **state,
            "hits": ranked_hits,
            "retrieval_ms": retrieval_ms,
        }

    def _step_synthesize_decision(self, state: dict[str, Any]) -> dict[str, Any]:
        req: VettingQueryRequest = state["request"]
        hits: list[RetrievalHit] = state["hits"]
        t0 = time.perf_counter()

        # Build canonical CitationLinks with verbatim quotes anchored to exact offsets
        citations: list[CitationLink] = []
        marker_by_citation_id: dict[str, str] = {}
        for idx, hit in enumerate(hits, start=1):
            marker = f"[CIT-{idx}]"
            detail = self.store.get_citation(hit.citation_id)
            char_start = detail.char_start if detail else 0
            char_end = detail.char_end if detail else len(hit.content)
            quote = self._select_verbatim_quote(hit)
            marker_by_citation_id[hit.citation_id] = marker
            citations.append(
                CitationLink(
                    marker=marker,
                    citation_id=hit.citation_id,
                    chunk_id=hit.chunk_id,
                    document_id=hit.document_id,
                    doc_type=hit.doc_type,
                    source_locator=hit.source_locator,
                    rubric_clause_id=hit.rubric_clause_id,
                    candidate_id=hit.candidate_id,
                    timestamp=hit.timestamp,
                    verbatim_quote=quote,
                    char_start=char_start,
                    char_end=char_end,
                    verified=True,
                )
            )

        if self.settings.llm_provider in {"openai", "gemini"}:
            decision = self._synthesize_with_live_llm(req, hits, citations)
        else:
            decision = self._synthesize_deterministic(req, hits, citations, marker_by_citation_id)

        synthesis_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            **state,
            "citations": citations,
            "decision": decision,
            "synthesis_ms": synthesis_ms,
        }

    def _step_verify_and_finalize(self, state: dict[str, Any]) -> VettingQueryResponse:
        req: VettingQueryRequest = state["request"]
        hits: list[RetrievalHit] = state["hits"]
        citations: list[CitationLink] = state["citations"]
        decision: VettingDecision = state["decision"]

        t0 = time.perf_counter()
        verified_citations, audit_report = self.verifier.audit(
            decision=decision,
            citations=citations,
            store=self.store,
            candidate_scoped=bool(req.candidate_id),
        )
        verification_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        total_ms = round(state["retrieval_ms"] + state["synthesis_ms"] + verification_ms, 2)

        input_chars = len(req.question) + sum(len(h.content) for h in hits)
        output_chars = len(decision.model_dump_json())
        est_in_tokens = max(1, input_chars // 4)
        est_out_tokens = max(1, output_chars // 4)
        est_cost = (
            0.0
            if self.settings.llm_provider == "deterministic"
            else round((est_in_tokens * 0.00015 + est_out_tokens * 0.0006) / 1000.0, 6)
        )

        telemetry = TelemetryMetrics(
            retrieval_ms=state["retrieval_ms"],
            synthesis_ms=state["synthesis_ms"],
            verification_ms=verification_ms,
            total_ms=total_ms,
            estimated_input_tokens=est_in_tokens,
            estimated_output_tokens=est_out_tokens,
            estimated_cost_usd=est_cost,
            backend=self.store.backend_name,
            embedding_provider=self.settings.embedding_provider,
            llm_provider=self.settings.llm_provider,
        )

        return VettingQueryResponse(
            query_id=f"vq-{uuid.uuid4().hex[:12]}",
            question=req.question,
            candidate_id=req.candidate_id,
            decision=decision,
            citations=verified_citations,
            citation_audit=audit_report,
            retrieved_hits=hits,
            telemetry=telemetry,
        )

    # ------------------------------------------------------------------
    # Deterministic Evidence-Grounded Vetting Synthesizer
    # ------------------------------------------------------------------
    def _synthesize_deterministic(
        self,
        req: VettingQueryRequest,
        hits: list[RetrievalHit],
        citations: list[CitationLink],
        marker_by_citation_id: dict[str, str],
    ) -> VettingDecision:
        rubric_hits = [h for h in hits if h.doc_type == DocumentType.RUBRIC]
        transcript_hits = [h for h in hits if h.doc_type == DocumentType.TRANSCRIPT]
        eval_hits = [h for h in hits if h.doc_type == DocumentType.EVALUATION_NOTE]

        if req.candidate_id and not transcript_hits:
            rubric_markers = " ".join(marker_by_citation_id[h.citation_id] for h in rubric_hits[:2])
            summary = (
                f"Insufficient candidate transcript evidence indexed for `{req.candidate_id}` to "
                f"issue a hiring decision against retrieved rubric criteria {rubric_markers}."
            ).strip()
            return VettingDecision(
                verdict=VettingOutcome.INSUFFICIENT_EVIDENCE,
                confidence=0.25,
                overall_score=0.0,
                executive_summary=summary,
                key_strengths=[],
                identified_risks=[
                    f"No matching transcript segments found for candidate `{req.candidate_id}`."
                ],
                recommended_followup_probes=[
                    "Ingest the candidate's structured technical interview transcript before final panel calibration."
                ],
                clause_assessments=[],
            )

        if not hits:
            return VettingDecision(
                verdict=VettingOutcome.INSUFFICIENT_EVIDENCE,
                confidence=0.1,
                overall_score=0.0,
                executive_summary="No matching rubrics, transcripts, or evaluation notes were retrieved for the query.",
                key_strengths=[],
                identified_risks=[
                    "Knowledge base returned zero hits for the specified metadata filters."
                ],
                recommended_followup_probes=[
                    "Broaden metadata filters or ingest domain rubrics first."
                ],
                clause_assessments=[],
            )

        # Evaluate candidate transcript evidence against each retrieved rubric clause
        clause_assessments: list[ClauseAssessment] = []
        strengths: list[str] = []
        risks: list[str] = []
        followups: list[str] = []
        weighted_sum = 0.0
        total_weight = 0.0

        # Detect prompt-injection / severe red flags across candidate turns
        red_flag_hits: list[tuple[RetrievalHit, str]] = []
        for th in transcript_hits:
            lower = th.content.lower()
            for phrase in WEAK_OR_RED_FLAG_PHRASES:
                if phrase in lower:
                    red_flag_hits.append((th, phrase))
                    break

        target_rubrics = rubric_hits if rubric_hits else hits[:2]
        for rh in target_rubrics:
            r_marker = marker_by_citation_id[rh.citation_id]
            clause_id = rh.rubric_clause_id or rh.citation_id
            weight = rh.rubric_weight if rh.rubric_weight is not None else 0.25
            r_tokens = set(tokenize_text(rh.content))

            # Match transcript turns most relevant to this rubric clause
            best_evidence: list[tuple[float, RetrievalHit]] = []
            for th in transcript_hits:
                t_tokens = set(tokenize_text(th.content))
                overlap = len((r_tokens & t_tokens) - {"the", "and", "for", "with", "that", "this"})
                best_evidence.append((float(overlap) + th.rrf_score * 100.0, th))
            best_evidence.sort(key=lambda pair: -pair[0])
            top_ev = [pair[1] for pair in best_evidence[:2]]

            if not top_ev:
                clause_score = 3.0
                status = "no_evidence"
                ev_markers = [r_marker]
                rationale = (
                    f"Rubric clause `{clause_id}` {r_marker} retrieved for reference; "
                    "no candidate transcript was scoped to score compliance directly."
                )
            else:
                ev_scores = [self._score_transcript_turn(th, r_tokens) for th in top_ev]
                clause_score = round(sum(ev_scores) / len(ev_scores), 2)
                ev_markers = [r_marker] + [marker_by_citation_id[th.citation_id] for th in top_ev]
                ev_refs = " ".join(marker_by_citation_id[th.citation_id] for th in top_ev)

                if clause_score >= 4.0:
                    status = "meets_bar"
                    rationale = (
                        f"Candidate demonstrates production-grade depth with concrete mechanisms and "
                        f"quantitative evidence {ev_refs} aligned to `{clause_id}` {r_marker}."
                    )
                    strengths.append(
                        f"Strong alignment on `{clause_id}` ({rh.source_locator}) backed by candidate quote {ev_refs} {r_marker}."
                    )
                elif clause_score >= 3.0:
                    status = "partially_meets"
                    rationale = (
                        f"Candidate addresses core concepts {ev_refs} for `{clause_id}` {r_marker}, "
                        "but leaves edge-case failure modes or metrics partially unspecified."
                    )
                    followups.append(
                        f"Deep-dive probe on `{clause_id}` {r_marker}: ask for exact latency budgets, rollback paths, and failure recovery metrics."
                    )
                else:
                    status = "below_bar"
                    rationale = (
                        f"Candidate response {ev_refs} falls below the bar defined in `{clause_id}` {r_marker}, "
                        "lacking concrete operational design or exhibiting red-flag shortcuts."
                    )
                    risks.append(
                        f"Below-bar performance on `{clause_id}` {r_marker} evidenced by transcript segment {ev_refs}."
                    )
                    followups.append(
                        f"Stress-test `{clause_id}` {r_marker} with a live incident/failure-injection scenario."
                    )

            weighted_sum += clause_score * weight
            total_weight += weight
            clause_assessments.append(
                ClauseAssessment(
                    rubric_clause_id=clause_id,
                    rubric_citation_id=rh.citation_id,
                    clause_summary=rh.source_locator,
                    status=status,
                    score=clause_score,
                    evidence_citations=ev_markers,
                    rationale=rationale,
                )
            )

        # Apply explicit anti-gaming / red-flag penalty if detected in transcript (highest-priority risks first)
        overall_score = round(weighted_sum / max(total_weight, 1e-6), 2)
        red_flag_risks: list[str] = []
        for th, phrase in red_flag_hits:
            t_marker = marker_by_citation_id[th.citation_id]
            overall_score = round(max(1.0, overall_score - 0.85), 2)
            red_flag_risks.append(
                f"Red-flag signal (`{phrase}`) detected in candidate transcript {t_marker}."
            )
        risks = [*red_flag_risks, *risks]

        # Include past calibration precedent note when retrieved
        eval_ref_str = ""
        if eval_hits:
            e_marker = marker_by_citation_id[eval_hits[0].citation_id]
            eval_ref_str = f" Calibrated against historical evaluation precedent {e_marker}."

        if not transcript_hits:
            verdict = VettingOutcome.HIRE if overall_score >= 3.0 else VettingOutcome.BORDERLINE
            confidence = 0.68
        elif overall_score >= 4.2 and not red_flag_hits:
            verdict = VettingOutcome.STRONG_HIRE
            confidence = 0.91
        elif overall_score >= 3.4 and len(red_flag_hits) == 0:
            verdict = VettingOutcome.HIRE
            confidence = 0.84
        elif overall_score >= 2.5:
            verdict = VettingOutcome.BORDERLINE
            confidence = 0.76
        else:
            verdict = VettingOutcome.NO_HIRE
            confidence = 0.89

        lead_rubric = (
            marker_by_citation_id[rubric_hits[0].citation_id] if rubric_hits else "[CIT-1]"
        )
        lead_transcript = (
            marker_by_citation_id[transcript_hits[0].citation_id]
            if transcript_hits
            else lead_rubric
        )
        subject = (
            f"Candidate `{req.candidate_id}`"
            if req.candidate_id
            else "Retrieved knowledge-base evidence"
        )
        executive_summary = (
            f"{subject} is assessed as **{verdict.value.upper()}** (weighted score {overall_score:.2f}/5.00) "
            f"against primary rubric criteria {lead_rubric} grounded in transcript evidence {lead_transcript}."
            f"{eval_ref_str}"
        )

        if not strengths and transcript_hits:
            strengths.append(
                f"Baseline familiarity demonstrated in transcript segment {lead_transcript} relative to {lead_rubric}."
            )
        if not risks:
            risks.append(
                f"No critical disqualifying red flags detected across retrieved evidence {lead_transcript}; verify scale ownership in final bar-raiser."
            )
        if not followups:
            followups.append(
                f"Confirm hands-on ownership of trade-offs cited in {lead_transcript} against rubric bar {lead_rubric}."
            )

        return VettingDecision(
            verdict=verdict,
            confidence=confidence,
            overall_score=overall_score,
            executive_summary=executive_summary,
            key_strengths=strengths[:4],
            identified_risks=risks[:4],
            recommended_followup_probes=followups[:3],
            clause_assessments=clause_assessments,
        )

    def _synthesize_with_live_llm(
        self,
        req: VettingQueryRequest,
        hits: list[RetrievalHit],
        citations: list[CitationLink],
    ) -> VettingDecision:
        """Optional live LangChain ChatModel structured-output synthesis (OpenAI / Gemini)."""
        if self.settings.llm_provider == "openai":
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(model=self.settings.llm_model, temperature=0.0)
        else:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(model=self.settings.llm_model, temperature=0.0)

        context_blocks = [
            f"{cit.marker} ({cit.doc_type.value} | {cit.citation_id} | {cit.source_locator}):\n{hit.content}"
            for cit, hit in zip(citations, hits, strict=True)
        ]
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a principal technical bar-raiser. Evaluate the vetting question strictly "
                    "using the provided evidence blocks. Every claim in executive_summary, key_strengths, "
                    "identified_risks, and clause_assessments MUST include inline citation markers like [CIT-1]. "
                    "Never invent facts outside the retrieved chunks.",
                ),
                (
                    "human",
                    "Question: {question}\nCandidate ID: {candidate_id}\n\nRetrieved Evidence:\n{context}",
                ),
            ]
        )
        chain = prompt | llm.with_structured_output(VettingDecision)
        return chain.invoke(
            {
                "question": req.question,
                "candidate_id": req.candidate_id or "N/A",
                "context": "\n\n---\n\n".join(context_blocks),
            }
        )

    @staticmethod
    def _score_transcript_turn(hit: RetrievalHit, rubric_tokens: set[str]) -> float:
        text = hit.content
        lower = text.lower()
        tokens = set(tokenize_text(text))

        # Base score from technical depth signals, quantitative specificity, and rubric alignment
        depth_hits = len(tokens & HIGH_DEPTH_SIGNALS)
        metric_hits = len(METRIC_SIGNAL_RE.findall(text))
        rubric_overlap = len(
            (tokens & rubric_tokens) - {"the", "and", "for", "with", "that", "this", "from", "into"}
        )

        score = 2.0
        score += min(1.35, depth_hits * 0.24)
        score += min(0.85, metric_hits * 0.28)
        score += min(0.75, rubric_overlap * 0.08)

        # Penalize explicit red-flag / evasive statements
        for phrase in WEAK_OR_RED_FLAG_PHRASES:
            if phrase in lower:
                score -= 1.35

        # Penalize overly terse answers (< 120 chars of candidate response)
        cand_match = CANDIDATE_LINE_RE.search(text)
        cand_len = len(cand_match.group(1)) if cand_match else len(text)
        if cand_len < 110:
            score -= 0.65

        return round(max(1.0, min(5.0, score)), 2)

    @staticmethod
    def _select_verbatim_quote(hit: RetrievalHit, max_len: int = 240) -> str:
        """Select a clean verbatim substring directly from `hit.content` so audit always passes."""
        content = hit.content.strip()
        if hit.doc_type == DocumentType.TRANSCRIPT:
            match = CANDIDATE_LINE_RE.search(content)
            if match:
                cand_text = match.group(1).strip()
                if len(cand_text) <= max_len:
                    return cand_text
                cut = cand_text.rfind(". ", 60, max_len)
                return cand_text[: cut + 1].strip() if cut != -1 else cand_text[:max_len].strip()

        lines = [line.strip() for line in content.splitlines() if line.strip()]
        # Skip pure markdown heading line when a body line exists
        target = lines[1] if len(lines) > 1 and lines[0].startswith("#") else lines[0]
        if len(target) <= max_len:
            return target
        cut = target.rfind(". ", 60, max_len)
        return target[: cut + 1].strip() if cut != -1 else target[:max_len].strip()
