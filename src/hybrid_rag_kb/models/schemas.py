"""Strictly typed domain schemas for Hybrid RAG ingestion, retrieval, and citation tracking."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class DocumentType(StrEnum):
    """Canonical knowledge-base artifact classes."""

    RUBRIC = "rubric"
    EVALUATION_NOTE = "evaluation_note"
    TRANSCRIPT = "transcript"


class DomainTrack(StrEnum):
    """Engineering specialization tracks used for rubric & candidate scoping."""

    APPLIED_AI = "applied_ai"
    BACKEND_DISTRIBUTED = "backend_distributed"
    ML_SYSTEMS = "ml_systems"
    FRONTEND_PLATFORM = "frontend_platform"


class SeniorityLevel(StrEnum):
    """Target leveling bar."""

    MID = "mid"
    SENIOR = "senior"
    STAFF = "staff"


class VettingOutcome(StrEnum):
    """Standardized panel / agent hiring verdict."""

    STRONG_HIRE = "strong_hire"
    HIRE = "hire"
    BORDERLINE = "borderline"
    NO_HIRE = "no_hire"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class RetrievalMode(StrEnum):
    """Supported retrieval execution strategies."""

    HYBRID = "hybrid"
    VECTOR = "vector"
    KEYWORD = "keyword"


class MetadataFilter(BaseModel):
    """Structured metadata filters pushed down to SQL WHERE / JSONB clauses."""

    doc_types: list[DocumentType] | None = Field(
        default=None,
        description="Restrict search to specific artifact types (rubric, evaluation_note, transcript).",
    )
    domain_track: DomainTrack | None = Field(
        default=None,
        description="Filter by technical track (e.g., applied_ai, backend_distributed).",
    )
    seniority: SeniorityLevel | None = Field(
        default=None,
        description="Filter by target seniority level (mid, senior, staff).",
    )
    candidate_id: str | None = Field(
        default=None,
        description="Scope retrieval to a specific candidate identifier (e.g., CAND-101).",
    )
    rubric_clause_id: str | None = Field(
        default=None,
        description="Exact or prefix rubric clause identifier (e.g., RUB-AI-2.1).",
    )
    outcome: VettingOutcome | None = Field(
        default=None,
        description="Filter past evaluation notes or transcripts by recorded hiring outcome.",
    )
    tags: list[str] | None = Field(
        default=None,
        description="Match chunks containing ALL specified metadata tags.",
    )
    min_rubric_weight: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum rubric clause weight (0.0 - 1.0).",
    )


class DocumentIngestRequest(BaseModel):
    """Payload to ingest a rubric, evaluation note, or candidate transcript."""

    document_id: str | None = Field(
        default=None,
        description="Optional stable document ID. Auto-derived from content hash if omitted.",
    )
    title: str = Field(..., min_length=3, max_length=200)
    doc_type: DocumentType
    domain_track: DomainTrack
    seniority: SeniorityLevel = SeniorityLevel.SENIOR
    content: str = Field(
        ..., min_length=20, description="Raw structured markdown or transcript text."
    )
    candidate_id: str | None = Field(
        default=None,
        description="Required for transcripts; optional for evaluation notes.",
    )
    candidate_name: str | None = None
    outcome: VettingOutcome | None = None
    rubric_version: str | None = Field(default=None, description="e.g., v2.4")
    tags: list[str] = Field(default_factory=list)
    extra_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tags", mode="before")
    @classmethod
    def _normalize_tags(cls, value: list[str] | None) -> list[str]:
        if not value:
            return []
        return sorted({tag.strip().lower() for tag in value if tag and tag.strip()})


class IndexedChunk(BaseModel):
    """Atomic indexed chunk with vector embedding, lexical tokens, and citation anchor."""

    chunk_id: str
    document_id: str
    citation_id: str = Field(
        ...,
        description="Human-readable canonical citation handle (e.g., RUB-AI-2.1 or TRN-CAND-101:04:12).",
    )
    chunk_index: int = Field(ge=0)
    doc_type: DocumentType
    domain_track: DomainTrack
    seniority: SeniorityLevel
    title: str
    content: str
    source_locator: str = Field(
        ...,
        description="Exact rubric clause title, transcript timestamp/speaker, or evaluation section.",
    )
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    candidate_id: str | None = None
    candidate_name: str | None = None
    rubric_clause_id: str | None = None
    rubric_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    speaker: str | None = None
    timestamp: str | None = None
    question_id: str | None = None
    outcome: VettingOutcome | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    content_hash: str
    embedding: list[float] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class DocumentSummary(BaseModel):
    """Lightweight metadata view of an indexed document."""

    document_id: str
    title: str
    doc_type: DocumentType
    domain_track: DomainTrack
    seniority: SeniorityLevel
    candidate_id: str | None = None
    candidate_name: str | None = None
    outcome: VettingOutcome | None = None
    chunk_count: int
    citation_ids: list[str]
    tags: list[str] = Field(default_factory=list)
    created_at: datetime


class DocumentDetail(DocumentSummary):
    """Full document record including raw content and indexed chunks."""

    content: str
    chunks: list[IndexedChunk]


class DocumentIngestResponse(BaseModel):
    """Result of ingesting and chunking a knowledge base document."""

    document_id: str
    title: str
    doc_type: DocumentType
    chunks_indexed: int
    citation_ids: list[str]
    content_hash: str
    backend: str
    latency_ms: float


class RetrievalHit(BaseModel):
    """A ranked retrieval result carrying vector, lexical, and fused RRF scores."""

    rank: int = Field(ge=1)
    chunk_id: str
    document_id: str
    citation_id: str
    doc_type: DocumentType
    domain_track: DomainTrack
    seniority: SeniorityLevel
    title: str
    source_locator: str
    content: str
    verbatim_excerpt: str
    candidate_id: str | None = None
    rubric_clause_id: str | None = None
    rubric_weight: float | None = None
    timestamp: str | None = None
    outcome: VettingOutcome | None = None
    tags: list[str] = Field(default_factory=list)
    vector_score: float = Field(ge=0.0, le=1.0)
    keyword_score: float = Field(ge=0.0, le=1.0)
    rrf_score: float = Field(ge=0.0)
    vector_rank: int | None = None
    keyword_rank: int | None = None
    matched_terms: list[str] = Field(default_factory=list)


class HybridSearchRequest(BaseModel):
    """Query payload for hybrid vector + keyword + metadata search."""

    query: str = Field(..., min_length=2, max_length=1500)
    mode: RetrievalMode = RetrievalMode.HYBRID
    top_k: int = Field(default=6, ge=1, le=25)
    alpha: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Weight given to dense vector rank vs. lexical keyword rank in RRF (1.0=vector only, 0.0=keyword only).",
    )
    filters: MetadataFilter = Field(default_factory=MetadataFilter)
    enable_rerank: bool = Field(
        default=True,
        description="Apply lexical-overlap and exact-clause boosting reranker after RRF.",
    )


class HybridSearchResponse(BaseModel):
    """Structured hybrid search response with score decomposition and latency."""

    query: str
    mode: RetrievalMode
    alpha: float
    total_hits: int
    backend: str
    applied_filters: MetadataFilter
    hits: list[RetrievalHit]
    latency_ms: float


class CitationLink(BaseModel):
    """Auditable link tying a vetting claim back to an exact rubric clause or candidate quote."""

    marker: str = Field(..., description="Inline citation marker such as [CIT-1].")
    citation_id: str = Field(..., description="Canonical source handle such as RUB-AI-2.1.")
    chunk_id: str
    document_id: str
    doc_type: DocumentType
    source_locator: str
    rubric_clause_id: str | None = None
    candidate_id: str | None = None
    timestamp: str | None = None
    verbatim_quote: str
    char_start: int
    char_end: int
    verified: bool = True
    verification_note: str = "Verbatim substring matched in indexed chunk."


class ClauseAssessment(BaseModel):
    """Per-rubric-clause evaluation tying requirements directly to candidate transcript evidence."""

    rubric_clause_id: str
    rubric_citation_id: str
    clause_summary: str
    status: str = Field(..., description="meets_bar | partially_meets | below_bar | no_evidence")
    score: float = Field(ge=0.0, le=5.0)
    evidence_citations: list[str] = Field(default_factory=list)
    rationale: str


class CitationAuditReport(BaseModel):
    """Deterministic post-generation verification audit for zero-hallucination guarantees."""

    passed: bool
    total_citations: int
    verified_citations: int
    rubric_citations_count: int
    transcript_citations_count: int
    eval_note_citations_count: int
    verbatim_verification_rate: float = Field(ge=0.0, le=1.0)
    has_dual_grounding: bool = Field(
        ...,
        description="True when decision is grounded in BOTH at least one rubric clause and candidate evidence.",
    )
    issues: list[str] = Field(default_factory=list)


class TelemetryMetrics(BaseModel):
    """Operational telemetry per retrieval / vetting request."""

    retrieval_ms: float
    synthesis_ms: float
    verification_ms: float
    total_ms: float
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_cost_usd: float
    backend: str
    embedding_provider: str
    llm_provider: str


class VettingDecision(BaseModel):
    """Structured vetting decision with inline citation markers and clause matrix."""

    verdict: VettingOutcome
    confidence: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=5.0)
    executive_summary: str
    key_strengths: list[str]
    identified_risks: list[str]
    recommended_followup_probes: list[str]
    clause_assessments: list[ClauseAssessment]


class VettingQueryRequest(BaseModel):
    """Ask a grounded vetting question or evaluate a candidate against domain rubrics."""

    question: str = Field(..., min_length=5, max_length=2000)
    candidate_id: str | None = Field(
        default=None,
        description="Candidate ID to evaluate (retrieves their transcript + matching rubrics & calibration notes).",
    )
    domain_track: DomainTrack | None = None
    seniority: SeniorityLevel | None = None
    rubric_clause_id: str | None = None
    top_k: int = Field(default=8, ge=2, le=20)
    alpha: float = Field(default=0.55, ge=0.0, le=1.0)
    include_eval_notes: bool = Field(
        default=True,
        description="Include past panel evaluation notes for calibration precedent.",
    )


class VettingQueryResponse(BaseModel):
    """Full citation-tracked vetting response returned by FastAPI."""

    query_id: str
    question: str
    candidate_id: str | None
    decision: VettingDecision
    citations: list[CitationLink]
    citation_audit: CitationAuditReport
    retrieved_hits: list[RetrievalHit]
    telemetry: TelemetryMetrics


class CitationDetail(BaseModel):
    """Direct lookup payload for inspecting a single citation anchor and surrounding context."""

    citation_id: str
    chunk_id: str
    document_id: str
    document_title: str
    doc_type: DocumentType
    domain_track: DomainTrack
    seniority: SeniorityLevel
    source_locator: str
    candidate_id: str | None = None
    rubric_clause_id: str | None = None
    timestamp: str | None = None
    verbatim_text: str
    char_start: int
    char_end: int
    surrounding_context: str
