"""Unit tests for structure-aware chunking, semantic embeddings, pgvector SQL builder, and citation auditing."""

from __future__ import annotations

import pytest

from hybrid_rag_kb.citations.verifier import CitationVerifier
from hybrid_rag_kb.ingestion.chunker import DocumentChunker
from hybrid_rag_kb.ingestion.seed_corpus import get_sample_corpus
from hybrid_rag_kb.models.schemas import (
    CitationLink,
    DocumentIngestRequest,
    DocumentType,
    DomainTrack,
    MetadataFilter,
    RetrievalMode,
    SeniorityLevel,
    VettingDecision,
    VettingOutcome,
)
from hybrid_rag_kb.retrieval.embeddings import DeterministicDomainEmbeddings, cosine_similarity
from hybrid_rag_kb.storage.memory_store import InMemoryHybridStore
from hybrid_rag_kb.storage.pgvector_store import (
    build_hybrid_search_sql,
    build_metadata_where_clause,
)


@pytest.mark.unit
def test_rubric_chunker_preserves_clause_ids_weights_and_exact_offsets() -> None:
    chunker = DocumentChunker(max_chunk_chars=1200, overlap_chars=100)
    rubric_doc = get_sample_corpus()[0]
    doc_id, chunks = chunker.chunk_document(rubric_doc)

    assert doc_id == "rubric-applied-ai-staff-v2"
    assert len(chunks) == 5
    clause_ids = [c.rubric_clause_id for c in chunks]
    assert clause_ids == ["RUB-AI-1.1", "RUB-AI-1.2", "RUB-AI-2.1", "RUB-AI-2.2", "RUB-AI-3.1"]
    assert sum(c.rubric_weight or 0.0 for c in chunks) == pytest.approx(1.0)

    # Exact character offsets must slice back to the exact chunk content in the raw document
    for chunk in chunks:
        assert rubric_doc.content[chunk.char_start : chunk.char_end] == chunk.content


@pytest.mark.unit
def test_transcript_chunker_pairs_qa_turns_with_timestamps() -> None:
    chunker = DocumentChunker(max_chunk_chars=1400, overlap_chars=100)
    transcript_doc = next(d for d in get_sample_corpus() if d.candidate_id == "CAND-101")
    _, chunks = chunker.chunk_document(transcript_doc)

    assert len(chunks) == 3
    assert [c.citation_id for c in chunks] == [
        "TRN-CAND-101:02:34",
        "TRN-CAND-101:08:28",
        "TRN-CAND-101:14:58",
    ]
    assert all(c.speaker == "Candidate" for c in chunks)
    for chunk in chunks:
        assert transcript_doc.content[chunk.char_start : chunk.char_end] == chunk.content


@pytest.mark.unit
def test_deterministic_embeddings_capture_domain_synonyms() -> None:
    emb = DeterministicDomainEmbeddings(dim=384)
    v_query = emb.embed_query("how to prevent LLM hallucinations using verified source quotes")
    v_match = emb.embed_query("deterministic citation grounding and verbatim provenance checks")
    v_other = emb.embed_query("quarterly office catering menu and parking passes")

    assert len(v_query) == 384
    assert emb.embed_query("pgvector HNSW tuning") == emb.embed_query("pgvector HNSW tuning")
    assert cosine_similarity(v_query, v_match) > cosine_similarity(v_query, v_other) + 0.15


@pytest.mark.unit
def test_pgvector_sql_builder_pushes_metadata_filters_and_rrf_ctes_safely() -> None:
    filters = MetadataFilter(
        doc_types=[DocumentType.RUBRIC, DocumentType.TRANSCRIPT],
        domain_track=DomainTrack.APPLIED_AI,
        seniority=SeniorityLevel.STAFF,
        candidate_id="CAND-101'; DROP TABLE kb_chunks;--",
        tags=["pgvector", "citations"],
        min_rubric_weight=0.2,
    )
    where_sql, where_params = build_metadata_where_clause(filters)
    assert "doc_type = ANY(%s)" in where_sql
    assert "domain_track = %s" in where_sql
    assert "tags @> %s::text[]" in where_sql
    assert "DROP TABLE" not in where_sql  # Injection string must stay strictly parameterized
    assert "CAND-101'; DROP TABLE kb_chunks;--" in where_params

    sql, params = build_hybrid_search_sql(
        query="RUB-AI-1.2 verbatim citation",
        query_embedding=[0.1, 0.2, 0.3, 0.4],
        top_k=5,
        alpha=0.55,
        mode=RetrievalMode.HYBRID,
        filters=filters,
        rrf_k=60,
    )
    assert "WITH filtered AS" in sql
    assert "embedding <=> %s::vector" in sql
    assert "ts_rank_cd(tsv, websearch_to_tsquery('english', %s))" in sql
    assert "FULL OUTER JOIN keyword_ranked" in sql
    assert sql.count("%s") == len(params)


@pytest.mark.unit
def test_citation_verifier_catches_fabricated_quotes_and_unresolved_markers() -> None:
    store = InMemoryHybridStore()
    chunker = DocumentChunker()
    emb = DeterministicDomainEmbeddings(dim=64)

    req = DocumentIngestRequest(
        document_id="rubric-test",
        title="Test Rubric",
        doc_type=DocumentType.RUBRIC,
        domain_track=DomainTrack.APPLIED_AI,
        seniority=SeniorityLevel.STAFF,
        content="## [RUB-TEST-1.1] Grounding (Weight: 0.5)\nAll claims must cite verbatim source quotes.",
    )
    doc_id, chunks = chunker.chunk_document(req)
    for c in chunks:
        c.embedding = emb.embed_query(c.content)
    store.upsert_document(req, doc_id, "abc123", chunks)

    decision = VettingDecision(
        verdict=VettingOutcome.HIRE,
        confidence=0.8,
        overall_score=4.0,
        executive_summary="Candidate meets bar [CIT-1] and also [CIT-99].",
        key_strengths=["Strong grounding [CIT-1]."],
        identified_risks=[],
        recommended_followup_probes=[],
        clause_assessments=[],
    )
    bad_citation = CitationLink(
        marker="[CIT-1]",
        citation_id="RUB-TEST-1.1",
        chunk_id=chunks[0].chunk_id,
        document_id=doc_id,
        doc_type=DocumentType.RUBRIC,
        source_locator=chunks[0].source_locator,
        rubric_clause_id="RUB-TEST-1.1",
        verbatim_quote="This quote was completely hallucinated by a model.",
        char_start=chunks[0].char_start,
        char_end=chunks[0].char_end,
    )

    verifier = CitationVerifier()
    checked, report = verifier.audit(decision, [bad_citation], store, candidate_scoped=True)
    assert report.passed is False
    assert checked[0].verified is False
    assert report.verbatim_verification_rate == 0.0
    assert any("CIT-99" in issue for issue in report.issues)
    assert any("verbatim substring check" in issue for issue in report.issues)
