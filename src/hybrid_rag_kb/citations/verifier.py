"""Deterministic post-generation citation verifier ensuring zero-hallucination provenance."""

from __future__ import annotations

import re

from hybrid_rag_kb.models.schemas import (
    CitationAuditReport,
    CitationLink,
    DocumentType,
    VettingDecision,
    VettingOutcome,
)
from hybrid_rag_kb.storage.base import HybridVectorStore

INLINE_MARKER_RE = re.compile(r"\[CIT-\d+\]")


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split()).strip().lower()


class CitationVerifier:
    """Verifies that every inline citation resolves and every quote exists verbatim in source."""

    def audit(
        self,
        decision: VettingDecision,
        citations: list[CitationLink],
        store: HybridVectorStore,
        *,
        candidate_scoped: bool = False,
    ) -> tuple[list[CitationLink], CitationAuditReport]:
        """Validate all citations against canonical indexed chunks and return audit report."""
        issues: list[str] = []
        citation_by_marker = {c.marker: c for c in citations}

        # 1. Verify every inline [CIT-N] marker mentioned in the decision resolves to a CitationLink
        decision_texts = [
            decision.executive_summary,
            *decision.key_strengths,
            *decision.identified_risks,
            *(ca.rationale for ca in decision.clause_assessments),
        ]
        referenced_markers: set[str] = set()
        for text in decision_texts:
            for marker in INLINE_MARKER_RE.findall(text):
                referenced_markers.add(marker)

        unresolved = sorted(referenced_markers - set(citation_by_marker))
        if unresolved:
            issues.append(f"Unresolved inline citation markers: {', '.join(unresolved)}")

        # 2. Verify every CitationLink exists in the backing store and matches verbatim text
        updated_citations: list[CitationLink] = []
        verified_count = 0
        rubric_count = 0
        transcript_count = 0
        eval_note_count = 0

        for link in citations:
            detail = store.get_citation(link.citation_id)
            if detail is None:
                issues.append(f"Citation handle `{link.citation_id}` not found in knowledge base.")
                updated_citations.append(
                    link.model_copy(
                        update={
                            "verified": False,
                            "verification_note": "Citation ID does not exist in backing store.",
                        }
                    )
                )
                continue

            norm_quote = _normalize_whitespace(link.verbatim_quote)
            norm_source = _normalize_whitespace(detail.verbatim_text)
            is_verbatim = bool(norm_quote) and norm_quote in norm_source

            if is_verbatim:
                verified_count += 1
                if link.doc_type == DocumentType.RUBRIC:
                    rubric_count += 1
                elif link.doc_type == DocumentType.TRANSCRIPT:
                    transcript_count += 1
                elif link.doc_type == DocumentType.EVALUATION_NOTE:
                    eval_note_count += 1
                updated_citations.append(
                    link.model_copy(
                        update={
                            "verified": True,
                            "verification_note": "Verbatim quote verified in canonical indexed chunk.",
                        }
                    )
                )
            else:
                issues.append(
                    f"Quote for `{link.citation_id}` ({link.marker}) failed verbatim substring check."
                )
                updated_citations.append(
                    link.model_copy(
                        update={
                            "verified": False,
                            "verification_note": "Quoted span not found verbatim in source chunk.",
                        }
                    )
                )

        total = len(updated_citations)
        verification_rate = (verified_count / total) if total > 0 else 0.0
        has_dual_grounding = rubric_count >= 1 and transcript_count >= 1

        if candidate_scoped and decision.verdict != VettingOutcome.INSUFFICIENT_EVIDENCE:
            if rubric_count == 0:
                issues.append("Candidate vetting decision lacks a verified rubric clause citation.")
            if transcript_count == 0:
                issues.append(
                    "Candidate vetting decision lacks a verified transcript quote citation."
                )

        passed = len(issues) == 0 and (
            total > 0 or decision.verdict == VettingOutcome.INSUFFICIENT_EVIDENCE
        )

        report = CitationAuditReport(
            passed=passed,
            total_citations=total,
            verified_citations=verified_count,
            rubric_citations_count=rubric_count,
            transcript_citations_count=transcript_count,
            eval_note_citations_count=eval_note_count,
            verbatim_verification_rate=round(verification_rate, 4),
            has_dual_grounding=has_dual_grounding,
            issues=issues,
        )
        return updated_citations, report
