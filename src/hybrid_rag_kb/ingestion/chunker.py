"""Structure-aware document chunking with exact character-offset citation anchors.

Each artifact type uses a tailored boundary detector:
- Rubrics: splits on canonical clause headers (`## [RUB-AI-1.1] ... (Weight: 0.25)`),
  preserving `rubric_clause_id`, `rubric_weight`, and clause-level citation IDs.
- Transcripts: groups Interviewer/Candidate turns anchored by `[MM:SS]` timestamps
  and optional `[Q#]` tags, producing `TRN-{candidate_id}:{timestamp}` citation IDs.
- Evaluation Notes: splits on markdown section headers (`## ...` / `### ...`),
  producing `EVAL-{doc_slug}#s{n}` citation IDs.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from hybrid_rag_kb.models.schemas import (
    DocumentIngestRequest,
    DocumentType,
    IndexedChunk,
)

RUBRIC_HEADER_RE = re.compile(
    r"(?m)^##\s+\[(?P<clause_id>[A-Z0-9][A-Z0-9._-]+)\]\s*(?P<title>[^\n]+)$"
)
WEIGHT_RE = re.compile(r"\(Weight:\s*(?P<weight>0?\.\d+|1\.0|1)\)", re.IGNORECASE)

TRANSCRIPT_TURN_RE = re.compile(
    r"(?m)^\[(?P<timestamp>\d{2}:\d{2}(?::\d{2})?)\]\s*"
    r"(?:\[(?P<qid>Q\d+[a-z]?)\]\s*)?"
    r"(?P<speaker>Interviewer|Candidate|Panelist|Hiring Manager)\s*:",
    re.IGNORECASE,
)

SECTION_HEADER_RE = re.compile(r"(?m)^#{2,3}\s+(?P<heading>[^\n]+)$")


@dataclass(frozen=True)
class _RawSpan:
    text: str
    char_start: int
    char_end: int
    source_locator: str
    citation_id: str
    rubric_clause_id: str | None = None
    rubric_weight: float | None = None
    speaker: str | None = None
    timestamp: str | None = None
    question_id: str | None = None


def compute_content_hash(text: str) -> str:
    """Return deterministic SHA-256 hex digest for deduplication & idempotent upserts."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def derive_document_id(req: DocumentIngestRequest) -> str:
    """Derive a clean deterministic document ID when caller does not specify one."""
    if req.document_id:
        return req.document_id.strip()
    prefix = {
        DocumentType.RUBRIC: "rubric",
        DocumentType.TRANSCRIPT: "transcript",
        DocumentType.EVALUATION_NOTE: "eval",
    }[req.doc_type]
    slug = re.sub(r"[^a-z0-9]+", "-", req.title.lower()).strip("-")[:28]
    digest = compute_content_hash(req.content)[:8]
    return f"{prefix}-{slug}-{digest}"


class DocumentChunker:
    """Structure-aware chunker that guarantees exact character offsets for citation auditing."""

    def __init__(self, max_chunk_chars: int = 900, overlap_chars: int = 120) -> None:
        self.max_chunk_chars = max_chunk_chars
        self.overlap_chars = min(overlap_chars, max_chunk_chars // 2)

    def chunk_document(self, req: DocumentIngestRequest) -> tuple[str, list[IndexedChunk]]:
        """Chunk an incoming document into IndexedChunk records (without embeddings yet)."""
        document_id = derive_document_id(req)
        content = req.content

        if req.doc_type == DocumentType.RUBRIC:
            spans = self._split_rubric(content, document_id)
        elif req.doc_type == DocumentType.TRANSCRIPT:
            spans = self._split_transcript(content, document_id, req.candidate_id)
        else:
            spans = self._split_evaluation_note(content, document_id)

        if not spans:
            spans = self._split_fallback(content, document_id, req.title)

        expanded_spans: list[_RawSpan] = []
        for span in spans:
            expanded_spans.extend(self._enforce_max_length(span))

        # Ensure citation_ids are strictly unique within the document
        seen_citations: dict[str, int] = {}
        chunks: list[IndexedChunk] = []
        for idx, span in enumerate(expanded_spans):
            citation_id = span.citation_id
            if citation_id in seen_citations:
                seen_citations[citation_id] += 1
                citation_id = f"{citation_id}.p{seen_citations[citation_id]}"
            else:
                seen_citations[citation_id] = 1

            chunk_hash = compute_content_hash(f"{document_id}:{idx}:{span.text}")
            chunk_id = f"{document_id}::c{idx:03d}"

            chunks.append(
                IndexedChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    citation_id=citation_id,
                    chunk_index=idx,
                    doc_type=req.doc_type,
                    domain_track=req.domain_track,
                    seniority=req.seniority,
                    title=req.title,
                    content=span.text,
                    source_locator=span.source_locator,
                    char_start=span.char_start,
                    char_end=span.char_end,
                    candidate_id=req.candidate_id,
                    candidate_name=req.candidate_name,
                    rubric_clause_id=span.rubric_clause_id,
                    rubric_weight=span.rubric_weight,
                    speaker=span.speaker,
                    timestamp=span.timestamp,
                    question_id=span.question_id,
                    outcome=req.outcome,
                    tags=list(req.tags),
                    metadata={
                        **req.extra_metadata,
                        "rubric_version": req.rubric_version,
                    },
                    content_hash=chunk_hash,
                )
            )
        return document_id, chunks

    def _split_rubric(self, content: str, document_id: str) -> list[_RawSpan]:
        matches = list(RUBRIC_HEADER_RE.finditer(content))
        if not matches:
            return []

        spans: list[_RawSpan] = []
        for i, match in enumerate(matches):
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            raw_slice = content[start:end]
            trimmed_start, trimmed_end, trimmed_text = self._trim_span(content, start, end)
            if not trimmed_text:
                continue

            clause_id = match.group("clause_id").strip().upper()
            title_line = match.group("title").strip()
            weight_match = WEIGHT_RE.search(title_line) or WEIGHT_RE.search(raw_slice)
            weight = float(weight_match.group("weight")) if weight_match else None
            clean_title = WEIGHT_RE.sub("", title_line).strip(" -–")

            spans.append(
                _RawSpan(
                    text=trimmed_text,
                    char_start=trimmed_start,
                    char_end=trimmed_end,
                    source_locator=f"Clause {clause_id}: {clean_title}",
                    citation_id=clause_id,
                    rubric_clause_id=clause_id,
                    rubric_weight=weight,
                )
            )
        return spans

    def _split_transcript(
        self,
        content: str,
        document_id: str,
        candidate_id: str | None,
    ) -> list[_RawSpan]:
        matches = list(TRANSCRIPT_TURN_RE.finditer(content))
        if not matches:
            return []

        cand_tag = (candidate_id or document_id[:12]).upper()
        # Pair each Interviewer question with the immediately following Candidate response
        # so the retrieved chunk retains both the prompt context and the verbatim candidate quote.
        spans: list[_RawSpan] = []
        i = 0
        while i < len(matches):
            current = matches[i]
            speaker = current.group("speaker").strip().title()
            start = current.start()
            question_id = current.group("qid")
            timestamp = current.group("timestamp")

            if speaker in {"Interviewer", "Panelist", "Hiring Manager"} and i + 1 < len(matches):
                next_turn = matches[i + 1]
                next_speaker = next_turn.group("speaker").strip().title()
                if next_speaker == "Candidate":
                    end = matches[i + 2].start() if i + 2 < len(matches) else len(content)
                    cand_ts = next_turn.group("timestamp")
                    qid = next_turn.group("qid") or question_id
                    t_start, t_end, t_text = self._trim_span(content, start, end)
                    if t_text:
                        locator_parts = [f"Transcript {cand_tag}", f"@{cand_ts}"]
                        if qid:
                            locator_parts.append(qid)
                        locator_parts.append("Candidate Response")
                        spans.append(
                            _RawSpan(
                                text=t_text,
                                char_start=t_start,
                                char_end=t_end,
                                source_locator=" · ".join(locator_parts),
                                citation_id=f"TRN-{cand_tag}:{cand_ts}",
                                speaker="Candidate",
                                timestamp=cand_ts,
                                question_id=qid,
                            )
                        )
                    i += 2
                    continue

            end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            t_start, t_end, t_text = self._trim_span(content, start, end)
            if t_text:
                locator = f"Transcript {cand_tag} · @{timestamp} · {speaker}"
                if question_id:
                    locator = f"Transcript {cand_tag} · @{timestamp} · {question_id} · {speaker}"
                spans.append(
                    _RawSpan(
                        text=t_text,
                        char_start=t_start,
                        char_end=t_end,
                        source_locator=locator,
                        citation_id=f"TRN-{cand_tag}:{timestamp}",
                        speaker=speaker,
                        timestamp=timestamp,
                        question_id=question_id,
                    )
                )
            i += 1
        return spans

    def _split_evaluation_note(self, content: str, document_id: str) -> list[_RawSpan]:
        matches = list(SECTION_HEADER_RE.finditer(content))
        if not matches:
            return []

        raw_slug = re.sub(r"^eval[-_]?(?:note[-_]?)?", "", document_id, flags=re.IGNORECASE)
        normalized = re.sub(r"[^A-Z0-9]+", "-", raw_slug.upper()).strip("-")
        if len(normalized) > 24:
            suffix = compute_content_hash(document_id)[:4].upper()
            short_id = f"{normalized[:19].rstrip('-')}-{suffix}"
        else:
            short_id = normalized or compute_content_hash(document_id)[:8].upper()
        spans: list[_RawSpan] = []
        for i, match in enumerate(matches):
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            t_start, t_end, t_text = self._trim_span(content, start, end)
            if not t_text:
                continue
            heading = match.group("heading").strip()
            spans.append(
                _RawSpan(
                    text=t_text,
                    char_start=t_start,
                    char_end=t_end,
                    source_locator=f"Eval Note · {heading}",
                    citation_id=f"EVAL-{short_id}#S{i + 1}",
                )
            )
        return spans

    def _split_fallback(self, content: str, document_id: str, title: str) -> list[_RawSpan]:
        short_id = re.sub(r"[^A-Z0-9]+", "-", document_id.upper()).strip("-")[:18]
        t_start, t_end, t_text = self._trim_span(content, 0, len(content))
        if not t_text:
            return []
        return [
            _RawSpan(
                text=t_text,
                char_start=t_start,
                char_end=t_end,
                source_locator=f"{title} (Full Text)",
                citation_id=f"DOC-{short_id}#S1",
            )
        ]

    def _enforce_max_length(self, span: _RawSpan) -> list[_RawSpan]:
        if len(span.text) <= self.max_chunk_chars:
            return [span]

        parts: list[_RawSpan] = []
        text = span.text
        cursor = 0
        part_num = 1
        while cursor < len(text):
            limit = min(cursor + self.max_chunk_chars, len(text))
            if limit < len(text):
                # Prefer splitting on paragraph or sentence boundary
                para_break = text.rfind("\n\n", cursor + 150, limit)
                sent_break = text.rfind(". ", cursor + 150, limit)
                if para_break != -1:
                    limit = para_break
                elif sent_break != -1:
                    limit = sent_break + 1

            sub_raw = text[cursor:limit]
            lead_trim = len(sub_raw) - len(sub_raw.lstrip())
            sub_clean = sub_raw.strip()
            if sub_clean:
                sub_start = span.char_start + cursor + lead_trim
                sub_end = sub_start + len(sub_clean)
                parts.append(
                    _RawSpan(
                        text=sub_clean,
                        char_start=sub_start,
                        char_end=sub_end,
                        source_locator=f"{span.source_locator} (Part {part_num})",
                        citation_id=f"{span.citation_id}"
                        if part_num == 1
                        else f"{span.citation_id}.p{part_num}",
                        rubric_clause_id=span.rubric_clause_id,
                        rubric_weight=span.rubric_weight,
                        speaker=span.speaker,
                        timestamp=span.timestamp,
                        question_id=span.question_id,
                    )
                )
                part_num += 1

            if limit >= len(text):
                break
            next_cursor = max(limit - self.overlap_chars, cursor + 1)
            cursor = next_cursor
        return parts

    @staticmethod
    def _trim_span(full_text: str, start: int, end: int) -> tuple[int, int, str]:
        segment = full_text[start:end]
        lstrip_delta = len(segment) - len(segment.lstrip())
        trimmed = segment.strip()
        trimmed_start = start + lstrip_delta
        trimmed_end = trimmed_start + len(trimmed)
        return trimmed_start, trimmed_end, trimmed
