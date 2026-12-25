"""LangChain-compatible embedding providers (deterministic semantic + OpenAI + Gemini)."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable

from langchain_core.embeddings import Embeddings

from hybrid_rag_kb.config import Settings

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._/-]*")

# Domain semantic concept clusters so deterministic embeddings capture genuine
# conceptual similarity even when query phrasing differs from exact rubric wording.
DOMAIN_CONCEPT_CLUSTERS: dict[str, tuple[str, ...]] = {
    "concept_hybrid_rag": (
        "rag",
        "retrieval",
        "pgvector",
        "hnsw",
        "ivfflat",
        "bm25",
        "tsvector",
        "rrf",
        "reciprocal",
        "fusion",
        "rerank",
        "reranking",
        "embedding",
        "embeddings",
        "chunking",
        "semantic",
        "lexical",
        "cosine",
    ),
    "concept_grounding_citations": (
        "citation",
        "citations",
        "grounding",
        "grounded",
        "hallucination",
        "hallucinations",
        "verbatim",
        "quote",
        "quotes",
        "provenance",
        "audit",
        "auditable",
        "traceability",
        "evidence",
        "clause",
        "factuality",
        "ungrounded",
    ),
    "concept_evaluation_quality": (
        "eval",
        "evals",
        "evaluation",
        "benchmark",
        "golden",
        "recall",
        "mrr",
        "ndcg",
        "precision",
        "regression",
        "consistency",
        "calibration",
        "rubric",
        "scorecard",
        "metrics",
        "f1",
    ),
    "concept_latency_scaling": (
        "latency",
        "p95",
        "p99",
        "throughput",
        "qps",
        "scaling",
        "autoscaling",
        "cache",
        "caching",
        "redis",
        "pool",
        "pooling",
        "concurrency",
        "bottleneck",
        "cold",
        "startup",
        "timeout",
        "slo",
        "sla",
    ),
    "concept_reliability_failures": (
        "failure",
        "failures",
        "fallback",
        "retry",
        "retries",
        "backoff",
        "circuit",
        "breaker",
        "idempotency",
        "idempotent",
        "dlq",
        "dead-letter",
        "outage",
        "resilience",
        "degradation",
        "poison",
        "rollback",
        "incident",
        "postmortem",
    ),
    "concept_security_guardrails": (
        "injection",
        "prompt-injection",
        "jailbreak",
        "guardrail",
        "guardrails",
        "pii",
        "redaction",
        "rbac",
        "auth",
        "secret",
        "secrets",
        "sanitization",
        "adversarial",
        "gaming",
        "spoofing",
        "tenant",
        "isolation",
    ),
    "concept_distributed_data": (
        "postgres",
        "postgresql",
        "sql",
        "transaction",
        "acid",
        "sharding",
        "partition",
        "partitioning",
        "replication",
        "lock",
        "deadlock",
        "kafka",
        "queue",
        "pubsub",
        "eventual",
        "consistency",
        "outbox",
        "saga",
        "cdc",
    ),
    "concept_agent_orchestration": (
        "agent",
        "agents",
        "langgraph",
        "langchain",
        "stateful",
        "checkpoint",
        "tool",
        "tools",
        "workflow",
        "orchestration",
        "reflection",
        "loop",
        "memory",
        "state",
        "multi-step",
    ),
    "concept_cost_finops": (
        "cost",
        "token",
        "tokens",
        "budget",
        "pricing",
        "usd",
        "finops",
        "quantization",
        "distillation",
        "batching",
        "routing",
        "tier",
        "tiered",
        "cheap",
        "efficiency",
    ),
    "concept_red_flag_shallow": (
        "buzzword",
        "vague",
        "evasive",
        "stuffing",
        "shallow",
        "fabricated",
        "unverified",
        "overfit",
        "hand-waving",
        "red-flag",
        "redflag",
        "superficial",
        "concern",
        "weak",
        "gap",
    ),
}

_TOKEN_TO_CONCEPTS: dict[str, list[str]] = {}
for _concept, _terms in DOMAIN_CONCEPT_CLUSTERS.items():
    for _term in _terms:
        _TOKEN_TO_CONCEPTS.setdefault(_term, []).append(_concept)


def tokenize_text(text: str) -> list[str]:
    """Lowercase domain-aware tokenizer retaining rubric IDs and technical tokens."""
    return TOKEN_RE.findall(text.lower())


class DeterministicDomainEmbeddings(Embeddings):
    """Zero-key LangChain Embeddings using concept-cluster + hashed n-gram projection.

    Produces L2-normalized dense vectors of dimension `dim` (default 384) that:
    - Are 100% deterministic across runs and platforms (ideal for CI & evaluation harnesses).
    - Capture domain synonymy via semantic concept projection (e.g. 'hallucination' <-> 'grounding').
    - Preserve fine-grained lexical semantics via token and character trigram hashing.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize_text(text)
        if not tokens:
            vec[0] = 1.0
            return vec

        # 1. Domain semantic concept features (high weight so paraphrases align in vector space)
        concept_counts: dict[str, float] = {}
        for tok in tokens:
            for concept in _TOKEN_TO_CONCEPTS.get(tok, ()):
                concept_counts[concept] = concept_counts.get(concept, 0.0) + 1.0
            # Prefix match for morphological variants (e.g., "hallucinating", "reranked")
            if len(tok) >= 5:
                stem = tok[:5]
                for term, concepts in _TOKEN_TO_CONCEPTS.items():
                    if len(term) >= 5 and term.startswith(stem):
                        for concept in concepts:
                            concept_counts[concept] = concept_counts.get(concept, 0.0) + 0.35

        for concept, count in concept_counts.items():
            weight = 2.6 * math.log1p(count)
            self._project_feature(vec, f"CONCEPT::{concept}", weight, projections=6)

        # 2. Unigram token projections (moderate weight)
        token_tf: dict[str, int] = {}
        for tok in tokens:
            token_tf[tok] = token_tf.get(tok, 0) + 1
        for tok, freq in token_tf.items():
            weight = 1.0 * math.log1p(freq)
            self._project_feature(vec, f"TOK::{tok}", weight, projections=2)

        # 3. Bigram phrase projections (captures multi-word technical expressions)
        for a, b in zip(tokens, tokens[1:], strict=False):
            self._project_feature(vec, f"BI::{a}_{b}", 0.75, projections=1)

        # 4. Character 4-gram projections for technical acronyms / typo tolerance
        for tok in token_tf:
            if len(tok) >= 4:
                for gram in self._char_ngrams(tok, 4):
                    self._project_feature(vec, f"CG::{gram}", 0.25, projections=1)

        return self._l2_normalize(vec)

    def _project_feature(
        self,
        vec: list[float],
        feature: str,
        weight: float,
        projections: int = 2,
    ) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=32).digest()
        for p in range(projections):
            offset = (p * 4) % 28
            bucket = int.from_bytes(digest[offset : offset + 3], "big") % self.dim
            sign = 1.0 if (digest[offset + 3] & 1) == 0 else -1.0
            vec[bucket] += sign * weight

    @staticmethod
    def _char_ngrams(token: str, n: int) -> Iterable[str]:
        for i in range(0, len(token) - n + 1):
            yield token[i : i + n]

    @staticmethod
    def _l2_normalize(vec: list[float]) -> list[float]:
        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 1e-12:
            vec[0] = 1.0
            return vec
        return [round(v / norm, 6) for v in vec]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute bounded [0, 1] cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    raw = dot / (norm_a * norm_b)
    # Clamp to [0.0, 1.0] for clean score interpretation
    return max(0.0, min(1.0, (raw + 1.0) / 2.0 if raw < 0 else raw))


def build_embeddings(settings: Settings) -> Embeddings:
    """Instantiate the configured LangChain Embeddings adapter."""
    if settings.embedding_provider == "openai":
        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError as exc:
            raise RuntimeError(
                "RAG_EMBEDDING_PROVIDER=openai requires `pip install -e '.[openai]'`."
            ) from exc
        return OpenAIEmbeddings(
            model=settings.embedding_model,
            dimensions=settings.embedding_dim,
        )

    if settings.embedding_provider == "gemini":
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
        except ImportError as exc:
            raise RuntimeError(
                "RAG_EMBEDDING_PROVIDER=gemini requires `pip install -e '.[gemini]'`."
            ) from exc
        return GoogleGenerativeAIEmbeddings(model=settings.embedding_model)

    return DeterministicDomainEmbeddings(dim=settings.embedding_dim)
