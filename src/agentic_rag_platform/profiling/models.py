"""Typed contracts for corpus profiling / requirement intake (accelerator MVP)."""

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Importance = Literal["low", "medium", "high"]


class ClientRequirement(BaseModel):
    """Structured client intake. Every field is optional input: clients who
    provide nothing get the bootstrap-general default plus profiler
    recommendations on strong-signal dials only (plan section 10)."""

    model_config = ConfigDict(extra="forbid")

    query_languages: List[str] = Field(default_factory=list)
    question_mix: Literal["lookup", "synthesis", "mixed", "balanced"] = "mixed"
    exact_term_importance: Importance = "medium"
    citation_granularity: Literal["paragraph", "section", "clause"] = "paragraph"
    latency_sla_ms: Optional[int] = Field(default=None, gt=0)
    quality_priority: Literal["cost", "quality", "balanced"] = "balanced"
    hardware_class: Literal["cpu", "gpu", "api"] = "cpu"
    store_backend: Literal["pinecone", "pgvector"] = "pinecone"


class CorpusFingerprint(BaseModel):
    """Deterministic measurements computed from a corpus (no LLM involved)."""

    document_count: int
    total_chars: int
    approx_total_tokens: int
    avg_doc_tokens: float
    p95_doc_tokens: float
    heading_ratio: float
    clause_density_per_1k_tokens: float
    table_line_ratio: float
    code_line_ratio: float
    duplicate_rate: float
    avg_paragraph_tokens: float
    # Dominant Unicode script buckets by character share, e.g. {"latin": 0.9}.
    script_shares: Dict[str, float]
    dominant_language_hint: str


class Recommendation(BaseModel):
    """Advisory recommendation: a bootstrap-general delta + rationale.

    ``overrides`` is a partial profile delta (only dials differing from
    bootstrap-general), suitable for an ``extends: bootstrap-general``
    entry in a client registry file. Nothing is auto-deployed: a human
    approves, and the evaluation harness validates.
    """

    archetype: str
    base_profile: str = "bootstrap-general"
    overrides: Dict[str, object]
    rationale: List[str]
    warnings: List[str]
    estimated_chunks: int
    estimated_tokens: int
