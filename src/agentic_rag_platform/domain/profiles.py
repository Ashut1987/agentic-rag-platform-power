"""Typed retrieval-profile contracts (Milestone 3, PR-A).

A RetrievalProfile is the versioned, per-corpus contract for chunking,
embedding, retrieval, and reranking. It is deliberately small: a client
profile overrides only the dials it cares about, everything else inherits
from the archetype preset or the ``bootstrap-general-v1`` default
(see ``docs/architecture/chunking-embedding-retrieval-strategy.md``).

Platform hard constraints live here and are never client-overridable:
the embedding-model allowlist catalog and the token-cap validation
(a chunk must never exceed the embedding model's input limit).
"""

import re
from dataclasses import dataclass
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ChunkingStrategy = Literal["recursive", "structure-aware"]
ChunkSizeUnit = Literal["tokens", "chars"]
RetrievalMode = Literal["dense", "hybrid"]
RerankStrategy = Literal["none", "lexical", "cross-encoder"]

# Governed dial values (see the accelerator plan, section 9.2). Ranges are
# enforced as allowlists so a client profile stays elastic without becoming
# an unbounded configuration surface.
ALLOWED_CHUNK_TOKENS = frozenset({256, 384, 512})
ALLOWED_CANDIDATE_K = frozenset({8, 20, 40})


@dataclass(frozen=True)
class EmbeddingModelSpec:
    """Platform-owned facts about an allowlisted embedding model.

    ``revision`` pins the exact Hugging Face commit SHA so a model
    download can never silently change under a deployed profile.
    """

    max_input_tokens: int
    dimension: int
    revision: str
    query_prefix: str = ""
    passage_prefix: str = ""
    normalize: bool = False
    backend: str = "sentence-transformers"


# The allowlist is a platform hard constraint: clients choose among these
# models, they do not invent specs. Adding a model means adding a reviewed
# entry here (and contract tests), not editing a client YAML.
EMBEDDING_CATALOG: dict[str, EmbeddingModelSpec] = {
    # Lightweight English-centric option (256-token cap). Available as a
    # client override for small/fast deployments; not the shipped default.
    "all-MiniLM-L6-v2": EmbeddingModelSpec(
        max_input_tokens=256,
        dimension=384,
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",  # pragma: allowlist secret
        backend="onnx",
    ),
    # Bootstrap-general default: multilingual (incl. Hindi), CPU-feasible,
    # but requires query/passage prefixes and normalization.
    "intfloat/multilingual-e5-small": EmbeddingModelSpec(
        max_input_tokens=512,
        dimension=384,
        revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",  # pragma: allowlist secret
        query_prefix="query: ",
        passage_prefix="passage: ",
        normalize=True,
        backend="onnx",
    ),
    # Quality/multilingual option for later presets (PR-C); listed now so
    # the catalog is the single place that grows.
    "BAAI/bge-m3": EmbeddingModelSpec(
        max_input_tokens=8192,
        dimension=1024,
        revision="5617a9f61b028005a4858fdac845db406aefb181",  # pragma: allowlist secret
        normalize=True,
        backend="onnx",
    ),
}


class EmbeddingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, max_length=120)

    @field_validator("model")
    @classmethod
    def require_allowlisted_model(cls, value: str) -> str:
        normalized = value.strip()
        if normalized not in EMBEDDING_CATALOG:
            allowed = ", ".join(sorted(EMBEDDING_CATALOG))
            raise ValueError(
                f"Embedding model {normalized!r} is not in the platform allowlist ({allowed})."
            )
        return normalized

    @property
    def catalog(self) -> EmbeddingModelSpec:
        return EMBEDDING_CATALOG[self.model]

    @property
    def max_input_tokens(self) -> int:
        return self.catalog.max_input_tokens

    @property
    def dimension(self) -> int:
        return self.catalog.dimension


class ChunkingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: ChunkingStrategy = "recursive"
    # Token-based sizing is the shipped default. "chars" remains available
    # for explicit custom profiles, but new profiles should use tokens.
    size_unit: ChunkSizeUnit = "tokens"
    chunk_size: int = Field(gt=0)
    overlap: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_overlap(self) -> "ChunkingSpec":
        if self.overlap >= self.chunk_size:
            raise ValueError("Chunking overlap must be smaller than the chunk size.")
        return self


class RetrievalSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: RetrievalMode = "dense"
    candidate_k: int = 20
    final_k: int = 5
    score_threshold: Optional[float] = None

    @field_validator("candidate_k")
    @classmethod
    def validate_candidate_k(cls, value: int) -> int:
        if value not in ALLOWED_CANDIDATE_K:
            raise ValueError(f"candidate_k must be one of {sorted(ALLOWED_CANDIDATE_K)}.")
        return value

    @model_validator(mode="after")
    def validate_final_k(self) -> "RetrievalSpec":
        if not 1 <= self.final_k <= self.candidate_k:
            raise ValueError("final_k must be between 1 and candidate_k.")
        if self.score_threshold is not None and not 0.0 <= self.score_threshold <= 1.0:
            raise ValueError("score_threshold must be between 0 and 1 when set.")
        return self


@dataclass(frozen=True)
class RerankerModelSpec:
    """Platform-owned facts about an allowlisted cross-encoder reranker."""

    max_input_tokens: int
    revision: str
    backend: str = "sentence-transformers"


# Cross-encoder allowlist (same hard-constraint pattern as embeddings).
RERANKER_CATALOG: dict[str, RerankerModelSpec] = {
    "BAAI/bge-reranker-base": RerankerModelSpec(
        max_input_tokens=512,
        revision="2cfc18c9415c912f9d8155881c133215df768a70",  # pragma: allowlist secret
        backend="onnx",
    ),
    "BAAI/bge-reranker-v2-m3": RerankerModelSpec(
        max_input_tokens=8192,
        revision="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",  # pragma: allowlist secret
    ),
}


class RerankingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: RerankStrategy = "lexical"
    model: Optional[str] = None
    candidate_n: Optional[int] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_model(self) -> "RerankingSpec":
        if self.strategy == "cross-encoder":
            if not self.model or self.model not in RERANKER_CATALOG:
                allowed = ", ".join(sorted(RERANKER_CATALOG))
                raise ValueError(
                    f"cross-encoder reranking requires an allowlisted model ({allowed})."
                )
        elif self.model is not None:
            raise ValueError("reranking.model is only allowed with the cross-encoder strategy.")
        return self


_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")


class RetrievalProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=80)
    version: int = Field(default=1, ge=1)
    archetype: str = Field(default="general", min_length=1, max_length=80)
    chunking: ChunkingSpec
    embedding: EmbeddingSpec
    retrieval: RetrievalSpec = Field(default_factory=RetrievalSpec)
    reranking: RerankingSpec = Field(default_factory=RerankingSpec)
    max_context_tokens: Optional[int] = Field(default=None, gt=0)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        normalized = value.strip()
        if not _NAME_PATTERN.match(normalized):
            raise ValueError("Profile name must be lowercase letters, digits, and hyphens.")
        return normalized

    @model_validator(mode="after")
    def validate_token_budget(self) -> "RetrievalProfile":
        if self.chunking.size_unit == "tokens":
            if self.chunking.chunk_size not in ALLOWED_CHUNK_TOKENS:
                raise ValueError(
                    f"chunk_size (tokens) must be one of {sorted(ALLOWED_CHUNK_TOKENS)}."
                )
            # Hard gate against silent truncation by the embedding model.
            if self.chunking.chunk_size > self.embedding.max_input_tokens:
                raise ValueError(
                    f"chunk_size {self.chunking.chunk_size} exceeds the "
                    f"{self.embedding.model!r} input limit of "
                    f"{self.embedding.max_input_tokens} tokens."
                )
        return self

    @property
    def profile_id(self) -> str:
        return f"{self.name}@v{self.version}"


def bootstrap_general_profile() -> RetrievalProfile:
    """Optimized generic-default profile for clients with no inputs (section 9)."""
    return RetrievalProfile.model_validate(
        {
            "name": "bootstrap-general",
            "version": 1,
            "archetype": "general",
            "chunking": {
                "strategy": "recursive",
                "size_unit": "tokens",
                "chunk_size": 384,
                "overlap": 48,
            },
            "embedding": {"model": "intfloat/multilingual-e5-small"},
            "retrieval": {"mode": "dense", "candidate_k": 20, "final_k": 5},
            "reranking": {"strategy": "lexical"},
            "max_context_tokens": 1800,
        }
    )


def builtin_profiles() -> dict[str, RetrievalProfile]:
    profiles = [bootstrap_general_profile()]
    return {profile.name: profile for profile in profiles}
