"""AgentSpec contract (Milestone 12 #1): versioned governed-agent definitions.

An AgentSpec is a *declarative, checksummed data contract* describing a
bounded agent a tenant wants published: template, schemas, sources,
prompt parameters, guardrails, model-tier alias, budget, permissions, and
evaluation cases. It executes nothing by itself — compilation into a
WorkerSpec/PipelineSpec happens in item #3 (`compile_agent`), creation in
item #4, sandbox evaluation in item #5, publishing operations in item #6.

Kernel-genericity invariant (plan D4): template ids, model tiers, and
source/profile ids are *allowlist strings* supplied by the deployment /
overlay. This module ships the closed MVP allowlist from the plan's
proposed Phase-0 default (`qa_retrieval`, `summarise`,
`extract_structured`); deployments extend it in code, never via client
data. No overlay/domain names appear here.
"""

import hashlib
import json
import re
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_NAME_PATTERN = r"^[a-z][a-z0-9_-]{0,79}$"
_VERSION_PATTERN = r"^\d+\.\d+\.\d+$"
_ID_PATTERN = r"^[a-z][a-z0-9_.-]{0,127}$"

# --- MVP allowlists (plan Phase-0 proposed default; extend in code only) ---

TEMPLATE_IDS = frozenset({"qa_retrieval", "summarise", "extract_structured"})
MODEL_TIERS = frozenset({"economy", "standard", "premium"})
FIELD_KINDS = frozenset({"text", "number", "boolean", "date", "enum"})
REFUSAL_MODES = frozenset({"refuse", "answer_best_effort"})
SOURCE_ID_PATTERN = _ID_PATTERN

BUDGET_CEILINGS = {"timeout_s": 600.0, "tokens": 200_000, "llm_calls": 50}
PROMPT_TEXT_MAX_LENGTH = 4000
EVAL_CASES_MAX = 50
SCHEMA_FIELDS_MAX = 20


class AgentStatus(str, Enum):
    DRAFT = "draft"
    VALIDATING = "validating"
    SANDBOX = "sandbox"
    PENDING_APPROVAL = "pending_approval"
    PUBLISHED = "published"
    REJECTED = "rejected"
    DISABLED = "disabled"


# Lifecycle transitions (plan #1): edits create new drafts; published
# versions are immutable; rollback moves the current pointer (item #6 ops
# perform that move — the transition table itself stays here).
ALLOWED_TRANSITIONS: Dict[AgentStatus, frozenset] = {
    AgentStatus.DRAFT: frozenset({AgentStatus.VALIDATING, AgentStatus.DISABLED}),
    AgentStatus.VALIDATING: frozenset(
        {AgentStatus.SANDBOX, AgentStatus.REJECTED, AgentStatus.DRAFT}
    ),
    AgentStatus.SANDBOX: frozenset({AgentStatus.PENDING_APPROVAL, AgentStatus.DRAFT}),
    AgentStatus.PENDING_APPROVAL: frozenset(
        {AgentStatus.PUBLISHED, AgentStatus.REJECTED, AgentStatus.DRAFT}
    ),
    AgentStatus.PUBLISHED: frozenset({AgentStatus.DISABLED}),
    AgentStatus.REJECTED: frozenset({AgentStatus.DRAFT}),
    AgentStatus.DISABLED: frozenset({AgentStatus.DRAFT}),
}


class AgentSpecError(ValueError):
    """Deterministic spec/lifecycle rejection with a field-level message."""


class SchemaField(BaseModel):
    """One allowlisted input/output field declaration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=_NAME_PATTERN)
    kind: str
    required: bool = True
    enum_values: Optional[List[str]] = Field(default=None, max_length=50)

    @field_validator("kind")
    @classmethod
    def _kind_allowlisted(cls, value: str) -> str:
        if value not in FIELD_KINDS:
            raise ValueError(f"field kind {value!r} not allowlisted: {sorted(FIELD_KINDS)}")
        return value

    @model_validator(mode="after")
    def _enum_rules(self) -> "SchemaField":
        if self.kind == "enum" and not self.enum_values:
            raise ValueError(f"field {self.name!r} of kind 'enum' requires enum_values")
        if self.kind != "enum" and self.enum_values:
            raise ValueError(f"field {self.name!r}: enum_values only valid for kind 'enum'")
        return self


class PromptSpec(BaseModel):
    """Template-bound prompt parameters; any free text is bounded untrusted data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    template_id: str = Field(pattern=_NAME_PATTERN)
    parameters: Dict[str, Any] = Field(default_factory=dict)
    text: Optional[str] = Field(default=None, max_length=PROMPT_TEXT_MAX_LENGTH)


class Guardrails(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    citation_required: bool = False
    refusal_mode: str = "refuse"
    jurisdiction_filter: Optional[str] = Field(default=None, max_length=128)

    @field_validator("refusal_mode")
    @classmethod
    def _refusal_allowlisted(cls, value: str) -> str:
        if value not in REFUSAL_MODES:
            raise ValueError(f"refusal_mode {value!r} not allowlisted: {sorted(REFUSAL_MODES)}")
        return value


class BudgetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    timeout_s: float = Field(default=60.0, gt=0)
    tokens: int = Field(default=10_000, ge=0)
    llm_calls: int = Field(default=5, ge=0)

    @model_validator(mode="after")
    def _within_ceilings(self) -> "BudgetSpec":
        for key, ceiling in BUDGET_CEILINGS.items():
            if getattr(self, key) > ceiling:
                raise ValueError(f"budget {key}={getattr(self, key)} exceeds ceiling {ceiling}")
        return self


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=_ID_PATTERN)
    question: str = Field(min_length=1, max_length=4000)
    expected_refusal: bool = False
    expected_terms: List[str] = Field(default_factory=list, max_length=20)


class AgentSpec(BaseModel):
    """Immutable, checksummed agent definition. Construction recomputes and
    verifies `checksum` unless the caller supplies the matching digest
    (round-trip through storage)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=_NAME_PATTERN)
    version: str = Field(pattern=_VERSION_PATTERN)
    template_id: str
    purpose: str = Field(min_length=1, max_length=2000)
    input_schema: List[SchemaField] = Field(default_factory=list, max_length=SCHEMA_FIELDS_MAX)
    output_schema: List[SchemaField] = Field(default_factory=list, max_length=SCHEMA_FIELDS_MAX)
    sources: List[str] = Field(default_factory=list, max_length=20)
    prompt: PromptSpec
    guardrails: Guardrails = Field(default_factory=Guardrails)
    model_tier: str = "standard"
    budget: BudgetSpec = Field(default_factory=BudgetSpec)
    permissions: List[str] = Field(default_factory=list, max_length=20)
    evaluation: List[EvalCase] = Field(default_factory=list, max_length=EVAL_CASES_MAX)
    status: AgentStatus = AgentStatus.DRAFT
    checksum: str = ""

    @field_validator("template_id")
    @classmethod
    def _template_allowlisted(cls, value: str) -> str:
        if value not in TEMPLATE_IDS:
            raise ValueError(f"template_id {value!r} not allowlisted: {sorted(TEMPLATE_IDS)}")
        return value

    @field_validator("model_tier")
    @classmethod
    def _tier_allowlisted(cls, value: str) -> str:
        if value not in MODEL_TIERS:
            raise ValueError(
                f"model_tier {value!r} must be an alias {sorted(MODEL_TIERS)}, "
                "never a raw vendor model string"
            )
        return value

    @field_validator("sources")
    @classmethod
    def _source_ids(cls, value: List[str]) -> List[str]:
        for source in value:
            if not re.match(SOURCE_ID_PATTERN, source or ""):
                raise ValueError(f"source id {source!r} is not a valid tenant-local id")
        if len(set(value)) != len(value):
            raise ValueError("source ids must be unique")
        return value

    @model_validator(mode="after")
    def _checksum_and_coverage(self) -> "AgentSpec":
        expected = compute_checksum(self)
        if self.checksum and self.checksum != expected:
            raise ValueError(
                f"checksum mismatch: spec declares {self.checksum!r}, computed {expected!r}"
            )
        object.__setattr__(self, "checksum", expected)
        return self


def _canonical_payload(spec: AgentSpec) -> dict:
    data = spec.model_dump(mode="json")
    data.pop("checksum", None)
    return data


def compute_checksum(spec: AgentSpec) -> str:
    canonical = json.dumps(_canonical_payload(spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_transition(current: AgentStatus, target: AgentStatus) -> None:
    """Fail closed on illegal lifecycle moves (deterministic message)."""
    if target not in ALLOWED_TRANSITIONS.get(current, frozenset()):
        raise AgentSpecError(
            f"illegal agent transition {current.value} -> {target.value}; "
            f"allowed: {sorted(s.value for s in ALLOWED_TRANSITIONS.get(current, ()))}"
        )


def validate_publisher_not_creator(
    created_by: Optional[str],
    actor: Optional[str],
    *,
    break_glass_reason: Optional[str] = None,
) -> None:
    """Separation of duties (Milestone 12 #2): creator != approver.

    Publishing is the gated step: the user who created a version may not be
    the user who publishes it, even when both hold publish-capable scopes
    (owner/admin ``*``). A non-empty ``break_glass_reason`` is the audited
    deployment override slot -- the publish service (item #6) supplies it
    only from deployment configuration, never from client data; the empty
    string is not an override. When either identity is unknown (system /
    pre-tracking rows, disabled-auth anonymous principal) there is no
    identity pair to compare and the check passes; the authenticated
    publish endpoint (item #7) is responsible for always supplying a real
    actor and recorded creator.
    """
    if break_glass_reason:
        return
    if created_by is not None and actor is not None and created_by == actor:
        raise AgentSpecError(
            "separation of duties: creator cannot publish own agent version; "
            "a different approver is required"
        )
