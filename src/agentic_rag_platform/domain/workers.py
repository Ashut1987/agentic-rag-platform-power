"""WorkerSpec contract + registry (Milestone 7, Multi-Agent Phase A #1).

A worker is a versioned, executable unit with declared input/output
schemas and execution governance metadata. This module is the
*contract only* layer: execution governance (`run_worker`) moved to
`application.worker_execution` in Milestone 11 #2, with delegating
compatibility wrappers kept at the bottom of this module.
Workers are trusted in-repo code registered by developers — never
dynamically loaded behaviour.
"""

import contextvars
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator

_NAME_PATTERN = r"^[a-z][a-z0-9_-]{0,79}$"
_VERSION_PATTERN = r"^\d+\.\d+\.\d+$"


class WorkerKind(str, Enum):
    SCRIPT = "script"
    MODEL = "model"
    LLM = "llm"
    HYBRID = "hybrid"


class BudgetClass(str, Enum):
    NONE = "none"
    TOKENS = "tokens"
    LLM_CALLS = "llm_calls"


def _version_tuple(version: str) -> Tuple[int, int, int]:
    parts = version.split(".")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


class WorkerRef(BaseModel):
    """A (name, version) reference to a registered worker."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=_NAME_PATTERN)
    version: str = Field(pattern=_VERSION_PATTERN)


class WorkerSpec(BaseModel):
    """Versioned worker contract. Closed validation: unknown fields,
    out-of-enum kind/budget values, non-Pydantic schemas, and
    non-callable handlers are all rejected at construction."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    name: str = Field(pattern=_NAME_PATTERN)
    version: str = Field(pattern=_VERSION_PATTERN)
    kind: WorkerKind
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]
    handler: Callable[..., Any]
    timeout_s: float = Field(default=30.0, gt=0, le=3600)
    max_retries: int = Field(default=0, ge=0, le=10)
    budget_class: BudgetClass = BudgetClass.NONE
    tenant_scoped: bool = False

    @field_validator("input_schema", "output_schema", mode="after")
    @classmethod
    def _schema_is_pydantic_model(cls, value: Any) -> Any:
        if not (isinstance(value, type) and issubclass(value, BaseModel)):
            raise ValueError("worker schemas must be Pydantic BaseModel subclasses")
        return value

    @field_validator("handler", mode="after")
    @classmethod
    def _handler_is_callable(cls, value: Any) -> Any:
        if not callable(value):
            raise ValueError("worker handler must be callable")
        return value

    @property
    def ref(self) -> WorkerRef:
        return WorkerRef(name=self.name, version=self.version)

    @property
    def version_tuple(self) -> Tuple[int, int, int]:
        return _version_tuple(self.version)


class WorkerRegistry:
    """Bounded registry of WorkerSpecs keyed by (name, version).

    Registration is code-only by design (Milestone 7 non-targets: no
    dynamic/YAML-loaded workers). Duplicate (name, version) pairs are
    rejected; the same name at different versions coexists.
    """

    def __init__(self) -> None:
        self._workers: Dict[Tuple[str, str], WorkerSpec] = {}

    def register(self, spec: WorkerSpec) -> WorkerSpec:
        key = (spec.name, spec.version)
        if key in self._workers:
            raise ValueError(f"Worker already registered: {spec.name}@{spec.version}")
        self._workers[key] = spec
        return spec

    def unregister(self, name: str, version: str) -> bool:
        """Remove one (name, version); True when something was removed.

        Eviction seam for compiled-agent disable/rollback (Milestone 12
        #3/#6): compiled registrations are runtime state, unlike the
        code-registered kernel workers, so they must be removable without
        a restart.
        """
        return self._workers.pop((name, version), None) is not None

    def replace(self, spec: WorkerSpec) -> WorkerSpec:
        """Swap the handler/contract of an existing (name, version).

        This is the substitution seam tests and future pipelines use to
        fake a worker by name/version without touching callers.
        """
        key = (spec.name, spec.version)
        if key not in self._workers:
            raise KeyError(f"Unknown worker: {spec.name}@{spec.version}")
        self._workers[key] = spec
        return spec

    def get(self, name: str, version: str) -> WorkerSpec:
        try:
            return self._workers[(name, version)]
        except KeyError:
            raise KeyError(f"Unknown worker: {name}@{version}") from None

    def resolve(self, name: str, version: Optional[str] = None) -> WorkerSpec:
        """Exact (name, version) lookup, or the highest version if omitted."""
        if version is not None:
            return self.get(name, version)
        candidates = [spec for (n, _), spec in self._workers.items() if n == name]
        if not candidates:
            raise KeyError(f"Unknown worker: {name}")
        return max(candidates, key=lambda spec: spec.version_tuple)

    def specs(self) -> Tuple[WorkerSpec, ...]:
        return tuple(sorted(self._workers.values(), key=lambda s: (s.name, s.version_tuple)))

    def __contains__(self, ref: WorkerRef) -> bool:
        return (ref.name, ref.version) in self._workers

    def __len__(self) -> int:
        return len(self._workers)

    def __iter__(self) -> Iterator[WorkerSpec]:
        return iter(self.specs())


# ---------------------------------------------------------------------------
# Per-job budget context (Milestone 8). Execution governance itself
# (`run_worker`, transient-retry classification) lives in
# `application.worker_execution` since Milestone 11 #2; the budget
# context is a contract value shared across workers in one execution.
# ---------------------------------------------------------------------------


class BudgetExceededError(RuntimeError):
    """Per-job budget/deadline exhausted before a worker could run."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class JobBudgetContext:
    """Mutable per-job budget shared across workers in one execution.

    `None` limits mean unlimited (0 = unlimited at resolution time, see
    `resolve_job_budget`). Token/LLM-call limits gate LLM/HYBRID
    workers only; the deadline gates every worker. Usage accumulates
    as workers complete (recorded by `run_worker` from accumulator
    deltas), so mid-pipeline checks see prior workers' spend.
    """

    deadline: Optional[datetime] = None
    token_budget: Optional[int] = None
    max_llm_calls: Optional[int] = None
    tokens_used: int = field(default=0)
    llm_calls_used: int = field(default=0)

    def check_before(self, spec: WorkerSpec, *, now: Optional[datetime] = None) -> None:
        current = now or datetime.now(timezone.utc)
        deadline = self.deadline
        if deadline is not None and deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        if deadline is not None and current > deadline:
            raise BudgetExceededError(f"deadline exceeded for worker {spec.name}")
        if spec.kind in (WorkerKind.LLM, WorkerKind.HYBRID):
            if self.max_llm_calls is not None and self.llm_calls_used >= self.max_llm_calls:
                raise BudgetExceededError(
                    f"max_llm_calls exceeded for worker {spec.name} "
                    f"({self.llm_calls_used} >= {self.max_llm_calls})"
                )
            if self.token_budget is not None and self.tokens_used >= self.token_budget:
                raise BudgetExceededError(
                    f"token budget exceeded for worker {spec.name} "
                    f"({self.tokens_used} >= {self.token_budget})"
                )

    def record_usage(self, tokens_in: int, tokens_out: int, llm_calls: int) -> None:
        self.tokens_used += tokens_in + tokens_out
        self.llm_calls_used += llm_calls


def resolve_job_budget(
    *,
    created_at: Optional[datetime],
    deadline_seconds: int = 0,
    token_budget: int = 0,
    max_llm_calls: int = 0,
) -> JobBudgetContext:
    """Build a budget from created_at + seconds and per-job limits.

    Zero means unlimited (demo-compatible, no behaviour change).
    """
    deadline = None
    if created_at is not None and deadline_seconds and deadline_seconds > 0:
        deadline = created_at + timedelta(seconds=deadline_seconds)
    return JobBudgetContext(
        deadline=deadline,
        token_budget=token_budget or None,
        max_llm_calls=max_llm_calls or None,
    )


_current_budget_var: contextvars.ContextVar[Optional[JobBudgetContext]] = contextvars.ContextVar(
    "current_job_budget", default=None
)


def get_current_budget() -> Optional[JobBudgetContext]:
    return _current_budget_var.get()


def set_current_budget(budget: Optional[JobBudgetContext]) -> contextvars.Token:
    return _current_budget_var.set(budget)


def reset_current_budget(token: contextvars.Token) -> None:
    _current_budget_var.reset(token)


async def run_worker(spec: WorkerSpec, payload: BaseModel) -> BaseModel:
    """Compatibility re-export of `application.worker_execution.run_worker`
    (Milestone 11 #2). Existing import paths keep working unchanged; new
    code should import execution governance from the application layer.
    """
    from ..application.worker_execution import run_worker as _run_worker

    return await _run_worker(spec, payload)


def is_transient_error(error: BaseException) -> bool:
    """Compatibility re-export of `application.worker_execution.is_transient_error`."""
    from ..application.worker_execution import is_transient_error as _is_transient_error

    return _is_transient_error(error)


def _retry_delay(attempt: int) -> float:
    """Compatibility re-export (existing tests import this private helper)."""
    from ..application.worker_execution import _retry_delay as _impl

    return _impl(attempt)
