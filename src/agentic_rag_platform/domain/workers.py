"""WorkerSpec contract + registry (Milestone 7, Multi-Agent Phase A #1).

A worker is a versioned, executable unit with declared input/output
schemas and execution governance metadata. This module is the *contract
only* layer: no execution semantics live here yet (wrapping existing
units is #2, pipeline compilation #3, governance enforcement #4 in
docs/architecture/milestone-7-plan.md). Workers are trusted in-repo
code registered by developers — never dynamically loaded behaviour.
"""

import asyncio
import contextvars
import inspect
import time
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
# Execution governance (Milestone 7 #4)
# NOTE (layering, tracked in milestone-7-plan follow-ups): execution
# lives beside the contract for now and imports observability lazily;
# long-term this belongs in the application layer alongside the
# god-module split.
# ---------------------------------------------------------------------------

_RETRY_BASE_SECONDS = 0.1
_TRANSIENT_TYPE_NAMES = {
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "TimeoutException",
    "TransportError",
}


def is_transient_error(error: BaseException) -> bool:
    """True only for timeout/connection-class failures worth retrying.

    Uses an explicit class-name set (which includes the httpx
    transport/timeout names) — deliberately not a module/suffix
    heuristic, which over-matched e.g. httpx.HTTPStatusError.
    Validation, evidence, and other deterministic failures (including
    TaskExecutionError) are never transient — same policy as the job
    worker today.
    """
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    return type(error).__name__ in _TRANSIENT_TYPE_NAMES


def _retry_delay(attempt: int) -> float:
    """Capped exponential backoff: 0.1s, 0.2s, 0.4s, ... at most 2.0s."""
    return min(_RETRY_BASE_SECONDS * (2 ** (attempt - 1)), 2.0)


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
    """Execute one worker under governance: timeout, bounded transient
    retries, and a `worker.<name>` span with duration/outcome/attempts
    and per-worker token-delta attribution (accumulator snapshot).

    Timeout enforcement applies to async handlers directly and to
    synchronous handlers via a threadpool (`asyncio.to_thread` +
    `wait_for`): on timeout the caller unblocks while the thread runs
    to completion in the background (threads are not cancellable).
    Exhausted transient failures re-raise the original error; mapping
    to HTTP-ish `TaskExecutionError` semantics happens at the
    workflow layer.
    Retry math note: enabling `max_retries` multiplies worst-case
    execution time by (retries + 1) — recompute the request-level
    timeout budget (PlatformSettings.worst_case_llm_seconds) before
    raising retries on shipped workers. All shipped workers currently
    declare 0 retries, so the budget is unchanged.
    """
    from ..observability.tracing import get_llm_usage, set_attributes, trace_span

    before = get_llm_usage()
    budget = get_current_budget()
    started = time.perf_counter()
    attempts = 0
    outcome = "success"
    error_type = ""
    with trace_span(
        f"worker.{spec.name}",
        {
            "worker.name": spec.name,
            "worker.version": spec.version,
            "worker.kind": spec.kind.value,
        },
    ) as span:
        try:
            while True:
                attempts += 1
                try:
                    if budget is not None:
                        budget.check_before(spec)
                    if inspect.iscoroutinefunction(spec.handler):
                        result = await asyncio.wait_for(
                            spec.handler(payload), timeout=spec.timeout_s
                        )
                    else:
                        result = await asyncio.wait_for(
                            asyncio.to_thread(spec.handler, payload), timeout=spec.timeout_s
                        )
                        if inspect.isawaitable(result):
                            result = await result
                    if not isinstance(result, spec.output_schema):
                        raise TypeError(
                            f"Worker {spec.name} returned {type(result).__name__}, "
                            f"expected {spec.output_schema.__name__}"
                        )
                    break
                except Exception as error:
                    if is_transient_error(error) and attempts <= spec.max_retries:
                        await asyncio.sleep(_retry_delay(attempts))
                        continue
                    outcome = "timeout" if isinstance(error, TimeoutError) else "error"
                    error_type = type(error).__name__
                    raise
        finally:
            after = get_llm_usage()
            tokens_in_delta = after["input_tokens"] - before["input_tokens"]
            tokens_out_delta = after["output_tokens"] - before["output_tokens"]
            llm_calls_delta = after.get("llm_calls", 0) - before.get("llm_calls", 0)
            if budget is not None:
                budget.record_usage(tokens_in_delta, tokens_out_delta, llm_calls_delta)
            attributes: Dict[str, Any] = {
                "worker.duration_ms": round((time.perf_counter() - started) * 1000, 3),
                "worker.outcome": outcome,
                "worker.attempts": attempts,
                "worker.tokens_in": tokens_in_delta,
                "worker.tokens_out": tokens_out_delta,
                "worker.llm_calls": llm_calls_delta,
            }
            if budget is not None:
                attributes["worker.budget_tokens_used"] = budget.tokens_used
                attributes["worker.budget_llm_calls_used"] = budget.llm_calls_used
            if error_type:
                attributes["worker.error_type"] = error_type
            set_attributes(span, attributes)
    return result
