"""WorkerSpec contract + registry (Milestone 7, Multi-Agent Phase A #1).

A worker is a versioned, executable unit with declared input/output
schemas and execution governance metadata. This module is the *contract
only* layer: no execution semantics live here yet (wrapping existing
units is #2, pipeline compilation #3, governance enforcement #4 in
docs/architecture/milestone-7-plan.md). Workers are trusted in-repo
code registered by developers — never dynamically loaded behaviour.
"""

import asyncio
import inspect
import time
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
            attributes: Dict[str, Any] = {
                "worker.duration_ms": round((time.perf_counter() - started) * 1000, 3),
                "worker.outcome": outcome,
                "worker.attempts": attempts,
                "worker.tokens_in": after["input_tokens"] - before["input_tokens"],
                "worker.tokens_out": after["output_tokens"] - before["output_tokens"],
            }
            if error_type:
                attributes["worker.error_type"] = error_type
            set_attributes(span, attributes)
    return result
