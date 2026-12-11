"""WorkerSpec contract + registry (Milestone 7, Multi-Agent Phase A #1).

A worker is a versioned, executable unit with declared input/output
schemas and execution governance metadata. This module is the *contract
only* layer: no execution semantics live here yet (wrapping existing
units is #2, pipeline compilation #3, governance enforcement #4 in
docs/architecture/milestone-7-plan.md). Workers are trusted in-repo
code registered by developers — never dynamically loaded behaviour.
"""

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
