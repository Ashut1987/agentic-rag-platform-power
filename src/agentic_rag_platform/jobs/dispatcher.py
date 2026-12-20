"""Stake-based dispatcher routing (Milestone 8 #2).

Routing is a pure, code-registered function: `(task_type,
stake_preset) -> (pipeline_name, pipeline_version)`. Unmapped
combinations fall back to the task's default pipeline; an unknown
stake preset value fails closed at claim time (the worker turns that
into a terminal deterministic failure). Routing is never LLM-chosen
and never data-driven by client YAML — registrations are code.

Scope today: the worker resolves a decision for every job at claim
time. `retrieve_answer` can execute a non-default compiled pipeline
through the route executor wired in `jobs.worker.main`; extract and
compare resolve decisions too (fail-closed preset validation) but
still execute through their workflow handlers, whose retrieval stage
is the retrieval pipeline — full per-task pipelines are a later
phase. The synchronous API path is unchanged (registry defaults).
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from ..stake_profile import PRESET_NAMES

# Pipeline each task type executes when no stake route overrides it.
TASK_DEFAULT_PIPELINES: Dict[str, Tuple[str, str]] = {
    "retrieve_answer": ("answer", "1.0.0"),
    "extract": ("retrieval", "1.0.0"),
    "compare": ("retrieval", "1.0.0"),
    # Milestone 12 #3: agent invocation resolves here so claim-time
    # routing succeeds; the route executor falls through for
    # non-retrieve_answer types and the workflow registry dispatches
    # per (tenant, agent, version) to the compiled agent. The
    # ("agent_invoke", "1.0.0") identity is declarative only.
    "agent_invoke": ("agent_invoke", "1.0.0"),
}

# Shipped stake routes: both built-in presets currently select the
# task-default pipelines. The table exists so engagements (and tests)
# can register different pipelines per preset in code.
DEFAULT_ROUTES: Dict[Tuple[str, str], Tuple[str, str]] = {
    (task_type, preset): pipeline
    for task_type, pipeline in TASK_DEFAULT_PIPELINES.items()
    for preset in sorted(PRESET_NAMES)
}


class DispatcherError(ValueError):
    """Routing cannot produce a decision (fail closed)."""


class UnknownStakePresetError(DispatcherError):
    """The tenant's persisted stake preset is not a known preset."""


@dataclass(frozen=True)
class RouteDecision:
    task_type: str
    stake_preset: Optional[str]
    pipeline_name: str
    pipeline_version: str
    source: str  # "stake" | "task_default"


class Dispatcher:
    """Pure (task_type, stake_preset) -> pipeline resolver."""

    def __init__(
        self,
        routes: Optional[Dict[Tuple[str, str], Tuple[str, str]]] = None,
    ) -> None:
        self._routes = dict(DEFAULT_ROUTES if routes is None else routes)

    def register_route(
        self, task_type: str, stake_preset: str, pipeline_name: str, pipeline_version: str
    ) -> None:
        if stake_preset not in PRESET_NAMES:
            raise ValueError(
                f"Unknown stake preset {stake_preset!r}; valid presets: "
                f"{', '.join(sorted(PRESET_NAMES))}."
            )
        self._routes[(task_type, stake_preset)] = (pipeline_name, pipeline_version)

    def resolve(self, task_type: str, stake_preset: Optional[str]) -> RouteDecision:
        if stake_preset is not None and stake_preset not in PRESET_NAMES:
            raise UnknownStakePresetError(
                f"Unknown stake preset {stake_preset!r}; valid presets: "
                f"{', '.join(sorted(PRESET_NAMES))}."
            )
        if stake_preset is not None and (task_type, stake_preset) in self._routes:
            name, version = self._routes[(task_type, stake_preset)]
            return RouteDecision(task_type, stake_preset, name, version, "stake")
        if task_type in TASK_DEFAULT_PIPELINES:
            name, version = TASK_DEFAULT_PIPELINES[task_type]
            return RouteDecision(task_type, stake_preset, name, version, "task_default")
        raise DispatcherError(f"No pipeline route for task type {task_type!r}.")
