"""Pipeline specs + LangGraph compiler (Milestone 7 #3).

A PipelineSpec is data: ordered worker references, unconditional
edges, and conditional routes keyed by *named predicate* functions.
Predicates are code registered by the caller (reviewed, in-repo) —
never YAML-loaded behaviour, and routing is never LLM-chosen.
`compile_pipeline` resolves every worker/predicate up front so unknown
names fail at compile time, not at runtime. Registration is code-only
via `PipelineRegistry.register` (bounded registry discipline, as with
workflows and workers).
"""

from typing import Any, Callable, Dict, List, Optional

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..domain.workers import WorkerRef, WorkerRegistry, WorkerSpec, run_worker
from .graph_workers import GraphWorkerInput

END_NODE = "END"
_END_TOKENS = {END_NODE, END}


class PipelineCompileError(ValueError):
    """Raised when a pipeline spec cannot be compiled (unknown names,
    structural mismatches). Distinct from runtime worker failures."""


class PipelineEdge(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)


class ConditionalRoute(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1)
    predicate: str = Field(pattern=r"^[a-z][a-z0-9_-]*$")
    mapping: Dict[str, str] = Field(min_length=1)


class PipelineSpec(BaseModel):
    """Versioned pipeline definition over registered workers.

    Worker names must be unique within a pipeline — even across
    versions — because the LangGraph node key is the worker name.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,79}$")
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    workers: List[WorkerRef] = Field(min_length=1)
    entry: str = Field(min_length=1)
    edges: List[PipelineEdge] = Field(default_factory=list)
    conditional_routes: List[ConditionalRoute] = Field(default_factory=list)

    @model_validator(mode="after")
    def _structural_validation(self) -> "PipelineSpec":
        names = [ref.name for ref in self.workers]
        if len(set(names)) != len(names):
            raise ValueError("pipeline worker names must be unique")
        known = set(names)

        def _check_target(target: str, where: str) -> None:
            if target not in known and target not in _END_TOKENS:
                raise ValueError(f"{where} target {target!r} is not a pipeline worker or END")

        if self.entry not in known:
            raise ValueError(f"entry {self.entry!r} is not a pipeline worker")
        for edge in self.edges:
            if edge.source not in known:
                raise ValueError(f"edge source {edge.source!r} is not a pipeline worker")
            _check_target(edge.target, "edge")
        seen_conditional: set[str] = set()
        for route in self.conditional_routes:
            if route.source not in known:
                raise ValueError(
                    f"conditional route source {route.source!r} is not a pipeline worker"
                )
            if route.source in seen_conditional:
                raise ValueError(f"duplicate conditional route for {route.source!r}")
            seen_conditional.add(route.source)
            for label, target in route.mapping.items():
                if not label:
                    raise ValueError("conditional route labels must not be blank")
                _check_target(target, "conditional route")
        return self


class PipelineRegistry:
    """Bounded registry of PipelineSpecs keyed by (name, version)."""

    def __init__(self) -> None:
        self._pipelines: Dict[tuple[str, str], PipelineSpec] = {}

    def register(self, spec: PipelineSpec) -> PipelineSpec:
        key = (spec.name, spec.version)
        if key in self._pipelines:
            raise ValueError(f"Pipeline already registered: {spec.name}@{spec.version}")
        self._pipelines[key] = spec
        return spec

    # Plan wording: registration entry point is register_pipeline().
    register_pipeline = register

    def unregister(self, name: str, version: str) -> bool:
        """Remove one (name, version); True when something was removed.
        Eviction seam for compiled-agent disable/rollback (Milestone 12 #3)."""
        return self._pipelines.pop((name, version), None) is not None

    def get(self, name: str, version: str) -> PipelineSpec:
        try:
            return self._pipelines[(name, version)]
        except KeyError:
            raise KeyError(f"Unknown pipeline: {name}@{version}") from None

    def resolve(self, name: str, version: Optional[str] = None) -> PipelineSpec:
        if version is not None:
            return self.get(name, version)
        candidates = [s for (n, _), s in self._pipelines.items() if n == name]
        if not candidates:
            raise KeyError(f"Unknown pipeline: {name}")

        def _tuple(spec: PipelineSpec) -> tuple[int, int, int]:
            major, minor, patch = spec.version.split(".")
            return (int(major), int(minor), int(patch))

        return max(candidates, key=_tuple)

    def specs(self) -> tuple[PipelineSpec, ...]:
        return tuple(self._pipelines.values())


def make_state_node(spec: WorkerSpec):
    """Adapt a worker spec to a LangGraph node function (state dict in/out)."""

    async def node(state):
        payload = GraphWorkerInput.model_validate(state)
        result = await run_worker(spec, payload)
        return result.model_dump(exclude_none=True)

    return node


def compile_pipeline(
    spec: PipelineSpec,
    worker_registry: WorkerRegistry,
    predicates: Dict[str, Callable[[Any], str]],
    *,
    state_schema: Any,
    node_wrapper: Optional[Callable[[str, Callable], Callable]] = None,
):
    """Compile a PipelineSpec into a LangGraph runnable.

    All worker refs and predicate names are resolved up front; any
    unknown name raises PipelineCompileError before anything executes.
    """
    resolved: Dict[str, WorkerSpec] = {}
    for ref in spec.workers:
        try:
            resolved[ref.name] = worker_registry.resolve(ref.name, ref.version)
        except KeyError as error:
            raise PipelineCompileError(
                f"pipeline {spec.name}@{spec.version} references unknown worker "
                f"{ref.name}@{ref.version}"
            ) from error
    for route in spec.conditional_routes:
        if route.predicate not in predicates:
            raise PipelineCompileError(
                f"pipeline {spec.name}@{spec.version} references unknown predicate "
                f"{route.predicate!r}"
            )

    workflow: StateGraph = StateGraph(state_schema)  # type: ignore[arg-type]
    for ref in spec.workers:
        node_fn = make_state_node(resolved[ref.name])
        if node_wrapper is not None:
            node_fn = node_wrapper(ref.name, node_fn)
        workflow.add_node(ref.name, node_fn)
    workflow.set_entry_point(spec.entry)
    for edge in spec.edges:
        workflow.add_edge(edge.source, END if edge.target in _END_TOKENS else edge.target)
    for route in spec.conditional_routes:
        workflow.add_conditional_edges(
            route.source,
            predicates[route.predicate],
            {
                label: (END if target in _END_TOKENS else target)
                for label, target in route.mapping.items()
            },
        )
    return workflow.compile()


def default_predicates(graph: Any) -> Dict[str, Callable[[Any], str]]:
    """Named route predicates over a ProductionAgentGraph (code, reviewed)."""
    return {"critic_route": graph.route_after_critic}


def _refs(*names: str) -> List[WorkerRef]:
    return [WorkerRef(name=name, version="1.0.0") for name in names]


def default_answer_pipeline() -> PipelineSpec:
    """The compiled-default answer pipeline (mirrors the hand-built graph)."""
    return PipelineSpec(
        name="answer",
        version="1.0.0",
        workers=_refs(
            "intent_routing", "retrieval", "rerank", "generator", "critic", "rewrite", "reject"
        ),
        entry="intent_routing",
        edges=[
            PipelineEdge(source="intent_routing", target="retrieval"),
            PipelineEdge(source="retrieval", target="rerank"),
            PipelineEdge(source="rerank", target="generator"),
            PipelineEdge(source="generator", target="critic"),
            PipelineEdge(source="rewrite", target="retrieval"),
            PipelineEdge(source="reject", target=END_NODE),
        ],
        conditional_routes=[
            ConditionalRoute(
                source="critic",
                predicate="critic_route",
                mapping={"valid": END_NODE, "retry": "rewrite", "invalid": "reject"},
            )
        ],
    )


def default_retrieval_pipeline() -> PipelineSpec:
    """The compiled-default retrieval-only pipeline (extract/compare shape)."""
    return PipelineSpec(
        name="retrieval",
        version="1.0.0",
        workers=_refs("intent_routing", "retrieval", "rerank"),
        entry="intent_routing",
        edges=[
            PipelineEdge(source="intent_routing", target="retrieval"),
            PipelineEdge(source="retrieval", target="rerank"),
            PipelineEdge(source="rerank", target=END_NODE),
        ],
    )
