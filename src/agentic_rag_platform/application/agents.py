"""Declarative agent handlers + compiler (Milestone 12 #3).

`compile_agent(spec, tenant_id, ...)` turns a validated `AgentSpec`
(#1) into a tenant-qualified `WorkerSpec` handler composed from the
existing trusted workflow units, and registers it (plus, for
extract_structured, a `PipelineSpec` over the workflow-step workers)
so the agent executes through the *existing* master dispatcher /
`JobWorker` under `run_worker` governance — the Creation Agent never
routes or executes client work at runtime (plan invariant 1/2).

Execution shape: one `agent_invoke` task type. The workflow registry
dispatches by (verified-principal tenant, agent_name, agent_version)
to the compiled registry; a lookup miss (unknown agent *or* foreign
tenant) fails closed as a 404 with no existence leak. `evict()`
removes the compiled registration immediately (disable/rollback take
effect without restart; the publish/disable/rollback *operations*
that call compile/evict are item #6).

Source boundary (review fix, PR #73): `spec.sources` is a hard
boundary, not a default. Retrieval templates require non-empty
declared sources at compile time; an invocation must resolve to one
declared source (explicit, spec-pinned, or the single declared
default) or it fails with the generic 422 — never an unrestricted
whole-namespace search. Direct-text summarise is the only path that
may run with empty declared sources, and it performs no retrieval.

Known limitations deferred to #6/#7 publish enforcement (tracked in
the PR, not silently carried): `model_tier`, most guardrails,
`permissions`, and QA/summarise `output_schema` are not consumed by
compilation yet; `compile_agent` and direct registry execution are
trusted internal seams (the API/JobWorker layers remain the scope
enforcement points until #6/#7); the extract `PipelineSpec` is a
declarative registry record — execution still goes through the
existing extract workflow; retrieved summarise summarises the
generated answer text, not the raw retrieved passages (quality risk
tracked for #5 evaluation).
"""

import hashlib
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, Optional

from pydantic import BaseModel, ConfigDict, ValidationError

from ..domain.agents import AgentSpec, AgentStatus
from ..domain.tasks import (
    AgentInvokeResult,
    AgentInvokeTask,
    ExtractionField,
    ExtractTask,
    RetrieveAnswerResult,
    RetrieveAnswerTask,
    SourceCitation,
    TaskRequest,
    TaskResponse,
)
from ..domain.workers import (
    BudgetClass,
    JobBudgetContext,
    WorkerKind,
    WorkerRef,
    WorkerSpec,
    get_current_budget,
    reset_current_budget,
    set_current_budget,
)
from ..observability.tracing import trace_span
from ..retrieval.pipeline import PipelineEdge, PipelineRegistry, PipelineSpec
from .worker_execution import run_worker
from .workers import TaskExecutionError, TextGenerationInput, execute_worker, render_markdown
from .workflows import WorkflowMode, WorkflowStep, principal_var

AGENT_INVOKE_TASK_TYPE = "agent_invoke"

# Per-template invocation input allowlists. Spec prompt parameters may
# only pin the scalar subset (deployment defaults); invocation-only
# keys (query/text/fields) are never spec-pinnable.
_TEMPLATE_INPUT_ALLOWLIST: Dict[str, frozenset] = {
    "qa_retrieval": frozenset({"query", "document_type", "source", "output_format"}),
    "summarise": frozenset({"text", "query", "document_type", "source", "output_format"}),
    "extract_structured": frozenset(
        {"query", "fields", "document_type", "source", "output_format"}
    ),
}
_SPEC_PARAMETER_ALLOWLIST = frozenset({"document_type", "source", "output_format"})
_DOCUMENT_TYPES = frozenset({"txt", "pdf", "docx"})
_OUTPUT_FORMATS = frozenset({"json", "markdown"})
_TEXT_MAX_LENGTH = 20_000

_EXTRACT_PIPELINE_WORKERS = ("extraction_generation", "validate_extraction_schema", "render_output")


class AgentCompileError(ValueError):
    """Deterministic compile-time rejection (unknown template/parameter,
    tenant mismatch, duplicate or unresolvable registration)."""


class AgentInvokeWorkerInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    request: AgentInvokeTask
    tenant_id: str


class AgentInvokeWorkerOutput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    response: TaskResponse


@dataclass(eq=False)
class CompiledAgent:
    """A compiled agent: its spec snapshot plus the registered refs.

    `pipeline_ref` is set only where the template composes a worker
    chain pipeline (extract_structured); qa_retrieval executes through
    the existing answer workflow/pipeline and summarise through the
    retrieval workflow + summarise worker, so they carry no extra
    PipelineSpec of their own.
    """

    tenant_id: str
    spec: AgentSpec
    worker_spec: WorkerSpec
    pipeline_spec: Optional[PipelineSpec] = None

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def version(self) -> str:
        return self.spec.version

    @property
    def template_id(self) -> str:
        return self.spec.template_id

    @property
    def worker_ref(self) -> WorkerRef:
        return self.worker_spec.ref

    @property
    def pipeline_ref(self) -> Optional[tuple]:
        if self.pipeline_spec is None:
            return None
        return (self.pipeline_spec.name, self.pipeline_spec.version)


def _qualified_name(prefix: str, tenant_id: str, spec: AgentSpec) -> str:
    """Tenant-qualified registry name within WorkerSpec limits (<=80)."""
    tenant_qual = hashlib.sha256(tenant_id.encode("utf-8")).hexdigest()[:8]
    version_part = spec.version.replace(".", "-")
    base = f"{prefix}-{tenant_qual}-{version_part}-{spec.name}"
    if len(base) <= 80:
        return base
    suffix = spec.checksum[:6]
    return f"{base[: 80 - len(suffix) - 1].rstrip('-')}-{suffix}"


def _min_cap(existing: Optional[int], cap: int) -> Optional[int]:
    """Effective budget cap: min(job cap, agent cap); 0/None = unlimited."""
    if not cap:
        return existing or None
    if existing is None:
        return cap
    return min(existing, cap)


@contextmanager
def _effective_agent_budget(spec: AgentSpec) -> Iterator[None]:
    """Tighten the current JobBudgetContext to min(job, agent caps),
    restoring afterwards. Creates a context when none is active so
    direct run_worker calls (sandbox, tests) are governed too."""
    budget_spec = spec.budget
    cap_deadline = datetime.now(timezone.utc) + timedelta(seconds=budget_spec.timeout_s)
    current = get_current_budget()
    if current is None:
        budget = JobBudgetContext(
            deadline=cap_deadline,
            token_budget=budget_spec.tokens or None,
            max_llm_calls=budget_spec.llm_calls or None,
        )
        token = set_current_budget(budget)
        try:
            yield
        finally:
            reset_current_budget(token)
        return
    saved_deadline, saved_tokens, saved_calls = (
        current.deadline,
        current.token_budget,
        current.max_llm_calls,
    )
    deadlines = [d for d in (saved_deadline, cap_deadline) if d is not None]
    current.deadline = min(deadlines) if deadlines else None
    current.token_budget = _min_cap(saved_tokens, budget_spec.tokens)
    current.max_llm_calls = _min_cap(saved_calls, budget_spec.llm_calls)
    try:
        yield
    finally:
        current.deadline, current.token_budget, current.max_llm_calls = (
            saved_deadline,
            saved_tokens,
            saved_calls,
        )


def _invalid_input() -> TaskExecutionError:
    # Generic message only: never echo client-supplied values (intake style).
    return TaskExecutionError("Invalid agent input.", 422)


def _validate_spec_parameters(spec: AgentSpec) -> None:
    if spec.prompt.template_id != spec.template_id:
        raise AgentCompileError(
            f"prompt template_id {spec.prompt.template_id!r} does not match "
            f"spec template_id {spec.template_id!r}"
        )
    for key, value in spec.prompt.parameters.items():
        if key not in _SPEC_PARAMETER_ALLOWLIST:
            raise AgentCompileError(
                f"unknown prompt parameter {key!r} for template {spec.template_id!r}; "
                f"allowed: {sorted(_SPEC_PARAMETER_ALLOWLIST)}"
            )
        if key == "document_type" and value not in _DOCUMENT_TYPES:
            raise AgentCompileError("prompt parameter 'document_type' is not allowlisted")
        if key == "output_format" and value not in _OUTPUT_FORMATS:
            raise AgentCompileError("prompt parameter 'output_format' is not allowlisted")
        if key == "source" and (not isinstance(value, str) or not value.strip()):
            raise AgentCompileError("prompt parameter 'source' must be a non-blank string")
        if key == "source" and value not in spec.sources:
            raise AgentCompileError(
                "prompt parameter 'source' is not one of the declared spec sources"
            )


def _merged_parameters(spec: AgentSpec, raw: Dict[str, Any]) -> Dict[str, Any]:
    """Spec-pinned defaults under invocation input, allowlist-checked."""
    allowed = _TEMPLATE_INPUT_ALLOWLIST[spec.template_id]
    if set(raw) - allowed:
        raise _invalid_input()
    merged: Dict[str, Any] = dict(spec.prompt.parameters)
    merged.update(raw)
    for doc_type in (merged.get("document_type"),):
        if doc_type is not None and doc_type not in _DOCUMENT_TYPES:
            raise _invalid_input()
    if merged.get("output_format") not in (None, *_OUTPUT_FORMATS):
        raise _invalid_input()
    source = merged.get("source")
    if source is not None and (not isinstance(source, str) or not source.strip()):
        raise _invalid_input()
    return merged


def _resolve_source(spec: AgentSpec, params: Dict[str, Any], *, required: bool) -> Optional[str]:
    """Resolve the retrieval source against the declared boundary.

    A supplied (or spec-pinned) source must be declared; with multiple
    declared sources the invocation must name one; a single declared
    source is the default. Anything else is the generic 422 — retrieval
    never falls back to an unrestricted tenant-namespace search.
    `required=False` is only for direct-text summarise, which performs
    no retrieval (a supplied source is still boundary-checked).
    """
    supplied = params.get("source")
    if supplied is not None:
        if supplied not in spec.sources:
            raise _invalid_input()
        return supplied
    if not spec.sources:
        if required:
            raise _invalid_input()
        return None
    if len(spec.sources) == 1:
        return spec.sources[0]
    if required:
        raise _invalid_input()
    return None


def _agent_response(
    invoke: AgentInvokeTask,
    spec: AgentSpec,
    value: Dict[str, Any],
    *,
    sources: list,
    warnings: Optional[list] = None,
    rendered_output: Optional[str] = None,
    retrieved_chunk_count: Optional[int] = None,
    critic_passed: Optional[bool] = None,
    output_format: str = "json",
) -> TaskResponse:
    return TaskResponse(
        task_id=str(uuid.uuid4()),
        task_type=AGENT_INVOKE_TASK_TYPE,
        status="completed",
        output_format=output_format,  # type: ignore[arg-type]
        sources=list(sources),
        warnings=list(warnings or []),
        artifact_refs=[],
        result=AgentInvokeResult(
            task_type=AGENT_INVOKE_TASK_TYPE,
            agent_name=spec.name,
            agent_version=spec.version,
            template_id=spec.template_id,
            value=value,
        ),
        rendered_output=rendered_output,
        retrieved_chunk_count=retrieved_chunk_count,
        critic_passed=critic_passed,
    )


def _from_underlying(
    invoke: AgentInvokeTask, spec: AgentSpec, underlying: TaskResponse
) -> TaskResponse:
    return _agent_response(
        invoke,
        spec,
        underlying.result.model_dump(mode="json"),
        sources=underlying.sources,
        warnings=underlying.warnings,
        rendered_output=underlying.rendered_output,
        retrieved_chunk_count=underlying.retrieved_chunk_count,
        critic_passed=underlying.critic_passed,
        output_format=underlying.output_format,
    )


def _make_qa_handler(spec: AgentSpec, workflow_registry: Any) -> Callable:
    async def handler(invoke: AgentInvokeTask) -> TaskResponse:
        params = _merged_parameters(spec, invoke.input)
        source = _resolve_source(spec, params, required=True)
        try:
            task = RetrieveAnswerTask(
                task_type="retrieve_answer",
                query=params.get("query"),
                document_type=params.get("document_type"),
                source=source,
                output_format=params.get("output_format") or "json",
            )
        except ValidationError:
            raise _invalid_input() from None
        underlying = await workflow_registry.execute(task, principal=principal_var.get())
        return _from_underlying(invoke, spec, underlying)

    return handler


def _make_extract_handler(spec: AgentSpec, workflow_registry: Any) -> Callable:
    async def handler(invoke: AgentInvokeTask) -> TaskResponse:
        params = _merged_parameters(spec, invoke.input)
        spec_field_names = [field.name for field in spec.output_schema]
        raw_fields = params.get("fields")
        if raw_fields is None:
            if not spec_field_names:
                raise _invalid_input()
            fields = [ExtractionField(name=name) for name in spec_field_names]
        else:
            try:
                fields = [ExtractionField.model_validate(item) for item in raw_fields]
            except (ValidationError, TypeError):
                raise _invalid_input() from None
            if spec_field_names and {f.name for f in fields} != set(spec_field_names):
                raise _invalid_input()
        source = _resolve_source(spec, params, required=True)
        try:
            task = ExtractTask(
                task_type="extract",
                query=params.get("query"),
                fields=fields,
                document_type=params.get("document_type"),
                source=source,
                output_format=params.get("output_format") or "json",
            )
        except ValidationError:
            raise _invalid_input() from None
        underlying = await workflow_registry.execute(task, principal=principal_var.get())
        return _from_underlying(invoke, spec, underlying)

    return handler


def _make_summarise_handler(
    spec: AgentSpec, workflow_registry: Any, worker_registry: Any
) -> Callable:
    async def handler(invoke: AgentInvokeTask) -> TaskResponse:
        params = _merged_parameters(spec, invoke.input)
        text = params.get("text")
        query = params.get("query")
        if bool(text) == bool(query):
            raise _invalid_input()
        sources: list[SourceCitation] = []
        warnings: list[str] = []
        retrieved_chunk_count: Optional[int] = None
        if text is not None:
            if not isinstance(text, str) or not text.strip() or len(text) > _TEXT_MAX_LENGTH:
                raise _invalid_input()
            # No retrieval on this path, but a supplied source is still
            # boundary-checked (empty declared sources reject any source).
            _resolve_source(spec, params, required=False)
            source_text = text
        else:
            source = _resolve_source(spec, params, required=True)
            try:
                task = RetrieveAnswerTask(
                    task_type="retrieve_answer",
                    query=query,
                    document_type=params.get("document_type"),
                    source=source,
                    output_format="json",
                )
            except ValidationError:
                raise _invalid_input() from None
            underlying = await workflow_registry.execute(task, principal=principal_var.get())
            result = underlying.result
            answer = result.answer if isinstance(result, RetrieveAnswerResult) else ""
            source_text = answer[:_TEXT_MAX_LENGTH]
            sources = underlying.sources
            warnings = underlying.warnings
            retrieved_chunk_count = underlying.retrieved_chunk_count
        prompt = (
            "Summarise the following text concisely, preserving key facts, "
            "numbers and conditions. Add nothing that is not in the text.\n\n"
            f"Text:\n{source_text}"
        )
        generated = await execute_worker(
            worker_registry, "summarise_generation", TextGenerationInput(prompt=prompt)
        )
        summary = generated.text
        output_format = params.get("output_format") or "json"
        rendered = None
        if output_format == "markdown":
            rendered = render_markdown(
                RetrieveAnswerResult(task_type="retrieve_answer", answer=summary), sources
            )
        return _agent_response(
            invoke,
            spec,
            {"task_type": "summarise", "summary": summary},
            sources=sources,
            warnings=warnings,
            rendered_output=rendered,
            retrieved_chunk_count=retrieved_chunk_count,
            output_format=output_format,
        )

    return handler


class CompiledAgentRegistry:
    """Tenant-keyed compiled agents + their external registrations.

    Registration is the publish-time seam (#6 calls compile_agent):
    worker/pipeline refs are registered up front (duplicates fail
    before anything is mutated) and the single `agent_invoke`
    workflow dispatch is bound on first use. `evict` reverses all
    registrations immediately.
    """

    def __init__(self, *, store: Any = None) -> None:
        self._compiled: Dict[tuple, CompiledAgent] = {}
        self.pipelines = PipelineRegistry()
        self._worker_registry: Any = None
        self._workflow_registry: Any = None
        # Optional AgentRegistryStore binding (Milestone 12 #6): when
        # bound, dispatch verifies each compiled entry against the DB
        # (published + current pointer) and lazily hydrates misses from
        # it — the cross-process coherence seam for API/worker splits.
        # Unbound registries (sandbox, tests) keep in-process behaviour.
        self._store = store

    def bind_store(self, store: Any) -> None:
        self._store = store

    def get(self, tenant_id: Optional[str], name: str, version: str) -> Optional[CompiledAgent]:
        if not tenant_id:
            return None
        return self._compiled.get((tenant_id, name, version))

    def list_compiled(self, tenant_id: str) -> tuple:
        return tuple(
            sorted(
                (c for (t, _, _), c in self._compiled.items() if t == tenant_id),
                key=lambda c: (c.name, c.version),
            )
        )

    def register(
        self,
        compiled: CompiledAgent,
        *,
        workflow_registry: Any = None,
        worker_registry: Any = None,
    ) -> CompiledAgent:
        workers = worker_registry or getattr(workflow_registry, "worker_registry", None)
        key = (compiled.tenant_id, compiled.name, compiled.version)
        if key in self._compiled:
            raise AgentCompileError(
                f"agent {compiled.name}@{compiled.version} already compiled "
                f"for tenant {compiled.tenant_id!r}"
            )
        if workers is not None and compiled.worker_ref in workers:
            raise AgentCompileError(
                f"worker {compiled.worker_ref.name}@{compiled.worker_ref.version} "
                "already registered"
            )
        if compiled.pipeline_spec is not None:
            try:
                self.pipelines.get(compiled.pipeline_spec.name, compiled.pipeline_spec.version)
            except KeyError:
                pass
            else:
                raise AgentCompileError(
                    f"pipeline {compiled.pipeline_spec.name}@{compiled.pipeline_spec.version} "
                    "already registered"
                )
        if workers is not None:
            workers.register(compiled.worker_spec)
            self._worker_registry = workers
        if compiled.pipeline_spec is not None:
            self.pipelines.register(compiled.pipeline_spec)
        self._compiled[key] = compiled
        if workflow_registry is not None:
            self.ensure_dispatch(workflow_registry)
        return compiled

    def ensure_dispatch(self, workflow_registry: Any) -> None:
        """Bind the agent_invoke dispatch handler on a workflow registry
        (once per registry; the handler dereferences this registry live,
        so later compiles/evictions are observed without rebinding)."""
        if workflow_registry is None:
            return
        self._workflow_registry = workflow_registry
        if not any(
            registration.task_type == AGENT_INVOKE_TASK_TYPE
            for registration in workflow_registry.registrations()
        ):
            workflow_registry.register(
                AGENT_INVOKE_TASK_TYPE,
                WorkflowMode.HYBRID,
                self._dispatch,
                (
                    WorkflowStep("validate_request", WorkflowMode.FUNCTION_ONLY),
                    WorkflowStep("resolve_compiled_agent", WorkflowMode.FUNCTION_ONLY),
                    WorkflowStep("execute_agent_worker", WorkflowMode.HYBRID),
                ),
            )

    def evict(
        self,
        tenant_id: str,
        name: str,
        version: str,
        *,
        worker_registry: Any = None,
    ) -> bool:
        compiled = self._compiled.pop((tenant_id, name, version), None)
        if compiled is None:
            return False
        workers = worker_registry or self._worker_registry
        if workers is not None:
            workers.unregister(compiled.worker_spec.name, compiled.worker_spec.version)
        if compiled.pipeline_spec is not None:
            self.pipelines.unregister(compiled.pipeline_spec.name, compiled.pipeline_spec.version)
        return True

    def _is_coherent(self, compiled: CompiledAgent) -> bool:
        """DB coherence for store-bound registries: the compiled entry is
        servable only while its version is published and still the
        current pointer (disable/rollback in another process win)."""
        if self._store is None:
            return True
        record = self._store.get_version(compiled.tenant_id, compiled.name, compiled.version)
        if record is None or record.status != AgentStatus.PUBLISHED:
            return False
        return (
            self._store.get_current_version(compiled.tenant_id, compiled.name) == compiled.version
        )

    def _hydrate(
        self, tenant_id: Optional[str], name: str, version: str
    ) -> Optional[CompiledAgent]:
        """Compile-on-miss from the DB (cross-process publish visibility)."""
        if not tenant_id or self._store is None or self._workflow_registry is None:
            return None
        record = self._store.get_version(tenant_id, name, version)
        if record is None or record.status != AgentStatus.PUBLISHED:
            return None
        if self._store.get_current_version(tenant_id, name) != version:
            return None
        try:
            return compile_agent(
                record.spec,
                tenant_id,
                principal=SimpleNamespace(tenant_id=tenant_id, user_id=None, tenant_slug=None),
                workflow_registry=self._workflow_registry,
                compiled_registry=self,
            )
        except AgentCompileError:
            return None

    async def _dispatch(self, request: TaskRequest) -> TaskResponse:
        if not isinstance(request, AgentInvokeTask):
            raise TypeError("agent_invoke workflow received an incompatible request")
        principal = principal_var.get()
        tenant_id = getattr(principal, "tenant_id", None)
        compiled = self.get(tenant_id, request.agent_name, request.agent_version)
        if compiled is not None and not self._is_coherent(compiled):
            self.evict(compiled.tenant_id, compiled.name, compiled.version)
            compiled = None
        if compiled is None:
            compiled = self._hydrate(tenant_id, request.agent_name, request.agent_version)
        if compiled is None:
            # Unknown agent and foreign tenant are indistinguishable here:
            # fail closed without leaking cross-tenant existence.
            raise TaskExecutionError("Agent not found for this tenant.", 404)
        # Effective budget = min(agent cap, job budget): tightening here
        # makes run_worker's own check_before on the compiled (HYBRID)
        # worker fail closed before any template work runs; the handler
        # re-applies the same tightening for direct run_worker calls.
        with _effective_agent_budget(compiled.spec):
            output = await run_worker(
                compiled.worker_spec,
                AgentInvokeWorkerInput(request=request, tenant_id=tenant_id or ""),
            )
        return output.response


_COMPILED_REGISTRY: Optional[CompiledAgentRegistry] = None


def get_compiled_agent_registry(*, store: Any = None) -> CompiledAgentRegistry:
    """Process-wide compiled registry singleton (Milestone 12 #6).

    The publish service and the worker/API wiring share this instance
    in-process so compile-on-publish, eviction, and dispatch observe
    one registry. Pass `store` (AgentRegistryStore) to bind DB
    coherence/hydration for cross-process visibility.
    """
    global _COMPILED_REGISTRY
    if _COMPILED_REGISTRY is None:
        _COMPILED_REGISTRY = CompiledAgentRegistry(store=store)
    elif store is not None:
        _COMPILED_REGISTRY.bind_store(store)
    return _COMPILED_REGISTRY


def reset_compiled_agent_registry() -> None:
    """Test seam: drop the singleton so suites stay isolated."""
    global _COMPILED_REGISTRY
    _COMPILED_REGISTRY = None


def compile_agent(
    spec: AgentSpec,
    tenant_id: str,
    *,
    principal: Any,
    workflow_registry: Any,
    compiled_registry: Optional[CompiledAgentRegistry] = None,
) -> CompiledAgent:
    """Compile one AgentSpec into registered, executable refs.

    Fail-closed tenant check: the verified principal's tenant must
    equal `tenant_id` (the spec itself carries no tenant — identity
    comes from credentials, never client data). Unknown template or
    prompt parameter, and unresolvable pipeline refs, fail here at
    compile time — the same discipline as `compile_pipeline`.
    """
    if not tenant_id or getattr(principal, "tenant_id", None) != tenant_id:
        raise AgentCompileError("compile tenant does not match the verified principal tenant")
    worker_registry = getattr(workflow_registry, "worker_registry", None)
    if worker_registry is None:
        raise AgentCompileError(
            "workflow registry has no worker registry to register the compiled agent into"
        )
    _validate_spec_parameters(spec)
    # Source boundary at compile time (PR #73 review): retrieval
    # templates must declare sources; only direct-text summarise may
    # compile with none. Extract additionally requires a declared
    # output schema so invocation fields can never be arbitrary.
    if spec.template_id in ("qa_retrieval", "extract_structured") and not spec.sources:
        raise AgentCompileError(
            f"template {spec.template_id!r} requires at least one declared source"
        )
    if spec.template_id == "extract_structured" and not spec.output_schema:
        raise AgentCompileError("template 'extract_structured' requires a non-empty output_schema")
    if spec.template_id == "qa_retrieval":
        template_handler = _make_qa_handler(spec, workflow_registry)
        pipeline_spec = None
    elif spec.template_id == "extract_structured":
        template_handler = _make_extract_handler(spec, workflow_registry)
        for ref_name in _EXTRACT_PIPELINE_WORKERS:
            try:
                worker_registry.resolve(ref_name, "1.0.0")
            except KeyError as error:
                raise AgentCompileError(
                    f"extract_structured pipeline references unknown worker {ref_name}@1.0.0"
                ) from error
        pipeline_name = _qualified_name("pipe", tenant_id, spec)
        pipeline_spec = PipelineSpec(
            name=pipeline_name,
            version=spec.version,
            workers=[WorkerRef(name=name, version="1.0.0") for name in _EXTRACT_PIPELINE_WORKERS],
            entry="extraction_generation",
            edges=[
                PipelineEdge(source="extraction_generation", target="validate_extraction_schema"),
                PipelineEdge(source="validate_extraction_schema", target="render_output"),
                PipelineEdge(source="render_output", target="END"),
            ],
        )
    elif spec.template_id == "summarise":
        template_handler = _make_summarise_handler(spec, workflow_registry, worker_registry)
        pipeline_spec = None
    else:  # pragma: no cover - AgentSpec allowlist rejects earlier; defence in depth
        raise AgentCompileError(f"unknown template {spec.template_id!r}")

    async def _handler(payload: AgentInvokeWorkerInput) -> AgentInvokeWorkerOutput:
        if payload.tenant_id != tenant_id:
            raise TaskExecutionError("Agent tenant mismatch.", 403)
        with trace_span(
            "agent.invoke",
            {
                "agent.name": spec.name,
                "agent.version": spec.version,
                "agent.template_id": spec.template_id,
                "agent.tenant_id": tenant_id,
            },
        ):
            with _effective_agent_budget(spec):
                response = await template_handler(payload.request)
        return AgentInvokeWorkerOutput(response=response)

    worker_spec = WorkerSpec(
        name=_qualified_name("agent", tenant_id, spec),
        version=spec.version,
        kind=WorkerKind.HYBRID,
        input_schema=AgentInvokeWorkerInput,
        output_schema=AgentInvokeWorkerOutput,
        handler=_handler,
        timeout_s=float(spec.budget.timeout_s),
        max_retries=0,
        budget_class=BudgetClass.TOKENS,
        tenant_scoped=True,
    )
    compiled = CompiledAgent(
        tenant_id=tenant_id,
        spec=spec,
        worker_spec=worker_spec,
        pipeline_spec=pipeline_spec,
    )
    registry = compiled_registry or CompiledAgentRegistry()
    registry.register(
        compiled, workflow_registry=workflow_registry, worker_registry=worker_registry
    )
    return compiled
