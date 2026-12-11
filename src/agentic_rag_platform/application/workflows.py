import contextvars
import json
import logging
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any, Awaitable, Callable, Optional

from ..domain.tasks import (
    CompareResult,
    CompareTask,
    ComparisonFinding,
    ExtractResult,
    ExtractTask,
    RetrieveAnswerResult,
    RetrieveAnswerTask,
    SourceCitation,
    TaskRequest,
    TaskResponse,
)
from ..domain.workers import BudgetExceededError, WorkerRef
from ..observability.tracing import record_llm_usage, set_attributes, trace_span
from ..retrieval.graph import bind_critic_llm
from ..retrieval.graph_workers import VerdictShapeInput
from .workers import (
    CitationVerifierInput,
    ComparisonGenerationInput,
    RenderOutputInput,
    TaskExecutionError,
    TextGenerationInput,
    ValidateExtractionInput,
    _model_text,
    execute_worker,
    register_workflow_workers,
    render_markdown,
)

logger = logging.getLogger(__name__)

# Request-scoped authenticated principal (M4c tenant routing). Set by
# TaskWorkflowRegistry.execute(principal=...) and read by handlers when
# building graph state; None in disabled-auth deployments.
principal_var: contextvars.ContextVar[Any] = contextvars.ContextVar("principal", default=None)


def _tenant_state() -> dict[str, Any]:
    principal = principal_var.get()
    if principal is None or not getattr(principal, "tenant_id", None):
        return {}
    return {
        "tenant_id": principal.tenant_id,
        "tenant_slug": principal.tenant_slug,
    }


class WorkflowMode(str, Enum):
    FUNCTION_ONLY = "function_only"
    LLM_ONLY = "llm_only"
    HYBRID = "hybrid"


# TaskExecutionError is defined in application.workers (Milestone 7 #2)
# and re-exported above for existing importers.


TaskHandler = Callable[[TaskRequest], Awaitable[TaskResponse]]


@dataclass(frozen=True)
class WorkflowStep:
    name: str
    mode: WorkflowMode
    # Optional worker reference (Milestone 7 #1). Purely declarative in
    # this item: registry mode derivation below stays based on step
    # modes for backward compatibility (deprecation path, not removed
    # in M7); worker execution arrives with items #2/#3.
    worker: Optional[WorkerRef] = None


@dataclass(frozen=True)
class WorkflowRegistration:
    task_type: str
    mode: WorkflowMode
    handler: TaskHandler
    steps: tuple[WorkflowStep, ...]


class TaskWorkflowRegistry:
    def __init__(self) -> None:
        self._workflows: dict[str, WorkflowRegistration] = {}

    def register(
        self,
        task_type: str,
        mode: WorkflowMode,
        handler: TaskHandler,
        steps: tuple[WorkflowStep, ...],
    ) -> None:
        if task_type in self._workflows:
            raise ValueError(f"Workflow already registered: {task_type}")
        if not steps:
            raise ValueError("A workflow must declare at least one execution step.")
        # Declaration integrity (M9): steps are the declared phases of the
        # workflow. The registry enforces that declarations are well-formed
        # and that the registration mode matches the modes the steps imply;
        # internal graph-node execution is not step-instrumented.
        names = [step.name.strip() for step in steps]
        if any(not name for name in names):
            raise ValueError("Workflow step names must not be blank.")
        if len(set(names)) != len(names):
            raise ValueError("Workflow step names must be unique.")
        # NOTE (M7 #1): an optional step.worker ref does not participate
        # in mode derivation yet — derivation stays mode-based.
        step_modes = {step.mode for step in steps}
        if step_modes == {WorkflowMode.FUNCTION_ONLY}:
            derived_mode = WorkflowMode.FUNCTION_ONLY
        elif step_modes == {WorkflowMode.LLM_ONLY}:
            derived_mode = WorkflowMode.LLM_ONLY
        else:
            derived_mode = WorkflowMode.HYBRID
        if mode != derived_mode:
            raise ValueError(
                f"Workflow mode {mode.value} does not match declared steps "
                f"(derived: {derived_mode.value})."
            )
        self._workflows[task_type] = WorkflowRegistration(task_type, mode, handler, steps)

    async def execute(self, request: TaskRequest, principal: Any = None) -> TaskResponse:
        registration = self._workflows.get(request.task_type)
        if registration is None:
            raise TaskExecutionError("The requested task type is not registered.", 422)
        token = principal_var.set(principal)
        try:
            with trace_span("workflow.execute", {"task.type": request.task_type}) as span:
                response = await registration.handler(request)
                set_attributes(
                    span,
                    {
                        "task.retrieved_chunk_count": response.retrieved_chunk_count,
                        "task.citation_count": len(response.sources),
                        "task.critic_passed": response.critic_passed,
                    },
                )
                return response
        except BudgetExceededError as error:
            raise TaskExecutionError(str(error), 429) from error
        except TimeoutError as error:
            # Worker/graph timeouts exhausted under governance surface
            # with the same 504 semantics as request timeouts (M7 #4).
            raise TaskExecutionError("The requested task type timed out.", 504) from error
        finally:
            principal_var.reset(token)

    def registrations(self) -> tuple[WorkflowRegistration, ...]:
        return tuple(self._workflows.values())


def _chunks(state: dict[str, Any]) -> list[dict[str, Any]]:
    return state.get("reranked_documents", [])


def _citations(chunks: list[dict[str, Any]]) -> list[SourceCitation]:
    citations = []
    seen = set()
    for chunk in chunks:
        chunk_id = chunk["id"]
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        citations.append(
            SourceCitation(
                chunk_id=chunk_id,
                document_id=chunk["doc_id"],
                document_version=chunk["doc_version"],
                source=chunk["source"],
                title=chunk["title"],
                document_type=chunk["document_type"],
                date=chunk["date"],
                section=chunk["section"],
                chunk_index=chunk["chunk_index"],
            )
        )
    return citations


def _response(
    request: TaskRequest,
    result: Any,
    sources: list[SourceCitation],
    warnings: Optional[list[str]] = None,
    retrieved_chunk_count: Optional[int] = None,
    critic_passed: Optional[bool] = None,
    worker_registry: Any = None,
) -> TaskResponse:
    rendered_output = None
    if request.output_format == "markdown":
        if worker_registry is not None:
            spec = worker_registry.resolve("render_output", "1.0.0")
            rendered_output = spec.handler(
                RenderOutputInput(result=result, sources=sources)
            ).rendered
        else:
            rendered_output = render_markdown(result, sources)
    return TaskResponse(
        task_id=str(uuid.uuid4()),
        task_type=request.task_type,
        status="completed",
        output_format=request.output_format,
        retrieved_chunk_count=retrieved_chunk_count,
        critic_passed=critic_passed,
        sources=sources,
        warnings=warnings or [],
        artifact_refs=[],
        result=result,
        rendered_output=rendered_output,
    )


def build_task_registry(
    agent_system: Any,
    graph_executor: Any,
    retrieval_executor: Any = None,
) -> TaskWorkflowRegistry:
    registry = TaskWorkflowRegistry()
    retrieval_executor = retrieval_executor or graph_executor
    # Milestone 7 #2: workflow-step workers; handlers compose through
    # this registry instead of inline closure calls.
    workers = register_workflow_workers(agent_system)
    # Substitution seam: tests (and future pipelines) can replace a
    # worker by name/version on this registry before executing.
    registry.worker_registry = workers

    async def retrieve_answer(request: TaskRequest) -> TaskResponse:
        if not isinstance(request, RetrieveAnswerTask):
            raise TypeError("retrieve_answer workflow received an incompatible request")
        state = await graph_executor.ainvoke(
            {
                "query": request.query,
                "document_type": request.document_type,
                "source": request.source,
                "loop_count": 0,
                **_tenant_state(),
            }
        )
        retrieved_chunk_count = len(_chunks(state))
        chunks = [] if state.get("rejected") else _chunks(state)
        warnings: list[str] = []
        if state.get("critic_malformed"):
            warnings.append(
                "Critic output was malformed; answer returned without critic verification."
            )
        citations = _citations(chunks)
        verified = await execute_worker(
            workers,
            "citation_verifier",
            CitationVerifierInput(
                cited_sources=[c.source for c in citations],
                retrieved_sources=[chunk["source"] for chunk in chunks],
            ),
        )
        if not verified.consistent:
            warnings.append(
                "Citation verifier: cited sources not in retrieved set: "
                + ", ".join(verified.missing_sources)
            )
        return _response(
            request,
            RetrieveAnswerResult(
                task_type="retrieve_answer",
                answer=state["generation"],
            ),
            citations,
            warnings=warnings,
            retrieved_chunk_count=retrieved_chunk_count,
            critic_passed=(
                None if state.get("critic_malformed") else not bool(state.get("rejected"))
            ),
            worker_registry=workers,
        )

    async def extract(request: TaskRequest) -> TaskResponse:
        if not isinstance(request, ExtractTask):
            raise TypeError("extract workflow received an incompatible request")
        state = await retrieval_executor.ainvoke(
            {
                "query": request.query,
                "document_type": request.document_type,
                "source": request.source,
                "loop_count": 0,
                **_tenant_state(),
            }
        )
        retrieved_chunk_count = len(_chunks(state))
        chunks = [] if state.get("rejected") else _chunks(state)
        if not chunks:
            values = {field.name: None for field in request.fields}
            warnings = ["Insufficient evidence to extract the requested fields."]
        else:
            field_specs = [
                {"name": item.name, "description": item.description} for item in request.fields
            ]
            context = "\n\n".join(
                f"[{chunk['source']}#{chunk['chunk_index']}] {chunk['content']}" for chunk in chunks
            )
            extraction_prompt = (
                "Extract the requested fields from the supplied context. Return only "
                "one JSON object with a top-level 'values' object containing exactly "
                "the requested field names. Each value must be a string or null. Use "
                "null when the evidence does not provide a value; do not infer missing "
                "facts.\n\n"
                f"Fields: {json.dumps(field_specs)}\n\nContext:\n{context}\n\nJSON:"
            )
            generated = await execute_worker(
                workers,
                "extraction_generation",
                TextGenerationInput(prompt=extraction_prompt),
            )
            validated = await execute_worker(
                workers,
                "validate_extraction_schema",
                ValidateExtractionInput(
                    raw_text=generated.text, fields=[field.name for field in request.fields]
                ),
            )
            values = validated.values
            warnings = []
        return _response(
            request,
            ExtractResult(task_type="extract", values=values),
            _citations(chunks),
            warnings,
            retrieved_chunk_count=retrieved_chunk_count,
            worker_registry=workers,
        )

    async def compare(request: TaskRequest) -> TaskResponse:
        if not isinstance(request, CompareTask):
            raise TypeError("compare workflow received an incompatible request")
        evidence_by_source: dict[str, list[dict[str, Any]]] = {}
        for source in request.sources:
            state = await retrieval_executor.ainvoke(
                {
                    "query": "Find evidence relevant to these comparison criteria: "
                    + "; ".join(request.criteria),
                    "source": source,
                    "loop_count": 0,
                    **_tenant_state(),
                }
            )
            evidence_by_source[source] = [] if state.get("rejected") else _chunks(state)
        retrieved_chunk_count = sum(len(chunks) for chunks in evidence_by_source.values())
        if any(not chunks for chunks in evidence_by_source.values()):
            raise TaskExecutionError(
                "No indexed evidence was found for one or more comparison sources.",
                422,
                retrieved_chunk_count=retrieved_chunk_count,
            )

        context = "\n\n".join(
            f"Source: {source}\n"
            + "\n".join(
                f"[{chunk['source']}#{chunk['chunk_index']}] {chunk['content']}" for chunk in chunks
            )
            for source, chunks in evidence_by_source.items()
        )
        values_example = json.dumps(
            {source: "<value this source states, or null>" for source in request.sources}
        )
        comparison_prompt = (
            "Compare the supplied source evidence using only what it states. Return "
            "only a JSON object with 'summary' and 'comparisons'. Each comparison "
            "must have 'criterion', 'values', and 'analysis'. 'values' must be a "
            "JSON object mapping each exact source path to the value that source "
            f"states for the criterion, or null when it states none. Example: {values_example}. "
            "Include every requested criterion exactly once. Keep each value and "
            "analysis concise. Do not invent facts.\n\n"
            f"Sources: {json.dumps(request.sources)}\n"
            f"Criteria: {json.dumps(request.criteria)}\n"
            f"Evidence:\n{context}"
        )
        generated = await execute_worker(
            workers,
            "comparison_generation",
            ComparisonGenerationInput(
                prompt=comparison_prompt,
                sources=list(request.sources),
                criteria=list(request.criteria),
            ),
        )
        payload = generated.payload

        critic_prompt = (
            "Evaluate whether every factual claim in this JSON comparison is "
            "supported by the supplied evidence and addresses the requested criteria. "
            "Return only JSON with boolean fields groundedness, relevance, "
            "insufficient_evidence, and unsupported_claims as an array of strings.\n\n"
            f"Criteria: {json.dumps(request.criteria)}\n"
            f"Evidence:\n{context}\n\nComparison:\n{json.dumps(payload)}"
        )
        verdict = None
        with trace_span("llm.critic", {"llm.operation": "critic"}) as span:
            try:
                critic_response = await bind_critic_llm(agent_system.critic_llm).ainvoke(
                    critic_prompt
                )
                record_llm_usage(
                    span, critic_response, prompt_text=critic_prompt, operation="critic"
                )
                verdict = (
                    await execute_worker(
                        workers,
                        "verdict_shape",
                        VerdictShapeInput(raw_text=_model_text(critic_response)),
                    )
                ).verdict
            except Exception:  # noqa: BLE001 - schema binding unsupported: plain retry
                verdict = None
            if verdict is None:
                critic_response = await agent_system.critic_llm.ainvoke(critic_prompt)
                record_llm_usage(
                    span, critic_response, prompt_text=critic_prompt, operation="critic"
                )
                verdict = (
                    await execute_worker(
                        workers,
                        "verdict_shape",
                        VerdictShapeInput(raw_text=_model_text(critic_response)),
                    )
                ).verdict
        warnings: list[str] = []
        if verdict is None:
            critic_passed = None
            warnings.append(
                "Critic output was malformed; comparison returned without critic verification."
            )
        else:
            critic_passed = bool(
                verdict["groundedness"]
                and verdict["relevance"]
                and not verdict["insufficient_evidence"]
            )
            if not critic_passed:
                raise TaskExecutionError(
                    "The comparison did not pass the evidence quality check.",
                    retrieved_chunk_count=retrieved_chunk_count,
                    critic_passed=False,
                )

        all_chunks = [chunk for chunks in evidence_by_source.values() for chunk in chunks]
        citations = _citations(all_chunks)
        verified = await execute_worker(
            workers,
            "citation_verifier",
            CitationVerifierInput(
                cited_sources=[c.source for c in citations],
                retrieved_sources=[chunk["source"] for chunk in all_chunks],
            ),
        )
        if not verified.consistent:
            warnings.append(
                "Citation verifier: cited sources not in retrieved set: "
                + ", ".join(verified.missing_sources)
            )
        result = CompareResult(
            task_type="compare",
            summary=payload["summary"],
            comparisons=[ComparisonFinding(**item) for item in payload["comparisons"]],
        )
        return _response(
            request,
            result,
            citations,
            warnings=warnings,
            retrieved_chunk_count=retrieved_chunk_count,
            critic_passed=critic_passed,
            worker_registry=workers,
        )

    # Step worker refs (M7 #2): declarative pointers into the graph-node
    # registry (retrieval/generator/critic) or the workflow-step
    # registry (validate/render/generation). Mode derivation still
    # comes from step modes; the compiler (#3) unifies execution.
    registry.register(
        "retrieve_answer",
        WorkflowMode.HYBRID,
        retrieve_answer,
        (
            WorkflowStep("validate_request", WorkflowMode.FUNCTION_ONLY),
            WorkflowStep(
                "retrieve_and_rerank",
                WorkflowMode.HYBRID,
                WorkerRef(name="retrieval", version="1.0.0"),
            ),
            WorkflowStep(
                "generate_answer",
                WorkflowMode.LLM_ONLY,
                WorkerRef(name="generator", version="1.0.0"),
            ),
            WorkflowStep(
                "critic_review", WorkflowMode.LLM_ONLY, WorkerRef(name="critic", version="1.0.0")
            ),
            WorkflowStep(
                "render_output",
                WorkflowMode.FUNCTION_ONLY,
                WorkerRef(name="render_output", version="1.0.0"),
            ),
        ),
    )
    registry.register(
        "extract",
        WorkflowMode.HYBRID,
        extract,
        (
            WorkflowStep("validate_request", WorkflowMode.FUNCTION_ONLY),
            WorkflowStep("retrieve_and_extract", WorkflowMode.HYBRID),
            WorkflowStep(
                "validate_extraction_schema",
                WorkflowMode.FUNCTION_ONLY,
                WorkerRef(name="validate_extraction_schema", version="1.0.0"),
            ),
            WorkflowStep(
                "render_output",
                WorkflowMode.FUNCTION_ONLY,
                WorkerRef(name="render_output", version="1.0.0"),
            ),
        ),
    )
    registry.register(
        "compare",
        WorkflowMode.HYBRID,
        compare,
        (
            WorkflowStep("validate_request", WorkflowMode.FUNCTION_ONLY),
            WorkflowStep("retrieve_sources", WorkflowMode.HYBRID),
            WorkflowStep(
                "generate_comparison",
                WorkflowMode.LLM_ONLY,
                WorkerRef(name="comparison_generation", version="1.0.0"),
            ),
            WorkflowStep(
                "critic_review", WorkflowMode.LLM_ONLY, WorkerRef(name="critic", version="1.0.0")
            ),
            WorkflowStep(
                "render_output",
                WorkflowMode.FUNCTION_ONLY,
                WorkerRef(name="render_output", version="1.0.0"),
            ),
        ),
    )
    return registry
