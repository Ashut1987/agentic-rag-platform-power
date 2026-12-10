import contextvars
import json
import logging
import re
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any, Awaitable, Callable, Optional

from pydantic import BaseModel, ValidationError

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
from ..domain.workers import WorkerRef
from ..observability.tracing import record_llm_usage, set_attributes, trace_span
from ..retrieval.graph import bind_critic_llm, try_parse_critic_verdict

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


class TaskExecutionError(RuntimeError):
    def __init__(
        self,
        message: str,
        status_code: int = 502,
        *,
        retrieved_chunk_count: Optional[int] = None,
        critic_passed: Optional[bool] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        # Telemetry signals for failed tasks (M2/M3), recorded by the API
        # layer from the exception when no TaskResponse is produced.
        self.retrieved_chunk_count = retrieved_chunk_count
        self.critic_passed = critic_passed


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
        finally:
            principal_var.reset(token)

    def registrations(self) -> tuple[WorkflowRegistration, ...]:
        return tuple(self._workflows.values())


class _ExtractionPayload(BaseModel):
    values: dict[str, Optional[str]]


class _ComparisonValue(BaseModel):
    criterion: str
    values: dict[str, Optional[str]]
    analysis: str


class _ComparisonPayload(BaseModel):
    summary: str
    comparisons: list[_ComparisonValue]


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
) -> TaskResponse:
    rendered_output = (
        render_markdown(result, sources) if request.output_format == "markdown" else None
    )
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


def _model_text(response: Any) -> str:
    return str(getattr(response, "content", response))


def _parse_json_object(raw: str, output_name: str) -> dict[str, Any]:
    candidate = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, re.DOTALL)
    if fenced:
        candidate = fenced.group(1)
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as error:
        logger.warning("%s output was not valid JSON.", output_name)
        raise TaskExecutionError(f"The model returned an invalid {output_name} result.") from error
    if not isinstance(value, dict):
        raise TaskExecutionError(f"The model returned an invalid {output_name} result.")
    return value


def _validate_payload(model: type[BaseModel], payload: dict[str, Any], name: str):
    try:
        return model.model_validate(payload)
    except ValidationError as error:
        logger.warning("%s output failed schema validation.", name)
        raise TaskExecutionError(f"The model returned an invalid {name} result.") from error


def _normalize_source_values(
    values: dict[str, Any], sources: list[str]
) -> Optional[dict[str, Optional[str]]]:
    """Map model-emitted value keys back to the exact requested sources.

    Small local models often suffix keys with a chunk index
    (``roadmap/initial.txt#0``) or wrap a value in a single-key object.
    Both forms unambiguously identify the source, so normalize them in
    Python rather than rejecting an otherwise grounded comparison.
    """
    normalized: dict[str, Optional[str]] = {}
    for source in sources:
        key = next(
            (
                candidate
                for candidate in values
                if candidate == source or candidate.startswith(source)
            ),
            None,
        )
        if key is None:
            return None
        value = values[key]
        if isinstance(value, dict):
            if len(value) != 1:
                return None
            value = next(iter(value.values()))
        if value is not None and not isinstance(value, str):
            value = str(value)
        normalized[source] = value
    return normalized


def render_markdown(result: Any, sources: list[SourceCitation]) -> str:
    if isinstance(result, RetrieveAnswerResult):
        sections = ["# Answer", result.answer]
    elif isinstance(result, ExtractResult):
        sections = ["# Extracted values"]
        sections.extend(
            f"- **{name}:** {value if value is not None else 'Not found'}"
            for name, value in result.values.items()
        )
    elif isinstance(result, CompareResult):
        sections = ["# Comparison", result.summary]
        for item in result.comparisons:
            sections.append(f"- **{item.criterion}:** {item.analysis}")
            sections.extend(
                f"  - {source}: {value if value is not None else 'Not found'}"
                for source, value in item.values.items()
            )
    else:
        raise TypeError(f"Unsupported task result type: {type(result).__name__}")

    if sources:
        sections.extend(
            [
                "",
                "## Sources",
                *[
                    f"- {source.title} ({source.source}, chunk {source.chunk_index})"
                    for source in sources
                ],
            ]
        )
    return "\n\n".join(sections)


def build_task_registry(
    agent_system: Any,
    graph_executor: Any,
    retrieval_executor: Any = None,
) -> TaskWorkflowRegistry:
    registry = TaskWorkflowRegistry()
    retrieval_executor = retrieval_executor or graph_executor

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
        return _response(
            request,
            RetrieveAnswerResult(
                task_type="retrieve_answer",
                answer=state["generation"],
            ),
            _citations(chunks),
            warnings=warnings,
            retrieved_chunk_count=retrieved_chunk_count,
            critic_passed=(
                None if state.get("critic_malformed") else not bool(state.get("rejected"))
            ),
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
            with trace_span("llm.extract", {"llm.operation": "extract"}) as span:
                model_response = await agent_system.generator_llm.ainvoke(extraction_prompt)
                record_llm_usage(
                    span, model_response, prompt_text=extraction_prompt, operation="extract"
                )
            payload = _validate_payload(
                _ExtractionPayload,
                _parse_json_object(_model_text(model_response), "extraction"),
                "extraction",
            )
            expected = {field.name for field in request.fields}
            if set(payload.values) != expected:
                raise TaskExecutionError("The model returned an extraction with unexpected fields.")
            values = payload.values
            warnings = []
        return _response(
            request,
            ExtractResult(task_type="extract", values=values),
            _citations(chunks),
            warnings,
            retrieved_chunk_count=retrieved_chunk_count,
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
        # Schema-constrained generation: small local models otherwise tend to
        # wrap the object in prose or use a string for 'values'. The enum names
        # the exact source keys; deterministic normalization below handles
        # servers that ignore propertyNames.
        comparison_schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["summary", "comparisons"],
            "properties": {
                "summary": {"type": "string"},
                "comparisons": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["criterion", "values", "analysis"],
                        "properties": {
                            "criterion": {"type": "string"},
                            "values": {
                                "type": "object",
                                "propertyNames": {"enum": list(request.sources)},
                                "additionalProperties": {"type": ["string", "null"]},
                            },
                            "analysis": {"type": "string"},
                        },
                    },
                },
            },
        }
        json_generator = agent_system.generator_llm.bind(
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "comparison",
                    "strict": True,
                    "schema": comparison_schema,
                },
            }
        )
        with trace_span("llm.compare", {"llm.operation": "compare"}) as span:
            model_response = await json_generator.ainvoke(comparison_prompt)
            record_llm_usage(
                span, model_response, prompt_text=comparison_prompt, operation="compare"
            )
        payload = _validate_payload(
            _ComparisonPayload,
            _parse_json_object(_model_text(model_response), "comparison"),
            "comparison",
        )
        by_criterion = {item.criterion: item for item in payload.comparisons}
        if set(by_criterion) != set(request.criteria) or len(by_criterion) != len(
            payload.comparisons
        ):
            raise TaskExecutionError(
                "The model returned a comparison with missing or unexpected criteria."
            )
        normalized_comparisons = []
        for criterion in request.criteria:
            item = by_criterion[criterion]
            normalized_values = _normalize_source_values(item.values, list(request.sources))
            if normalized_values is None:
                raise TaskExecutionError(
                    "The model returned a comparison with unexpected source keys."
                )
            normalized_comparisons.append(
                _ComparisonValue(
                    criterion=criterion, values=normalized_values, analysis=item.analysis
                )
            )
        payload = _ComparisonPayload(summary=payload.summary, comparisons=normalized_comparisons)

        critic_prompt = (
            "Evaluate whether every factual claim in this JSON comparison is "
            "supported by the supplied evidence and addresses the requested criteria. "
            "Return only JSON with boolean fields groundedness, relevance, "
            "insufficient_evidence, and unsupported_claims as an array of strings.\n\n"
            f"Criteria: {json.dumps(request.criteria)}\n"
            f"Evidence:\n{context}\n\nComparison:\n{json.dumps(payload.model_dump())}"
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
                verdict = try_parse_critic_verdict(_model_text(critic_response))
            except Exception:  # noqa: BLE001 - schema binding unsupported: plain retry
                verdict = None
            if verdict is None:
                critic_response = await agent_system.critic_llm.ainvoke(critic_prompt)
                record_llm_usage(
                    span, critic_response, prompt_text=critic_prompt, operation="critic"
                )
                verdict = try_parse_critic_verdict(_model_text(critic_response))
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
        result = CompareResult(
            task_type="compare",
            summary=payload.summary,
            comparisons=[ComparisonFinding(**item.model_dump()) for item in payload.comparisons],
        )
        return _response(
            request,
            result,
            _citations(all_chunks),
            warnings=warnings,
            retrieved_chunk_count=retrieved_chunk_count,
            critic_passed=critic_passed,
        )

    registry.register(
        "retrieve_answer",
        WorkflowMode.HYBRID,
        retrieve_answer,
        (
            WorkflowStep("validate_request", WorkflowMode.FUNCTION_ONLY),
            WorkflowStep("retrieve_and_rerank", WorkflowMode.HYBRID),
            WorkflowStep("generate_answer", WorkflowMode.LLM_ONLY),
            WorkflowStep("critic_review", WorkflowMode.LLM_ONLY),
            WorkflowStep("render_output", WorkflowMode.FUNCTION_ONLY),
        ),
    )
    registry.register(
        "extract",
        WorkflowMode.HYBRID,
        extract,
        (
            WorkflowStep("validate_request", WorkflowMode.FUNCTION_ONLY),
            WorkflowStep("retrieve_and_extract", WorkflowMode.HYBRID),
            WorkflowStep("validate_extraction_schema", WorkflowMode.FUNCTION_ONLY),
            WorkflowStep("render_output", WorkflowMode.FUNCTION_ONLY),
        ),
    )
    registry.register(
        "compare",
        WorkflowMode.HYBRID,
        compare,
        (
            WorkflowStep("validate_request", WorkflowMode.FUNCTION_ONLY),
            WorkflowStep("retrieve_sources", WorkflowMode.HYBRID),
            WorkflowStep("generate_comparison", WorkflowMode.LLM_ONLY),
            WorkflowStep("critic_review", WorkflowMode.LLM_ONLY),
            WorkflowStep("render_output", WorkflowMode.FUNCTION_ONLY),
        ),
    )
    return registry
