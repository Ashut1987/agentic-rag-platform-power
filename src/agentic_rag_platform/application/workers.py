"""Workflow-step workers (Milestone 7 #2).

The inline units that used to live inside the extract/compare handlers
(generation calls, schema validation, comparison generation, markdown
rendering) are registered here as versioned WorkerSpecs. Workflow
handlers compose them through `execute_worker`; prompts, spans, token
recording, validation errors, and normalization logic are moved
verbatim — behaviour is identical, only the seam changed. Graph-node
workers live in `retrieval/graph_workers.py`; the pipeline compiler
(#3) will unify both registries.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from ..domain.tasks import (
    CompareResult,
    ExtractResult,
    RetrieveAnswerResult,
    SourceCitation,
    TaskRequest,
)
from ..domain.workers import (
    BudgetClass,
    BudgetExceededError,
    WorkerKind,
    WorkerRegistry,
    WorkerSpec,
    is_transient_error,
    run_worker,
)
from ..observability.tracing import record_llm_usage, trace_span
from ..retrieval.graph_workers import register_verdict_shape

logger = logging.getLogger(__name__)


class TaskExecutionError(RuntimeError):
    """Deterministic task failure with telemetry attributes.

    Canonical home is here (Milestone 7 #2); `application.workflows`
    re-exports it so existing imports keep working.
    """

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
        self.retrieved_chunk_count = retrieved_chunk_count
        self.critic_passed = critic_passed


class _ExtractionPayload(BaseModel):
    values: dict[str, Optional[str]]


class _ComparisonValue(BaseModel):
    criterion: str
    values: dict[str, Optional[str]]
    analysis: str


class _ComparisonPayload(BaseModel):
    summary: str
    comparisons: list[_ComparisonValue]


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


# ---------------------------------------------------------------------------
# Worker DTOs + handlers
# ---------------------------------------------------------------------------


class TextGenerationInput(BaseModel):
    prompt: str


class TextGenerationOutput(BaseModel):
    text: str


class ValidateExtractionInput(BaseModel):
    raw_text: str
    fields: List[str]


class ValidateExtractionOutput(BaseModel):
    values: Dict[str, Optional[str]]


class ComparisonGenerationInput(BaseModel):
    prompt: str
    sources: List[str]
    criteria: List[str]


class ComparisonGenerationOutput(BaseModel):
    payload: Dict[str, Any]


class RenderOutputInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    result: Any
    sources: List[Any]


class RenderOutput(BaseModel):
    rendered: Optional[str] = None


class NormalizeSourceKeysInput(BaseModel):
    values: Dict[str, Any]
    sources: List[str]


class NormalizeSourceKeysOutput(BaseModel):
    normalized: Optional[Dict[str, Optional[str]]] = None


class CitationVerifierInput(BaseModel):
    cited_sources: List[str]
    retrieved_sources: List[str]


class CitationVerifierOutput(BaseModel):
    consistent: bool
    missing_sources: List[str] = Field(default_factory=list)


class IntakeGuardInput(BaseModel):
    payload: Dict[str, Any]
    tenant_id: Optional[str] = None
    tenant_required: bool = False


class IntakeGuardOutput(BaseModel):
    task_type: str
    payload: Dict[str, Any]


def intake_guard_handler(payload: IntakeGuardInput) -> IntakeGuardOutput:
    """Validate a stored/submitted payload against the task union.

    Deterministic failures raise TaskExecutionError(422) with a
    generic message — pydantic's own error text embeds input values,
    which must never leak into job errors or audit details.
    """
    if payload.tenant_required and not payload.tenant_id:
        raise TaskExecutionError("Tenant selection required for this task.", 422)
    if not isinstance(payload.payload, dict) or "task_type" not in payload.payload:
        raise TaskExecutionError("Invalid task payload.", 422)
    try:
        validated = TypeAdapter(TaskRequest).validate_python(payload.payload)
    except ValidationError:
        raise TaskExecutionError("Invalid task payload.", 422) from None
    return IntakeGuardOutput(
        task_type=validated.task_type, payload=validated.model_dump(mode="json")
    )


def register_intake_guard(registry: Optional[WorkerRegistry] = None) -> WorkerRegistry:
    """Registry holding only the intake guard (worker claim-time seam)."""
    registry = registry or WorkerRegistry()
    registry.register(
        WorkerSpec(
            name="intake_guard",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=IntakeGuardInput,
            output_schema=IntakeGuardOutput,
            handler=intake_guard_handler,
            tenant_scoped=True,
        )
    )
    return registry


def _make_extraction_generation_handler(generator_llm: Any):
    async def handler(payload: TextGenerationInput) -> TextGenerationOutput:
        with trace_span("llm.extract", {"llm.operation": "extract"}) as span:
            model_response = await generator_llm.ainvoke(payload.prompt)
            record_llm_usage(span, model_response, prompt_text=payload.prompt, operation="extract")
        return TextGenerationOutput(text=_model_text(model_response))

    return handler


def _make_summarise_generation_handler(generator_llm: Any):
    """Summarise text supplied in the prompt (Milestone 12 #3 template).

    Plain text in/out like extraction generation, but with its own span
    operation so summarise spend is attributable separately in telemetry.
    """

    async def handler(payload: TextGenerationInput) -> TextGenerationOutput:
        with trace_span("llm.summarise", {"llm.operation": "summarise"}) as span:
            model_response = await generator_llm.ainvoke(payload.prompt)
            record_llm_usage(
                span, model_response, prompt_text=payload.prompt, operation="summarise"
            )
        return TextGenerationOutput(text=_model_text(model_response))

    return handler


def _validate_extraction_handler(payload: ValidateExtractionInput) -> ValidateExtractionOutput:
    model_payload = _validate_payload(
        _ExtractionPayload,
        _parse_json_object(payload.raw_text, "extraction"),
        "extraction",
    )
    if set(model_payload.values) != set(payload.fields):
        raise TaskExecutionError("The model returned an extraction with unexpected fields.")
    return ValidateExtractionOutput(values=model_payload.values)


def _normalize_source_keys_handler(payload: NormalizeSourceKeysInput) -> NormalizeSourceKeysOutput:
    return NormalizeSourceKeysOutput(
        normalized=_normalize_source_values(payload.values, list(payload.sources))
    )


def _citation_verifier_handler(payload: CitationVerifierInput) -> CitationVerifierOutput:
    retrieved = set(payload.retrieved_sources)
    missing = sorted({source for source in payload.cited_sources if source not in retrieved})
    return CitationVerifierOutput(consistent=not missing, missing_sources=missing)


def _make_comparison_generation_handler(
    generator_llm: Any, worker_registry: Optional[WorkerRegistry] = None
):
    async def handler(payload: ComparisonGenerationInput) -> ComparisonGenerationOutput:
        # Schema-constrained generation: small local models otherwise tend
        # to wrap the object in prose or use a string for 'values'. The
        # enum names the exact source keys; deterministic normalization
        # below handles servers that ignore propertyNames.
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
                                "propertyNames": {"enum": list(payload.sources)},
                                "additionalProperties": {"type": ["string", "null"]},
                            },
                            "analysis": {"type": "string"},
                        },
                    },
                },
            },
        }
        json_generator = generator_llm.bind(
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
            model_response = await json_generator.ainvoke(payload.prompt)
            record_llm_usage(span, model_response, prompt_text=payload.prompt, operation="compare")
        validated = _validate_payload(
            _ComparisonPayload,
            _parse_json_object(_model_text(model_response), "comparison"),
            "comparison",
        )
        by_criterion = {item.criterion: item for item in validated.comparisons}
        if set(by_criterion) != set(payload.criteria) or len(by_criterion) != len(
            validated.comparisons
        ):
            raise TaskExecutionError(
                "The model returned a comparison with missing or unexpected criteria."
            )
        normalized_comparisons = []
        for criterion in payload.criteria:
            item = by_criterion[criterion]
            if worker_registry is not None:
                normalized_out = await execute_worker(
                    worker_registry,
                    "normalize_source_keys",
                    NormalizeSourceKeysInput(values=item.values, sources=list(payload.sources)),
                )
                normalized_values = normalized_out.normalized
            else:
                normalized_values = _normalize_source_values(item.values, list(payload.sources))
            if normalized_values is None:
                raise TaskExecutionError(
                    "The model returned a comparison with unexpected source keys."
                )
            normalized_comparisons.append(
                _ComparisonValue(
                    criterion=criterion, values=normalized_values, analysis=item.analysis
                )
            )
        normalized = _ComparisonPayload(
            summary=validated.summary, comparisons=normalized_comparisons
        )
        return ComparisonGenerationOutput(payload=normalized.model_dump())

    return handler


def _render_output_handler(payload: RenderOutputInput) -> RenderOutput:
    return RenderOutput(rendered=render_markdown(payload.result, payload.sources))


def register_workflow_workers(agent_system: Any) -> WorkerRegistry:
    """Register the workflow-step workers bound to this agent system.

    The generator is resolved lazily by attribute access at
    registration where present; agent systems without one (retrieve-only
    fakes in tests) still register cleanly and simply never invoke the
    generation workers.
    """
    registry = WorkerRegistry()
    generator_llm = getattr(agent_system, "generator_llm", None)
    # Deterministic verifier workers (Milestone 9 #3).
    registry.register(
        WorkerSpec(
            name="normalize_source_keys",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=NormalizeSourceKeysInput,
            output_schema=NormalizeSourceKeysOutput,
            handler=_normalize_source_keys_handler,
        )
    )
    registry.register(
        WorkerSpec(
            name="citation_verifier",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=CitationVerifierInput,
            output_schema=CitationVerifierOutput,
            handler=_citation_verifier_handler,
        )
    )
    register_verdict_shape(registry)
    registry.register(
        WorkerSpec(
            name="extraction_generation",
            version="1.0.0",
            kind=WorkerKind.LLM,
            input_schema=TextGenerationInput,
            output_schema=TextGenerationOutput,
            handler=_make_extraction_generation_handler(generator_llm),
            budget_class=BudgetClass.LLM_CALLS,
        )
    )
    registry.register(
        WorkerSpec(
            name="summarise_generation",
            version="1.0.0",
            kind=WorkerKind.LLM,
            input_schema=TextGenerationInput,
            output_schema=TextGenerationOutput,
            handler=_make_summarise_generation_handler(generator_llm),
            budget_class=BudgetClass.LLM_CALLS,
        )
    )
    registry.register(
        WorkerSpec(
            name="validate_extraction_schema",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=ValidateExtractionInput,
            output_schema=ValidateExtractionOutput,
            handler=_validate_extraction_handler,
        )
    )
    registry.register(
        WorkerSpec(
            name="comparison_generation",
            version="1.0.0",
            kind=WorkerKind.LLM,
            input_schema=ComparisonGenerationInput,
            output_schema=ComparisonGenerationOutput,
            handler=_make_comparison_generation_handler(generator_llm, registry),
            budget_class=BudgetClass.LLM_CALLS,
        )
    )
    registry.register(
        WorkerSpec(
            name="render_output",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=RenderOutputInput,
            output_schema=RenderOutput,
            handler=_render_output_handler,
        )
    )
    return registry


async def execute_worker(
    registry: WorkerRegistry, name: str, payload: BaseModel, version: str = "1.0.0"
):
    """Resolve a worker by name/version and run it under governance.

    Exhausted transient failures map to TaskExecutionError semantics
    (timeout -> 504, connection -> 502); deterministic failures
    (including handler-raised TaskExecutionError) pass through unchanged.
    """
    spec = registry.resolve(name, version)
    if not isinstance(payload, spec.input_schema):
        raise TypeError(
            f"Worker {name} expects {spec.input_schema.__name__}, got {type(payload).__name__}"
        )
    try:
        return await run_worker(spec, payload)
    except BudgetExceededError as error:
        raise TaskExecutionError(str(error), status_code=429) from error
    except TaskExecutionError:
        raise
    except TimeoutError as error:
        raise TaskExecutionError(f"Worker {name} timed out.", status_code=504) from error
    except ConnectionError as error:
        raise TaskExecutionError(
            f"Worker {name} failed due to a connection error.", status_code=502
        ) from error
    except Exception as error:
        if is_transient_error(error):
            raise TaskExecutionError(
                f"Worker {name} failed due to a connection error.", status_code=502
            ) from error
        raise
