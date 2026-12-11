"""OpenTelemetry tracing for workflows, LangGraph nodes, and LLM calls.

Design notes:
- Spans are created through the OTel API; without a configured SDK
  provider they are no-ops, so instrumentation is safe in tests and in
  deployments that have not configured an exporter.
- Set ``OTEL_EXPORTER_OTLP_ENDPOINT`` to enable export (e.g. to a local
  OTel collector, Phoenix, Grafana, or LangSmith's OTLP endpoint).
- Prompt/response payloads are captured **only** when
  ``TRACE_LLM_PAYLOADS=true`` (truncated), matching the platform's
  metadata-only telemetry default. Token usage and timing are always
  recorded on LLM spans when the provider returns usage metadata.
"""

import contextvars
import logging
import os
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

from opentelemetry import trace
from opentelemetry.trace import Span

logger = logging.getLogger(__name__)

_initialized = False
PAYLOAD_LIMIT = 4000


def init_tracing(exporter: Any = None) -> bool:
    """Configure the global tracer provider once. Returns True if enabled.

    With no ``OTEL_EXPORTER_OTLP_ENDPOINT`` and no injected exporter this
    is a no-op (spans remain unrecorded) and returns False.
    """
    global _initialized
    if _initialized:
        return True
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    if exporter is None and not endpoint:
        logger.info("OpenTelemetry export disabled (OTEL_EXPORTER_OTLP_ENDPOINT unset).")
        return False

    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    if exporter is None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter()
        processor = BatchSpanProcessor(exporter)
    else:
        processor = SimpleSpanProcessor(exporter)
    resource = Resource.create(
        {"service.name": os.getenv("OTEL_SERVICE_NAME", "agentic-rag-platform")}
    )
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(processor)
    trace.set_tracer_provider(provider)
    _initialized = True
    logger.info("OpenTelemetry tracing enabled.")
    return True


def get_tracer():
    return trace.get_tracer("agentic_rag_platform")


@contextmanager
def trace_span(name: str, attributes: Optional[Mapping[str, Any]] = None) -> Iterator[Span]:
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for key, value in attributes.items():
                if value is not None:
                    span.set_attribute(key, value)
        yield span


# Per-request LLM token accumulator (FinOps telemetry, Milestone 5 G4).
# record_llm_usage adds to the active accumulator; the API middleware and
# job worker reset it per unit of work and read totals for metrics.
_llm_usage_var: contextvars.ContextVar[Optional[Dict[str, int]]] = contextvars.ContextVar(
    "llm_usage", default=None
)


def reset_llm_usage() -> contextvars.Token:
    return _llm_usage_var.set({"input_tokens": 0, "output_tokens": 0, "llm_calls": 0})


def get_llm_usage() -> Dict[str, int]:
    current = _llm_usage_var.get()
    if current is None:
        return {"input_tokens": 0, "output_tokens": 0, "llm_calls": 0}
    return {**{"input_tokens": 0, "output_tokens": 0, "llm_calls": 0}, **current}


def _accumulate_usage(input_tokens: int, output_tokens: int, llm_calls: int = 0) -> None:
    current = _llm_usage_var.get()
    if current is not None:
        current["input_tokens"] = current.get("input_tokens", 0) + input_tokens
        current["output_tokens"] = current.get("output_tokens", 0) + output_tokens
        current["llm_calls"] = current.get("llm_calls", 0) + llm_calls


def _payloads_enabled() -> bool:
    return os.getenv("TRACE_LLM_PAYLOADS", "").strip().lower() in {"1", "true", "yes"}


def record_llm_usage(
    span: Span,
    response: Any,
    *,
    prompt_text: Optional[str] = None,
    operation: Optional[str] = None,
) -> None:
    """Attach token-usage/model attributes (and opt-in payloads) to a span."""
    usage = getattr(response, "usage_metadata", None)
    if not isinstance(usage, Mapping):
        metadata = getattr(response, "response_metadata", None) or {}
        usage = metadata.get("token_usage", {}) if isinstance(metadata, Mapping) else {}
    if isinstance(usage, Mapping):
        input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
        output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
        if input_tokens is not None:
            span.set_attribute("llm.input_tokens", int(input_tokens))
        if output_tokens is not None:
            span.set_attribute("llm.output_tokens", int(output_tokens))
        if usage.get("total_tokens") is not None:
            span.set_attribute("llm.total_tokens", int(usage["total_tokens"]))
        _accumulate_usage(int(input_tokens or 0), int(output_tokens or 0), llm_calls=1)
    else:
        # No usage metadata from the endpoint: the call still happened.
        _accumulate_usage(0, 0, llm_calls=1)
    metadata = getattr(response, "response_metadata", None) or {}
    if isinstance(metadata, Mapping):
        model = metadata.get("model_name") or metadata.get("model")
        if model:
            span.set_attribute("llm.model", str(model))
    if operation:
        span.set_attribute("llm.operation", operation)
    if _payloads_enabled():
        if prompt_text:
            span.set_attribute("llm.prompt", prompt_text[:PAYLOAD_LIMIT])
        content = getattr(response, "content", None)
        if isinstance(content, str) and content:
            span.set_attribute("llm.completion", content[:PAYLOAD_LIMIT])


def set_attributes(span: Span, attributes: Mapping[str, Any]) -> None:
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, (str, bool, int, float)):
            span.set_attribute(key, value)
        elif isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
            span.set_attribute(key, [str(v) for v in value])
