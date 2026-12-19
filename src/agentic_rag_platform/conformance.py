"""Worker conformance kit — shipped in the kernel package (Milestone 10 #1).

Canonical home of the helpers promoted in Milestone 9 #5 from
tests/unit/test_worker_conformance.py (Milestone 7 #5). Overlay
applications import them from the installed wheel
(`from agentic_rag_platform.conformance import ...`) instead of
copying test files; `tests/conformance/` re-exports this module for
in-repo consumers. This module's public names (`assert_*` helpers,
dummy specs, Echo DTOs) are a compatibility surface: keep the set
minimal and versioned with the package.

A worker is conformant when it passes: contract shape, schema
round-trip, timeout enforcement, retry-policy classification, budget
class, and tenant-context propagation. Execution governance itself
lives in `application.worker_execution.run_worker` (re-exported as
`domain.workers.run_worker` for compatibility, Milestone 11 #2).
"""

import unittest
from types import SimpleNamespace
from typing import Optional

from pydantic import BaseModel

from agentic_rag_platform.application.workers import TaskExecutionError
from agentic_rag_platform.application.workflows import principal_var
from agentic_rag_platform.domain.agents import (
    AgentSpec,
    AgentStatus,
    EvalCase,
    PromptSpec,
    compute_checksum,
    validate_transition,
)
from agentic_rag_platform.domain.workers import (
    BudgetClass,
    WorkerKind,
    WorkerSpec,
    is_transient_error,
    run_worker,
)
from agentic_rag_platform.observability.tracing import record_llm_usage, trace_span

__all__ = [
    "AGENT_SPEC_CONFORMANCE_VERSION",
    "assert_agent_spec_contract",
    "assert_agent_transition",
    "EchoInput",
    "EchoOutput",
    "assert_retry_policy",
    "assert_schema_round_trip",
    "assert_tenant_context",
    "assert_timeout_enforced",
    "assert_worker_contract",
    "dummy_llm_spec",
    "dummy_script_spec",
]


def assert_worker_contract(case: unittest.TestCase, spec: WorkerSpec) -> None:
    case.assertIsInstance(spec, WorkerSpec)
    case.assertEqual(spec.ref.name, spec.name)
    case.assertIn(spec.kind, list(WorkerKind))
    case.assertIn(spec.budget_class, list(BudgetClass))
    case.assertGreater(spec.timeout_s, 0)
    case.assertGreaterEqual(spec.max_retries, 0)
    case.assertTrue(issubclass(spec.input_schema, BaseModel))
    case.assertTrue(issubclass(spec.output_schema, BaseModel))
    case.assertTrue(callable(spec.handler))


async def assert_schema_round_trip(case, spec, payload):
    case.assertIsInstance(payload, spec.input_schema)
    # Input re-validates from its own dump; output is the declared schema.
    case.assertIsNotNone(spec.input_schema.model_validate(payload.model_dump()))
    result = await run_worker(spec, payload)
    case.assertIsInstance(result, spec.output_schema)
    case.assertIsNotNone(spec.output_schema.model_validate(result.model_dump()))
    return result


async def assert_timeout_enforced(case, spec_with_tiny_timeout, payload):
    with case.assertRaises(TimeoutError):
        await run_worker(spec_with_tiny_timeout, payload)


def assert_retry_policy(case: unittest.TestCase) -> None:
    case.assertTrue(is_transient_error(TimeoutError("slow")))
    case.assertTrue(is_transient_error(ConnectionError("down")))

    class HTTPStatusError(Exception):
        pass

    case.assertFalse(is_transient_error(HTTPStatusError("500")))
    case.assertFalse(is_transient_error(ValueError("bad input")))
    case.assertFalse(is_transient_error(TaskExecutionError("No indexed evidence.", 422)))


async def assert_tenant_context(case, spec, payload, expected_slug):
    token = principal_var.set(SimpleNamespace(tenant_id="tenant-1", tenant_slug=expected_slug))
    try:
        result = await run_worker(spec, payload)
    finally:
        principal_var.reset(token)
    case.assertEqual(result.tenant_slug, expected_slug)
    return result


# --- Dummy workers (demonstration fixtures; no kernel changes) --------------


class EchoInput(BaseModel):
    text: str


class EchoOutput(BaseModel):
    text: str
    tenant_slug: Optional[str] = None


def _tenant_slug() -> Optional[str]:
    principal = principal_var.get()
    return getattr(principal, "tenant_slug", None) if principal is not None else None


async def _echo_script(payload: EchoInput) -> EchoOutput:
    return EchoOutput(text=payload.text.upper(), tenant_slug=_tenant_slug())


async def _echo_llm(payload: EchoInput) -> EchoOutput:
    with trace_span("llm.dummy") as span:
        record_llm_usage(
            span,
            SimpleNamespace(
                usage_metadata={"input_tokens": 3, "output_tokens": 2},
                response_metadata={},
            ),
            operation="dummy",
        )
    return EchoOutput(text=f"llm:{payload.text}", tenant_slug=_tenant_slug())


def dummy_script_spec(**overrides) -> WorkerSpec:
    values = {
        "name": "echo_script",
        "version": "1.0.0",
        "kind": WorkerKind.SCRIPT,
        "input_schema": EchoInput,
        "output_schema": EchoOutput,
        "handler": _echo_script,
        "tenant_scoped": True,
    }
    values.update(overrides)
    return WorkerSpec(**values)


# --- AgentSpec conformance (Milestone 12 #1) ----------------------------------
#
# Versioned surface for overlay consumers: spec round-trip + checksum
# stability + deterministic rejection of invalid specs/transitions.
# Bump AGENT_SPEC_CONFORMANCE_VERSION on any breaking change to these
# helpers or the AgentSpec contract they assert.

AGENT_SPEC_CONFORMANCE_VERSION = "1.0.0"


def dummy_agent_spec(**overrides) -> AgentSpec:
    from agentic_rag_platform.domain.agents import BudgetSpec, Guardrails, SchemaField

    values = {
        "name": "support_qa",
        "version": "1.0.0",
        "template_id": "qa_retrieval",
        "purpose": "Answer tenant support questions from tenant sources.",
        "input_schema": [SchemaField(name="question", kind="text")],
        "output_schema": [SchemaField(name="answer", kind="text")],
        "sources": ["kb-main"],
        "prompt": PromptSpec(template_id="qa_retrieval", parameters={"top_k": 5}),
        "guardrails": Guardrails(citation_required=True),
        "model_tier": "standard",
        "budget": BudgetSpec(timeout_s=60.0, tokens=10000, llm_calls=5),
        "permissions": ["agents:create"],
        "evaluation": [EvalCase(id="refusal-1", question="Unrelated?", expected_refusal=True)],
    }
    values.update(overrides)
    return AgentSpec(**values)


def assert_agent_spec_contract(case: unittest.TestCase, spec: AgentSpec) -> None:
    case.assertIsInstance(spec, AgentSpec)
    case.assertEqual(spec.checksum, compute_checksum(spec))
    round_tripped = AgentSpec.model_validate_json(spec.model_dump_json())
    case.assertEqual(round_tripped, spec)


def assert_agent_transition(
    case: unittest.TestCase, current: AgentStatus, target: AgentStatus
) -> None:
    with case.assertRaises(Exception):
        validate_transition(current, target)


def dummy_llm_spec(**overrides) -> WorkerSpec:
    values = {
        "name": "echo_llm",
        "version": "1.0.0",
        "kind": WorkerKind.LLM,
        "input_schema": EchoInput,
        "output_schema": EchoOutput,
        "handler": _echo_llm,
        "budget_class": BudgetClass.LLM_CALLS,
        "tenant_scoped": True,
    }
    values.update(overrides)
    return WorkerSpec(**values)
