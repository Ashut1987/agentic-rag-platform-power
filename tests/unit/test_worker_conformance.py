"""Worker conformance kit (Milestone 7 #5).

Reusable contract checks other applications can copy: the `assert_*`
helpers below are self-contained (imports at the top of this file) and
are demonstrated on dummy script/llm workers defined here — no kernel
code was touched to register them. A new worker is conformant when it
passes: contract shape, schema round-trip, timeout enforcement,
retry-policy classification, budget class, and tenant-context
propagation. Execution governance itself lives in
`domain.workers.run_worker` (see test_worker_governance.py).
"""

import asyncio
import unittest
from types import SimpleNamespace
from typing import Optional

from pydantic import BaseModel

from agentic_rag_platform.application.workers import TaskExecutionError
from agentic_rag_platform.application.workflows import principal_var
from agentic_rag_platform.domain.workers import (
    BudgetClass,
    WorkerKind,
    WorkerRegistry,
    WorkerSpec,
    is_transient_error,
    run_worker,
)
from agentic_rag_platform.observability.tracing import record_llm_usage, trace_span
from agentic_rag_platform.retrieval.graph import GraphState
from agentic_rag_platform.retrieval.graph_workers import (
    GraphWorkerInput,
    GraphWorkerOutput,
)
from agentic_rag_platform.retrieval.pipeline import (
    PipelineEdge,
    PipelineRegistry,
    PipelineSpec,
    compile_pipeline,
)

# --- Copyable conformance helpers -------------------------------------------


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


# --- Dummy workers (defined here only; no kernel changes) --------------------


class EchoInput(BaseModel):
    text: str


class EchoOutput(BaseModel):
    text: str
    tenant_slug: Optional[str] = None


async def _echo_script(payload: EchoInput) -> EchoOutput:
    principal = principal_var.get()
    slug = getattr(principal, "tenant_slug", None) if principal is not None else None
    return EchoOutput(text=payload.text.upper(), tenant_slug=slug)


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
    principal = principal_var.get()
    slug = getattr(principal, "tenant_slug", None) if principal is not None else None
    return EchoOutput(text=f"llm:{payload.text}", tenant_slug=slug)


def _dummy_script_spec(**overrides) -> WorkerSpec:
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


def _dummy_llm_spec(**overrides) -> WorkerSpec:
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


class WorkerConformanceTests(unittest.IsolatedAsyncioTestCase):
    async def test_script_worker_passes_conformance(self):
        spec = _dummy_script_spec()
        assert_worker_contract(self, spec)
        result = await assert_schema_round_trip(self, spec, EchoInput(text="hello"))
        self.assertEqual(result.text, "HELLO")
        self.assertEqual(spec.budget_class, BudgetClass.NONE)
        await assert_tenant_context(self, spec, EchoInput(text="hi"), "acme")

    async def test_llm_worker_passes_conformance(self):
        spec = _dummy_llm_spec()
        assert_worker_contract(self, spec)
        result = await assert_schema_round_trip(self, spec, EchoInput(text="hello"))
        self.assertEqual(result.text, "llm:hello")
        self.assertEqual(spec.budget_class, BudgetClass.LLM_CALLS)
        await assert_tenant_context(self, spec, EchoInput(text="hi"), "globex")

    async def test_timeout_enforced_on_dummy_worker(self):
        async def slow(payload: EchoInput) -> EchoOutput:
            await asyncio.sleep(0.2)
            return EchoOutput(text="late")

        spec = _dummy_script_spec(name="echo_slow", handler=slow, timeout_s=0.01)
        await assert_timeout_enforced(self, spec, EchoInput(text="x"))

    def test_retry_policy_classification(self):
        assert_retry_policy(self)

    async def test_external_style_worker_and_pipeline_without_kernel_changes(self):
        # A brand-new worker + pipeline defined entirely in this test:
        # registration, compilation, and execution need no kernel edits.
        async def shout(payload: GraphWorkerInput) -> GraphWorkerOutput:
            return GraphWorkerOutput(generation=(payload.query or "").upper())

        async def exclaim(payload: GraphWorkerInput) -> GraphWorkerOutput:
            return GraphWorkerOutput(generation=f"{payload.generation or ''}!")

        workers = WorkerRegistry()
        for name, handler in [("shout", shout), ("exclaim", exclaim)]:
            workers.register(
                WorkerSpec(
                    name=name,
                    version="2.3.1",
                    kind=WorkerKind.SCRIPT,
                    input_schema=GraphWorkerInput,
                    output_schema=GraphWorkerOutput,
                    handler=handler,
                    tenant_scoped=True,
                )
            )
        pipelines = PipelineRegistry()
        pipelines.register_pipeline(
            PipelineSpec(
                name="external_echo",
                version="0.1.0",
                workers=[
                    workers.resolve("shout").ref,
                    workers.resolve("exclaim").ref,
                ],
                entry="shout",
                edges=[PipelineEdge(source="shout", target="exclaim")],
            )
        )
        compiled = compile_pipeline(
            pipelines.resolve("external_echo"), workers, {}, state_schema=GraphState
        )
        result = await compiled.ainvoke({"query": "hello", "loop_count": 0})
        self.assertEqual(result["generation"], "HELLO!")


if __name__ == "__main__":
    unittest.main()
