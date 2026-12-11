"""Worker conformance kit tests (Milestone 7 #5, promoted in M9 #5).

The reusable helpers now live in the importable
`tests.conformance.workers` package; this file consumes them on the
dummy workers and proves an external-style worker+pipeline can be
registered, compiled, and run with no kernel changes.
"""

import asyncio
import unittest

from agentic_rag_platform.domain.workers import (
    BudgetClass,
    WorkerKind,
    WorkerRegistry,
    WorkerSpec,
)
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
from tests.conformance.workers import (
    EchoInput,
    EchoOutput,
    assert_retry_policy,
    assert_schema_round_trip,
    assert_tenant_context,
    assert_timeout_enforced,
    assert_worker_contract,
    dummy_llm_spec,
    dummy_script_spec,
)


class WorkerConformanceTests(unittest.IsolatedAsyncioTestCase):
    async def test_script_worker_passes_conformance(self):
        spec = dummy_script_spec()
        assert_worker_contract(self, spec)
        result = await assert_schema_round_trip(self, spec, EchoInput(text="hello"))
        self.assertEqual(result.text, "HELLO")
        self.assertEqual(spec.budget_class, BudgetClass.NONE)
        await assert_tenant_context(self, spec, EchoInput(text="hi"), "acme")

    async def test_llm_worker_passes_conformance(self):
        spec = dummy_llm_spec()
        assert_worker_contract(self, spec)
        result = await assert_schema_round_trip(self, spec, EchoInput(text="hello"))
        self.assertEqual(result.text, "llm:hello")
        self.assertEqual(spec.budget_class, BudgetClass.LLM_CALLS)
        await assert_tenant_context(self, spec, EchoInput(text="hi"), "globex")

    async def test_timeout_enforced_on_dummy_worker(self):
        async def slow(payload: EchoInput) -> EchoOutput:
            await asyncio.sleep(0.2)
            return EchoOutput(text="late")

        spec = dummy_script_spec(name="echo_slow", handler=slow, timeout_s=0.01)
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
