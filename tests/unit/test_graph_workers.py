"""Milestone 7 #2: existing units as registered workers.

Proves the substitution seams (fakes replace workers by name/version in
both the graph-node registry and the workflow-step registry) and the
tenant-propagation regression path, with behaviour otherwise unchanged
(existing suites are the compatibility net).
"""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from agentic_rag_platform.application.workflows import build_task_registry
from agentic_rag_platform.auth.service import Principal
from agentic_rag_platform.domain.tasks import ExtractTask, RetrieveAnswerTask
from agentic_rag_platform.domain.workers import BudgetClass, WorkerKind
from agentic_rag_platform.retrieval.graph import ProductionAgentGraph
from agentic_rag_platform.retrieval.graph_workers import (
    GraphWorkerInput,
    GraphWorkerOutput,
    register_graph_workers,
)

_CHUNK = {
    "id": "chunk-1",
    "doc_id": "doc-1",
    "doc_version": "v1",
    "source": "docs/handbook.txt",
    "title": "handbook",
    "document_type": "txt",
    "date": "",
    "section": "",
    "chunk_index": 0,
    "content": "Employees receive 24 days of annual leave.",
    "score": 0.9,
}


class GraphWorkerSubstitutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_graph_runs_on_substituted_workers(self):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.max_rewrites = 0
        registry = register_graph_workers(graph)

        async def fake_retrieval(payload: GraphWorkerInput) -> GraphWorkerOutput:
            return GraphWorkerOutput(retrieved_documents=[dict(_CHUNK)])

        async def fake_rerank(payload: GraphWorkerInput) -> GraphWorkerOutput:
            return GraphWorkerOutput(reranked_documents=list(payload.retrieved_documents or []))

        async def fake_generator(payload: GraphWorkerInput) -> GraphWorkerOutput:
            return GraphWorkerOutput(generation="substituted answer")

        async def fake_critic(payload: GraphWorkerInput) -> GraphWorkerOutput:
            return GraphWorkerOutput(
                critic_verdict={
                    "groundedness": True,
                    "relevance": True,
                    "insufficient_evidence": False,
                    "unsupported_claims": [],
                },
                critic_malformed=False,
            )

        for name, handler in [
            ("retrieval", fake_retrieval),
            ("rerank", fake_rerank),
            ("generator", fake_generator),
            ("critic", fake_critic),
        ]:
            spec = registry.resolve(name, "1.0.0")
            registry.replace(spec.model_copy(update={"handler": handler}))

        graph.worker_registry = registry
        result = await graph.build_graph().ainvoke({"query": "leave?", "loop_count": 0})

        self.assertEqual(result["generation"], "substituted answer")
        self.assertEqual(result["reranked_documents"][0]["source"], "docs/handbook.txt")
        self.assertFalse(result.get("rejected", False))

    def test_graph_worker_specs_carry_governance_metadata(self):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.llm_timeout_seconds = 42.0
        graph.critic_timeout_seconds = 7.0
        registry = register_graph_workers(graph)

        self.assertEqual(registry.resolve("intent_routing").kind, WorkerKind.SCRIPT)
        self.assertEqual(registry.resolve("retrieval").kind, WorkerKind.HYBRID)
        generator = registry.resolve("generator")
        self.assertEqual(generator.kind, WorkerKind.LLM)
        self.assertEqual(generator.budget_class, BudgetClass.LLM_CALLS)
        self.assertEqual(generator.timeout_s, 42.0)
        self.assertEqual(registry.resolve("critic").timeout_s, 7.0)
        node_names = {
            "intent_routing",
            "retrieval",
            "rerank",
            "generator",
            "critic",
            "rewrite",
            "reject",
        }
        self.assertTrue(
            all(spec.tenant_scoped for spec in registry.specs() if spec.name in node_names)
        )
        # Query-planner utilities are pure/deterministic: not tenant-scoped.
        self.assertFalse(registry.resolve("intent_plan").tenant_scoped)
        self.assertFalse(registry.resolve("rewrite_fallback").tenant_scoped)


class WorkflowWorkerSubstitutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_tenant_principal_propagates_through_worker_composition(self):
        captured = {}

        class FakeExecutor:
            async def ainvoke(self, state):
                captured.update(state)
                return {"generation": "ok", "reranked_documents": []}

        registry = build_task_registry(SimpleNamespace(), FakeExecutor())
        principal = Principal(
            user_id="u1",
            email="owner@acme.test",
            tenant_id="tenant-1",
            tenant_slug="acme",
            roles=["owner"],
            scopes={"*"},
            auth_type="jwt",
        )
        await registry.execute(
            RetrieveAnswerTask(task_type="retrieve_answer", query="leave?"),
            principal=principal,
        )
        self.assertEqual(captured.get("tenant_id"), "tenant-1")
        self.assertEqual(captured.get("tenant_slug"), "acme")
        self.assertIsNotNone(registry.worker_registry.resolve("render_output", "1.0.0"))

    async def test_validate_extraction_worker_can_be_substituted(self):
        class FakeRetrievalExecutor:
            async def ainvoke(self, _request):
                return {"reranked_documents": [dict(_CHUNK)]}

        generator = SimpleNamespace(
            ainvoke=AsyncMock(return_value=SimpleNamespace(content='{"values":{"owner":"Ada"}}'))
        )
        registry = build_task_registry(
            SimpleNamespace(generator_llm=generator), object(), FakeRetrievalExecutor()
        )

        async def fake_validate(payload):
            from agentic_rag_platform.application.workers import ValidateExtractionOutput

            return ValidateExtractionOutput(values={"owner": "Substituted"})

        spec = registry.worker_registry.resolve("validate_extraction_schema", "1.0.0")
        registry.worker_registry.replace(spec.model_copy(update={"handler": fake_validate}))

        response = await registry.execute(
            ExtractTask(
                task_type="extract",
                query="Who owns it?",
                fields=[{"name": "owner"}],
            )
        )
        self.assertEqual(response.result.values, {"owner": "Substituted"})

    async def test_execute_worker_rejects_wrong_payload_type(self):
        from agentic_rag_platform.application.workers import execute_worker

        registry = build_task_registry(SimpleNamespace(), object())
        with self.assertRaises(TypeError):
            await execute_worker(registry.worker_registry, "render_output", "not-a-payload")


if __name__ == "__main__":
    unittest.main()
