"""PipelineSpec + compiler tests (Milestone 7 #3).

Proves the compiled defaults route identically to the hand-built graph
(critic valid/retry/invalid, retrieval-only shape) using substituted
workers, and that unknown worker/predicate names fail at compile time.
"""

import unittest

from pydantic import ValidationError

from agentic_rag_platform.domain.workers import WorkerRef
from agentic_rag_platform.retrieval.graph import GraphState, ProductionAgentGraph
from agentic_rag_platform.retrieval.graph_workers import (
    GraphWorkerInput,
    GraphWorkerOutput,
    register_graph_workers,
)
from agentic_rag_platform.retrieval.pipeline import (
    PipelineCompileError,
    PipelineEdge,
    PipelineRegistry,
    PipelineSpec,
    compile_pipeline,
    default_answer_pipeline,
    default_predicates,
    default_retrieval_pipeline,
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

_PASS = {
    "groundedness": True,
    "relevance": True,
    "insufficient_evidence": False,
    "unsupported_claims": [],
}
_FAIL = {
    "groundedness": False,
    "relevance": True,
    "insufficient_evidence": False,
    "unsupported_claims": ["unsupported date"],
}


def _bare_graph():
    graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
    graph.max_rewrites = 1
    return graph


def _install_fakes(graph, *, critic_verdicts):
    """Replace retrieval/rerank/generator/critic/rewrite handlers.

    critic_verdicts: verdicts handed out in order, last one repeats.
    Returns the calls log dict.
    """
    calls = {"critic": 0, "generator": []}
    registry = register_graph_workers(graph)

    async def fake_retrieval(payload: GraphWorkerInput) -> GraphWorkerOutput:
        return GraphWorkerOutput(retrieved_documents=[dict(_CHUNK)])

    async def fake_rerank(payload: GraphWorkerInput) -> GraphWorkerOutput:
        return GraphWorkerOutput(reranked_documents=list(payload.retrieved_documents or []))

    async def fake_generator(payload: GraphWorkerInput) -> GraphWorkerOutput:
        calls["generator"].append(payload.loop_count)
        return GraphWorkerOutput(generation=f"answer-{payload.loop_count}")

    async def fake_critic(payload: GraphWorkerInput) -> GraphWorkerOutput:
        verdict = critic_verdicts[min(calls["critic"], len(critic_verdicts) - 1)]
        calls["critic"] += 1
        return GraphWorkerOutput(critic_verdict=dict(verdict), critic_malformed=False)

    async def fake_rewrite(payload: GraphWorkerInput) -> GraphWorkerOutput:
        return GraphWorkerOutput(
            sub_queries=[f"{payload.query} retry"],
            loop_count=(payload.loop_count or 0) + 1,
        )

    for name, handler in [
        ("retrieval", fake_retrieval),
        ("rerank", fake_rerank),
        ("generator", fake_generator),
        ("critic", fake_critic),
        ("rewrite", fake_rewrite),
    ]:
        spec = registry.resolve(name, "1.0.0")
        registry.replace(spec.model_copy(update={"handler": handler}))
    graph.worker_registry = registry
    return calls


class CompiledRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_valid_verdict_ends_without_rewrite(self):
        graph = _bare_graph()
        calls = _install_fakes(graph, critic_verdicts=[_PASS])
        compiled = compile_pipeline(
            default_answer_pipeline(),
            graph.worker_registry,
            default_predicates(graph),
            state_schema=GraphState,
        )
        result = await compiled.ainvoke({"query": "leave?", "loop_count": 0})
        self.assertEqual(result["generation"], "answer-0")
        self.assertEqual(calls["critic"], 1)
        self.assertFalse(result.get("rejected", False))

    async def test_failed_verdict_retries_once_then_valid(self):
        graph = _bare_graph()
        calls = _install_fakes(graph, critic_verdicts=[_FAIL, _PASS])
        compiled = compile_pipeline(
            default_answer_pipeline(),
            graph.worker_registry,
            default_predicates(graph),
            state_schema=GraphState,
        )
        result = await compiled.ainvoke({"query": "leave?", "loop_count": 0})
        self.assertEqual(result["generation"], "answer-1")
        self.assertEqual(calls["critic"], 2)
        self.assertEqual(calls["generator"], [0, 1])

    async def test_exhausted_verdict_rejects(self):
        graph = _bare_graph()
        graph.max_rewrites = 0
        _install_fakes(graph, critic_verdicts=[_FAIL])
        compiled = compile_pipeline(
            default_answer_pipeline(),
            graph.worker_registry,
            default_predicates(graph),
            state_schema=GraphState,
        )
        result = await compiled.ainvoke({"query": "leave?", "loop_count": 0})
        self.assertTrue(result["rejected"])
        self.assertIn("don't have enough evidence", result["generation"])

    async def test_retrieval_pipeline_stops_after_rerank(self):
        graph = _bare_graph()
        calls = _install_fakes(graph, critic_verdicts=[_PASS])
        compiled = compile_pipeline(
            default_retrieval_pipeline(),
            graph.worker_registry,
            default_predicates(graph),
            state_schema=GraphState,
        )
        result = await compiled.ainvoke({"query": "leave?", "loop_count": 0})
        self.assertEqual(result["reranked_documents"][0]["source"], "docs/handbook.txt")
        self.assertNotIn("generation", result)
        self.assertEqual(calls["generator"], [])

    async def test_build_graph_is_the_compiled_default(self):
        graph = _bare_graph()
        _install_fakes(graph, critic_verdicts=[_PASS])
        result = await graph.build_graph().ainvoke({"query": "leave?", "loop_count": 0})
        self.assertEqual(result["generation"], "answer-0")


class CompileTimeFailureTests(unittest.TestCase):
    def test_unknown_worker_ref_fails_compile(self):
        graph = _bare_graph()
        registry = register_graph_workers(graph)
        spec = default_answer_pipeline().model_copy(
            update={
                "workers": [
                    *default_answer_pipeline().workers,
                    WorkerRef(name="missing_worker", version="1.0.0"),
                ]
            }
        )
        with self.assertRaises(PipelineCompileError):
            compile_pipeline(spec, registry, default_predicates(graph), state_schema=GraphState)

    def test_unknown_predicate_fails_compile(self):
        graph = _bare_graph()
        registry = register_graph_workers(graph)
        predicates = default_predicates(graph)
        del predicates["critic_route"]
        with self.assertRaises(PipelineCompileError):
            compile_pipeline(
                default_answer_pipeline(), registry, predicates, state_schema=GraphState
            )

    def test_spec_structure_validation(self):
        with self.assertRaises(ValidationError):
            PipelineSpec(
                name="broken",
                version="1.0.0",
                workers=[WorkerRef(name="a_worker", version="1.0.0")],
                entry="not_present",
            )
        with self.assertRaises(ValidationError):
            PipelineSpec(
                name="broken",
                version="1.0.0",
                workers=[WorkerRef(name="a_worker", version="1.0.0")],
                entry="a_worker",
                edges=[PipelineEdge(source="a_worker", target="ghost")],
            )


class PipelineRegistryTests(unittest.TestCase):
    def test_register_duplicate_rejected_and_resolve_latest(self):
        registry = PipelineRegistry()
        registry.register_pipeline(default_answer_pipeline())
        with self.assertRaises(ValueError):
            registry.register_pipeline(default_answer_pipeline())
        self.assertEqual(registry.resolve("answer").version, "1.0.0")
        with self.assertRaises(KeyError):
            registry.resolve("missing")


if __name__ == "__main__":
    unittest.main()
