import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agentic_rag_platform.application.workflows import (
    TaskWorkflowRegistry,
    WorkflowMode,
    WorkflowStep,
)
from agentic_rag_platform.domain.profiles import bootstrap_general_profile
from agentic_rag_platform.domain.tasks import RetrieveAnswerResult, TaskResponse
from agentic_rag_platform.observability.tracing import init_tracing, record_llm_usage, trace_span
from agentic_rag_platform.retrieval.graph import ProductionAgentGraph


class TracingTests(unittest.IsolatedAsyncioTestCase):
    exporter = InMemorySpanExporter()

    @classmethod
    def setUpClass(cls):
        init_tracing(exporter=cls.exporter)

    def setUp(self):
        self.exporter.clear()

    def span_names(self):
        return [span.name for span in self.exporter.get_finished_spans()]

    def test_span_records_attributes_and_token_usage_without_payloads(self):
        response = SimpleNamespace(
            content="the answer",
            usage_metadata={"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
            response_metadata={"model_name": "local-model"},
        )
        with patch.dict(os.environ, {"TRACE_LLM_PAYLOADS": "false"}):
            with trace_span("llm.test", {"llm.operation": "test"}) as span:
                record_llm_usage(span, response, prompt_text="secret prompt", operation="test")

        spans = self.exporter.get_finished_spans()
        self.assertEqual(len(spans), 1)
        attrs = spans[0].attributes
        self.assertEqual(attrs["llm.input_tokens"], 11)
        self.assertEqual(attrs["llm.output_tokens"], 7)
        self.assertEqual(attrs["llm.total_tokens"], 18)
        self.assertEqual(attrs["llm.model"], "local-model")
        self.assertNotIn("llm.prompt", attrs)
        self.assertNotIn("llm.completion", attrs)

    def test_payload_capture_is_opt_in(self):
        response = SimpleNamespace(content="visible completion", usage_metadata={})
        with patch.dict(os.environ, {"TRACE_LLM_PAYLOADS": "true"}):
            with trace_span("llm.payload") as span:
                record_llm_usage(span, response, prompt_text="visible prompt")

        attrs = self.exporter.get_finished_spans()[0].attributes
        self.assertEqual(attrs["llm.prompt"], "visible prompt")
        self.assertEqual(attrs["llm.completion"], "visible completion")

    async def test_retrieval_graph_emits_per_node_spans(self):
        class FakeVectorStore:
            def query(self, _vector, *, top_k, namespace, filter=None):
                return [
                    {
                        "id": "chunk-1",
                        "score": 0.5,
                        "metadata": {
                            "content": "evidence text",
                            "source": "doc.txt",
                            "title": "doc",
                            "document_type": "txt",
                            "date": "",
                            "section": "",
                            "doc_id": "d1",
                            "doc_version": "v1",
                            "chunk_index": 0,
                        },
                    }
                ]

        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.embeddings = SimpleNamespace(embed_query=lambda _text: [0.0])
        graph.vector_store = FakeVectorStore()
        graph.namespace = "portfolio-documents"
        graph.active_namespace_store = SimpleNamespace(read=lambda _ns: "active-ns")

        result = await graph.build_retrieval_graph().ainvoke(
            {"query": "evidence?", "loop_count": 0}
        )

        self.assertEqual(len(result["reranked_documents"]), 1)
        names = self.span_names()
        self.assertIn("graph.intent_routing", names)
        self.assertIn("graph.retrieval", names)
        self.assertIn("graph.rerank", names)
        rerank_span = [s for s in self.exporter.get_finished_spans() if s.name == "graph.rerank"][0]
        self.assertEqual(rerank_span.attributes["retrieval.reranked_count"], 1)

    async def test_retrieval_spans_carry_profile_attributes(self):
        class FakeVectorStore:
            def query(self, _vector, *, top_k, namespace, filter=None):
                return [
                    {
                        "id": "chunk-1",
                        "score": 0.5,
                        "metadata": {
                            "content": "evidence text",
                            "source": "doc.txt",
                            "title": "doc",
                            "document_type": "txt",
                            "date": "",
                            "section": "",
                            "doc_id": "d1",
                            "doc_version": "v1",
                            "chunk_index": 0,
                            "retrieval_profile": "bootstrap-general@v1",
                        },
                    }
                ]

        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.embeddings = SimpleNamespace(embed_query=lambda _text: [0.0])
        graph.vector_store = FakeVectorStore()
        graph.namespace = "portfolio-documents"
        graph.active_namespace_store = SimpleNamespace(read=lambda _ns: "active-ns")
        graph.retrieval_profile = bootstrap_general_profile()

        await graph.build_retrieval_graph().ainvoke({"query": "evidence?", "loop_count": 0})

        spans = {s.name: s for s in self.exporter.get_finished_spans()}
        for name in ("graph.retrieval", "graph.rerank"):
            attrs = spans[name].attributes
            self.assertEqual(attrs["retrieval.profile"], "bootstrap-general@v1")
            self.assertEqual(attrs["chunking.strategy"], "recursive")
            self.assertEqual(attrs["retrieval.candidate_k"], 20)
            self.assertEqual(attrs["retrieval.final_k"], 5)

    async def test_workflow_execution_emits_a_span(self):
        async def handler(request):
            return TaskResponse(
                task_id="task-1",
                task_type=request.task_type,
                status="completed",
                output_format="json",
                sources=[],
                warnings=[],
                artifact_refs=[],
                result=RetrieveAnswerResult(task_type="retrieve_answer", answer="ok"),
                retrieved_chunk_count=3,
                critic_passed=True,
            )

        registry = TaskWorkflowRegistry()
        registry.register(
            "retrieve_answer",
            WorkflowMode.HYBRID,
            handler,
            (
                WorkflowStep("validate_request", WorkflowMode.FUNCTION_ONLY),
                WorkflowStep("generate_answer", WorkflowMode.LLM_ONLY),
            ),
        )

        from agentic_rag_platform.domain.tasks import RetrieveAnswerTask

        await registry.execute(RetrieveAnswerTask(task_type="retrieve_answer", query="q?"))

        spans = [s for s in self.exporter.get_finished_spans() if s.name == "workflow.execute"]
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].attributes["task.type"], "retrieve_answer")
        self.assertEqual(spans[0].attributes["task.retrieved_chunk_count"], 3)
        self.assertEqual(spans[0].attributes["task.critic_passed"], True)


if __name__ == "__main__":
    unittest.main()
