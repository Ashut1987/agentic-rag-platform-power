import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
from pydantic import TypeAdapter, ValidationError

from agentic_rag_platform.api import RequestIdFilter, app, request_id_var
from agentic_rag_platform.application.workflows import (
    TaskExecutionError,
    TaskWorkflowRegistry,
    WorkflowMode,
    WorkflowStep,
    build_task_registry,
    render_markdown,
)
from agentic_rag_platform.domain.tasks import (
    CompareTask,
    ExtractTask,
    RetrieveAnswerResult,
    RetrieveAnswerTask,
    TaskRequest,
    TaskResponse,
)
from agentic_rag_platform.ingestion.service import promote_staged_namespace
from agentic_rag_platform.storage.active_namespace import ActiveNamespaceStore
from agentic_rag_platform.storage.request_metrics import (
    initialize_metrics_store,
    read_dashboard_metrics,
)


class FakeIndex:
    def __init__(self, vector_count):
        self.vector_count = vector_count

    def namespace_vector_count(self, _namespace):
        return self.vector_count

    def wait_for_namespace_count(self, _namespace, expected_count, _timeout):
        if self.vector_count != expected_count:
            raise TimeoutError("vector count not reached")


class TaskSchemaTests(unittest.TestCase):
    def test_task_request_is_discriminated_and_rejects_duplicate_fields(self):
        adapter = TypeAdapter(TaskRequest)
        request = adapter.validate_python(
            {
                "task_type": "retrieve_answer",
                "query": "  Find the decision  ",
            }
        )
        self.assertIsInstance(request, RetrieveAnswerTask)
        self.assertEqual(request.query, "Find the decision")

        with self.assertRaises(ValidationError):
            ExtractTask(
                task_type="extract",
                query="Find key details",
                fields=[{"name": "owner"}, {"name": " Owner "}],
            )

        with self.assertRaises(ValidationError):
            adapter.validate_python({"task_type": "unregistered", "query": "hello"})

    def test_markdown_rendering_is_a_deterministic_function(self):
        model = Mock()
        result = RetrieveAnswerResult(
            task_type="retrieve_answer",
            answer="The evidence supports the stated date.",
        )
        output = render_markdown(result, [])

        self.assertIn("The evidence supports the stated date.", output)
        model.ainvoke.assert_not_called()


class RegistryTests(unittest.IsolatedAsyncioTestCase):
    async def test_registered_retrieval_workflow_returns_typed_result(self):
        citation = {
            "id": "chunk-1",
            "doc_id": "doc-1",
            "doc_version": "v1",
            "source": "plans/initial.txt",
            "title": "initial",
            "document_type": "txt",
            "date": "",
            "section": "",
            "chunk_index": 0,
            "content": "The project ends in June.",
            "score": 0.9,
        }

        class FakeExecutor:
            async def ainvoke(self, _request):
                return {
                    "generation": "The project ends in June.",
                    "reranked_documents": [citation],
                }

        agent_system = SimpleNamespace(
            generator_llm=Mock(),
            critic_llm=Mock(),
        )
        registry = build_task_registry(agent_system, FakeExecutor())
        response = await registry.execute(
            RetrieveAnswerTask(
                task_type="retrieve_answer",
                query="When does the project end?",
                output_format="markdown",
            )
        )

        self.assertIsInstance(response, TaskResponse)
        self.assertEqual(response.status, "completed")
        self.assertEqual(response.result.answer, "The project ends in June.")
        self.assertEqual(response.sources[0].chunk_id, "chunk-1")
        self.assertEqual(response.retrieved_chunk_count, 1)
        self.assertTrue(response.critic_passed)
        self.assertIn("## Sources", response.rendered_output)
        agent_system.generator_llm.ainvoke.assert_not_called()
        agent_system.critic_llm.ainvoke.assert_not_called()
        self.assertEqual(
            [item.mode for item in registry.registrations()],
            [WorkflowMode.HYBRID, WorkflowMode.HYBRID, WorkflowMode.HYBRID],
        )
        self.assertEqual(
            registry.registrations()[0].steps[-1].mode,
            WorkflowMode.FUNCTION_ONLY,
        )
        self.assertNotIn(
            WorkflowMode.LLM_ONLY,
            [step.mode for step in registry.registrations()[0].steps[-1:]],
        )

    async def test_retrieve_answer_malformed_critic_warns_and_nulls_verdict(self):
        citation = {
            "id": "chunk-1",
            "doc_id": "doc-1",
            "doc_version": "v1",
            "source": "plans/initial.txt",
            "title": "initial",
            "document_type": "txt",
            "date": "",
            "section": "",
            "chunk_index": 0,
            "content": "The project ends in June.",
            "score": 0.9,
        }

        class FakeExecutor:
            async def ainvoke(self, _request):
                return {
                    "generation": "The project ends in June.",
                    "reranked_documents": [citation],
                    "critic_malformed": True,
                }

        registry = build_task_registry(SimpleNamespace(), FakeExecutor())
        response = await registry.execute(
            RetrieveAnswerTask(task_type="retrieve_answer", query="When does it end?")
        )

        self.assertEqual(response.result.answer, "The project ends in June.")
        self.assertIsNone(response.critic_passed)
        self.assertEqual(
            response.warnings,
            ["Critic output was malformed; answer returned without critic verification."],
        )

    async def test_registry_rejects_unknown_task_type(self):
        registry = TaskWorkflowRegistry()
        request = RetrieveAnswerTask(task_type="retrieve_answer", query="Question")

        with self.assertRaises(TaskExecutionError):
            await registry.execute(request)

    def test_registry_rejects_duplicate_or_blank_step_names(self):
        registry = TaskWorkflowRegistry()

        async def handler(_request):
            raise AssertionError("must not run")

        with self.assertRaises(ValueError):
            registry.register(
                "dup",
                WorkflowMode.FUNCTION_ONLY,
                handler,
                (
                    WorkflowStep("one", WorkflowMode.FUNCTION_ONLY),
                    WorkflowStep("one", WorkflowMode.FUNCTION_ONLY),
                ),
            )
        with self.assertRaises(ValueError):
            registry.register(
                "blank",
                WorkflowMode.FUNCTION_ONLY,
                handler,
                (WorkflowStep("  ", WorkflowMode.FUNCTION_ONLY),),
            )

    def test_registry_rejects_mode_mismatch_with_declared_steps(self):
        registry = TaskWorkflowRegistry()

        async def handler(_request):
            raise AssertionError("must not run")

        with self.assertRaises(ValueError):
            registry.register(
                "mismatch",
                WorkflowMode.FUNCTION_ONLY,
                handler,
                (WorkflowStep("generate", WorkflowMode.LLM_ONLY),),
            )

    async def test_extraction_uses_user_query_and_one_llm_call(self):
        class FakeRetrievalExecutor:
            def __init__(self):
                self.requests = []

            async def ainvoke(self, request):
                self.requests.append(request)
                return {
                    "reranked_documents": [
                        {
                            "id": "owner-chunk",
                            "doc_id": "project-doc",
                            "doc_version": "v1",
                            "source": "project.txt",
                            "title": "Project",
                            "document_type": "txt",
                            "date": "",
                            "section": "",
                            "chunk_index": 0,
                            "content": "Ada owns the project.",
                            "score": 0.9,
                        }
                    ],
                }

        retrieval = FakeRetrievalExecutor()
        generator = SimpleNamespace(
            ainvoke=AsyncMock(return_value=SimpleNamespace(content='{"values":{"owner":"Ada"}}'))
        )
        critic = SimpleNamespace(ainvoke=AsyncMock())
        registry = build_task_registry(
            SimpleNamespace(generator_llm=generator, critic_llm=critic),
            object(),
            retrieval,
        )
        response = await registry.execute(
            ExtractTask(
                task_type="extract",
                query="Who owns the project?",
                fields=[{"name": "owner"}],
            )
        )

        self.assertEqual(response.result.values, {"owner": "Ada"})
        self.assertEqual(retrieval.requests[0]["query"], "Who owns the project?")
        generator.ainvoke.assert_awaited_once()
        critic.ainvoke.assert_not_called()

    async def test_extraction_without_evidence_returns_null_values(self):
        class FakeRetrievalExecutor:
            async def ainvoke(self, _request):
                return {"reranked_documents": []}

        generator = SimpleNamespace(ainvoke=AsyncMock())
        registry = build_task_registry(
            SimpleNamespace(generator_llm=generator, critic_llm=SimpleNamespace()),
            object(),
            FakeRetrievalExecutor(),
        )
        response = await registry.execute(
            ExtractTask(
                task_type="extract",
                query="Who owns the project?",
                fields=[{"name": "owner"}],
            )
        )

        self.assertEqual(response.result.values, {"owner": None})
        self.assertTrue(response.warnings)
        generator.ainvoke.assert_not_called()

    async def test_comparison_uses_retrieval_only_executor_and_one_model_pass(self):
        class FakeRetrievalExecutor:
            def __init__(self):
                self.requests = []

            async def ainvoke(self, request):
                self.requests.append(request)
                source = request["source"]
                return {
                    "reranked_documents": [
                        {
                            "id": f"{source}-chunk",
                            "doc_id": source,
                            "doc_version": "v1",
                            "source": source,
                            "title": source,
                            "document_type": "txt",
                            "date": "",
                            "section": "",
                            "chunk_index": 0,
                            "content": f"Evidence in {source}.",
                            "score": 0.9,
                        }
                    ]
                }

        class ExplodingExecutor:
            async def ainvoke(self, _request):
                raise AssertionError("The full answer/critic graph must not run.")

        retrieval = FakeRetrievalExecutor()

        class FakeGenerator:
            def __init__(self):
                self.bind_calls = []
                self.ainvoke = AsyncMock(
                    return_value=SimpleNamespace(
                        content=(
                            '{"summary":"The date changed.",'
                            '"comparisons":[{"criterion":"date",'
                            '"values":{"old.txt":"June","new.txt":"July"},'
                            '"analysis":"The date moved from June to July."}]}'
                        )
                    )
                )

            def bind(self, **kwargs):
                self.bind_calls.append(kwargs)
                return self

        generator = FakeGenerator()
        critic = SimpleNamespace(
            ainvoke=AsyncMock(
                return_value=SimpleNamespace(
                    content=(
                        '{"groundedness":true,"relevance":true,'
                        '"insufficient_evidence":false,"unsupported_claims":[]}'
                    )
                )
            )
        )
        registry = build_task_registry(
            SimpleNamespace(generator_llm=generator, critic_llm=critic),
            ExplodingExecutor(),
            retrieval,
        )
        response = await registry.execute(
            CompareTask(
                task_type="compare",
                sources=["old.txt", "new.txt"],
                criteria=["date"],
            )
        )

        self.assertEqual(response.result.comparisons[0].values["new.txt"], "July")
        self.assertEqual(response.retrieved_chunk_count, 2)
        self.assertTrue(response.critic_passed)
        self.assertEqual(len(response.sources), 2)
        self.assertEqual(
            [request["source"] for request in retrieval.requests],
            ["old.txt", "new.txt"],
        )
        generator.ainvoke.assert_awaited_once()
        critic.ainvoke.assert_awaited_once()
        self.assertEqual(len(generator.bind_calls), 1)
        response_format = generator.bind_calls[0]["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        values_schema = response_format["json_schema"]["schema"]["properties"]["comparisons"][
            "items"
        ]["properties"]["values"]
        self.assertEqual(values_schema["propertyNames"]["enum"], ["old.txt", "new.txt"])
        prompt = generator.ainvoke.await_args.args[0]
        self.assertIn('"old.txt": "<value this source states, or null>"', prompt)
        self.assertIn('"new.txt": "<value this source states, or null>"', prompt)

    async def test_comparison_normalizes_order_and_chunk_suffixed_keys(self):
        class FakeRetrievalExecutor:
            async def ainvoke(self, request):
                source = request["source"]
                return {
                    "reranked_documents": [
                        {
                            "id": f"{source}-chunk",
                            "doc_id": source,
                            "doc_version": "v1",
                            "source": source,
                            "title": source,
                            "document_type": "txt",
                            "date": "",
                            "section": "",
                            "chunk_index": 0,
                            "content": f"Evidence in {source}.",
                            "score": 0.9,
                        }
                    ]
                }

        class FakeGenerator:
            def bind(self, **_kwargs):
                return self

            async def ainvoke(self, _prompt):
                return SimpleNamespace(
                    content=(
                        '{"summary":"Both changed.",'
                        '"comparisons":['
                        '{"criterion":"budget","values":{"old.txt#0":"$100","new.txt#0":"$110"},'
                        '"analysis":"Budget grew."},'
                        '{"criterion":"date","values":{"old.txt#0":"June","new.txt#0":"July"},'
                        '"analysis":"Date moved."}]}'
                    )
                )

        critic = SimpleNamespace(
            ainvoke=AsyncMock(
                return_value=SimpleNamespace(
                    content=(
                        '{"groundedness":true,"relevance":true,'
                        '"insufficient_evidence":false,"unsupported_claims":[]}'
                    )
                )
            )
        )
        registry = build_task_registry(
            SimpleNamespace(generator_llm=FakeGenerator(), critic_llm=critic),
            object(),
            FakeRetrievalExecutor(),
        )

        response = await registry.execute(
            CompareTask(
                task_type="compare",
                sources=["old.txt", "new.txt"],
                criteria=["date", "budget"],
            )
        )

        self.assertEqual(
            [item.criterion for item in response.result.comparisons], ["date", "budget"]
        )
        self.assertEqual(
            response.result.comparisons[0].values, {"old.txt": "June", "new.txt": "July"}
        )
        self.assertEqual(
            response.result.comparisons[1].values, {"old.txt": "$100", "new.txt": "$110"}
        )


class TaskApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.previous_database_path = os.environ.get("TELEMETRY_DB_FILE")
        os.environ["TELEMETRY_DB_FILE"] = str(
            Path(self.temporary_directory.name) / "metrics.sqlite3"
        )
        initialize_metrics_store()

    def tearDown(self):
        if self.previous_database_path is None:
            os.environ.pop("TELEMETRY_DB_FILE", None)
        else:
            os.environ["TELEMETRY_DB_FILE"] = self.previous_database_path
        self.temporary_directory.cleanup()

    async def test_task_endpoint_validates_and_returns_registered_result(self):
        class FakeRegistry:
            async def execute(self, request, principal=None):
                return TaskResponse(
                    task_id="task-1",
                    task_type=request.task_type,
                    status="completed",
                    output_format="json",
                    sources=[],
                    warnings=[],
                    artifact_refs=[],
                    result=RetrieveAnswerResult(
                        task_type="retrieve_answer",
                        answer="Supported response.",
                    ),
                )

        app.state.task_registry = FakeRegistry()
        app.state.request_timeout = 5
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/api/v1/tasks",
                json={
                    "task_type": "retrieve_answer",
                    "query": "What is supported?",
                },
            )
            invalid = await client.post(
                "/api/v1/tasks",
                json={"task_type": "unregistered", "query": "Do something"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["result"]["answer"], "Supported response.")
        self.assertRegex(response.headers["X-Request-ID"], r"^[a-f0-9]{32}$")
        self.assertEqual(invalid.status_code, 422)
        dashboard = read_dashboard_metrics()
        self.assertEqual(dashboard["summary"]["total_requests"], 2)

    async def test_monitoring_requires_api_key_when_configured(self):
        transport = httpx.ASGITransport(app=app)
        with patch.dict(
            os.environ,
            {"MONITORING_API_KEY": "test-secret"},  # pragma: allowlist secret
        ):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                unauthorized = await client.get("/api/v1/monitoring/summary")
                authorized = await client.get(
                    "/api/v1/monitoring/summary",
                    headers={"X-API-Key": "test-secret"},
                )

        self.assertEqual(unauthorized.status_code, 401)
        self.assertEqual(authorized.status_code, 200)

    def test_request_id_filter_uses_the_context_variable(self):
        import logging

        token = request_id_var.set("abc123")
        try:
            record = logging.LogRecord(
                name="test",
                level=logging.INFO,
                pathname=__file__,
                lineno=1,
                msg="hello",
                args=(),
                exc_info=None,
            )
            self.assertTrue(RequestIdFilter().filter(record))
            self.assertEqual(record.request_id, "abc123")
        finally:
            request_id_var.reset(token)

    async def test_telemetry_failure_does_not_fail_the_request(self):
        class FakeRegistry:
            async def execute(self, request, principal=None):
                return TaskResponse(
                    task_id="task-1",
                    task_type=request.task_type,
                    status="completed",
                    output_format="json",
                    sources=[],
                    warnings=[],
                    artifact_refs=[],
                    result=RetrieveAnswerResult(
                        task_type="retrieve_answer",
                        answer="Supported response.",
                    ),
                )

        app.state.task_registry = FakeRegistry()
        app.state.request_timeout = 5
        transport = httpx.ASGITransport(app=app)
        with patch(
            "agentic_rag_platform.api.record_request",
            side_effect=RuntimeError("metrics store unavailable"),
        ):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.post(
                    "/api/v1/tasks",
                    json={
                        "task_type": "retrieve_answer",
                        "query": "What is supported?",
                    },
                )

        self.assertEqual(response.status_code, 200)
        self.assertRegex(response.headers["X-Request-ID"], r"^[a-f0-9]{32}$")


class ActiveNamespaceTests(unittest.TestCase):
    def test_promotes_only_after_expected_vector_count_is_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ActiveNamespaceStore(Path(directory) / "active.json")
            store.promote("previous")

            promote_staged_namespace(FakeIndex(3), store, "staging", 3, 0)

            self.assertEqual(store.read("fallback"), "staging")

    def test_failed_validation_keeps_the_previous_namespace_active(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ActiveNamespaceStore(Path(directory) / "active.json")
            store.promote("previous")

            with self.assertRaises(TimeoutError):
                promote_staged_namespace(FakeIndex(2), store, "staging", 3, 0)

            self.assertEqual(store.read("fallback"), "previous")

    def test_invalid_active_manifest_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "active.json"
            manifest.write_text("not-json", encoding="utf-8")
            store = ActiveNamespaceStore(manifest)

            with self.assertRaises(RuntimeError):
                store.read("fallback")


if __name__ == "__main__":
    unittest.main()
