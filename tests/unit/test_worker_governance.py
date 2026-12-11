"""Per-worker governance tests (Milestone 7 #4): timeout enforcement,
transient-only bounded retries, span attribution, token deltas, and
TaskExecutionError mapping at the workflow layer.
"""

import asyncio
import time
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import BaseModel

from agentic_rag_platform.application.workers import TaskExecutionError, execute_worker
from agentic_rag_platform.domain.workers import (
    WorkerKind,
    WorkerRegistry,
    WorkerSpec,
    _retry_delay,
    is_transient_error,
    run_worker,
)
from agentic_rag_platform.observability.tracing import (
    _llm_usage_var,
    record_llm_usage,
    reset_llm_usage,
    trace_span,
)
from agentic_rag_platform.retrieval.graph import GraphState, ProductionAgentGraph
from agentic_rag_platform.retrieval.graph_workers import register_graph_workers
from agentic_rag_platform.retrieval.pipeline import (
    compile_pipeline,
    default_predicates,
    default_retrieval_pipeline,
)


class _In(BaseModel):
    query: str = "q"


class _Out(BaseModel):
    answer: str = "ok"


class _FakeSpan:
    def __init__(self):
        self.attributes = {}

    def set_attribute(self, key, value):
        self.attributes[key] = value


class GovernanceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.spans = []

        @contextmanager
        def fake_trace_span(name, attributes=None):
            span = _FakeSpan()
            span.attributes["span.name"] = name
            span.attributes.update(attributes or {})
            self.spans.append(span)
            yield span

        def fake_set_attributes(span, attributes):
            span.attributes.update(attributes)

        self._patchers = [
            patch("agentic_rag_platform.observability.tracing.trace_span", fake_trace_span),
            patch(
                "agentic_rag_platform.observability.tracing.set_attributes",
                fake_set_attributes,
            ),
        ]
        for patcher in self._patchers:
            patcher.start()
        self._usage_token = reset_llm_usage()

    def tearDown(self):
        _llm_usage_var.reset(self._usage_token)
        for patcher in self._patchers:
            patcher.stop()

    def _spec(self, handler, **overrides):
        values = {
            "name": "dummy",
            "version": "1.0.0",
            "kind": WorkerKind.SCRIPT,
            "input_schema": _In,
            "output_schema": _Out,
            "handler": handler,
        }
        values.update(overrides)
        return WorkerSpec(**values)

    def _worker_span(self):
        return [s for s in self.spans if s.attributes.get("span.name") == "worker.dummy"][0]

    async def test_success_span_attributes_and_token_delta(self):
        async def handler(payload):
            with trace_span("llm.fake") as span:
                record_llm_usage(
                    span,
                    SimpleNamespace(
                        usage_metadata={"input_tokens": 10, "output_tokens": 5},
                        response_metadata={},
                    ),
                    operation="fake",
                )
            return _Out(answer="done")

        result = await run_worker(self._spec(handler), _In())
        self.assertEqual(result.answer, "done")
        attrs = self._worker_span().attributes
        self.assertEqual(attrs["worker.name"], "dummy")
        self.assertEqual(attrs["worker.version"], "1.0.0")
        self.assertEqual(attrs["worker.kind"], "script")
        self.assertEqual(attrs["worker.outcome"], "success")
        self.assertEqual(attrs["worker.attempts"], 1)
        self.assertEqual(attrs["worker.tokens_in"], 10)
        self.assertEqual(attrs["worker.tokens_out"], 5)
        self.assertGreaterEqual(attrs["worker.duration_ms"], 0)

    async def test_timeout_enforced_for_async_handlers(self):
        calls = 0

        async def slow(payload):
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.2)
            return _Out()

        with self.assertRaises(TimeoutError):
            await run_worker(self._spec(slow, timeout_s=0.01), _In())
        self.assertEqual(calls, 1)
        self.assertEqual(self._worker_span().attributes["worker.outcome"], "timeout")

    async def test_transient_failure_retried_then_succeeds(self):
        calls = 0

        async def flaky(payload):
            nonlocal calls
            calls += 1
            if calls < 3:
                raise ConnectionError("down")
            return _Out(answer="recovered")

        result = await run_worker(self._spec(flaky, max_retries=2), _In())
        self.assertEqual(result.answer, "recovered")
        self.assertEqual(calls, 3)
        self.assertEqual(self._worker_span().attributes["worker.attempts"], 3)

    async def test_deterministic_failures_are_never_retried(self):
        calls = 0

        async def invalid(payload):
            nonlocal calls
            calls += 1
            raise TaskExecutionError("No indexed evidence.", 422)

        with self.assertRaises(TaskExecutionError):
            await run_worker(self._spec(invalid, max_retries=3), _In())
        self.assertEqual(calls, 1)
        attrs = self._worker_span().attributes
        self.assertEqual(attrs["worker.outcome"], "error")
        self.assertEqual(attrs["worker.error_type"], "TaskExecutionError")

    async def test_timeout_exhausts_bounded_retries(self):
        calls = 0

        async def slow(payload):
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.2)
            return _Out()

        with self.assertRaises(TimeoutError):
            await run_worker(self._spec(slow, timeout_s=0.01, max_retries=1), _In())
        self.assertEqual(calls, 2)

    def test_retry_delay_is_capped_and_status_errors_not_transient(self):
        self.assertEqual(_retry_delay(1), 0.1)
        self.assertEqual(_retry_delay(3), 0.4)
        self.assertEqual(_retry_delay(10), 2.0)
        self.assertEqual(_retry_delay(11), 2.0)

        class HTTPStatusError(Exception):
            pass

        self.assertFalse(is_transient_error(HTTPStatusError("500")))
        self.assertTrue(is_transient_error(ConnectionError("down")))
        self.assertTrue(is_transient_error(TimeoutError("slow")))

    async def test_sync_handler_timeout_enforced_via_threadpool(self):
        def slow_sync(payload):
            time.sleep(0.2)
            return _Out()

        with self.assertRaises(TimeoutError):
            await run_worker(self._spec(slow_sync, timeout_s=0.01), _In())
        self.assertEqual(self._worker_span().attributes["worker.outcome"], "timeout")

    async def test_sync_handler_runs(self):
        def sync_handler(payload):
            return _Out(answer="sync")

        result = await run_worker(self._spec(sync_handler), _In())
        self.assertEqual(result.answer, "sync")

    async def test_execute_worker_maps_exhausted_transients(self):
        async def always_timeout(payload):
            await asyncio.sleep(0.2)
            return _Out()

        registry = WorkerRegistry()
        registry.register(self._spec(always_timeout, timeout_s=0.01))
        with self.assertRaises(TaskExecutionError) as caught:
            await execute_worker(registry, "dummy", _In())
        self.assertEqual(caught.exception.status_code, 504)

        async def always_conn(payload):
            raise ConnectionError("refused")

        registry2 = WorkerRegistry()
        registry2.register(self._spec(always_conn, max_retries=1))
        with self.assertRaises(TaskExecutionError) as caught2:
            await execute_worker(registry2, "dummy", _In())
        self.assertEqual(caught2.exception.status_code, 502)

    async def test_graph_node_timeout_propagates_as_timeout_error(self):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.max_rewrites = 0
        registry = register_graph_workers(graph)

        from agentic_rag_platform.retrieval.graph_workers import GraphWorkerOutput

        async def sleepy_graph(payload):
            await asyncio.sleep(0.2)
            return GraphWorkerOutput()

        spec = registry.resolve("retrieval", "1.0.0")
        registry.replace(spec.model_copy(update={"handler": sleepy_graph, "timeout_s": 0.01}))
        compiled = compile_pipeline(
            default_retrieval_pipeline(),
            registry,
            default_predicates(graph),
            state_schema=GraphState,
        )
        with self.assertRaises(TimeoutError):
            await compiled.ainvoke({"query": "q", "loop_count": 0})

    def test_shipped_workers_declare_zero_retries(self):
        # Worst-case timeout budget (settings) is unchanged while every
        # shipped worker declares max_retries=0 (see run_worker docs).
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.llm_timeout_seconds = 60.0
        graph.critic_timeout_seconds = 15.0
        for spec in register_graph_workers(graph).specs():
            self.assertEqual(spec.max_retries, 0, spec.name)


if __name__ == "__main__":
    unittest.main()
