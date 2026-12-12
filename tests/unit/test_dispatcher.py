"""Stake dispatcher routing tests (Milestone 8 #2): pure resolution,
fail-closed unknown presets, and worker claim-time routing with a
dummy pipeline substituted per preset.
"""

import tempfile
import unittest
from pathlib import Path

from agentic_rag_platform.auth.store import AppDbStore
from agentic_rag_platform.domain.tasks import (
    RetrieveAnswerResult,
    TaskResponse,
)
from agentic_rag_platform.jobs.dispatcher import (
    TASK_DEFAULT_PIPELINES,
    Dispatcher,
    DispatcherError,
    UnknownStakePresetError,
)
from agentic_rag_platform.jobs.worker import JobWorker
from agentic_rag_platform.storage.jobs import JobStore
from agentic_rag_platform.storage.request_metrics import initialize_metrics_store

PAYLOAD = {"task_type": "retrieve_answer", "query": "q?", "output_format": "json"}


def _success_response():
    return TaskResponse(
        task_id="task-1",
        task_type="retrieve_answer",
        status="completed",
        output_format="json",
        sources=[],
        warnings=[],
        artifact_refs=[],
        result=RetrieveAnswerResult(task_type="retrieve_answer", answer="ok"),
    )


class FakeRegistry:
    def __init__(self):
        self.calls = []

    async def execute(self, request, principal=None):
        self.calls.append((request, principal))
        return _success_response()


class DispatcherResolveTests(unittest.TestCase):
    def test_defaults_without_stake(self):
        dispatcher = Dispatcher()
        for task_type, (name, version) in TASK_DEFAULT_PIPELINES.items():
            decision = dispatcher.resolve(task_type, None)
            self.assertEqual((decision.pipeline_name, decision.pipeline_version), (name, version))
            self.assertEqual(decision.source, "task_default")

    def test_preset_routes_fall_back_to_task_default_pipeline(self):
        dispatcher = Dispatcher()
        decision = dispatcher.resolve("retrieve_answer", "private-pilot")
        self.assertEqual(decision.source, "stake")
        self.assertEqual(decision.pipeline_name, "answer")

    def test_custom_route_overrides_per_preset(self):
        dispatcher = Dispatcher()
        dispatcher.register_route("retrieve_answer", "private-pilot", "dummy_pipe", "9.9.9")
        decision = dispatcher.resolve("retrieve_answer", "private-pilot")
        self.assertEqual(
            (decision.pipeline_name, decision.pipeline_version), ("dummy_pipe", "9.9.9")
        )
        # Other preset still resolves the default chain.
        other = dispatcher.resolve("retrieve_answer", "regulated-enterprise")
        self.assertEqual(other.pipeline_name, "answer")

    def test_unknown_preset_fails_closed(self):
        dispatcher = Dispatcher()
        with self.assertRaises(UnknownStakePresetError):
            dispatcher.resolve("retrieve_answer", "custom-unknown")
        with self.assertRaises(ValueError):
            dispatcher.register_route("retrieve_answer", "custom-unknown", "x", "1.0.0")

    def test_unknown_task_type_fails_closed(self):
        with self.assertRaises(DispatcherError):
            Dispatcher().resolve("no_such_task", None)


class WorkerRoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.db = root / "app.sqlite3"
        self.telemetry = root / "metrics.sqlite3"
        initialize_metrics_store(self.telemetry)
        auth_store = AppDbStore(self.db)
        auth_store.init_db()
        self.tenant_routed = auth_store.create_tenant(
            "routed", "Routed", stake_profile="private-pilot"
        )
        self.tenant_plain = auth_store.create_tenant("plain", "Plain")
        self.tenant_bogus = auth_store.create_tenant(
            "bogus", "Bogus", stake_profile="custom-unknown"
        )
        self.store = JobStore(self.db)
        self.store.init_db()

    def tearDown(self):
        self._tmp.cleanup()

    def _worker(self, registry, executor):
        dispatcher = Dispatcher()
        dispatcher.register_route("retrieve_answer", "private-pilot", "dummy_pipe", "9.9.9")
        return JobWorker(
            self.store,
            registry,
            worker_id="w1",
            retry_base_seconds=0,
            lease_seconds=60,
            telemetry_path=self.telemetry,
            app_db_path=self.db,
            dispatcher=dispatcher,
            route_executor=executor,
        )

    def _enqueue(self, tenant):
        job, _ = self.store.enqueue(
            task_type="retrieve_answer",
            payload=dict(PAYLOAD),
            tenant_id=tenant.id,
            scopes=["tasks:create"],
        )
        return job

    async def test_stake_preset_routes_to_dummy_pipeline(self):
        decisions = []

        async def executor(decision, request, principal):
            decisions.append(decision)
            if decision.pipeline_name == "dummy_pipe":
                return _success_response()
            return None

        registry = FakeRegistry()
        job = self._enqueue(self.tenant_routed)
        await self._worker(registry, executor).run_once()

        self.assertEqual(decisions[0].pipeline_name, "dummy_pipe")
        self.assertEqual(decisions[0].source, "stake")
        self.assertEqual(registry.calls, [])
        self.assertEqual(self.store.get(job.id).status, "succeeded")

    async def test_no_stake_falls_through_to_registry_handler(self):
        decisions = []

        async def executor(decision, request, principal):
            decisions.append(decision)
            return None

        registry = FakeRegistry()
        job = self._enqueue(self.tenant_plain)
        await self._worker(registry, executor).run_once()

        self.assertEqual(decisions[0].source, "task_default")
        self.assertEqual(len(registry.calls), 1)
        self.assertEqual(self.store.get(job.id).status, "succeeded")

    async def test_unknown_stake_preset_fails_closed_at_claim(self):
        called = False

        async def executor(decision, request, principal):
            nonlocal called
            called = True
            return None

        registry = FakeRegistry()
        job = self._enqueue(self.tenant_bogus)
        await self._worker(registry, executor).run_once()

        record = self.store.get(job.id)
        self.assertEqual(record.status, "failed")
        self.assertIn("Unknown stake preset", record.error or "")
        self.assertFalse(called)
        self.assertEqual(registry.calls, [])


if __name__ == "__main__":
    unittest.main()
