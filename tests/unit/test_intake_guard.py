"""Intake guard tests (Milestone 9 #1): deterministic payload
validation at worker claim time, no payload-value leakage in errors.
"""

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agentic_rag_platform.application.workers import (
    IntakeGuardInput,
    TaskExecutionError,
    execute_worker,
    intake_guard_handler,
    register_intake_guard,
)
from agentic_rag_platform.domain.tasks import RetrieveAnswerResult, TaskResponse
from agentic_rag_platform.jobs.worker import JobWorker
from agentic_rag_platform.storage.jobs import JobStore
from agentic_rag_platform.storage.request_metrics import initialize_metrics_store
from agentic_rag_platform.storage.schedules import ScheduleStore


class IntakeGuardHandlerTests(unittest.TestCase):
    def test_valid_payload_round_trips(self):
        out = intake_guard_handler(
            IntakeGuardInput(
                payload={"task_type": "retrieve_answer", "query": "leave?"},
                tenant_id="t1",
                tenant_required=True,
            )
        )
        self.assertEqual(out.task_type, "retrieve_answer")
        self.assertEqual(out.payload["query"], "leave?")

    def test_invalid_payload_generic_message_without_leakage(self):
        with self.assertRaises(TaskExecutionError) as caught:
            intake_guard_handler(
                IntakeGuardInput(
                    payload={
                        "task_type": "retrieve_answer",
                        "query": 12345,
                        "source": "SENTINEL-LEAK-MARKER",
                    }
                )
            )
        self.assertEqual(caught.exception.status_code, 422)
        self.assertEqual(str(caught.exception), "Invalid task payload.")
        self.assertNotIn("SENTINEL-LEAK-MARKER", str(caught.exception))
        self.assertNotIn("12345", str(caught.exception))

    def test_missing_task_type_and_tenant_required(self):
        with self.assertRaises(TaskExecutionError):
            intake_guard_handler(IntakeGuardInput(payload={"query": "x"}))
        with self.assertRaises(TaskExecutionError) as caught:
            intake_guard_handler(
                IntakeGuardInput(
                    payload={"task_type": "retrieve_answer", "query": "x"},
                    tenant_required=True,
                )
            )
        self.assertIn("Tenant", str(caught.exception))

    def test_unknown_task_type_rejected(self):
        with self.assertRaises(TaskExecutionError):
            intake_guard_handler(
                IntakeGuardInput(payload={"task_type": "no_such_task", "query": "x"})
            )


class _FakeRegistry:
    def __init__(self):
        self.calls = []

    async def execute(self, request, principal=None):
        self.calls.append(request)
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


class WorkerIntakeIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.db = root / "app.sqlite3"
        self.telemetry = root / "metrics.sqlite3"
        initialize_metrics_store(self.telemetry)
        self.store = JobStore(self.db)
        self.store.init_db()
        self.schedules = ScheduleStore(self.db)
        self.schedules.init_db()

    def tearDown(self):
        self._tmp.cleanup()

    def _worker(self, registry, **kwargs):
        return JobWorker(
            self.store,
            registry,
            worker_id="w1",
            retry_base_seconds=0,
            lease_seconds=60,
            telemetry_path=self.telemetry,
            intake_registry=register_intake_guard(),
            **kwargs,
        )

    async def test_invalid_stored_payload_fails_deterministically(self):
        registry = _FakeRegistry()
        job, _ = self.store.enqueue(
            task_type="retrieve_answer",
            payload={"task_type": "retrieve_answer"},  # missing query
            tenant_id="t1",
            scopes=["tasks:create"],
            max_attempts=3,
        )
        await self._worker(registry).run_once()
        record = self.store.get(job.id)
        # Deterministic terminal failure, NOT retry/dead-letter.
        self.assertEqual(record.status, "failed")
        self.assertIn("Invalid task payload", record.error or "")
        self.assertEqual(registry.calls, [])

    async def test_valid_payload_executes_normally(self):
        registry = _FakeRegistry()
        job, _ = self.store.enqueue(
            task_type="retrieve_answer",
            payload={"task_type": "retrieve_answer", "query": "q?"},
            tenant_id="t1",
            scopes=["tasks:create"],
        )
        await self._worker(registry).run_once()
        self.assertEqual(self.store.get(job.id).status, "succeeded")
        self.assertEqual(len(registry.calls), 1)

    async def test_invalid_schedule_template_blocked_at_claim(self):
        self.schedules.create_schedule(
            name="broken",
            cron_expr="*/15 * * * *",
            task_type="retrieve_answer",
            payload={"task_type": "retrieve_answer"},  # invalid template
            tenant_id="t1",
            tenant_slug="acme",
            now=datetime.now(timezone.utc) - timedelta(minutes=20),
        )
        registry = _FakeRegistry()
        worker = self._worker(registry, schedule_store=self.schedules)
        await worker.run_once()
        jobs = self.store.list_jobs("t1")
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].status, "failed")
        self.assertIn("Invalid task payload", jobs[0].error or "")
        self.assertEqual(registry.calls, [])

    async def test_execute_worker_runs_guard(self):
        registry = register_intake_guard()
        out = await execute_worker(
            registry,
            "intake_guard",
            IntakeGuardInput(payload={"task_type": "retrieve_answer", "query": "x"}),
        )
        self.assertEqual(out.task_type, "retrieve_answer")


if __name__ == "__main__":
    unittest.main()
