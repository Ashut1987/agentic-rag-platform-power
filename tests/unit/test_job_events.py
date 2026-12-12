"""Dead-letter + job_events audit tests (Milestone 8 #4)."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException

from agentic_rag_platform.application.workflows import TaskExecutionError
from agentic_rag_platform.auth.service import Principal
from agentic_rag_platform.domain.tasks import (
    RetrieveAnswerResult,
    TaskResponse,
)
from agentic_rag_platform.jobs.worker import JobWorker
from agentic_rag_platform.storage.jobs import JobStore
from agentic_rag_platform.storage.request_metrics import (
    initialize_metrics_store,
    record_request,
)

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
    def __init__(self, behaviors):
        self.behaviors = list(behaviors)
        self.calls = []

    async def execute(self, request, principal=None):
        self.calls.append((request, principal))
        behavior = self.behaviors.pop(0) if self.behaviors else "ok"
        if behavior == "ok":
            return _success_response()
        if behavior == "task-error":
            raise TaskExecutionError("No indexed evidence.", 422)
        raise RuntimeError("boom")


class JobEventLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.db = root / "app.sqlite3"
        self.telemetry = root / "metrics.sqlite3"
        initialize_metrics_store(self.telemetry)
        self.store = JobStore(self.db)
        self.store.init_db()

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
            **kwargs,
        )

    def _enqueue(self, **kwargs):
        defaults = {
            "task_type": "retrieve_answer",
            "payload": dict(PAYLOAD),
            "tenant_id": "t1",
            "scopes": ["tasks:create"],
        }
        defaults.update(kwargs)
        job, _ = self.store.enqueue(**defaults)
        return job

    def _events(self, job):
        return [(e["event"], e["actor"]) for e in self.store.list_events(job.id, "t1")]

    async def test_success_lifecycle_sequence(self):
        registry = FakeRegistry(["ok"])
        job = self._enqueue()
        await self._worker(registry).run_once()
        self.assertEqual(
            self._events(job),
            [
                ("queued", "api"),
                ("claimed", "w1"),
                ("started", "w1"),
                ("step_passed", "w1"),
                ("succeeded", "w1"),
            ],
        )

    async def test_retry_then_success_lifecycle_sequence(self):
        registry = FakeRegistry(["boom", "ok"])
        job = self._enqueue(max_attempts=3)
        worker = self._worker(registry)
        await worker.run_once()
        await worker.run_once()
        self.assertEqual(
            [event for event, _ in self._events(job)],
            [
                "queued",
                "claimed",
                "started",
                "step_failed",
                "retry",
                "claimed",
                "started",
                "step_passed",
                "succeeded",
            ],
        )

    async def test_dead_letter_after_attempts_exhausted(self):
        registry = FakeRegistry(["boom", "boom"])
        job = self._enqueue(max_attempts=2)
        worker = self._worker(registry)
        await worker.run_once()
        await worker.run_once()

        record = self.store.get(job.id)
        self.assertEqual(record.status, "dead_lettered")
        events = [event for event, _ in self._events(job)]
        self.assertEqual(events[-2:], ["step_failed", "dead_lettered"])
        self.assertIn("dead_lettered", events)
        # Queryable exactly like other statuses.
        listed = self.store.list_jobs("t1", status="dead_lettered")
        self.assertEqual([row.id for row in listed], [job.id])

    async def test_budget_blocked_lifecycle_sequence(self):
        registry = FakeRegistry(["ok"])
        job = self._enqueue()
        worker = self._worker(registry, token_cap=10)
        record_request(
            "prior-usage",
            "POST",
            "/api/v1/tasks",
            200,
            1.0,
            path=self.telemetry,
            tenant_id="t1",
            tokens_in=20,
            tokens_out=5,
        )
        await worker.run_once()
        events = self._events(job)
        self.assertEqual(
            events,
            [("queued", "api"), ("claimed", "w1"), ("budget_blocked", "w1"), ("failed", "w1")],
        )
        self.assertEqual(registry.calls, [])

    async def test_events_endpoint_tenant_scoping(self):
        from agentic_rag_platform import api

        registry = FakeRegistry(["ok"])
        job = self._enqueue()
        await self._worker(registry).run_once()
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(job_store=self.store)))

        owner = Principal(
            user_id="u1",
            email="o@x.test",
            tenant_id="t1",
            tenant_slug="acme",
            roles=["owner"],
            scopes={"*"},
            auth_type="jwt",
        )
        events = api.list_task_job_events(job.id, request, owner)
        self.assertEqual(events[0].event, "queued")
        self.assertEqual(events[-1].event, "succeeded")

        outsider = Principal(
            user_id="u2",
            email="o@y.test",
            tenant_id="t2",
            tenant_slug="globex",
            roles=["owner"],
            scopes={"*"},
            auth_type="jwt",
        )
        with self.assertRaises(HTTPException) as caught:
            api.list_task_job_events(job.id, request, outsider)
        self.assertEqual(caught.exception.status_code, 404)


class JobEventPurgeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "app.sqlite3"
        self.store = JobStore(self.db)
        self.store.init_db()

    def tearDown(self):
        self._tmp.cleanup()

    def _completed(self, finished_days_ago):
        job, _ = self.store.enqueue(
            task_type="retrieve_answer", payload=dict(PAYLOAD), tenant_id="t1"
        )
        self.store.claim_one("w1", lease_seconds=60)
        self.store.complete(job.id, "w1", {"answer": "text"})
        finished = (datetime.now(timezone.utc) - timedelta(days=finished_days_ago)).isoformat()
        with closing(sqlite3.connect(self.db)) as conn:
            conn.execute("UPDATE jobs SET finished_at = ? WHERE id = ?", (finished, job.id))
            conn.commit()
        return job

    def test_events_purged_30_days_after_payload_window(self):
        old = self._completed(100)
        recent = self._completed(10)
        self.assertTrue(self.store.list_events(old.id, "t1"))

        scrubbed = self.store.purge_terminal_payloads(7)

        self.assertEqual(scrubbed, 2)
        self.assertEqual(self.store.get(old.id).payload, {})
        self.assertEqual(self.store.list_events(old.id, "t1"), [])
        self.assertTrue(self.store.list_events(recent.id, "t1"))


if __name__ == "__main__":
    unittest.main()
