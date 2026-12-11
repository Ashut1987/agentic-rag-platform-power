"""Scheduler tests (Milestone 8 #5): due/not-due, idempotent firing,
disabled schedules, skip-missed backfill, CAS advancement, and worker
poller integration with a fake clock.
"""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agentic_rag_platform.domain.tasks import RetrieveAnswerResult, TaskResponse
from agentic_rag_platform.jobs.worker import JobWorker
from agentic_rag_platform.storage.jobs import JobStore
from agentic_rag_platform.storage.request_metrics import initialize_metrics_store
from agentic_rag_platform.storage.schedules import ScheduleStore

NOW = datetime(2026, 12, 11, 10, 7, tzinfo=timezone.utc)
PAYLOAD = {"task_type": "retrieve_answer", "query": "q?"}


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


class ScheduleStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "app.sqlite3"
        self.schedules = ScheduleStore(self.db)
        self.schedules.init_db()
        self.jobs = JobStore(self.db)
        self.jobs.init_db()

    def tearDown(self):
        self._tmp.cleanup()

    def _create(self, name="nightly", cron="*/15 * * * *", **overrides):
        values = {
            "name": name,
            "cron_expr": cron,
            "task_type": "retrieve_answer",
            "payload": dict(PAYLOAD),
            "tenant_id": "t1",
            "tenant_slug": "acme",
            "now": NOW,
        }
        values.update(overrides)
        return self.schedules.create_schedule(**values)

    def test_create_computes_next_run_and_validates(self):
        record = self._create()
        self.assertEqual(record.next_run_at, "2026-12-11T10:15:00+00:00")
        self.assertTrue(record.enabled)
        with self.assertRaises(ValueError):
            self._create(name="bad", cron="not-a-cron-expression")
        with self.assertRaises(ValueError):
            self._create()  # duplicate name+tenant

    def test_due_and_not_due(self):
        self._create()
        self.assertEqual(self.schedules.due_schedules(NOW), [])
        due_at = NOW + timedelta(minutes=9)  # 10:16 > next 10:15
        self.assertEqual(len(self.schedules.due_schedules(due_at)), 1)

    def test_materialise_creates_job_once_and_advances(self):
        self._create()
        fire_time = NOW + timedelta(minutes=9)
        created = self.schedules.materialise_due(fire_time, self.jobs)
        self.assertEqual(len(created), 1)
        job = created[0]
        self.assertEqual(job.idempotency_key, "nightly:2026-12-11T10:15:00+00:00")
        self.assertEqual(job.tenant_id, "t1")
        self.assertEqual(job.scopes, ["tasks:create", "tasks:read"])

        schedule = self.schedules.get_schedule("nightly", "t1")
        self.assertEqual(schedule.last_job_id, job.id)
        self.assertEqual(schedule.next_run_at, "2026-12-11T10:30:00+00:00")
        # Second poll at the same instant: nothing due, no duplicate job.
        self.assertEqual(self.schedules.materialise_due(fire_time, self.jobs), [])
        self.assertEqual(len(self.jobs.list_jobs("t1")), 1)

    def test_forced_refire_replays_same_job_via_idempotency(self):
        record = self._create()
        first = self.schedules.materialise_due(NOW + timedelta(minutes=9), self.jobs)[0]
        # Simulate a poller that already fired but crashed before advancing:
        # force next_run_at back to the fired slot and poll again.
        with closing(sqlite3.connect(self.db)) as conn:
            conn.execute(
                "UPDATE scheduled_jobs SET next_run_at = ? WHERE id = ?",
                (record.next_run_at, record.id),
            )
            conn.commit()
        again = self.schedules.materialise_due(NOW + timedelta(minutes=9), self.jobs)
        self.assertEqual(again[0].id, first.id)
        self.assertEqual(len(self.jobs.list_jobs("t1")), 1)

    def test_disabled_schedule_never_fires(self):
        self._create(name="off", enabled=False)
        self.assertEqual(self.schedules.materialise_due(NOW + timedelta(days=1), self.jobs), [])

    def test_skip_missed_backfills_at_most_one(self):
        record = self._create(cron="0 * * * *")  # hourly, next 11:00
        # Pretend the poller was down: next_run is 3 hours in the past.
        stale = (NOW - timedelta(hours=3)).isoformat()
        with closing(sqlite3.connect(self.db)) as conn:
            conn.execute(
                "UPDATE scheduled_jobs SET next_run_at = ? WHERE id = ?", (stale, record.id)
            )
            conn.commit()
        created = self.schedules.materialise_due(NOW, self.jobs)
        self.assertEqual(len(created), 1)
        schedule = self.schedules.get_schedule("nightly", "t1")
        self.assertGreater(schedule.next_run_at, NOW.isoformat())
        self.assertEqual(len(self.jobs.list_jobs("t1")), 1)

    def test_mark_run_cas_rejects_stale_fire(self):
        record = self._create()
        stale = record.next_run_at
        self.assertTrue(
            self.schedules.mark_run(record.id, "job-1", stale, NOW + timedelta(minutes=9))
        )
        # Second advance attempt for the same fire loses the CAS.
        self.assertFalse(
            self.schedules.mark_run(record.id, "job-2", stale, NOW + timedelta(minutes=9))
        )


class SchedulerWorkerIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_materialises_and_executes_due_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "app.sqlite3"
            telemetry = Path(directory) / "metrics.sqlite3"
            initialize_metrics_store(telemetry)
            schedules = ScheduleStore(db)
            schedules.init_db()
            jobs = JobStore(db)
            jobs.init_db()
            record = schedules.create_schedule(
                name="nightly",
                cron_expr="*/15 * * * *",
                task_type="retrieve_answer",
                payload=dict(PAYLOAD),
                tenant_id="t1",
                tenant_slug="acme",
                now=datetime.now(timezone.utc) - timedelta(minutes=20),
            )
            registry = FakeRegistry()
            worker = JobWorker(
                jobs,
                registry,
                worker_id="w1",
                retry_base_seconds=0,
                lease_seconds=60,
                telemetry_path=telemetry,
                schedule_store=schedules,
            )
            await worker.run_once()

            self.assertEqual(len(registry.calls), 1)
            schedule = schedules.get_schedule("nightly", "t1")
            self.assertIsNotNone(schedule.last_job_id)
            self.assertEqual(jobs.get(schedule.last_job_id).status, "succeeded")
            self.assertEqual(record.name, "nightly")


if __name__ == "__main__":
    unittest.main()
