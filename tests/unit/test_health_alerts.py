"""Health alert hooks tests (Milestone 8 #6): detector purity with fake
clocks, webhook emission (metadata only, failures never block), and
worker-loop integration for stall/spike/zero-output detection.
"""

import json
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from agentic_rag_platform.domain.tasks import RetrieveAnswerResult, TaskResponse
from agentic_rag_platform.jobs import worker as worker_module
from agentic_rag_platform.jobs.health import (
    emit_alert,
    is_zero_output,
    lease_spike_alert,
    stall_alerts,
    zero_output_alert,
)
from agentic_rag_platform.jobs.worker import JobWorker
from agentic_rag_platform.storage.jobs import JobStore
from agentic_rag_platform.storage.request_metrics import initialize_metrics_store
from agentic_rag_platform.storage.schedules import ScheduleStore

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
PAYLOAD = {"task_type": "retrieve_answer", "query": "q?"}


class DetectorTests(unittest.TestCase):
    def test_lease_spike_threshold(self):
        self.assertIsNone(lease_spike_alert(0, 5, now=NOW))
        self.assertIsNone(lease_spike_alert(4, 5, now=NOW))
        alert = lease_spike_alert(5, 5, now=NOW)
        self.assertEqual(alert.kind, "lease_reclaim_spike")
        self.assertEqual(alert.detail, {"reclaimed": 5, "threshold": 5})
        self.assertIsNone(lease_spike_alert(99, 0, now=NOW))  # threshold 0 disables

    def test_stall_alerts_map_rows(self):
        rows = [
            {"job_id": "j1", "tenant_id": "t1", "lease_expires_at": "2026-12-11T11:00:00+00:00"},
            {"job_id": "j2", "tenant_id": "t1", "lease_expires_at": "2026-12-11T11:30:00+00:00"},
        ]
        alerts = stall_alerts(rows, now=NOW)
        self.assertEqual([a.job_id for a in alerts], ["j1", "j2"])
        self.assertTrue(all(a.kind == "stall" for a in alerts))

    def test_zero_output_matrix(self):
        self.assertTrue(is_zero_output(None))
        self.assertTrue(is_zero_output({}))
        self.assertTrue(is_zero_output({"result": {"answer": ""}}))
        self.assertTrue(is_zero_output({"result": {"answer": "   "}}))
        self.assertFalse(is_zero_output({"result": {"answer": "ok"}}))
        self.assertFalse(is_zero_output({"result": {"summary": "s", "comparisons": []}}))

    def test_zero_output_alert_requires_flag(self):
        schedule = SimpleNamespace(name="nightly", expect_output=False)
        self.assertIsNone(zero_output_alert(schedule, "j1", {}, now=NOW))
        schedule.expect_output = True
        alert = zero_output_alert(schedule, "j1", {"result": {"answer": ""}}, now=NOW)
        self.assertEqual(alert.kind, "zero_output")
        self.assertEqual(alert.schedule_name, "nightly")
        self.assertIsNone(zero_output_alert(schedule, "j1", {"result": {"answer": "x"}}, now=NOW))


class WebhookEmissionTests(unittest.TestCase):
    def test_webhook_receives_metadata_only(self):
        received = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            alert = lease_spike_alert(7, 5, now=NOW)
            emit_alert(alert, f"http://127.0.0.1:{server.server_address[1]}/hook")
        finally:
            server.shutdown()
        self.assertEqual(received["kind"], "lease_reclaim_spike")
        self.assertEqual(received["detail"], {"reclaimed": 7, "threshold": 5})
        self.assertIsNone(received["job_id"])

    def test_webhook_failure_never_raises(self):
        alert = lease_spike_alert(7, 5, now=NOW)
        emit_alert(alert, "http://127.0.0.1:9/hook")  # closed port: refused
        emit_alert(alert, "")  # log-only path


class _FakeRegistry:
    def __init__(self, answer="ok"):
        self.answer = answer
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
            result=RetrieveAnswerResult(task_type="retrieve_answer", answer=self.answer),
        )


class WorkerAlertIntegrationTests(unittest.IsolatedAsyncioTestCase):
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
        self.alerts = []
        self._orig_emit = worker_module.emit_alert
        worker_module.emit_alert = lambda alert, url="": self.alerts.append(alert)

    def tearDown(self):
        worker_module.emit_alert = self._orig_emit
        self._tmp.cleanup()

    def _worker(self, registry, **kwargs):
        return JobWorker(
            self.store,
            registry,
            worker_id="w1",
            retry_base_seconds=0,
            lease_seconds=60,
            telemetry_path=self.telemetry,
            lease_spike_threshold=1,
            stall_after_seconds=60,
            **kwargs,
        )

    async def test_stall_and_spike_detected_before_reap(self):
        job, _ = self.store.enqueue(
            task_type="retrieve_answer",
            payload=dict(PAYLOAD),
            tenant_id="t1",
            scopes=["tasks:create"],
            max_attempts=3,
        )
        self.store.claim_one("w-other", lease_seconds=-1)
        expired = (datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat()
        with closing(sqlite3.connect(self.db)) as conn:
            conn.execute("UPDATE jobs SET lease_expires_at = ? WHERE id = ?", (expired, job.id))
            conn.commit()

        await self._worker(_FakeRegistry()).run_once()

        kinds = [a.kind for a in self.alerts]
        self.assertEqual(kinds[:2], ["stall", "lease_reclaim_spike"])
        self.assertEqual(self.alerts[0].job_id, job.id)

    async def test_zero_output_scheduled_run_alerts(self):
        self.schedules.create_schedule(
            name="nightly",
            cron_expr="*/15 * * * *",
            task_type="retrieve_answer",
            payload=dict(PAYLOAD),
            tenant_id="t1",
            tenant_slug="acme",
            expect_output=True,
            now=datetime.now(timezone.utc) - timedelta(minutes=20),
        )
        worker = self._worker(_FakeRegistry(answer=""), schedule_store=self.schedules)
        await worker.run_once()

        zero = [a for a in self.alerts if a.kind == "zero_output"]
        self.assertEqual(len(zero), 1)
        self.assertEqual(zero[0].schedule_name, "nightly")


if __name__ == "__main__":
    unittest.main()
