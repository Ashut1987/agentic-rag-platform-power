import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agentic_rag_platform.application.workflows import TaskExecutionError
from agentic_rag_platform.domain.tasks import (
    RetrieveAnswerResult,
    RetrieveAnswerTask,
    TaskResponse,
)
from agentic_rag_platform.jobs.worker import JobWorker
from agentic_rag_platform.storage.jobs import JobStore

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
        if behavior == "ok-usage":
            from types import SimpleNamespace

            from agentic_rag_platform.observability.tracing import (
                record_llm_usage,
                trace_span,
            )

            with trace_span("llm.fake") as span:
                record_llm_usage(
                    span,
                    SimpleNamespace(
                        usage_metadata={
                            "input_tokens": 10,
                            "output_tokens": 5,
                            "total_tokens": 15,
                        },
                        response_metadata={},
                    ),
                    operation="fake",
                )
            return _success_response()
        if behavior == "ok":
            return _success_response()
        if behavior == "task-error":
            raise TaskExecutionError("No indexed evidence.", 422)
        raise RuntimeError("boom")


class JobStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = JobStore(Path(self._tmp.name) / "app.sqlite3")
        self.store.init_db()

    def tearDown(self):
        self._tmp.cleanup()

    def _enqueue(self, **kwargs):
        defaults = {"task_type": "retrieve_answer", "payload": dict(PAYLOAD)}
        defaults.update(kwargs)
        return self.store.enqueue(**defaults)

    def test_idempotency_key_dedupes_per_tenant(self):
        first, created1 = self._enqueue(tenant_id="t1", idempotency_key="k1")
        second, created2 = self._enqueue(tenant_id="t1", idempotency_key="k1")
        other_tenant, created3 = self._enqueue(tenant_id="t2", idempotency_key="k1")

        self.assertTrue(created1)
        self.assertFalse(created2)
        self.assertEqual(first.id, second.id)
        self.assertTrue(created3)
        self.assertNotEqual(first.id, other_tenant.id)

    def test_claim_is_exclusive_and_heartbeat_checks_worker(self):
        job, _ = self._enqueue()

        claimed = self.store.claim_one("w1", lease_seconds=60)
        self.assertEqual(claimed.id, job.id)
        self.assertEqual(claimed.attempts, 1)
        self.assertIsNone(self.store.claim_one("w2", lease_seconds=60))

        self.assertFalse(self.store.heartbeat(job.id, "w2", 60))
        self.assertTrue(self.store.heartbeat(job.id, "w1", 60))

    def test_expired_lease_requeues_until_max_attempts(self):
        job, _ = self._enqueue(max_attempts=2)
        claimed = self.store.claim_one("w1", lease_seconds=-1)
        self.assertEqual(claimed.id, job.id)

        self.assertEqual(self.store.reap_expired_leases(), 1)
        record = self.store.get(job.id)
        self.assertEqual(record.status, "queued")

        second = self.store.claim_one("w1", lease_seconds=-1)
        self.assertEqual(second.attempts, 2)
        self.assertEqual(self.store.reap_expired_leases(), 1)
        # Exhausted lease attempts dead-letter (Milestone 8 #4), distinct
        # from deterministic `failed`.
        self.assertEqual(self.store.get(job.id).status, "dead_lettered")

    def test_fail_requeues_then_exhausts(self):
        job, _ = self._enqueue(max_attempts=2)
        self.store.claim_one("w1")
        failed = self.store.fail(job.id, "w1", "boom", retry_delay_seconds=0)
        self.assertEqual(failed.status, "queued")

        self.store.claim_one("w1")
        failed = self.store.fail(job.id, "w1", "boom again", retry_delay_seconds=0)
        self.assertEqual(failed.status, "dead_lettered")
        self.assertEqual(failed.error, "boom again")

    def test_cancel_running_job_discards_result_on_complete(self):
        job, _ = self._enqueue()
        self.store.claim_one("w1")

        cancelled = self.store.request_cancel(job.id)
        self.assertTrue(cancelled.cancel_requested)
        self.assertEqual(cancelled.status, "running")

        completed = self.store.complete(job.id, "w1", {"answer": "ok"})
        self.assertEqual(completed.status, "cancelled")
        self.assertIsNone(completed.result)

    def test_purge_terminal_payloads_scrubs_old_terminal_only(self):
        job, _ = self._enqueue()
        self.store.claim_one("w1")
        self.store.complete(job.id, "w1", {"answer": "secret answer"})
        queued, _ = self._enqueue()

        future = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()
        purged = self.store.purge_terminal_payloads(7, now_iso=future)

        self.assertEqual(purged, 1)
        record = self.store.get(job.id)
        self.assertEqual(record.status, "succeeded")
        self.assertEqual(record.payload, {})
        self.assertIsNone(record.result)
        self.assertEqual(self.store.get(queued.id).payload["task_type"], "retrieve_answer")
        self.assertEqual(self.store.purge_terminal_payloads(7, now_iso=future), 0)

    def test_tenant_scoped_get_and_list(self):
        job_a, _ = self._enqueue(tenant_id="t1", tenant_slug="acme")
        job_b, _ = self._enqueue(tenant_id="t2", tenant_slug="globex")

        self.assertIsNone(self.store.get(job_b.id, tenant_id="t1"))
        listed = self.store.list_jobs(tenant_id="t1")
        self.assertEqual([job.id for job in listed], [job_a.id])


class JobWorkerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = JobStore(Path(self._tmp.name) / "app.sqlite3")
        self.store.init_db()

    def tearDown(self):
        self._tmp.cleanup()

    def _worker(self, registry):
        from agentic_rag_platform.storage.request_metrics import initialize_metrics_store

        telemetry_path = Path(self._tmp.name) / "metrics.sqlite3"
        initialize_metrics_store(telemetry_path)
        self.telemetry_path = telemetry_path
        return JobWorker(
            self.store,
            registry,
            worker_id="w1",
            retry_base_seconds=0,
            lease_seconds=60,
            telemetry_path=telemetry_path,
        )

    async def test_worker_completes_job(self):
        registry = FakeRegistry(["ok"])
        job, _ = self.store.enqueue(task_type="retrieve_answer", payload=dict(PAYLOAD))
        worker = self._worker(registry)

        self.assertTrue(await worker.run_once())

        record = self.store.get(job.id)
        self.assertEqual(record.status, "succeeded")
        self.assertEqual(record.result["result"]["answer"], "ok")
        self.assertEqual(len(registry.calls), 1)
        self.assertIsInstance(registry.calls[0][0], RetrieveAnswerTask)

    async def test_legacy_tenant_job_without_scopes_fails_closed(self):
        # Milestone 11 #8: tenant rows enqueued before scope persistence
        # (empty scopes) must be denied deterministically — handler
        # never called, no inferred wildcard authority.
        registry = FakeRegistry(["ok"])
        job, _ = self.store.enqueue(
            task_type="retrieve_answer",
            payload=dict(PAYLOAD),
            tenant_id="t1",
            tenant_slug="acme",
        )
        worker = self._worker(registry)

        self.assertTrue(await worker.run_once())

        record = self.store.get(job.id)
        self.assertEqual(record.status, "failed")
        self.assertEqual(registry.calls, [])
        self.assertIn("403", record.error or "")
        self.assertIn("no recorded scopes", record.error or "")

    async def test_modern_tenant_job_with_scopes_still_executes(self):
        registry = FakeRegistry(["ok"])
        job, _ = self.store.enqueue(
            task_type="retrieve_answer",
            payload=dict(PAYLOAD),
            tenant_id="t1",
            tenant_slug="acme",
            scopes=["tasks:create"],
        )
        worker = self._worker(registry)

        self.assertTrue(await worker.run_once())

        record = self.store.get(job.id)
        self.assertEqual(record.status, "succeeded")
        self.assertEqual(len(registry.calls), 1)
        principal = registry.calls[0][1]
        self.assertEqual(principal.scopes, {"tasks:create"})

    async def test_worker_records_token_telemetry(self):
        from agentic_rag_platform.storage.request_metrics import read_dashboard_metrics

        registry = FakeRegistry(["ok-usage"])
        job, _ = self.store.enqueue(task_type="retrieve_answer", payload=dict(PAYLOAD))
        worker = self._worker(registry)

        await worker.run_once()

        dashboard = read_dashboard_metrics(path=self.telemetry_path)
        self.assertEqual(dashboard["summary"]["total_requests"], 1)
        self.assertEqual(dashboard["summary"]["total_tokens_in"], 10)
        self.assertEqual(dashboard["summary"]["total_tokens_out"], 5)
        self.assertEqual(dashboard["summary"]["avg_tokens_per_request"], 15.0)

    async def test_worker_blocks_job_when_tenant_token_cap_exceeded(self):
        from agentic_rag_platform.storage.request_metrics import record_request

        registry = FakeRegistry(["ok"])
        job, _ = self.store.enqueue(
            task_type="retrieve_answer", payload=dict(PAYLOAD), tenant_id="t1"
        )
        worker = self._worker(registry)
        worker.token_cap = 10
        record_request(
            "prior-usage",
            "POST",
            "/api/v1/tasks",
            200,
            1.0,
            path=self.telemetry_path,
            tenant_id="t1",
            tokens_in=20,
            tokens_out=5,
        )

        await worker.run_once()

        self.assertEqual(registry.calls, [])
        record = self.store.get(job.id)
        self.assertEqual(record.status, "failed")
        self.assertIn("token budget", (record.error or "").lower())

    async def test_worker_retries_transient_failure_then_succeeds(self):
        registry = FakeRegistry(["boom", "ok"])
        job, _ = self.store.enqueue(
            task_type="retrieve_answer", payload=dict(PAYLOAD), max_attempts=3
        )
        worker = self._worker(registry)

        await worker.run_once()
        self.assertEqual(self.store.get(job.id).status, "queued")

        await worker.run_once()
        record = self.store.get(job.id)
        self.assertEqual(record.status, "succeeded")
        self.assertEqual(record.attempts, 2)

    async def test_worker_task_error_is_terminal_without_retry(self):
        registry = FakeRegistry(["task-error", "ok"])
        job, _ = self.store.enqueue(
            task_type="retrieve_answer", payload=dict(PAYLOAD), max_attempts=3
        )
        worker = self._worker(registry)

        await worker.run_once()

        record = self.store.get(job.id)
        self.assertEqual(record.status, "failed")
        self.assertIn("422", record.error)
        self.assertEqual(len(registry.calls), 1)

    async def test_cancelled_job_never_executes(self):
        registry = FakeRegistry(["ok"])
        job, _ = self.store.enqueue(task_type="retrieve_answer", payload=dict(PAYLOAD))
        self.store.request_cancel(job.id)
        worker = self._worker(registry)

        self.assertFalse(await worker.run_once())
        self.assertEqual(registry.calls, [])
        self.assertEqual(self.store.get(job.id).status, "cancelled")


if __name__ == "__main__":
    unittest.main()
