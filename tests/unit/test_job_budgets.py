"""Per-job budgets & deadlines tests (Milestone 8 #3).

Covers resolve/check semantics, mid-pipeline exhaustion through the
shared budget context, worker expired-before-start failure, stake
preset defaults, and the execute_worker 429 mapping. Zero budgets
(unlimited) must leave behaviour unchanged.
"""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from pydantic import BaseModel

from agentic_rag_platform.application.workers import TaskExecutionError, execute_worker
from agentic_rag_platform.auth.store import AppDbStore
from agentic_rag_platform.domain.tasks import RetrieveAnswerResult, TaskResponse
from agentic_rag_platform.domain.workers import (
    BudgetExceededError,
    JobBudgetContext,
    WorkerKind,
    WorkerRegistry,
    WorkerSpec,
    reset_current_budget,
    resolve_job_budget,
    run_worker,
    set_current_budget,
)
from agentic_rag_platform.jobs.worker import JobWorker
from agentic_rag_platform.observability.tracing import (
    _llm_usage_var,
    record_llm_usage,
    reset_llm_usage,
    trace_span,
)
from agentic_rag_platform.stake_profile import preset_values
from agentic_rag_platform.storage.jobs import JobStore
from agentic_rag_platform.storage.request_metrics import initialize_metrics_store


class _In(BaseModel):
    query: str = "q"


class _Out(BaseModel):
    answer: str = "ok"


def _llm_spec(handler, **overrides):
    values = {
        "name": "dummy_llm",
        "version": "1.0.0",
        "kind": WorkerKind.LLM,
        "input_schema": _In,
        "output_schema": _Out,
        "handler": handler,
    }
    values.update(overrides)
    return WorkerSpec(**values)


def _recording_llm_handler(calls: list):
    async def handler(payload: _In) -> _Out:
        calls.append(payload)
        with trace_span("llm.fake") as span:
            record_llm_usage(
                span,
                SimpleNamespace(
                    usage_metadata={"input_tokens": 80, "output_tokens": 70},
                    response_metadata={},
                ),
                operation="fake",
            )
        return _Out()

    return handler


class BudgetContextTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._usage_token = reset_llm_usage()
        self._budget_token = None

    def tearDown(self):
        if self._budget_token is not None:
            reset_current_budget(self._budget_token)
        _llm_usage_var.reset(self._usage_token)

    def test_resolve_zero_is_unlimited(self):
        budget = resolve_job_budget(
            created_at=datetime.now(timezone.utc),
            deadline_seconds=0,
            token_budget=0,
            max_llm_calls=0,
        )
        self.assertIsNone(budget.deadline)
        self.assertIsNone(budget.token_budget)
        self.assertIsNone(budget.max_llm_calls)

    def test_resolve_deadline_from_created_at(self):
        created = datetime(2026, 12, 11, 0, 0, tzinfo=timezone.utc)
        budget = resolve_job_budget(created_at=created, deadline_seconds=60)
        self.assertEqual(budget.deadline, created + timedelta(seconds=60))

    def test_check_before_deadline_and_limits(self):
        spec = _llm_spec(_recording_llm_handler([]))
        budget = JobBudgetContext(deadline=datetime(2026, 1, 1, tzinfo=timezone.utc))
        with self.assertRaises(BudgetExceededError):
            budget.check_before(spec)

        budget = JobBudgetContext(token_budget=100, tokens_used=100)
        with self.assertRaises(BudgetExceededError):
            budget.check_before(spec)

        budget = JobBudgetContext(max_llm_calls=1, llm_calls_used=1)
        with self.assertRaises(BudgetExceededError):
            budget.check_before(spec)

        # Script workers ignore token/call limits but not the deadline.
        script_spec = WorkerSpec(
            name="s",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=_In,
            output_schema=_Out,
            handler=_recording_llm_handler([]),
        )
        JobBudgetContext(token_budget=0, tokens_used=999, max_llm_calls=0).check_before(script_spec)

    async def test_mid_pipeline_llm_call_budget_exhaustion(self):
        calls: list = []
        spec = _llm_spec(_recording_llm_handler(calls))
        budget = JobBudgetContext(max_llm_calls=1)
        self._budget_token = set_current_budget(budget)

        await run_worker(spec, _In())
        self.assertEqual(budget.llm_calls_used, 1)
        self.assertEqual(budget.tokens_used, 150)

        with self.assertRaises(BudgetExceededError):
            await run_worker(spec, _In())
        self.assertEqual(len(calls), 1)  # second execution never started

    async def test_execute_worker_maps_budget_exceeded_to_429(self):
        calls: list = []
        registry = WorkerRegistry()
        registry.register(_llm_spec(_recording_llm_handler(calls)))
        self._budget_token = set_current_budget(JobBudgetContext(token_budget=100))

        await execute_worker(registry, "dummy_llm", _In())
        with self.assertRaises(TaskExecutionError) as caught:
            await execute_worker(registry, "dummy_llm", _In())
        self.assertEqual(caught.exception.status_code, 429)
        self.assertEqual(len(calls), 1)

    def test_regulated_preset_budget_defaults(self):
        values = preset_values("regulated-enterprise")
        self.assertEqual(values["job_deadline_seconds"], 900)
        self.assertEqual(values["job_token_budget"], 200000)
        self.assertEqual(values["job_max_llm_calls"], 100)


class _FakeRegistry:
    def __init__(self):
        self.calls = []

    async def execute(self, request, principal=None):
        self.calls.append((request, principal))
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


class WorkerDeadlineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.db = root / "app.sqlite3"
        self.telemetry = root / "metrics.sqlite3"
        initialize_metrics_store(self.telemetry)
        auth_store = AppDbStore(self.db)
        auth_store.init_db()
        self.tenant_plain = auth_store.create_tenant("plain", "Plain")
        self.tenant_regulated = auth_store.create_tenant(
            "reg", "Regulated", stake_profile="regulated-enterprise"
        )
        self.store = JobStore(self.db)
        self.store.init_db()

    def tearDown(self):
        self._tmp.cleanup()

    def _worker(self, registry, **budgets):
        return JobWorker(
            self.store,
            registry,
            worker_id="w1",
            retry_base_seconds=0,
            lease_seconds=60,
            telemetry_path=self.telemetry,
            **budgets,
        )

    def _aged_job(self, tenant_id, age_seconds):
        job, _ = self.store.enqueue(
            task_type="retrieve_answer",
            payload={"task_type": "retrieve_answer", "query": "q"},
            tenant_id=tenant_id,
            scopes=["tasks:create"],
        )
        created = datetime.now(timezone.utc) - timedelta(seconds=age_seconds)
        with closing(sqlite3.connect(self.db)) as conn:
            conn.execute(
                "UPDATE jobs SET created_at = ? WHERE id = ?",
                (created.isoformat(), job.id),
            )
            conn.commit()
        return job

    async def test_expired_before_start_fails_terminally(self):
        registry = _FakeRegistry()
        job = self._aged_job(self.tenant_plain.id, age_seconds=120)
        worker = self._worker(registry, job_deadline_seconds=60)
        await worker.run_once()
        record = self.store.get(job.id)
        self.assertEqual(record.status, "failed")
        self.assertIn("deadline exceeded", record.error or "")
        self.assertEqual(registry.calls, [])

    async def test_stake_preset_deadline_applies_without_settings(self):
        registry = _FakeRegistry()
        # Regulated preset deadline is 900s; job aged 1000s is expired
        # even though deployment settings leave the deadline unset.
        job = self._aged_job(self.tenant_regulated.id, age_seconds=1000)
        worker = self._worker(registry, app_db_path=self.db)
        await worker.run_once()
        record = self.store.get(job.id)
        self.assertEqual(record.status, "failed")
        self.assertIn("deadline exceeded", record.error or "")
        self.assertEqual(registry.calls, [])

    async def test_unexpired_job_runs_normally_with_budget(self):
        registry = _FakeRegistry()
        job = self._aged_job(self.tenant_plain.id, age_seconds=5)
        worker = self._worker(registry, job_deadline_seconds=600, job_max_llm_calls=10)
        await worker.run_once()
        self.assertEqual(self.store.get(job.id).status, "succeeded")
        self.assertEqual(len(registry.calls), 1)


if __name__ == "__main__":
    unittest.main()
