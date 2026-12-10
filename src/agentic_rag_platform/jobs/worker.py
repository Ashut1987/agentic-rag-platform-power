"""Durable job worker (Milestone 4d).

Polls the jobs table, claims work with a lease (heartbeat-extended while
running), executes through the same TaskWorkflowRegistry the API uses,
and records terminal state. Retryable failures requeue with exponential
backoff until max_attempts; cancellation is cooperative (checked before
execution and before recording success). Run as a separate process:

    agentic-rag-worker [--once] [--poll-interval 1.0] [--lease-seconds 300]
"""

import argparse
import asyncio
import logging
import time
import uuid
from contextlib import suppress
from typing import Any, Optional

from dotenv import load_dotenv

from ..application.workflows import (
    TaskExecutionError,
    TaskWorkflowRegistry,
    build_task_registry,
)
from ..auth.service import Principal
from ..config import load_settings
from ..domain.tasks import TaskRequest
from ..observability.tracing import _llm_usage_var, get_llm_usage, reset_llm_usage
from ..retrieval.graph import ProductionAgentGraph
from ..storage.jobs import JobRecord, JobStore
from ..storage.request_metrics import (
    check_tenant_token_budget,
    initialize_metrics_store,
    record_request,
)

load_dotenv()
logger = logging.getLogger(__name__)


class JobWorker:
    def __init__(
        self,
        store: JobStore,
        registry: TaskWorkflowRegistry,
        *,
        worker_id: Optional[str] = None,
        lease_seconds: float = 300,
        poll_interval_seconds: float = 1.0,
        retry_base_seconds: float = 2.0,
        payload_retention_days: int = 7,
        telemetry_path: Any = None,
        token_cap: int = 0,
    ) -> None:
        self.store = store
        self.registry = registry
        self.worker_id = worker_id or uuid.uuid4().hex
        self.lease_seconds = lease_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.retry_base_seconds = retry_base_seconds
        self.payload_retention_days = payload_retention_days
        self.telemetry_path = telemetry_path
        self.token_cap = token_cap
        self._last_purge_at = 0.0

    def _principal_for(self, job: JobRecord) -> Optional[Principal]:
        if not job.tenant_id:
            return None
        return Principal(
            user_id=job.user_id,
            email=job.email,
            tenant_id=job.tenant_id,
            tenant_slug=job.tenant_slug,
            roles=[],
            # Scopes recorded at enqueue time; "*" only for legacy rows
            # enqueued before scope persistence (empty list).
            scopes=set(job.scopes) if job.scopes else {"*"},
            auth_type="job",
        )

    async def _heartbeat_loop(self, job_id: str) -> None:
        interval = max(1.0, self.lease_seconds / 3)
        try:
            while True:
                await asyncio.sleep(interval)
                updated = await asyncio.to_thread(
                    self.store.heartbeat, job_id, self.worker_id, self.lease_seconds
                )
                if not updated:
                    return
        except asyncio.CancelledError:
            return

    async def run_once(self) -> bool:
        if time.monotonic() - self._last_purge_at > 3600:
            self._last_purge_at = time.monotonic()
            purged = await asyncio.to_thread(
                self.store.purge_terminal_payloads, self.payload_retention_days
            )
            if purged:
                logger.info("Purged payload/result from %d terminal jobs.", purged)
        await asyncio.to_thread(self.store.reap_expired_leases)
        job = await asyncio.to_thread(self.store.claim_one, self.worker_id, self.lease_seconds)
        if job is None:
            return False

        if job.cancel_requested:
            await asyncio.to_thread(self.store.complete, job.id, self.worker_id, {})
            logger.info("Job %s cancelled before execution.", job.id)
            return True

        heartbeat = asyncio.create_task(self._heartbeat_loop(job.id))
        usage_token = reset_llm_usage()
        started_at = time.perf_counter()
        status_code = 200
        response = None
        try:
            from pydantic import TypeAdapter

            request = TypeAdapter(TaskRequest).validate_python(job.payload)
            if self.token_cap > 0 and job.tenant_id:
                budget = await asyncio.to_thread(
                    check_tenant_token_budget, job.tenant_id, self.token_cap, self.telemetry_path
                )
                if not budget["allowed"]:
                    raise TaskExecutionError(
                        "Daily token budget exceeded for this tenant.", status_code=429
                    )
            response = await self.registry.execute(request, principal=self._principal_for(job))
            result = response.model_dump(mode="json")
            await asyncio.to_thread(self.store.complete, job.id, self.worker_id, result)
            logger.info("Job %s succeeded (attempt %d).", job.id, job.attempts)
        except TaskExecutionError as error:
            status_code = error.status_code
            # Deterministic task failures (validation/evidence) are not
            # retried: requeueing would repeat the same outcome.
            terminal_error = f"TaskExecutionError({error.status_code}): {error}"
            logger.warning("Job %s terminal task failure: %s", job.id, terminal_error)
            await asyncio.to_thread(
                self.store.fail,
                job.id,
                self.worker_id,
                terminal_error,
                force_terminal=True,
            )
        except Exception as error:  # noqa: BLE001 - worker must survive job failures
            status_code = 500
            delay = min(self.retry_base_seconds * (2 ** max(0, job.attempts - 1)), 60.0)
            logger.warning(
                "Job %s failed (%s); retry in %.0fs.", job.id, type(error).__name__, delay
            )
            await asyncio.to_thread(
                self.store.fail,
                job.id,
                self.worker_id,
                f"{type(error).__name__}: {error}",
                retry_delay_seconds=delay,
            )
        finally:
            heartbeat.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat
            usage = get_llm_usage()
            try:
                await asyncio.to_thread(
                    record_request,
                    job.id,
                    "JOB",
                    "/api/v1/tasks",
                    status_code,
                    (time.perf_counter() - started_at) * 1000,
                    getattr(response, "retrieved_chunk_count", None),
                    len(response.sources) if response is not None else None,
                    getattr(response, "critic_passed", None),
                    job.task_type,
                    self.telemetry_path,
                    tenant_id=job.tenant_id,
                    tokens_in=usage["input_tokens"] or None,
                    tokens_out=usage["output_tokens"] or None,
                )
            except Exception as telemetry_error:  # noqa: BLE001 - never fail a job on telemetry
                logger.warning(
                    "Job telemetry recording failed (%s).", type(telemetry_error).__name__
                )
            _llm_usage_var.reset(usage_token)
        return True

    async def run_forever(self) -> None:
        logger.info("Job worker %s started.", self.worker_id)
        while True:
            did_work = await self.run_once()
            if not did_work:
                await asyncio.sleep(self.poll_interval_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the durable task job worker.")
    parser.add_argument("--once", action="store_true", help="Process at most one job and exit")
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--lease-seconds", type=float, default=300)
    parser.add_argument("--worker-id", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = load_settings()
    graph = ProductionAgentGraph(settings)
    initialize_metrics_store(settings.telemetry_db_file)
    registry = build_task_registry(graph, graph.build_graph(), graph.build_retrieval_graph())
    store = JobStore(settings.app_db_file)
    store.init_db()
    worker = JobWorker(
        store,
        registry,
        worker_id=args.worker_id,
        lease_seconds=args.lease_seconds,
        poll_interval_seconds=args.poll_interval,
        payload_retention_days=getattr(settings, "job_payload_retention_days", 7),
        telemetry_path=settings.telemetry_db_file,
        token_cap=getattr(settings, "tenant_daily_token_cap", 0),
    )
    if args.once:
        asyncio.run(worker.run_once())
    else:
        asyncio.run(worker.run_forever())


if __name__ == "__main__":
    main()
