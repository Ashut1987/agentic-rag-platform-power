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
import sys
import time
import uuid
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional

from dotenv import load_dotenv

from ..application.workers import IntakeGuardInput, execute_worker, register_intake_guard
from ..application.workflows import (
    TaskExecutionError,
    TaskWorkflowRegistry,
    _chunks,
    _citations,
    _response,
    build_task_registry,
)
from ..auth.service import Principal
from ..auth.store import AppDbStore
from ..config import load_settings
from ..domain.tasks import RetrieveAnswerResult, TaskRequest, TaskResponse
from ..domain.workers import (
    WorkerRegistry,
    reset_current_budget,
    resolve_job_budget,
    set_current_budget,
)
from ..observability.tracing import _llm_usage_var, get_llm_usage, reset_llm_usage
from ..retrieval.graph import GraphState, ProductionAgentGraph, _trace_node
from ..retrieval.pipeline import (
    PipelineRegistry,
    compile_pipeline,
    default_answer_pipeline,
    default_predicates,
    default_retrieval_pipeline,
)
from ..stake_profile import PRESET_NAMES, preset_values
from ..storage.jobs import JobRecord, JobStore
from ..storage.request_metrics import (
    check_tenant_token_budget,
    initialize_metrics_store,
    record_request,
)
from ..storage.schedules import ScheduleStore
from .dispatcher import TASK_DEFAULT_PIPELINES, Dispatcher, DispatcherError, RouteDecision
from .health import AlertEvent, emit_alert, lease_spike_alert, stall_alerts, zero_output_alert

load_dotenv()
logger = logging.getLogger(__name__)


def _build_route_executor(graph: Any, pipeline_registry: PipelineRegistry, workflow_registry: Any):
    """Route executor for stake-based dispatch (Milestone 8 #2).

    Only `retrieve_answer` has a full compiled pipeline today: a
    non-default routed pipeline for it is compiled and executed here;
    every other decision (defaults, other task types) returns None to
    fall through to the normal workflow handler, behaviour-identical.
    """

    async def executor(decision: RouteDecision, request: TaskRequest, principal: Any):
        if request.task_type != "retrieve_answer":
            return None
        if (decision.pipeline_name, decision.pipeline_version) == TASK_DEFAULT_PIPELINES[
            request.task_type
        ]:
            return None
        try:
            spec = pipeline_registry.resolve(decision.pipeline_name, decision.pipeline_version)
            compiled = compile_pipeline(
                spec,
                graph.worker_registry,
                default_predicates(graph),
                state_schema=GraphState,
                node_wrapper=lambda name, fn: _trace_node(name, fn, graph),
            )
        except Exception as error:  # noqa: BLE001 - routing failures are deterministic
            raise TaskExecutionError(
                f"Pipeline routing failed: {error}", status_code=422
            ) from error
        state = await compiled.ainvoke(
            {
                "query": request.query,
                "document_type": request.document_type,
                "source": request.source,
                "loop_count": 0,
                **(
                    {"tenant_id": principal.tenant_id, "tenant_slug": principal.tenant_slug}
                    if principal is not None and principal.tenant_id
                    else {}
                ),
            }
        )
        chunks = [] if state.get("rejected") else _chunks(state)
        warnings: list[str] = []
        if state.get("critic_malformed"):
            warnings.append(
                "Critic output was malformed; answer returned without critic verification."
            )
        return _response(
            request,
            RetrieveAnswerResult(task_type="retrieve_answer", answer=state["generation"]),
            _citations(chunks),
            warnings=warnings,
            retrieved_chunk_count=len(_chunks(state)),
            critic_passed=(
                None if state.get("critic_malformed") else not bool(state.get("rejected"))
            ),
            worker_registry=getattr(workflow_registry, "worker_registry", None),
        )

    return executor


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
        app_db_path: Any = None,
        intake_registry: Optional[WorkerRegistry] = None,
        schedule_store: Optional[ScheduleStore] = None,
        alert_webhook_url: str = "",
        lease_spike_threshold: int = 5,
        stall_after_seconds: int = 60,
        job_deadline_seconds: int = 0,
        job_token_budget: int = 0,
        job_max_llm_calls: int = 0,
        dispatcher: Optional[Dispatcher] = None,
        route_executor: Optional[
            Callable[
                [RouteDecision, TaskRequest, Optional[Principal]], Awaitable[Optional[TaskResponse]]
            ]
        ] = None,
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
        self.app_db_path = app_db_path
        self.intake_registry = intake_registry
        self.schedule_store = schedule_store
        self.alert_webhook_url = alert_webhook_url
        self.lease_spike_threshold = lease_spike_threshold
        self.stall_after_seconds = stall_after_seconds
        self.job_deadline_seconds = job_deadline_seconds
        self.job_token_budget = job_token_budget
        self.job_max_llm_calls = job_max_llm_calls
        self.dispatcher = dispatcher
        self.route_executor = route_executor
        self._last_purge_at = 0.0

    def _stake_for(self, job: JobRecord) -> Optional[str]:
        """Persisted stake preset for the job's tenant (None = unset).

        Lookup failures (missing app DB/tenant row) fall back to None
        (task-default routing); *unknown* persisted values fail closed
        in Dispatcher.resolve, not here.
        """
        if not job.tenant_id or not self.app_db_path:
            return None
        try:
            tenant = AppDbStore(self.app_db_path).get_tenant_by_id(job.tenant_id)
        except Exception as error:  # noqa: BLE001 - routing falls back to defaults
            logger.warning(
                "Tenant stake lookup failed (%s); using task default.", type(error).__name__
            )
            return None
        return tenant.stake_profile if tenant else None

    def _preset_budget_values(self, stake: Optional[str]) -> dict:
        if stake is not None and stake in PRESET_NAMES:
            return preset_values(stake)
        return {}

    def _budget_configured(self, stake: Optional[str] = None) -> bool:
        if self.job_deadline_seconds or self.job_token_budget or self.job_max_llm_calls:
            return True
        preset = self._preset_budget_values(stake)
        return any(
            preset.get(key)
            for key in ("job_deadline_seconds", "job_token_budget", "job_max_llm_calls")
        )

    async def _emit_alert(self, alert: Optional[AlertEvent]) -> None:
        if alert is None:
            return
        with suppress(Exception):
            await asyncio.to_thread(emit_alert, alert, self.alert_webhook_url)

    async def _record_event(self, job: JobRecord, event: str, detail: dict) -> None:
        # Audit writes must never mask the job's own terminal transition.
        with suppress(Exception):
            await asyncio.to_thread(
                self.store.record_event, job.id, job.tenant_id, event, self.worker_id, detail
            )

    def _budget_for(self, job: JobRecord, stake: Optional[str]):
        preset = self._preset_budget_values(stake)
        try:
            created_at = datetime.fromisoformat(job.created_at) if job.created_at else None
        except ValueError:
            created_at = None
        return resolve_job_budget(
            created_at=created_at,
            deadline_seconds=preset.get("job_deadline_seconds") or self.job_deadline_seconds,
            token_budget=preset.get("job_token_budget") or self.job_token_budget,
            max_llm_calls=preset.get("job_max_llm_calls") or self.job_max_llm_calls,
        )

    def _principal_for(self, job: JobRecord) -> Optional[Principal]:
        if not job.tenant_id:
            return None
        return Principal(
            user_id=job.user_id,
            email=job.email,
            tenant_id=job.tenant_id,
            tenant_slug=job.tenant_slug,
            roles=[],
            # Scopes recorded at enqueue time, exactly as persisted.
            # Empty stays empty (Milestone 11 #8): legacy rows enqueued
            # before scope persistence are denied at the worker gate in
            # run_once instead of executing with an inferred wildcard.
            scopes=set(job.scopes),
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
        now_dt = datetime.now(timezone.utc)
        if self.stall_after_seconds >= 0:
            stall_cutoff = (now_dt - timedelta(seconds=self.stall_after_seconds)).isoformat()
            stalled = await asyncio.to_thread(self.store.list_stalled_running, stall_cutoff)
            for stall_alert in stall_alerts(stalled, now=now_dt):
                await self._emit_alert(stall_alert)
        reclaimed = await asyncio.to_thread(self.store.reap_expired_leases)
        await self._emit_alert(lease_spike_alert(reclaimed, self.lease_spike_threshold, now=now_dt))
        if self.schedule_store is not None:
            try:
                materialised = await asyncio.to_thread(
                    self.schedule_store.materialise_due,
                    datetime.now(timezone.utc),
                    self.store,
                )
                if materialised:
                    logger.info("Materialised %d scheduled job(s).", len(materialised))
            except Exception as error:  # noqa: BLE001 - poller must not stop claiming
                logger.warning("Schedule materialisation failed (%s).", type(error).__name__)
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
        budget_token = None
        try:
            from pydantic import TypeAdapter

            if self.intake_registry is not None:
                # Intake guard (M9 #1): stored payloads (incl. scheduler
                # templates that bypass API validation) fail deterministically
                # here instead of retrying into dead-letter. Tenant-required
                # enforcement stays at the API principal layer, hence False.
                guarded = await execute_worker(
                    self.intake_registry,
                    "intake_guard",
                    IntakeGuardInput(payload=job.payload, tenant_id=job.tenant_id),
                )
                request = TypeAdapter(TaskRequest).validate_python(guarded.payload)
            else:
                request = TypeAdapter(TaskRequest).validate_python(job.payload)
            if self.token_cap > 0 and job.tenant_id:
                cap_check = await asyncio.to_thread(
                    check_tenant_token_budget, job.tenant_id, self.token_cap, self.telemetry_path
                )
                if not cap_check["allowed"]:
                    raise TaskExecutionError(
                        "Daily token budget exceeded for this tenant.", status_code=429
                    )
            principal = self._principal_for(job)
            if job.tenant_id and not job.scopes:
                # Fail closed (Milestone 11 #8): a tenant job with no
                # recorded scopes predates scope persistence. Never
                # backfill authority; the submitter must resubmit
                # through the scoped API path. Deterministic/terminal.
                raise TaskExecutionError(
                    "Legacy job has no recorded scopes (enqueued before scope "
                    "persistence); refusing to execute with inferred authority. "
                    "Resubmit the task.",
                    status_code=403,
                )
            response = None
            stake = None
            if (
                self.dispatcher is not None
                or self._budget_configured()
                or self.app_db_path is not None
            ):
                stake = await asyncio.to_thread(self._stake_for, job)
            decision = None
            if self.dispatcher is not None:
                try:
                    decision = self.dispatcher.resolve(request.task_type, stake)
                except DispatcherError as error:
                    raise TaskExecutionError(str(error), status_code=422) from error
            if self._budget_configured(stake):
                budget = self._budget_for(job, stake)
                if budget.deadline is not None and datetime.now(timezone.utc) > budget.deadline:
                    raise TaskExecutionError(
                        "Job deadline exceeded before execution.", status_code=429
                    )
                budget_token = set_current_budget(budget)
            await self._record_event(
                job, "started", {"attempt": job.attempts, "task_type": job.task_type}
            )
            if decision is not None and self.route_executor is not None:
                response = await self.route_executor(decision, request, principal)
            if response is None:
                response = await self.registry.execute(request, principal=principal)
            await self._record_event(job, "step_passed", {"attempt": job.attempts})
            result = response.model_dump(mode="json")
            if self.schedule_store is not None:
                schedule = await asyncio.to_thread(
                    self.schedule_store.get_schedule_by_last_job_id, job.id
                )
                await self._emit_alert(
                    zero_output_alert(schedule, job.id, result, now=datetime.now(timezone.utc))
                )
            await asyncio.to_thread(self.store.complete, job.id, self.worker_id, result)
            logger.info("Job %s succeeded (attempt %d).", job.id, job.attempts)
        except TaskExecutionError as error:
            status_code = error.status_code
            event_name = "budget_blocked" if error.status_code == 429 else "step_failed"
            event_detail = (
                {"reason": str(error)[:160]}
                if event_name == "budget_blocked"
                else {"error_type": type(error).__name__, "status_code": error.status_code}
            )
            await self._record_event(job, event_name, event_detail)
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
            await self._record_event(
                job,
                "step_failed",
                {"error_type": type(error).__name__, "attempt": job.attempts},
            )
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
            if budget_token is not None:
                reset_current_budget(budget_token)
        return True

    async def run_forever(self) -> None:
        logger.info("Job worker %s started.", self.worker_id)
        while True:
            did_work = await self.run_once()
            if not did_work:
                await asyncio.sleep(self.poll_interval_seconds)


def _schedules_cli(args: argparse.Namespace, settings: Any) -> None:
    """`agentic-rag-worker schedules list|add|remove` (Milestone 8 #5).

    Admin surface is CLI-only in M8 (no new HTTP). Payload templates
    are operator-supplied JSON and must be secret-free by construction.
    """
    import json as _json

    store = ScheduleStore(settings.app_db_file)
    store.init_db()
    if args.schedules_action == "list":
        for record in store.list_schedules():
            print(
                f"{record.name} tenant={record.tenant_slug or '-'} cron={record.cron_expr!r} "
                f"task={record.task_type} enabled={record.enabled} "
                f"next={record.next_run_at} last_job={record.last_job_id or '-'}"
            )
        return
    if args.schedules_action == "remove":
        record = store.get_schedule(args.schedule_name)
        if record is None:
            print(f"schedule {args.schedule_name!r} not found", file=sys.stderr)
            sys.exit(2)
        store.remove_schedule(record.id)
        print(f"removed schedule {record.name}")
        return
    # add
    try:
        payload = _json.loads(args.payload_json or "{}")
    except _json.JSONDecodeError as error:
        print(f"--payload-json is not valid JSON: {error}", file=sys.stderr)
        sys.exit(2)
    if not isinstance(payload, dict):
        print("--payload-json must be a JSON object", file=sys.stderr)
        sys.exit(2)
    tenant_id = tenant_slug = None
    if args.tenant_slug:
        tenant = AppDbStore(settings.app_db_file).get_tenant_by_slug(args.tenant_slug)
        if tenant is None:
            print(f"tenant {args.tenant_slug!r} not found", file=sys.stderr)
            sys.exit(2)
        tenant_id, tenant_slug = tenant.id, tenant.slug
    scopes = (
        [scope.strip() for scope in args.scopes.split(",") if scope.strip()]
        if args.scopes
        else None
    )
    try:
        record = store.create_schedule(
            name=args.schedule_name,
            cron_expr=args.cron,
            task_type=args.task_type,
            payload=payload,
            tenant_id=tenant_id,
            tenant_slug=tenant_slug,
            scopes=scopes,
            enabled=not args.disabled,
            expect_output=args.expect_output,
        )
    except ValueError as error:
        print(str(error), file=sys.stderr)
        sys.exit(2)
    print(
        f"created schedule {record.name} next_run={record.next_run_at} tenant={tenant_slug or '-'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the durable task job worker.")
    parser.add_argument("--once", action="store_true", help="Process at most one job and exit")
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--lease-seconds", type=float, default=300)
    parser.add_argument("--worker-id", default=None)
    parser.add_argument("command", nargs="?", default=None, choices=[None, "schedules"])
    parser.add_argument(
        "schedules_action", nargs="?", default=None, choices=[None, "list", "add", "remove"]
    )
    parser.add_argument("--schedule-name", default=None)
    parser.add_argument("--cron", default=None)
    parser.add_argument("--task-type", default=None)
    parser.add_argument("--payload-json", default=None)
    parser.add_argument("--tenant-slug", default=None)
    parser.add_argument("--scopes", default=None, help="Comma-separated job scopes")
    parser.add_argument("--disabled", action="store_true")
    parser.add_argument(
        "--expect-output",
        action="store_true",
        help="Alert when a scheduled run succeeds with zero output (Milestone 8 #6)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = load_settings()
    if args.command == "schedules":
        _schedules_cli(args, settings)
        return
    graph = ProductionAgentGraph(settings)
    initialize_metrics_store(settings.telemetry_db_file)
    registry = build_task_registry(graph, graph.build_graph(), graph.build_retrieval_graph())
    pipelines = PipelineRegistry()
    pipelines.register_pipeline(default_answer_pipeline())
    pipelines.register_pipeline(default_retrieval_pipeline())
    # Published-agent hydration (Milestone 12 #6): compile currently
    # published agents into this process's registry at startup; the
    # store-bound dispatch also hydrates lazily on miss and denies
    # stale entries after cross-process disable/rollback.
    try:
        from ..application.agent_publishing import hydrate_published_agents
        from ..application.agents import get_compiled_agent_registry
        from ..storage.agents import AgentRegistryStore

        agent_store = AgentRegistryStore(
            settings.app_db_file, audit_store=AppDbStore(settings.app_db_file)
        )
        agent_store.init_db()
        hydrated = hydrate_published_agents(
            registry, get_compiled_agent_registry(store=agent_store), agent_store
        )
        if hydrated:
            logger.info("Hydrated %d published agent(s) at startup.", hydrated)
    except Exception as error:  # noqa: BLE001 - hydration must not block the worker
        logger.warning("Agent hydration skipped (%s).", type(error).__name__)
    store = JobStore(settings.app_db_file)
    store.init_db()
    schedule_store = ScheduleStore(settings.app_db_file)
    schedule_store.init_db()
    worker = JobWorker(
        store,
        registry,
        worker_id=args.worker_id,
        lease_seconds=args.lease_seconds,
        poll_interval_seconds=args.poll_interval,
        payload_retention_days=getattr(settings, "job_payload_retention_days", 7),
        telemetry_path=settings.telemetry_db_file,
        token_cap=getattr(settings, "tenant_daily_token_cap", 0),
        job_deadline_seconds=getattr(settings, "job_deadline_seconds", 0),
        job_token_budget=getattr(settings, "job_token_budget", 0),
        job_max_llm_calls=getattr(settings, "job_max_llm_calls", 0),
        app_db_path=settings.app_db_file,
        intake_registry=register_intake_guard(),
        schedule_store=schedule_store,
        alert_webhook_url=getattr(settings, "alert_webhook_url", ""),
        lease_spike_threshold=getattr(settings, "alert_lease_spike_threshold", 5),
        stall_after_seconds=getattr(settings, "alert_stall_after_seconds", 60),
        dispatcher=Dispatcher(),
        route_executor=_build_route_executor(graph, pipelines, registry),
    )
    if args.once:
        asyncio.run(worker.run_once())
    else:
        asyncio.run(worker.run_forever())


if __name__ == "__main__":
    main()
