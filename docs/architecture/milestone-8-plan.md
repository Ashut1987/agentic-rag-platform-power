# Milestone 8 — Master Dispatcher (Multi-Agent Phase B)

- Status: **Implemented** (created 2026-12-11, after Milestone 7 / Phase A merged in PRs #22–#27; items #1–#6 merged in PRs #28–#33, #7 implemented on its branch — complete on merge)
- Baseline: `main` @ `990e2fd` (M7 merged; 234 unit tests green; ~8.6/10)
- Target: the job worker becomes a **master dispatcher** — it routes work by
  task + tenant stake, enforces per-job budgets/deadlines, dead-letters
  poison jobs, runs schedules, and writes an audit trail of every
  assignment. Still deterministic software: no LLM-chosen routing.
- Process: **one PR per item**, suite + golden-path CI green at every merge.

## Delivered (all seven items; #1–#6 merged, #7 on its branch)

| # | Item | Gain | Effort |
|---|---|---|---|
| 1 | StakeProfile Phase 1.1 — tenant stake persistence + per-tenant retention | Onboarding/audit | S–M |
| 2 | Dispatcher routing by stake (task_type × preset → pipeline) | Multi-agent core | M |
| 3 | Per-job budgets & deadlines (incl. llm_calls accounting) | FinOps/resilience | M |
| 4 | Dead-letter state + `job_events` audit (+ events endpoint) | Operability | M |
| 5 | Scheduler — `scheduled_jobs` table polled by the worker | Ingestion lane enabler | M |
| 6 | Health alert hooks — stall / zero-output detection, optional webhook | Operability | S |
| 7 | Docs truth pass + claims register update | Consulting readiness | S |

## Item detail

### #1 StakeProfile Phase 1.1 (piggybacked store work)
- Tenant columns: `stake_profile`, `data_classification`, `retention_days`
  (nullable = deployment global), ALTER-if-missing pattern already used in
  stores. `agentic-rag-auth create-tenant` gains `--stake-preset`,
  `--classification`, `--retention-days`.
- JobStore purge joins per-tenant retention (`COALESCE(tenant.retention,
  global)`) instead of one global window; tenant-scoped purge tests.
- Onboard CLI records the stake used in the evidence pack.
- Acceptance: preset persistence round-trips; purge honours per-tenant days;
  no behaviour change for tenants without stake values.
- **Implemented (item #1 PR):** tenant columns `stake_profile`,
  `data_classification` (closed public/internal/confidential/
  restricted), `retention_days` (nullable = global, ≥1 when set)
  with ALTER-if-missing migration in `init_db`; `create_tenant`
  kwargs + `agentic-rag-auth create-tenant --stake-preset/
  --classification/--retention-days`; `JobStore.purge_terminal_payloads`
  resolves per-tenant retention (COALESCE semantics, tenant-less and
  pre-1.1 DBs fall back to the global window); deployment seeding and
  `agentic-rag-onboard` (`--stake-preset/--classification/
  --retention-days`) forward stake at tenant creation and record it
  in the evidence pack (`tenant_stake`).

### #2 Dispatcher routing by stake
- A code-registered routing table maps `(task_type, stake_preset) ->
  pipeline name/version`; unmapped combinations fall back to the task's
  default pipeline. Routing is a pure function, unit-tested per preset.
- The worker resolves the pipeline at claim time from the job's tenant stake
  (falling back to deployment profile) and executes that pipeline — today it
  executes the single registry handler per task_type.
- Sync API path unchanged (registry default pipelines).
- Acceptance: same job under two presets executes different registered
  pipelines (dummy pipelines in tests); unknown preset/stake values fail
  closed at seed/claim time with a clear error.
- **Implemented (item #2 PR):** `jobs/dispatcher.py` — pure
  `Dispatcher.resolve(task_type, stake_preset)` over a code-registered
  routing table (both shipped presets currently map to each task's
  default pipeline; `register_route` extends it in code), task-default
  fallback, and `UnknownStakePresetError` fail-closed for values
  outside the known preset names. The worker resolves stake from the
  tenant row at claim time (`AppDbStore.get_tenant_by_id`); a
  non-default `retrieve_answer` decision executes the routed compiled
  pipeline via the route executor in `jobs.worker.main`, everything
  else falls through to the existing registry handler (sync API path
  unchanged). Dummy-pipeline routing and fail-closed behaviour proven
  in `tests/unit/test_dispatcher.py`.

### #3 Per-job budgets & deadlines
- `JobBudget` context (deadline, token budget remainder from the soft cap,
  `max_llm_calls`): checked before LLM/hybrid workers in `run_worker`;
  llm_calls counted at execution (accumulator snapshot per worker, as with
  tokens in M7 #4).
- Deadline = created_at + per-pipeline budget (stake preset default);
  expired-before-start jobs fail terminally with a budget reason, never
  silently drop.
- Acceptance: budget-exhaustion tests at submit, worker-execution, and
  mid-pipeline points; telemetry/event reason recorded (feeds #4), no
  change when budgets are unset (0 = unlimited, demo-compatible).
- **Implemented (item #3 PR):** `JobBudgetContext` in
  `domain/workers.py` (deadline from `created_at + deadline_seconds`,
  reported-token budget, `max_llm_calls`; all zero/unset = unlimited).
  `llm_calls` joins the tracing accumulator (counted per recorded LLM
  response, usage or not). `run_worker` checks the contextvar-propagated
  budget before LLM/HYBRID workers and records per-worker usage deltas
  into it, so mid-pipeline exhaustion stops later workers;
  `execute_worker`/registry map exhaustion to 429. Worker resolves
  budgets at claim: stake preset defaults (regulated: 900s / 200k
  tokens / 100 calls; private-pilot unlimited) override deployment
  settings (`JOB_DEADLINE_SECONDS`/`JOB_TOKEN_BUDGET`/`JOB_MAX_LLM_CALLS`,
  full plumbing incl. compose parity test); expired-before-start jobs
  fail terminally with a deadline reason. Reasons ride the existing
  job error/telemetry (event recording arrives with #4).

### #4 Dead-letter + job_events audit
- New terminal status `dead_lettered` after `max_attempts` exhausted
  (distinct from `failed` deterministic errors); included in payload purge
  and in `GET /api/v1/jobs?status=dead_lettered`.
- `job_events` table: job_id, tenant, event (`queued|claimed|started|
  step_passed|step_failed|retry|budget_blocked|dead_lettered|succeeded|
  failed|cancelled`), actor (api/worker id), redacted detail JSON, at.
  Written by API (queued) and worker (all transitions); metadata only —
  same redaction discipline as telemetry.
- `GET /api/v1/jobs/{id}/events` gated by `jobs:read`, tenant-scoped.
- Acceptance: lifecycle test asserts the event sequence for success,
  retry-then-success, dead-letter, and budget-blocked paths.
- **Implemented (item #4 PR):** terminal `dead_lettered` status when
  transient retries exhaust (lease-expiry exhaustion included;
  deterministic failures remain `failed`), included in payload purge
  and `?status=dead_lettered` listing. `job_events` audit table
  (job_id, tenant, event, actor, redacted detail JSON, timestamps)
  written by the store for `queued` (API, only on creation — replayed
  idempotent submits don't duplicate) / `claimed` / `retry` /
  `succeeded` / `failed` / `dead_lettered` / `cancelled` transitions
  and by the worker for `started` / `step_passed` / `step_failed` /
  `budget_blocked`; event-write failures are suppressed so they can
  never mask a job's terminal transition. `GET
  /api/v1/jobs/{id}/events` gated by `jobs:read`, tenant-scoped
  (cross-tenant 404). Events are purged 30 days after each job's
  payload-retention window (per-tenant retention + 30d).

### #5 Scheduler
- `scheduled_jobs` table: name, cron expression, task_type, payload template
  (JSON, secret-free by construction), tenant_id, enabled,
  last_run_at/next_run_at/last_job_id.
- Worker poller materialises due schedules into jobs with idempotency key
  `<name>:<scheduled_for>` (reuses the jobs idempotency index — double-fire
  safe). Cron parsing via `croniter` (pinned; the only new dependency).
- Admin via store + CLI verbs on the worker (`agentic-rag-worker schedules
  list/add/remove`) — no new HTTP surface in M8.
- Acceptance: fake-clock tests for due/not-due, idempotent double-poll,
  disabled schedule, backfill policy = skip missed (documented).
- **Implemented (item #5 PR):** `storage/schedules.py` —
  `scheduled_jobs` (name, cron, task_type, payload template JSON,
  tenant id/slug, scopes, enabled, last/next run + last_job_id).
  Worker poller materialises due schedules each loop with
  idempotency key `<name>:<scheduled_for>` and CAS advancement on
  `next_run_at` (double-fire safe across pollers); missed slots are
  skipped (next computed from now, at most one catch-up job).
  Admin via `agentic-rag-worker schedules list|add|remove` CLI (no
  new HTTP surface); tenant resolved by slug at add time. Sole new
  dependency: `croniter>=7,<8` (requirements.txt + the
  requirements-api.txt subset, guarded by a subset-parity test).

### #6 Health alert hooks (minimal)
- Generic detectors in the worker loop: expired-lease reclaim spikes,
  scheduled run with zero output (job succeeded but produced no result
  artifact — app-defined flag on the schedule), stall (running past
  deadline without heartbeat).
- Emission: structured warning log + optional webhook POST to
  `ALERT_WEBHOOK_URL` when set (payload = event metadata only). No paging
  product integration in M8.
- Acceptance: detector tests with fake clocks; webhook failure never
  blocks job execution.
- **Implemented (item #6 PR):** `jobs/health.py` — pure detectors
  (`lease_spike_alert` threshold, `stall_alerts` over running jobs past
  lease expiry + grace, `zero_output_alert` for schedules flagged
  `expect_output` whose succeeded job produced no result artifact;
  `scheduled_jobs.expect_output` column + CLI `--expect-output`) and
  `emit_alert` (structured warning log + optional webhook POST of
  metadata only, failures logged and swallowed). Worker loop runs
  stall detection before reaping (so stalled jobs alert before being
  reclaimed), spike detection on the reap count, and zero-output
  checks after schedule-materialised jobs complete. Settings
  `ALERT_WEBHOOK_URL`/`ALERT_LEASE_SPIKE_THRESHOLD` (default 5)/
  `ALERT_STALL_AFTER_SECONDS` (default 60) with full plumbing
  (compose parity test included).

### #7 Docs + claims
- Overview (dispatcher model), repository guide (new tables/modules),
  threat model (scheduler/webhook boundaries), claims register: approved
  additions limited to shipped dispatcher behaviour; still non-claims:
  multi-host scale-out (single-host store remains), hard budget guarantees
  (soft), LLM routing, plugin/tool registry (Phase C/D).
- **Implemented (item #7 PR):** overview dispatcher-model section,
  threat-model scheduler/webhook boundaries, README dispatcher bullet
  and soft-budget wording, repository-guide rows. Exit criterion 3
  demonstration added to the golden-path smoke: the fake model 500s on
  a `poison-smoke` marker (CI only, `--poison-check`), so the smoke
  proves a job dead-letters after exhausting retries and that the
  events endpoint + `?status=dead_lettered` listing expose it.

## Claims register additions (Milestone 8)

**Approved — shipped:** claim-time routing by task + persisted tenant
stake (fail-closed on unknown presets); per-job deadlines and
soft token/LLM-call budgets with stake-preset defaults; dead-letter
state with full `job_events` audit trail and events endpoint;
cron scheduling via the worker poller (CLI-administered, idempotent
firing, skip-missed); health alerts (lease-spike/stall/zero-output)
to log + optional metadata-only webhook.
**Still non-claims:** multi-host scale-out (single-host stores remain);
hard budget guarantees (soft, blind where usage is unmeasured);
LLM routing or model routing by content; plugin/dynamic worker
loading or tool/credential brokering (Phase C/D).

## Non-targets (unchanged discipline)

- Kernel worker library — intake guard, planner, deterministic verifier,
  ingestion framework (Phase C, Milestone 9 candidate).
- Overlay application implementations and UI template (Phases D/E).
- Multi-host app stores, gateway limiting, streaming, model routing by
  content (routing here is by task+stake only).
- New settings without the plumbing checklist; any new setting ships with
  parity test + `.env.example` + validation + docs in the same PR.
- Repository hygiene: this repo is the generic kernel only. Overlay
  applications, their domains, and downstream product plans live in their
  own repositories and are not named or described here.

## Risks and guards

- **Dispatcher complexity creep:** routing stays a pure, tested function;
  if a case needs conditionals beyond (task_type, preset), that is a
  pipeline-internal predicate (M7), not dispatcher logic.
- **Scheduler double-fire:** idempotency-key-per-fire is the guard; the
  poller must claim schedules with the same lease discipline as jobs.
- **Event volume:** job_events grows with jobs; piggyback the existing
  purge cadence (events older than terminal payloads + 30d, documented).
- **Freeze:** items land in order #1→#7, one PR each; Phase C planning
  starts only when #4's audit trail is live (it is Phase C's input).

## Follow-ups (tracked, non-blocking)

- **Golden-path duration watch:** the poison-smoke dead-letter proof
  adds retry-backoff + poll time (~15–30s) to every golden-path run.
  Current job duration is ~5 min against a 30-min timeout — acceptable
  for the proof it buys. If duration creeps toward ~10 min, speed the
  poison path up (e.g. seed the poison job via the store with
  `max_attempts=1` during smoke setup instead of the API-default 3).
- Requirements-subset generation is folded into the god-module split
  tracked in `milestone-6-plan.md` (generate `requirements-api.txt`
  from `requirements.txt` when `deployment.py` is next touched).

## Exit criteria

1. All seven items merged as separate PRs; suite + golden-path CI green.
   _(#1–#6 merged in PRs #28–#33, each 10/10 CI incl. golden path; #7 on
   its branch.)_
2. A dummy second pipeline routes by stake preset in tests without kernel
   edits outside the routing table. _(Done in #2: dummy_pipe routing.)_
3. Dead-letter and events endpoints demonstrated in the smoke test.
   _(Done in #7: CI fake-model poison check in the golden path.)_
4. Docs/claims accurate; freeze lifts for Milestone 9 (Phase C) planning.
   _(Docs/claims done in #7; freeze lifts on #7 merge.)_
