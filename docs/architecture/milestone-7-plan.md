# Milestone 7 — WorkerSpec & Pipeline Compiler (Multi-Agent Phase A)

- Status: **Implemented** (created 2026-12-11, after Milestone 6 merged in PR #21; items #1–#4 merged in PRs #22–#26, #5 implemented on its branch — complete on merge)
- Baseline: `main` @ `d2dca8e` (M6 merged; 191 unit tests green; ~8.5/10)
- Target: the kernel's steps become **executable, versioned workers**
  composed into pipelines — behaviour-identical for the existing three
  workflows, but with the contract overlay applications will register
  against. This is Phase A of the wider multi-agent bootstrap
  programme only (its design doc is not tracked in this repo yet).
- Process (from M6 review): **one PR per item**, each behaviour-preserving
  unless stated, suite green at every merge.

## Delivered (all five items; #1–#4 merged, #5 on its branch)

| # | Item | Gain | Effort |
|---|---|---|---|
| 1 | `WorkerSpec` contract + worker registry | Foundation | M |
| 2 | Existing units wrapped as workers | Foundation | M |
| 3 | Pipeline definitions + LangGraph compiler | Foundation | M |
| 4 | Per-worker execution governance (timeout/retry/budget attribution) | Operability | S–M |
| 5 | Conformance kit + docs truth pass | Adoptability | S |

## Item detail

### #1 WorkerSpec contract + registry
- New `domain/workers.py`: `WorkerKind` (`script|model|llm|hybrid`),
  `WorkerSpec` (name, version, kind, input/output Pydantic schemas, handler,
  `timeout_s`, `max_retries`, `budget_class` none/tokens/llm_calls,
  tenant-scoped flag). Closed validation, duplicate (name, version) rejected.
- `WorkflowStep` gains an optional worker reference; mode derivation from
  step modes stays backward-compatible for one release (deprecation noted,
  not removed in M7).
- Acceptance: contract tests (schema mismatch rejected, duplicate rejected,
  kind/budget enums closed); no behaviour change; suite green.
- **Implemented (item #1 PR):** `domain/workers.py` (`WorkerKind`,
  `BudgetClass`, `WorkerSpec`, `WorkerRef`, `WorkerRegistry` with
  duplicate rejection and semver resolve); `WorkflowStep.worker`
  optional ref, mode derivation unchanged; contract tests in
  `tests/unit/test_workers.py`. No execution semantics yet (#2–#4).

### #2 Existing units wrapped as workers
- Register the graph nodes as workers: `intent_routing` (script),
  `retrieval`/`rerank` (hybrid), `generator`/`critic`/`rewrite` (llm),
  `reject` (script). Extract/compare inline steps (`validate_extraction_schema`,
  `render_output`, comparison generation) become named workers the same way.
- Handlers become pipeline compositions over the registry instead of direct
  closure calls; `principal_var` tenant propagation through workers is
  explicitly regression-tested (tenant routing tests stay green).
- Acceptance: test fakes can substitute a worker by name/version in tests;
  all 191 existing tests pass unchanged in behaviour (test edits only where
  substitution seams require).
- **Implemented (item #2 PR):** graph nodes registered in
  `retrieval/graph_workers.py` (`intent_routing` script, `retrieval`/
  `rerank` hybrid, `generator`/`critic`/`rewrite` llm with budget class
  and timeouts from settings, `reject` script; all tenant-scoped) and
  the graph builds nodes through the registry (DTO round-trip,
  partial-update semantics preserved, `_trace_node` instrumentation
  unchanged). Extract/compare inline units moved to
  `application/workers.py` as workers (`extraction_generation`,
  `validate_extraction_schema`, `comparison_generation`,
  `render_output`); workflow handlers compose via `execute_worker`;
  `TaskExecutionError`/payload models/`render_markdown` moved with
  re-exports so existing imports are unchanged. Substitution seams:
  `WorkerRegistry.replace`, `graph.worker_registry`, and
  `TaskWorkflowRegistry.worker_registry`. Tenant propagation and
  substitution covered in `tests/unit/test_graph_workers.py`; zero
  existing tests edited.

### #3 Pipeline definitions + compiler
- `PipelineSpec`: name, version, ordered worker refs, conditional routes as
  named script predicates (code, reviewed — never YAML-loaded behaviour).
- Compiler builds the LangGraph `StateGraph` from a spec, reusing the
  existing `_trace_node` instrumentation. `build_graph` /
  `build_retrieval_graph` become compiled defaults; the critic
  valid/retry/invalid routing and retrieval-only shape are expressed as
  pipeline data + predicates, proven identical by existing graph tests.
- `register_pipeline()` in code only (bounded registry discipline unchanged).
- Acceptance: compiled pipelines produce identical critic/rewrite/reject
  routing on fixture states; unknown worker/predicate names fail at compile
  time, not runtime.
- **Implemented (item #3 PR):** `retrieval/pipeline.py` —
  `PipelineSpec` (ordered `WorkerRef`s, edges, conditional routes by
  named predicate), `PipelineRegistry.register_pipeline()` (code-only),
  and `compile_pipeline` building the LangGraph `StateGraph` through
  the existing `_trace_node` wrapper. `build_graph`/
  `build_retrieval_graph` are now compiled defaults
  (`default_answer_pipeline` / `default_retrieval_pipeline` with the
  `critic_route` predicate); unknown worker/predicate names raise
  `PipelineCompileError` at compile time. Routing equivalence proven
  in `tests/unit/test_pipeline.py` plus the unchanged graph suites.

### #4 Per-worker execution governance
- Wrapper enforces per-worker `timeout_s` (`asyncio.wait_for`), bounded
  retries only for transient classes (timeouts/connection errors; never for
  validation/evidence failures — same policy as the job worker today).
- Span attributes per execution: `worker.name/version/kind`, duration,
  outcome; token delta attributed per worker via accumulator snapshots
  (feeds existing tenant telemetry; no new stores).
- Worker failures map to existing `TaskExecutionError` semantics/status
  codes; critic-malformed behaviour (null + warning) unchanged.
- Acceptance: timeout/retry/budget unit tests with dummy workers; worst-case
  timeout budget updated if retry maths changes it (startup warning stays
  truthful).
- **Implemented (item #4 PR):** `run_worker` governance in
  `domain/workers.py` — `asyncio.wait_for` timeouts for async handlers
  (sync handlers documented as cooperative), bounded retries for
  transient classes only (builtin timeout/connection + httpx transport
  names; validation/evidence/`TaskExecutionError` never retried),
  `worker.<name>` spans with name/version/kind/duration/outcome/
  attempts/error-type and per-worker token-delta attribution via
  accumulator snapshots (no new stores). Both execution paths route
  through it (pipeline `make_state_node`, workflow `execute_worker`
  mapping exhausted transients to 504/502; registry `execute` maps
  graph `TimeoutError` to 504). Retrieval/rerank specs carry 120s
  timeouts for cold embedding load. All shipped workers declare
  `max_retries=0`, so the worst-case timeout budget maths is
  unchanged (documented in `run_worker`); critic-malformed
  null+warning behaviour untouched.

### #5 Conformance kit + docs
- `tests/unit/test_worker_conformance.py`: reusable contract checks other
  repos can copy (schema round-trip, timeout, retry policy, budget class,
  tenant context propagation) demonstrated on dummy script/llm workers.
- Docs truth pass: overview (worker/pipeline model), repository guide
  (new modules), threat model note (workers are trusted in-repo code, not
  plugins — no hot-loading), claims register additions limited to
  "registered workers/pipelines, code-reviewed composition".
- Acceptance: a new worker can be added in a test following only the docs;
  suite + golden-path CI green.
- **Implemented (item #5 PR):** `tests/unit/test_worker_conformance.py`
  — copyable `assert_*` helpers (contract, schema round-trip, timeout,
  retry-policy classification, budget class, tenant-context
  propagation) demonstrated on dummy script/llm workers plus an
  external-style worker+pipeline registered and compiled entirely in
  the test. Docs truth pass: overview worker/pipeline model section,
  repository-guide rows, threat-model worker/plugin boundary
  (trusted in-repo code, no hot-loading).

## Claims register additions (Milestone 7)

**Approved — shipped:** "registered workers/pipelines, code-reviewed
composition" with per-worker timeout/retry governance and span/token
attribution. **Not added:** any plugin, dynamic-loading, LLM-routing,
or autonomous-agent claims — all remain non-targets below.

## Follow-ups (tracked, from item #4 review)

- **Layering:** `run_worker` execution governance lives in
  `domain/workers.py` (lazy observability import) for cohesion with
  the contract; long-term it belongs in the application layer,
  alongside the god-module split noted in the Milestone 6 plan.
- Tightened in the #4 review fix: transient classification is an
  explicit class-name set (the httpx module/suffix heuristic
  over-matched `HTTPStatusError`), retry backoff is capped at 2.0s
  per sleep, and sync handlers run via threadpool + `wait_for` so
  their timeouts are enforced (thread itself not cancellable).
- **Conformance helpers promotion (from #5 review, tracked with
  StakeProfile Phase 1.1):** the `assert_*` helpers currently live in
  `tests/unit/test_worker_conformance.py` (copyable by design). Before /
  as the first overlay application (Phase D) starts, promote them to an
  importable `tests/conformance/` helper module so overlay repos import
  rather than copy them; update the kit's dummy-worker tests to consume
  the import. Trigger: first Phase D PR that adds an app worker.

## Non-targets (unchanged discipline)

- Master dispatcher upgrades — routing by stake, dead-letter, scheduler,
  `job_events` audit (Phase B, Milestone 8 candidate).
- Kernel worker library — intake guard, query planner, deterministic
  verifier utilities, ingestion framework (Phase C).
- Overlay application implementations (Phase D) and UI template (Phase E).
- Dynamic/YAML-defined agents or pipelines; LLM-chosen routing; tool
  registry and credential brokering for workers (designed later, as
  registered code with per-worker permissions).
- New env settings without the plumbing checklist (parity test, .env.example,
  validation, docs) — M7 aims for zero new settings.

## Risks and guards

- **Over-generalization:** every abstraction in #1–#3 must be exercised by an
  existing workflow immediately; anything only a hypothetical future app
  needs is deferred to its milestone.
- **Behaviour drift:** the existing suite (incl. tenant routing, critic
  routing, LLM-call-count tests) is the net — a red test stops the item,
  it is not edited to fit without explicit behaviour rationale.
- **God-module growth:** put the contract in `domain/workers.py` and the
  compiler beside the graph, not into `workflows.py`/`graph.py` further.

## Exit criteria for 8.5+ → next milestone

1. All five items merged as separate PRs, suite + golden-path CI green.
   _(Items #1–#4 merged in PRs #22–#26; #5 on its branch — suite and
   golden-path green at each step, verified in CI.)_
2. A dummy external-style worker registered in tests passes the conformance
   kit without touching kernel code. _(Done in #5:
   `test_external_style_worker_and_pipeline_without_kernel_changes`.)_
3. Docs describe the worker/pipeline model accurately; claims register
   updated; freeze lifted for Milestone 8 (Phase B) planning.
   _(Docs done in #5; freeze lifts on #5 merge.)_
