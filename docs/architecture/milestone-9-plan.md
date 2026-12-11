# Milestone 9 — Kernel Worker Library (Multi-Agent Phase C)

- Status: **Implemented** (created 2026-12-11, after Milestones 7–8 merged in PRs #22–#34; items #1–#4 merged in PRs #35–#38, #5 implemented on its branch — complete on merge)
- Baseline: `main` @ `217b100` (M8 merged; 282 unit tests green)
- Target: the reusable, deterministic **kernel worker library** —
  intake guard, query planner, verifier utilities, and a staged
  ingestion framework — registered as ordinary workers/pipelines
  through the Milestone 7 contracts, exercised immediately by the
  existing three workflows. Still deterministic software: no
  LLM-chosen routing, no dynamic loading.
- Process: **one PR per item**, suite + golden-path CI green at every
  merge. Behaviour-preserving unless an item states its one
  intentional semantics change; a red existing test stops the item.

## Delivered (item #1 implemented; #2–#5 pending, one PR each)

| # | Item | Gain | Effort |
|---|---|---|---|
| 1 | Intake guard worker (payload validation at worker claim) | Kernel library | S |
| 2 | Query planner utilities (deterministic intent/rewrite-gap workers) | Kernel library | S–M |
| 3 | Deterministic verifier workers (citation/source consistency) | Trustworthiness | S–M |
| 4 | Ingestion framework (staged workers composed by the ingest service) | Kernel library | M |
| 5 | Conformance-kit promotion + docs/claims close-out | Adoptability | S |

## Item detail

### #1 Intake guard worker
- `intake_guard` script worker in `application/workers.py`: validates a
  stored payload against the discriminated `TaskRequest` union and,
  when `tenant_required`, the presence of a tenant; invalid payloads
  raise deterministic `TaskExecutionError(422)` with a generic
  message (no payload values leaked into errors/events).
- The job worker executes it at claim time when an intake registry is
  injected (production wiring in `jobs.worker.main`): invalid stored
  payloads — including scheduler templates that bypass API validation —
  fail terminally as `failed`, not retry-then-dead-letter.
  **Intentional semantics change** (the one in this item): previously
  such payloads died as generic transient failures.
- Acceptance: guard unit tests (valid round-trip, invalid payload,
  tenant-required, no value leakage); worker integration test
  (invalid payload -> terminal failed, handler never called);
  unchanged behaviour for valid jobs.

### #2 Query planner utilities
- Deterministic query-planning units extracted from the graph:
  intent routing's sub-query formation and the rewrite node's
  evidence-gap fallback (empty/same rewrite -> gap-augmented query),
  as named script workers the graph nodes compose. No behaviour
  change; existing routing/rewrite tests are the net.
- **Implemented (item #2 PR):** `retrieval/query_planner.py` —
  `plan_intent_query` and `fallback_rewrite_query` (logic moved
  verbatim incl. 200-char gap truncation and default phrase),
  registered as `intent_plan` / `rewrite_fallback` script workers
  (not tenant-scoped: pure functions). `intent_routing_node` and
  `rewrite_node` compose them via the graph worker registry.
  Pure-function matrix + node-integration tests in
  `tests/unit/test_query_planner.py`.

### #3 Deterministic verifier workers
- Script workers for checks that are currently implicit or scattered:
  citation/source consistency (every cited source ∈ retrieved set),
  verdict-shape checks (the critic verdict parser promoted to its
  own registered worker), and source-key normalization promoted to
  its own registered worker (`normalize_source_keys`, exercised by
  comparison generation which already depends on it).
  Wired as advisory/verifying steps in existing handlers; gating
  behaviour changes only where a check already gates today.
- **Implemented (item #3 PR):** three registered script workers —
  `normalize_source_keys` (promoted from the comparison-generation
  helper, now executed through the registry inside that worker),
  `verdict_shape` (whole-response critic parser as a worker,
  registered in both graph and workflow registries and used by the
  graph critic node and the compare critic — malformed stays
  null+warning, gating unchanged), and `citation_verifier`
  (cited ⊆ retrieved set check, wired advisory in retrieve/compare
  handlers: inconsistent citations append a warning, never gate).
  Note: citations are built from retrieved chunks today, so the
  verifier is tautologically consistent on current paths — it is
  the seam for future model-emitted citations. Tests in
  `tests/unit/test_verifiers.py`; existing behavior suites unchanged.

### #4 Ingestion framework
- The monolithic ingest path decomposed into staged workers
  (load -> chunk -> embed -> upsert -> activate) registered in code
  and composed by the ingestion service; staged-namespace atomicity,
  profile stamping, and tenant routing unchanged. Golden-path ingest
  and the staged-ingestion tests are the net.
- **Implemented (item #4 PR):** `ingestion/framework.py` — the five
  staged workers registered via `register_ingestion_workers`
  (load/chunk script, embed model, upsert/activate script with
  governance timeouts; logic moved verbatim: document loading with
  dedupe, vector ids/metadata stamping, batched upsert,
  count-verify-then-promote activation). `ingestion.service.ingest`
  resolves tenant context as before, then composes the stages via
  `execute_worker` under an `asyncio.run` boundary (CLI/sync entry
  point unchanged); `load_documents`/`_make_vectors`/`_vector_id`
  re-exported from the service for compatibility. Substitution seam:
  `ingest(worker_registry=...)` injection, proven in tests with a
  fake embed worker. Existing ingestion suites pass unedited.

### #5 Conformance promotion + docs/claims
- Promote the `assert_*` helpers from
  `tests/unit/test_worker_conformance.py` into an importable
  `tests/conformance/` package consumed by the kit (tracked since
  the M7 #5 review; landed ahead of Phase D so overlay repos import
  rather than copy). Docs truth pass for the library surface;
  claims additions limited to shipped kernel workers.
- **Implemented (item #5 PR):** helpers promoted to
  `tests/conformance/` (importable package: `assert_*` helpers +
  dummy specs, consumed by `test_worker_conformance.py` which keeps
  the external-style worker+pipeline proof); docs truth pass
  (overview conformance pointer, repository-guide rows, README
  kernel-library scope sentence); claims additions limited to the
  shipped kernel library (intake guard, query planner, verifiers,
  staged ingestion framework, conformance kit).

## Non-targets (unchanged discipline)

- Overlay application implementations and UI template (Phases D/E) —
  this repo stays the generic kernel only.
- Dynamic/YAML-defined agents or pipelines; LLM-chosen routing;
  tool/credential brokering for workers.
- Multi-host stores, gateway limiting, streaming, model routing.
- New env settings without the plumbing checklist (parity test,
  `.env.example`, validation, docs) in the same PR.

## Risks and guards

- **Over-generalization:** every library worker must be exercised by
  an existing workflow in the same PR; hypothetical-future-only
  utilities stay out.
- **Behaviour drift:** the existing suite (incl. tenant routing,
  critic routing, LLM-call counts, staged ingestion) is the net;
  the single intentional change is #1's deterministic intake failure.
- **God modules:** library workers live in `application/workers.py` /
  `retrieval/graph_workers.py` / the ingestion package seams, not by
  growing `workflows.py`/`graph.py` further. (The tracked
  deployment/onboarding split and execution-layering note from
  Milestones 6–8 remain carried follow-ups, untouched here.)

## Follow-ups (tracked, non-blocking)

- **Conformance packaging decision (due at Phase D start, before the
  first overlay worker lands):** `tests/conformance/` is not shipped
  in the wheel (`packages.find where = ["src"]` verified), so an
  overlay repo importing the kernel package still cannot import the
  kit. Decide: ship `agentic_rag_platform/conformance.py` inside the
  package vs overlay repos copying `tests/conformance/`. In-repo
  promotion (this milestone #5) is done as planned either way.
- **Ingestion `asyncio.run` boundary:** `ingest()` is a sync CLI entry
  point; any future async ingest endpoint must call it via a
  threadpool (comment added at the call site in #5 review fix).

## Exit criteria

1. All five items merged as separate PRs; suite + golden-path CI green.
   _(#1–#4 merged in PRs #35–#38, each 10/10 CI incl. golden path;
   #5 on its branch.)_
2. Each kernel worker is exercised by an existing workflow (no
   dead abstractions), with substitution proven by tests.
   _(Intake guard at claim, planner in graph nodes, verifiers in
   handlers, ingestion stages in the service — all substitution-tested.)_
3. Ingestion runs through the staged worker composition with
   identical namespace/profile behaviour in the golden path.
   _(Proven live in CI golden path since #4.)_
4. Docs/claims accurate; freeze lifts for Milestone 10 (Phase D
   overlay) planning. _(Done in #5; freeze lifts on #5 merge.)_
