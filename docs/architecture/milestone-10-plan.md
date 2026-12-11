# Milestone 10 — First Overlay Application (Multi-Agent Phase D)

- Status: **Complete** (created 2026-12-11, after Milestone 9 merged in PRs #35–#39; items #1–#4 merged in PRs #40–#43; released in v0.3.0)
- Baseline: `main` @ `8689e4b` (M9 merged; 312 unit tests green at M9 close)
- Target: prove the bootstrap claim end to end — a real application built
  entirely as an **overlay** on the kernel contracts (workers, pipelines,
  dispatcher, ingestion framework), with zero kernel forks. The overlay
  itself lives in its own repository; this milestone delivers the small
  generic kernel surface it needs plus an in-repo reference spike that
  proves the pattern before the real overlay build starts.
- Process: **one PR per item**, suite + golden-path CI green at every merge.

## Delivered (items #1–#3 merged in PRs #40–#42; #4 implemented on its branch)

| # | Item | Gain | Effort |
|---|---|---|---|
| 1 | Conformance packaging decision + shipped helpers | Adoptability | S |
| 2 | Source registry contract (`SourceSpec` + loader) in the ingestion framework | Overlay enablement | S–M |
| 3 | Reference overlay spike (in-repo fixture app, end to end) | Proof of generalisation | M |
| 4 | Docs/claims close-out | Consulting readiness | S |

## Item detail

### #1 Conformance packaging (decision first, then code)
- Decision: ship the `assert_*` helpers **inside the kernel package**
  (`agentic_rag_platform/conformance.py`, re-exported from
  `tests/conformance/`) so overlay repos import them from the installed
  wheel instead of copying test files. Alternative (vendor-copy) rejected:
  it forks the contract tests on day one.
- Acceptance: helpers importable from an installed wheel in a clean venv;
  existing kit tests consume the shipped module; no test behaviour change.
- **Implemented (item #1 PR):** decision taken — ship in-package.
  `src/agentic_rag_platform/conformance.py` is now the canonical home
  (public `assert_*` helpers + dummy specs as a versioned compatibility
  surface); `tests/conformance/workers.py` is a thin re-export shim so
  in-repo consumers keep their import path. Verified: wheel build
  contains `agentic_rag_platform/conformance.py`, a clean-venv install
  imports it and passes a dummy-spec contract check, and the existing
  kit tests run unchanged against the shipped module.

### #2 Source registry contract
- `SourceSpec` in the ingestion package: name, listing URLs, parser
  identifier, schedule, doc types, enabled flag — validated, secret-free.
- Loader reads the overlay's sources file; the M8 scheduler consumes
  enabled entries to materialise ingestion jobs (idempotent per fire, as
  shipped). Site-specific parsing stays in overlay workers.
- Acceptance: loader unit tests (valid/invalid/duplicate sources, disabled
  entries never schedule); scheduler integration test with a fixture source.
- **Implemented (item #2 PR):** `ingestion/sources.py` — `SourceSpec`
  (name, secret-free listing URLs: http(s) only, no credentials/query/
  fragment, parser slug, cron-validated schedule, doc types, enabled;
  extra fields forbidden), `load_sources` (YAML `sources:` file,
  duplicate names/URLs rejected), and `register_source_schedules`
  converting enabled specs to schedules (`source-<name>`,
  task `ingest_source`, payload template carrying source/parser/URLs;
  idempotent re-registration). Scheduler materialisation of a fixture
  source proven in tests (idempotency key per fire). Execution of
  `ingest_source` jobs (fetch/parse via overlay parser workers) lands
  with the Item #3 spike; until then such jobs fail closed at the
  registry rather than silently.

### #3 Reference overlay spike (in-repo, disposable)
- A fixture overlay under `examples/overlay-spike/`: two tiny fixture
  sources (local files standing in for remote listings), one custom parser
  worker, one rules worker, composed into a pipeline via the kernel
  registries, run through dispatcher + ingestion + evaluation.
- Purpose is contract proof, not a product: if the spike needs a kernel
  edit, that edit is the milestone's real work and lands as its own PR.
- Acceptance: spike runs end to end in CI (fake model, fixture corpus);
  kernel diff for app behaviour = zero outside items #1–#2.
- **Implemented (item #3 PR):** `examples/overlay-spike/` — sources.yaml
  (two fixture sources, one disabled), fixture documents, a fixture
  parser worker + deterministic rules worker composed into a compiled
  pipeline, and a composition root (`run_spike`) that loads sources,
  registers schedules, materialises the due job, resolves dispatcher
  routing by stake to the spike pipeline, executes parser→rules,
  ingests through the kernel staged workers, and evaluates with the
  kernel harness. Kernel diff for app behaviour: **zero** (no `src/`
  changes in this PR) — if the spike had needed a kernel edit, it
  would have landed separately per the plan. End to end in CI via
  `tests/unit/test_overlay_spike.py` (fake embeddings/store; the
  spike has no LLM workers, so no model endpoint is needed).

### #4 Docs/claims close-out
- Overview/repository-guide: overlay application pattern section (how an
  external repo registers workers/pipelines/sources, conformance import).
- Claims register: approved addition limited to "overlay applications
  compose kernel workers/pipelines without kernel edits, demonstrated by
  the reference spike"; still non-claims: multi-host scale, tool
  brokering, dynamic loading.
- Client onboarding input form (client-facing pack, kept outside this
  repo): regenerate its copy when items #1–#2 change the conformance
  import path or source-registry field names, so the form's Stage 2
  destinations G1/G11 never point at superseded contracts.
- **Implemented (item #4 PR):** overview gains the overlay application
  pattern section (external-repo wiring: `WorkerSpec` registration in
  code, `PipelineSpec`/`compile_pipeline`, `Dispatcher.register_route`,
  canonical `SourceSpec` fields `name`/`listing_urls`/`parser`/
  `schedule`/`doc_types`/`enabled`, conformance import
  `agentic_rag_platform.conformance`); the stale `tests/conformance/`
  references in overview/README are corrected to the shipped package
  module; repository-guide rows for `conformance.py` and
  `examples/overlay-spike/` are placed in their canonical sections;
  the claims register (pilot-hardening-plan) gains the approved
  overlay addition verbatim-limited to the spike demonstration, with
  multi-host scale, tool brokering and dynamic loading restated as
  prohibited/non-claims, and the README scope surfaces promote the
  same wording. The client-facing input-form pack itself is kept
  outside this repo by design: this PR fixes the canonical field
  names and import path in-repo (overview pattern section) so the
  external pack's G1 (source fields) and G11 (conformance import)
  destinations can be regenerated against them without pointing at
  superseded contracts — regenerating that external artifact is
  tracked outside this repository and is not claimed as done here.

## Non-targets (unchanged discipline)

- The real overlay application build itself (its own repo, its own plan;
  Phase 0 document/legal/data work proceeds there in parallel).
- UI template (Phase E), tool registry/credential brokering, LLM routing.
- New env settings without the plumbing checklist in the same PR.

## Risks and guards

- **Spike != product:** the fixture overlay must stay small; anything only
  the real overlay needs is built there, using kernel contracts — if the
  kernel lacks a contract, it is added generically (item scope), never
  app-shaped.
- **Packaging decision irreversibility:** once shipped in the wheel, the
  conformance module's API is a compatibility surface — keep it minimal
  (the current `assert_*` set) and versioned with the package.

## Follow-ups for the real overlay build (review nits, non-blocking)

Tracked 2026-12-11 from post-release review; none block the spike's
contract-proof purpose, but the real overlay (its own repo) should
close each explicitly:

1. **Execute through the JobWorker claim path.** The spike
   composition root (`examples/overlay-spike/overlay_spike/run.py`)
   resolves dispatcher routing and then invokes the compiled
   pipeline directly — it never runs under a worker claim.
   The real overlay's first integration task should prove execution
   via the worker claim path, inheriting stake budgets/deadlines,
   `job_events` audit, intake guard and telemetry rather than only
   demonstrating route resolution.
2. **Own DTOs per worker.** Spike workers reuse `GraphWorkerInput`
   (`extra="allow"`; `source_name` rides as an extra key read via
   `model_dump`). Acceptable in a disposable spike; the real overlay
   should define its own input/output schemas per worker, checked
   with the shipped conformance kit
   (`agentic_rag_platform.conformance`).
3. **Client input form sync (external pack).** The client-facing
   deliverables pack is kept outside this repo; its regeneration is
   now unblocked because the canonical names are final in-repo:
   G1 source fields = `SourceSpec` (`name`, `listing_urls`,
   `parser`, `schedule`, `doc_types`, `enabled`) and G11 import =
   `agentic_rag_platform.conformance`. Regenerate the external form
   against those names the next time the pack is touched (~10 min);
   not tracked as done in this repo.

## Exit criteria

1. All four items merged separately; suite + golden-path CI green.
   _(#1–#3 merged in PRs #40–#42, each 10/10 CI incl. golden path;
   #4 on its branch.)_
2. Reference spike runs in CI against the unmodified kernel contracts.
   _(Done in #3: zero `src/` diff.)_
3. Conformance helpers importable from the installed wheel.
   _(Done in #1: wheel + clean-venv verified.)_
4. Freeze lifts for the overlay application build (external repo) and
   Milestone 11 (Phase E UI template) planning.
   _(Lifts on #4 merge; docs/claims close-out done in #4.)_
