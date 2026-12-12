# Milestone 11 — Behaviour-Preserving Refactor & Carried Follow-ups

- Status: **In progress** (drafted 2026-12-11 from user scope, after Milestone 10 merged in PRs #40–#43 and v0.3.0 released; UAT fix PR #45 merged; hardening batch #6–#10 added by external review; items #1–#9 merged in PRs #47–#56, #10 implemented on its branch — final item)
- Baseline: `main` @ `3b2c692` (324 unit tests green: 323 + UAT feedback-rendering regression)
- Target: clear the carried refactor/maintenance follow-ups from
  Milestones 6–9 with **zero behaviour change**: single-source
  requirements generation, execution-layer correction for
  `run_worker`, cohesion splits of the two god modules behind
  import-preserving facades, the orjson audit re-check (issue #25),
  and golden-path duration tracking — plus a small hardening batch
  from independent external review (lean test path, per-request DB
  churn/bounded caches, fail-closed legacy scopes, per-IP login
  throttling, logging/timestamp correctness, version single-sourcing).
- Process: **one PR per item**, suite + golden-path CI green at every
  merge. **Behaviour-preserving only**, except items #8/#9 whose
  intentional fail-closed semantics changes are stated in their own
  sections — if an item uncovers a behaviour question beyond those,
  it stops and becomes a separate decision, it is not folded in.
  No new features; no new env settings without the plumbing checklist
  in the same PR (settings → `.env.example` → Compose passthrough →
  accelerator validation → docs).

## Delivered (none yet — plan)

| # | Item | Gain | Effort |
|---|---|---|---|
| 1 | Requirements single-source generation (`requirements-api.txt` generated from `requirements.txt`) | Drift-proof slim image deps | S–M |
| 2 | Move `run_worker` execution to the application layer (domain re-export kept) | Correct layering; domain no longer imports observability | S |
| 3 | Split `deployment.py` / `onboarding.py` by cohesion behind facades | God-module retirement without breaking CLIs/imports | M–L |
| 4 | Re-check orjson pip-audit ignores (issue #25) | Remove temporary ignores iff upstream fixed | S (conditional) |
| 5 | Record golden-path duration (baseline + per-item watch) | Early warning on the ~5 min CI path vs 30 min timeout | XS |
| 6 | Lean `[test]` extras (torch-free unit-suite installs) | Contributor ergonomics | S (after #1) |
| 7 | Graph DB-churn fix + bounded/locked caches | Performance correctness | S |
| 8 | Legacy job scopes fail closed (remove `{"*"}` fallback) | Security | S |
| 9 | Login per-IP throttle + logging config + timestamp parsing | Security/reliability nits | S |
| 10 | Version single-source + lockfile decision; diagram into repo docs | Release hygiene | S |

## Item detail

### #1 Requirements single-source generation
- Today `requirements-api.txt` (33 lines) is a hand-maintained subset
  of `requirements.txt` (35 lines): identical except `streamlit`
  (UI stack) and `sentence-transformers` (torch stack) removed.
  Drift already shipped once (missing `croniter` in M8 #5); the
  subset-parity test (`tests/unit/test_deployment_config.py`,
  `test_split_requirement_files_are_subsets_of_full`) guards the
  class but not equality with the intended subset.
- Change: a deterministic generator (e.g.
  `scripts/generate_requirements_api.py`) deriving
  `requirements-api.txt` from `requirements.txt` by removing the
  explicit denylist (`streamlit`, `sentence-transformers`) and
  emitting the surviving lines byte-stably. The committed
  `requirements-api.txt` becomes generated output; CI fails on
  drift (regenerate-and-compare), so the Docker build path
  (`requirements-api.txt`) is unchanged. Implementation note: the
  denylist is `streamlit`, `sentence-transformers`, **and**
  `langchain-huggingface` — the last rides with the torch stack
  (its only in-repo use is a lazy import on the local-dev
  HuggingFace embedding path), which keeps the generated
  dependency set identical to the hand-maintained file.
- Acceptance: generator output committed and idempotent
  (regenerate → zero diff); subset-parity test kept and passing
  (extended, not weakened); slim-image dependency set identical to
  today's (prove by diffing generated vs current file — expected
  diff is header/comments only).
- **Implemented (item #1 PR):** `scripts/generate_requirements_api.py`
  (`--check` drift mode) + regenerated `requirements-api.txt`
  (dependency lines byte-identical set; diff is header/generated
  notice plus the `# Job scheduler` section comment restored from
  source). Drift guard: `test_requirements_api_matches_generator`
  in `test_deployment_config.py` alongside the kept subset-parity
  test. Golden-path duration on this PR recorded at review/merge.

### #2 `run_worker` execution moves to the application layer
- Today `domain/workers.py` (363 lines) defines the spec/registry
  contracts **and** `run_worker` execution, which lazily imports
  observability — execution governance is an application-layer
  concern living in the domain module.
- Change: move the `run_worker` implementation (timeout/threadpool,
  transient-retry classification, budget check, span/token
  attribution) to a new application-layer module (e.g.
  `application/worker_execution.py`) importing domain contracts and
  observability directly. `domain.workers.run_worker` remains as a
  compatibility re-export (lazy delegating wrapper, matching the
  existing lazy-import pattern) so **no call site changes**:
  `retrieval/graph.py`, `retrieval/pipeline.py`,
  `application/workers.py`, `conformance.py`, and all tests keep
  importing from `domain.workers`.
- Acceptance: existing governance/conformance/budget tests pass
  unmodified; `domain/workers.py` has no observability import (not
  even lazy) after the move; import identity/behaviour of
  `from agentic_rag_platform.domain.workers import run_worker`
  unchanged.
- **Implemented (item #2 PR):** implementation (timeout/threadpool,
  transient classification + capped backoff, budget check,
  span/token attribution) moved verbatim to
  `application/worker_execution.py`; `domain/workers.py` keeps
  delegating wrappers for `run_worker`, `is_transient_error`, and
  the private `_retry_delay` (one existing governance test imports
  it) — zero call-site/test changes. Budget context
  (`JobBudgetContext`, `resolve_job_budget`, context-var accessors)
  stays in domain as a contract value. New layering test
  (`test_worker_execution_layering.py`) pins both import paths and
  the observability-free domain module.

### #3 God-module splits behind facades (`deployment.py`, `onboarding.py`)
- `deployment.py` is 841 lines with clear fault lines by function
  cluster; `onboarding.py` is 552 lines (`OnboardConfig`, `Ledger`,
  `OnboardRun` stages + evidence, `run_onboard`, `main`). Tracked
  since Milestone 6, deliberately deferred while behaviour was
  landing.
- Change: split by cohesion into sibling submodules behind facades
  that preserve every existing module/CLI path:
  - deployment: env (`load_env_file`, `merge_process_secrets`,
    `build_effective_env`, `validate_env`) / compose+provisioning
    (`run_compose`, seed/ingest, grants/RLS, `up_stack`,
    `start_accelerator`) / smoke (`run_smoke`) / CI
    (`ci_golden_path`) — `deployment.py` re-exports the public
    surface and keeps `main()` dispatch, so
    `python -m agentic_rag_platform.deployment ci-golden-path`
    (and `start-accelerator`) keep working, as do the ps1/sh
    wrappers and `onboarding.py`'s `deployment.DeploymentError`
    import.
  - onboarding: stages vs evidence/ledger submodules behind
    `onboarding.py`, preserving `agentic-rag-onboard` and the
    names tests import (`OnboardConfig`, `run_onboard`, …).
- Acceptance: all existing tests pass with **unmodified import
  paths**; `python -m agentic_rag_platform.deployment
  ci-golden-path` and the wrapper scripts work unchanged;
  golden-path CI green (it drives this code); no public name moves
  without a facade re-export. If the combined diff is too large
  for one reviewable PR, land as 3a (deployment) then 3b
  (onboarding) with the same acceptance per half.
- **Implemented 3a (item #3 PR, deployment half):** `deployment.py`
  (841 → ~150 lines) is now a facade re-exporting `deployment_env`
  (153), `deployment_compose` (320), `deployment_smoke` (174), and
  `deployment_ci` (161); `main()` CLI stays in the facade. All 23
  top-level definitions verified byte-identical to the pre-split
  file (AST source-segment comparison). `python -m
  agentic_rag_platform.deployment ci-golden-path --help` verified;
  facade identity + CLI pinned by `test_deployment_facade.py`.
  Existing tests' mock patch targets moved to the defining
  submodules (`deployment_smoke._http_json`,
  `deployment_compose.run_compose`) — test wiring only, all import
  paths unchanged. Onboarding half follows as 3b.
- **Implemented 3b (item #3 second PR, onboarding half):**
  `onboarding.py` (552 → ~160 lines) is now a facade re-exporting
  `onboarding_stages` (config/ledger/stages, ~330) and
  `onboarding_evidence` (~120; former `OnboardRun._evidence_pack`
  body moved verbatim apart from the `self`→`run` receiver rename,
  delegated to from the class). All other top-level definitions
  verified byte-identical (AST comparison); `run_onboard`, `main`,
  and the `agentic-rag-onboard` entry point unchanged. Facade
  identity + CLI pinned by `test_onboarding_facade.py`. Item #3
  complete with 3b.

### #4 Re-check orjson pip-audit ignores (issue #25)
- Temporary exact-ID ignores (`PYSEC-2026-4403..4406`) live in
  `.github/workflows/security.yml` and `release.yml` because orjson
  3.13.0 (via pinecone) has four advisories with no fixed release.
- **Re-checked at plan draft (2026-12-11): still unfixed** — latest
  PyPI release remains 3.13.0 and OSV lists
  `last_affected: 3.13.0` for PYSEC-2026-4403. Expected outcome of
  this item is therefore most likely "evidence refreshed, ignores
  kept, #25 stays open" — that is a valid completion.
- Change (only if a fixed release exists at implementation time):
  remove the four `--ignore-vuln` flags from both workflows, prove
  bare `pip-audit` passes in CI, close #25 with the evidence.
- Acceptance: either (a) ignores removed + bare audit green +
  #25 closed, or (b) ignores retained with dated re-check evidence
  recorded here and #25 explicitly still open. Never remove on
  hope; never widen the ignore set.
- **Implemented (item #4 PR — outcome (b)):** re-checked 2026-12-12:
  PyPI latest orjson is still 3.13.0; OSV ranges for
  PYSEC-2026-4403/4405/4406 end at `last_affected: 3.13.0` and
  4404 lists 3.13.0 among affected versions; a bare local
  `pip-audit` still reports all four IDs (the only other local
  findings are stale-venv pillow entries that CI's fresh resolve
  does not hit). Ignores unchanged in both workflows (comment
  evidence refreshed); #25 remains open with the re-check posted
  as an issue comment.

### #5 Golden-path duration record & watch
- Baseline recorded at plan draft (2026-12-11): last 8 completed
  golden-path runs **4.0–5.2 min** (workflow timeout 30 min).
  The poison check added ~15–30s in M8; watch for trend, not
  single runs.
- Change: record the golden-path duration in each item PR's notes
  (and update the table here at #3/close-out). Investigate (as a
  separate, behaviour-preserving optimisation decision if needed)
  if sustained duration exceeds ~10 min.
- Acceptance: baseline above plus a post-#3 measurement recorded;
  no timeout changes in this milestone without evidence.
- **Implemented (item #5 PR — duration log):** completed-run
  durations (all successful, timeout 30 min unchanged):

  | Window | Runs | Duration range |
  |---|---|---|
  | Pre-M11 baseline (at draft, 2026-12-11) | last 8 | 4.0–5.2 min |
  | M11 #1 requirements gen (PR #47 head) | 1 | 3.8 min |
  | M11 #2 run_worker move (PR #48 head + merge) | 2 | 4.4 / 4.3 min |
  | M11 #3a deployment split (PR #49 head + merge) | 2 | 4.2 / 4.2 min |
  | M11 #3b onboarding split (PR #50 head + merge) | 2 | 3.7 / 3.9 min |

  Post-#3 measurements sit inside (slightly below) the baseline
  band — the refactors introduced no golden-path regression; no
  timeout change made. Sustained watch continues under ongoing CI
  hygiene (investigate only if sustained > ~10 min).

### #6 Lean test extras (after #1)
- Add a `[test]` extras set mirroring the torch-free API requirements plus
  pytest/ruff, so the full unit suite runs without the torch stack;
  default `[dev]` keeps full local-experimentation deps. CI quality job
  switches to `[test]`.
- Acceptance: clean-venv `[test]` install collects (no import errors) and
  passes the suite; `[dev]` behaviour unchanged.
- **Implemented (item #6 PR):** extras are additive, so the base
  dynamic dependencies now read the generated `requirements-api.txt`
  (slim set; Docker unaffected — images install requirements files
  and this package `--no-deps`); `[dev]` regains the denylist
  packages (streamlit/sentence-transformers/langchain-huggingface)
  plus all dev tools, so `.[dev]` installs are unchanged; `[test]`
  = slim base + quality-job tooling (pytest/ruff/bandit/build).
  CI quality job switched to `.[test]` (cache path +=
  requirements-api.txt); security/release stay on `.[dev]`.
  Suite adjustments for lean envs: Streamlit AppTest case skips
  without streamlit; the lazy-embeddings test injects a fake
  `langchain_huggingface` module so its coverage runs everywhere.
  Verified in a clean venv: `.[test]` install has no
  torch/streamlit/sentence-transformers, suite passes (332 passed,
  UI case skipped), bandit + `pip check` clean, wheel metadata
  carries the full stack only under `extra == "dev"`. Golden-path
  host install (`pip install -e .`, slim base) verified by CI
  golden path on this PR.

### #7 Graph DB churn + bounded caches
- Cache one `AppDbStore` per graph (init once) instead of constructing +
  `init_db()` per retrieval/rerank invocation; bound and lock
  `_tenant_services` / `_tenant_embeddings` and `api._sqlite_limiters`
  (simple caps; values are per-tenant/per-DSN and small).
- Acceptance: init-call-count test (once per graph), concurrent tenant
  resolution test, eviction observationally neutral (lazy reload).
- **Implemented (item #7 PR):** graph caches one `AppDbStore` per
  instance (`_app_store()`, init_db once; reads still hit the DB per
  call so profile/corpus freshness is preserved); tenant
  service/embeddings caches are guarded by one RLock and FIFO-capped
  (32 services / 8 embeddings); `api._sqlite_limiters` is locked and
  capped at 16 entries. Eviction only drops the cached object —
  next use lazily rebuilds. Pinned by
  `test_graph_cache_bounds.py` (init-once counting, 16-thread
  concurrent resolution returning one service/limiter, eviction
  rebuild with correct namespace/profile).

### #8 Legacy job scopes fail closed (intentional behaviour change)
- Remove the `{"*"}` fallback for jobs with empty persisted scopes in
  `JobWorker._principal_for`: empty stays empty, so legacy rows fail
  deterministically at scope gates instead of executing with wildcard
  authority. Release note must state queued legacy jobs may need
  resubmission; no silent backfill of authority.
- Acceptance: legacy-row test (denied, handler never called); modern rows
  unchanged; fallback removed entirely (not toggled).
- **Implemented (item #8 PR — intentional behaviour change):**
  `{"*"}` fallback removed from `JobWorker._principal_for` (empty
  stays empty); the worker now denies tenant jobs with no recorded
  scopes deterministically (TaskExecutionError 403, terminal
  `failed` + `step_failed` event, handler never called) before
  stake/budget/executor paths. **Release note for the next version
  must state: queued legacy jobs enqueued before scope persistence
  will fail with 403 and must be resubmitted through the scoped API
  path; no authority is backfilled.** Existing tests that enqueued
  tenant jobs without scopes now persist `["tasks:create"]`
  (simulating the real submit path) in budgets/dispatcher/
  intake/events/health suites; demo (tenant-less) jobs and
  scheduler-materialised jobs (DEFAULT_SCOPES) are unaffected.

### #9 Login IP throttle + logging/timestamp nits (intentional where stated)
- `/auth/login` requires both the existing per-email limit and a per-IP
  limit (same limiter stores; IP from socket peer by default,
  forwarded-for honoured only behind documented proxy deployment).
- Replace import-time `_attach_request_id_filter()` mutation with logging
  configuration at lifespan startup so later-created loggers are filtered.
- Purge paths parse ISO timestamps instead of lexicographic comparison.
- Acceptance: credential-stuffing simulation (many emails, one IP → 429),
  legitimate lockout unchanged; post-startup logger carries request_id;
  mixed-offset fixture purges correctly.
- **Implemented (item #9 PR):** login checks per-IP (`login-ip:<ip>`)
  then per-email on the same limiter store/cap; client IP is the
  socket peer unless the new `AUTH_TRUST_PROXY_HEADERS` setting
  (plumbing checklist followed: config + `.env.example` + Compose
  anchor) opts in to X-Forwarded-For for documented proxy
  deployments. `_attach_request_id_filter()` import-time mutation
  replaced by `_configure_request_id_logging()` at lifespan startup
  (root handlers + existing loggers; later-created loggers carry
  request_id via root-handler propagation). Job payload/event purge
  and metrics prune/initialize now parse ISO timestamps to aware
  datetimes (naive = UTC, unparseable = keep) instead of
  lexicographic string comparison. Pinned by
  `test_login_throttle_logging_purge.py` (stuffing simulation,
  lockout unchanged, trusted-proxy IP selection, post-startup
  logger, mixed-offset fixtures for both purge paths).

### #10 Version single-source, lockfile decision, diagram into repo
- Package version aligns with the release line (`0.3.x`); FastAPI version
  reads package metadata (no `1.2.0` drift). Record the dependency-locking
  decision (generated hashed lock for the Docker image vs ranges +
  apt-upgrade-for-CVEs) with a revisit trigger.
- Commit the architecture & I/O diagram under `docs/assets/` and embed it
  in the README architecture section.
- Acceptance: OpenAPI info version == package version; decision text in
  deploy docs; README renders the diagram.
- **Implemented (item #10 PR):** version single-sourced in
  `pyproject.toml` (`0.4.0.dev0` — next release line after v0.3.0;
  release tags strip `.dev0`); FastAPI `version=` now reads package
  metadata via `_package_version()` (pyproject fallback when
  uninstalled), retiring the hardcoded `1.2.0`. Dependency-locking
  decision recorded in `deploy/README.md`: keep ranges + build-time
  pip/apt upgrades + pip-audit/Dependabot, hashed lock deferred
  with explicit revisit triggers. Architecture & I/O diagram
  committed at `docs/assets/architecture.mmd` and embedded
  identically in the README (test-pinned). Pin tests in
  `test_version_single_source.py`.

## Non-targets (unchanged discipline)

- No new features and no behaviour changes (including no
  `src/` semantics edits inside refactor PRs).
- Phase E UI template — not in this milestone's scope (deferred to
  a later milestone); the shipped `ui.py` receives fixes only.
- The real overlay application build (its own repo).
- New env settings without the plumbing checklist in the same PR.
- orjson version pinning/forking if it remains unfixed (item #4 is
  re-check-and-report unless upstream ships).

## Risks and guards

- **Facade breakage:** `python -m …deployment`, wrapper scripts and
  onboarding's deployment imports are the contract — covered by
  existing tests plus golden-path CI driving the same paths.
  Submodule cycles (deployment ↔ onboarding) must not be created;
  onboarding keeps depending on the deployment facade, not vice
  versa.
- **Silent behaviour drift in moves:** pure moves only — reviewers
  diff against `git log --follow` moves; any logic edit inside a
  move needs explicit callout or the item stops.
- **requirements generation:** denylist must stay explicit and
  small; a new dependency lands in `requirements.txt` first and
  the generator decides subset membership deterministically.
- **run_worker re-export:** the lazy wrapper must preserve
  exception types (`TaskExecutionError` mapping) and budget/span
  behaviour exactly — governance tests are the guard.

## Exit criteria

1. All five items merged separately; suite + golden-path CI green
   at every merge.
2. `requirements-api.txt` is generated output (drift-checked in
   CI); subset-parity test retained and passing.
3. `run_worker` implementation lives in the application layer;
   `domain.workers.run_worker` import path unchanged and working;
   domain module free of observability imports.
4. `deployment.py`/`onboarding.py` sizes roughly halved by
   cohesion behind facades; all module/CLI paths preserved
   (`python -m agentic_rag_platform.deployment ci-golden-path`
   verified).
5. orjson item closed either way with evidence: ignores removed
   and #25 closed, or ignores kept with dated evidence and #25
   open.
6. Golden-path duration baseline + post-split measurement recorded
   here; sustained-duration watch handed to ongoing CI hygiene.
7. Lean `[test]` install runs the suite torch-free; no `{"*"}` fallback
   remains outside the documented owner/admin and demo-anonymous scopes;
   package/API versions agree; architecture diagram renders in the README.
