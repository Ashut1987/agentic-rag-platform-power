# Milestone 11 — Behaviour-Preserving Refactor & Carried Follow-ups

- Status: **Proposed** (drafted 2026-12-11 from user scope, after Milestone 10 merged in PRs #40–#43 and v0.3.0 released; UAT fix PR #45 also merged)
- Baseline: `main` @ `3b2c692` (324 unit tests green: 323 + UAT feedback-rendering regression)
- Target: clear the carried refactor/maintenance follow-ups from
  Milestones 6–9 with **zero behaviour change**: single-source
  requirements generation, execution-layer correction for
  `run_worker`, cohesion splits of the two god modules behind
  import-preserving facades, the orjson audit re-check (issue #25),
  and golden-path duration tracking.
- Process: **one PR per item**, suite + golden-path CI green at every
  merge. **Behaviour-preserving only** — if an item uncovers a
  behaviour question, it stops and becomes a separate decision, it
  is not folded in. No new features; no new env settings without the
  plumbing checklist in the same PR (settings → `.env.example` →
  Compose passthrough → accelerator validation → docs).

## Delivered (none yet — plan)

| # | Item | Gain | Effort |
|---|---|---|---|
| 1 | Requirements single-source generation (`requirements-api.txt` generated from `requirements.txt`) | Drift-proof slim image deps | S–M |
| 2 | Move `run_worker` execution to the application layer (domain re-export kept) | Correct layering; domain no longer imports observability | S |
| 3 | Split `deployment.py` / `onboarding.py` by cohesion behind facades | God-module retirement without breaking CLIs/imports | M–L |
| 4 | Re-check orjson pip-audit ignores (issue #25) | Remove temporary ignores iff upstream fixed | S (conditional) |
| 5 | Record golden-path duration (baseline + per-item watch) | Early warning on the ~5 min CI path vs 30 min timeout | XS |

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
  (`requirements-api.txt`) is unchanged.
- Acceptance: generator output committed and idempotent
  (regenerate → zero diff); subset-parity test kept and passing
  (extended, not weakened); slim-image dependency set identical to
  today's (prove by diffing generated vs current file — expected
  diff is header/comments only).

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
