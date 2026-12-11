# Milestone 6 — Repeatable Onboarding & FinOps Completion

- Status: **Implemented** (2026-12-11) on `feature/milestone-6`, after
  the Milestone 5 hardening PR (#20) merged.
- Accepted sequence (from the joint review): #7 → #6 → #5a → #3 → #5b
  → #1 → #2 → #4. The shared Python deployment core landed inside #3
  so CI calls it directly on Linux; bash wrappers landed last (#4).

## Delivered

| # | Item | Delivered as |
|---|---|---|
| 7 | Security residuals | `OIDC_REQUIRE_EMAIL_VERIFIED` gate (enforced only where the email claim is used for linking/JIT; regulated stake preset forces it); accelerator refuses the empty/`local-token-bypass` model key (any explicit non-default value is legitimate); prompt-injection *plumbing* regression fixtures, labelled never-resistance-proof |
| 6 | Evaluation gate | Default golden set expanded to 30 questions; archetype seed sets (legal-regulatory 12, manuals-procedures 10, support-kb 12; research/code deferred pending representative corpora); `--fail-under-recall` exit-code gate; stamped sample report in `docs/reports/` (synthetic corpus only) |
| 5a | Tokens-by-task | Dashboard `by_task_type` aggregates incl. unmeasured-request counts; Streamlit monitoring table |
| 3 | CI golden path | Shared Python deployment core (`deployment.py`); deterministic fake-model fixture (`scripts/fake_model_server.py`, real ONNX embeddings retained); `accelerator-golden-path` CI job with ephemeral secrets and an ephemeral Compose project; Compose `x-common-env` anchor + parity test |
| 5b | Daily token cap | `TENANT_DAILY_TOKEN_CAP`: soft budget on *reported* tokens per UTC day, checked at API submit (429) and re-checked at worker execution (terminal 429); unmeasured usage surfaced separately, never blocks alone |
| 1 | StakeProfile Phase 1 | Contract + `private-pilot` / `regulated-enterprise` presets + custom YAML overrides; settings resolver (`apply_stake_profile`) and env generation (deployment core `--stake-file`, `start-accelerator.ps1 -StakeFile`); regulated preset forces verified-email linking. Phase 1 maps existing settings only — no new runtime behaviour, retrieval dials stay with the eval-locked profile |
| 2 | Onboard CLI | `agentic-rag-onboard`: validate → Postgres → seed → fingerprint → recommend → **human approval gate (exit 3)** → ingest → start stack → seed owners → evaluate → smoke → redacted evidence pack; resumable ledger; host-run over Compose (no Docker socket) |
| 4 | Bash parity | Thin `start-accelerator.sh` / `smoke-accelerator.sh` wrappers over the same Python core; CI `bash -n` syntax check |

## Claims register updates

**Approved additions (shipped):** operator-run one-command onboarding
with human approval and redacted evidence pack; stake presets
mapping onto existing settings; automated CI golden path with a fake
model fixture; tokens-by-task telemetry; soft per-tenant daily token
cap on reported usage; evaluation gate with `--fail-under-recall`.

**Still prohibited / not claimed:** percentage savings; semantic
response caching (ADR 0002 unchanged); LLM routing by task/tenant;
hard (pre-spend) budget guarantees — the cap is soft and blind where
endpoints don't report usage; prompt-injection *resistance* (fixtures
are plumbing regressions); self-service client onboarding (onboard is
an operator tool with a human gate); multi-host scale-out.

## Known limits carried forward

- Single-host state (SQLite app DB/metrics on a shared volume) — unchanged.
- StakeProfile is Phase 1: a mapping over existing settings, not a
  general configuration product. Preset sprawl is a named risk.
- Golden seed sets for research/code archetypes await representative
  pilot corpora; seed questions are labelled as such.
- The token cap's accuracy is bounded by endpoint usage reporting.
- Injection fixtures exercise plumbing with fake models; real-model
  behaviour sampling remains a per-pilot duty.

## Review follow-ups (non-blocking, tracked 2026-12-11)

Addressed on this branch: canonical term is **StakeProfile**
(module `stake_profile.py`, file `stake-profile.example.yaml`);
the deployment core's forced-topology list (accelerator profile +
pgvector + rate-limit defaults) is now explicit in the
`stake_profile` module docstring so its override of stake values on
the deployment path is not silent; `*.sh text eol=lf` pinned in
`.gitattributes`; the golden-path job moved to its own workflow with
path filters so docs-only PRs skip it.

Tracked, deliberately not in this PR:

- **StakeProfile Phase 1.1** - persist stake on the tenant row
  (stake columns on tenant + per-tenant retention derived from it).
  Phase 1 is mapping-only by design. Tracked alongside, from the
  Milestone 7 #5 review: promote the worker conformance `assert_*`
  helpers from `tests/unit/test_worker_conformance.py` into an
  importable `tests/conformance/` module before/as the first overlay
  application (Phase D) adds its first worker - see the follow-ups in
  `milestone-7-plan.md`. (In-repo promotion done in M9 #5; the
  packaging decision — ship `agentic_rag_platform/conformance.py` in
  the wheel vs overlay repos copying `tests/conformance/` — is
  tracked in `milestone-9-plan.md` follow-ups, due at Phase D start.)
- **God-module split** — `deployment.py` (~760 lines) and
  `onboarding.py` (~520) to be split by cohesion (core / smoke / CI)
  when next touched substantively; the shared-core seams (env,
  compose, smoke, CI) already mark the fault lines. Fold in:
  generate `requirements-api.txt` from `requirements.txt` (minus the
  UI/torch stacks) at build/release time instead of maintaining the
  curated subset by hand — the subset-parity test guards the class
  until then (drift shipped a missing croniter in M8 #5).
- **Process** — Milestone 6 landed as one ~58-file PR (mitigated by
  per-item commits). Future milestones: one PR per item.

## Non-targets (unchanged from Milestone 5)

Internet-facing multi-tenant SaaS; autonomous self-service onboarding;
multi-region active-active.
