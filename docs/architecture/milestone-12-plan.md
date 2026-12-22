# Milestone 12 — Governed Agent Studio (control plane on the existing kernel)

> **Coding-agent entry point — read this first.**
> This plan implements the approved product decision (2026-12-19): **one Bootstrap
> Accelerator; Agent Studio is an optional advanced module, not a second accelerator
> and not a fork.** Follow the item sequence (§Items) with **one PR per item**,
> suite + golden-path CI green at every merge, architect review before merge.
> Hard invariants: (1) the existing deterministic dispatcher/`JobWorker` remains the
> only runtime master — the Creation Agent never routes, publishes, or executes
> client work at runtime; (2) the kernel stays generic — **no overlay/domain names
> in kernel code, docs, settings, or defaults** (domain templates/sources/cases
> live in overlay repos); (3) MVP is declarative/allowlisted templates only — no
> arbitrary code generation, no unapproved connectors/MCP; (4) any new env setting
> follows the plumbing checklist in the same PR (settings → `.env.example` →
> Compose passthrough → accelerator validation → docs). Stop at each item's
> acceptance gate and report deviations with rationale instead of improvising.

- Status: **Complete** (drafted 2026-12-19; items #1–#8 shipped — #8 hardening/
  docs/evidence lands with the final PR; Phase 0 decisions D1–D3 and D6 frozen
  2026-12-20 (AT) — see Appendix B; D4–D5 remain deployment-time decisions
  for the pilot overlay, by design)
- Baseline: `main` @ `5d504be` (v0.4.0 line; Milestone 11 complete)
- Target: clients' trained maintainers create bounded agents from simple text or
  templates; a draft-only Creation Agent proposes an `AgentSpec`; deterministic
  validators + sandbox evaluation + human approval publish it as a versioned
  `WorkerSpec`/`PipelineSpec` executed by the existing master dispatcher.
- Process: one PR per item, behaviour of existing paths unchanged unless an item
  states otherwise. No new feature jumps the queue ahead of the measurement and
  governance for the previous one (freeze rule).

## Background & decisions (frozen)

| # | Decision | Rationale |
|---|---|---|
| D1 | One accelerator; Studio = optional module (Advanced Edition packaging allowed) | Avoids brand/architecture split; reuses kernel governance end-to-end |
| D2 | Control plane ≠ runtime plane | Creation/validation/publishing lives outside request execution; runtime invariant preserved |
| D3 | MVP = declarative templates only | Arbitrary code/MCP before governance exists would contradict the platform thesis |
| D4 | Kernel stays generic; first consumer is an overlay tenant | Preserves no-fork overlay pattern (Milestone 10) |
| D5 | Creator ≠ approver (separation of duties) | Self-published agents would bypass the evaluation gate |

Deliberately not this milestone: LLM-chosen routing, runtime self-modification,
dynamic/YAML-loaded behaviour, plugin loading, multi-agent free-running loops,
production auto-tuning. (Consistent with Milestone 7–10 non-targets.)

## Item map

| # | Item | Gain | Effort |
|---|---|---|---|
| 0 | Phase 0 — decision freeze (templates, scopes, pilot tenant, creation-model tier) | Prevents scope drift before code | XS (architect) |
| 1 | `AgentSpec` contract + lifecycle + registry (app-DB, checksummed, immutable versions) + conformance helpers | Versioned compatibility surface for agent definitions | M |
| 2 | Studio scopes in closed role enum (`agents:create/test/read/publish/disable`) + maintainer mapping | Least-privilege control plane; kernel stays closed-enum | S |
| 3 | Declarative template handlers + `compile_agent()` (per-tenant WorkerSpec/PipelineSpec registration, fail-closed tenant checks) | Published agents run as ordinary governed workers | M–L |
| 4 | Creation Agent worker (draft-only, structured output) + deterministic validator pipeline | Text → validatable draft; LLM output treated as untrusted |
| 5 | Sandbox evaluation runner (capped budget, persisted evidence per version) | Publish gate evidence (citations, refusals, tokens, latency) |
| 6 | Publish/disable/rollback operations (compile-on-publish, registry eviction, active-pointer rollback) | Safe lifecycle without redeploys |
| 7 | Studio API + UI (wizard, draft editor, sandbox view, approval queue, lifecycle actions) | Client-usable surface; monitor integration |
| 8 | Hardening: threat-model update, runbook variant, claims-register entries, load/latency smoke | Evidence and honest shipped-vs-roadmap labelling |

## Item detail

### #0 Phase 0 — decision freeze (architect, no code)

Freeze before PR #1 opens:

- MVP template subset (proposed default: `qa_retrieval`, `summarise`,
  `extract_structured` first; `classify`/`compare`/`report` only if PR #3 handlers
  validate cheaply against existing workflows).
- Scope additions and role mapping (§#2 default below); separation-of-duties on,
  break-glass admin publish off unless sponsor enables (audited either way).
- Pilot tenant = first overlay consumer (templates/sources/golden cases supplied
  by that overlay repo — kernel ships none).
- Creation Agent model tier for POC (deployment config alias; pilot provider
  follows the residency decision in the overlay plan, not this milestone).

Acceptance: decisions recorded in this file's Status header (date + initials);
coding agent does not start #1 until freeze is marked done.

### #1 AgentSpec contract + registry

- Pydantic `AgentSpec` (`extra="forbid"`): `name` (slug pattern, tenant-unique,
  immutable), `version`, `template_id` (allowlisted), `purpose`, bounded
  `input_schema`/`output_schema` (allowlisted field/output shapes only),
  `sources` (tenant-owned profile/source ids), `prompt` (template id + bounded
  parameters; client text is untrusted data), `guardrails`
  (citation-required, refusal mode, filters), `model_tier` (alias only — never a
  raw vendor model string), `budget` (timeout/tokens/LLM calls, ceiling-checked),
  `permissions`, `evaluation` cases, `status`, plus SHA-256 `checksum` over the
  canonical JSON.
- Lifecycle: `draft → validating → sandbox → pending_approval → published |
  rejected`, plus `disabled` and rollback-by-pointer. Published versions are
  immutable; edits create new drafts.
- Storage: app-DB tables `agents` (identity/current pointer) +
  `agent_versions` (immutable spec JSON + checksum + status) + transitions via
  the existing audit helper (metadata only).
- Conformance kit (`conformance.py`, versioned surface): spec round-trip,
  checksum stability, validator rejection cases, lifecycle transition guards.

Acceptance: contract tests green (valid spec round-trips; unknown
template/field/source, over-budget, cross-tenant source id, and illegal
transitions all reject deterministically); no runtime execution yet; kernel
genericity grep gate (no overlay/domain names in kernel additions).

### #2 Studio scopes

- Extend the closed role enum's scope mapping only (roles themselves unchanged):
  `maintainer += {agents:create, agents:test, agents:read}`;
  `reader += {agents:read}` (published agents of own tenant only);
  `ingestor`/`monitor` unchanged; `owner`/`admin` keep `*`.
- `agents:publish` and `agents:disable` are held by owner/admin (`*`) in MVP;
  publish additionally enforces creator ≠ approver in the service layer
  (break-glass override is deployment-configured, audited with reason).
- Scope checks reuse `require_scopes` AND-semantics; execution of published
  agents keeps existing task scopes.

Acceptance: scope-mapping unit tests (maintainer create/test, reader read-only,
SoD rejection, `*` passthrough, unauthenticated 401 in auth modes); existing
auth tests unmodified and green.

### #3 Declarative handlers + compiler

- Generic trusted handlers per MVP template, composed from existing units:
  `qa_retrieval` (existing answer pipeline), `summarise` (retrieval-optional +
  summarise worker + formatter), `extract_structured` (existing extract
  generation/validation workers), and — only if Phase 0 confirms — `classify`,
  `compare`, `report` (existing compare/render workers). Each handler is a
  registered `WorkerSpec` (kind, schemas, timeout, budget class,
  `tenant_scoped=True`).
- `compile_agent(spec, tenant_id)`: resolves template + validated parameters,
  cross-checks tenant against the verified principal (fail closed), registers
  tenant-qualified worker/pipeline refs, and returns refs — unknown template or
  parameter fails at compile time (same discipline as `compile_pipeline`).
- Publish path registers dispatcher routes in code (task type = agent invocation
  task); disable/rollback evict the compiled registration immediately.
- Effective budget = min(agent spec cap, stake/job budget) via existing
  `JobBudgetContext`/`run_worker` governance; spans carry agent name/version.

Acceptance: fixture agents for each MVP template publish → execute via
`JobWorker` → telemetry/token attribution recorded; cross-tenant invocation and
spec/principal tenant mismatch denied; disable/rollback effective without
restart (test-proven).

### #4 Creation Agent + validators

- Draft-only LLM worker (kind `llm`, budget class tokens): simple text and/or
  template choice in → structured `AgentSpec` draft **or** clarifying questions
  out (missing purpose/sources/output/eval cases). Structured-output binding
  where supported; tolerant parsing must never relax downstream validation.
- Deterministic validator pipeline (code, not LLM): schema → allowlists →
  source existence/enabled-in-tenant → prompt/content policy (length caps,
  injection markers, secret-shaped content rejection) → budget ceilings →
  evaluation-case coverage (≥3 cases incl. ≥1 expected refusal for
  citation-required templates). Failures return field-level reasons; no silent
  auto-fix of untrusted fields.
- Creation spend is metered (`record_llm_usage`) and charged to the creator's
  tenant budget; the worker has **no publish/execute-client-work capability**
  (capability negative tests).

Acceptance: text→draft and text→clarifying-questions contract tests; malicious
specs (injection in creation text, oversized prompt, foreign source id,
over-budget, secret-shaped strings) rejected deterministically; dummy/local
endpoint paths covered like other LLM workers.

### #5 Sandbox evaluation

- Runner compiles the draft in an isolated tenant-scoped sandbox context,
  executes evaluation cases under a hard test budget (tokens/calls/timeout),
  and persists an evidence report per version: answers, citations, refusal
  correctness, verifier outcomes, latency, tokens, estimated tier cost class.
- Publish gate: thresholds per template (e.g. citation-required templates must
  cite on answer cases and refuse on refusal cases); below-threshold drafts
  cannot transition to `pending_approval` (or can, but approval UI shows the
  failing evidence and publish still requires the gate — pick one in Phase 0
  and test it).
- Sandbox results are metadata+evidence artifacts; raw sensitive sample content
  follows existing telemetry/payload policy (opt-in only).

Acceptance: sandbox pass/fail fixtures per template; budget exhaustion stops
the run with `budget_blocked` evidence; report persisted and linked to version
checksum.

### #6 Publish / disable / rollback operations

- Approve → publish: re-validate, compile (#3), register, flip active pointer,
  audit (approver, checksum, budget snapshot, sandbox run id).
- Disable: immediate registry eviction + dispatcher route removal; in-flight
  jobs finish under their claimed leases or cancel cooperatively (existing
  job semantics — state which in the PR).
- Rollback: pointer move to a prior published version + recompile; never
  mutate stored versions.
- CLI parity for operators (`agentic-rag-agents list|show|disable|rollback`
  or equivalent under existing CLI patterns) — secret-free, scope-checked.

Acceptance: lifecycle integration test (publish → invoke → disable → invoke
denied → rollback → invoke previous version) green; audit trail complete.

### #7 Studio API + UI

- API endpoints under existing auth/scope gates: draft CRUD (versioned),
  validate, sandbox run/results, submit-for-approval, publish/reject, disable,
  rollback, list/get (tenant-scoped). No endpoint lets the Creation Agent or a
  reader publish.
- UI (accelerator profile): wizard (template or free-text entry + clarifying
  questions), bounded draft editor, sandbox evidence view, approval queue,
  lifecycle actions, per-agent usage/cost/quality links into existing monitor
  surfaces. Loopback/demo profile keeps login-gating behaviour consistent with
  the existing Streamlit/API auth posture.
- Monitor integration: per-agent/version aggregates (calls, refusals, tokens,
  latency, verifier failures) tenant-scoped behind `monitor:read`.

Acceptance: end-to-end UI test path (create → sandbox → approve → publish →
invoke as reader → disable/rollback) on the demo profile; cross-tenant and
SoD UI/API negatives covered.

### #8 Hardening, docs, evidence

- Threat model: creation-plane attacks (malicious spec/text, sandbox abuse,
  registry confusion, approval bypass) with mitigations mapped to tests.
- Runbook: Studio rehearsal variant (create → sandbox → approve → invoke →
  rollback) + failure drills (budget exhausted, publish denied, rollback).
- Claims register: Studio capabilities labelled shipped only after #1–#7 merge;
  deferred items (reader requests, connectors/MCP adapters, code-generating
  builder, multi-IdP/SAML) remain roadmap — never marketed as shipped.
- Architecture overview: control-plane vs runtime-plane section + overlay
  pattern update (overlays supply templates/sources/cases; kernel generic).
- Load/latency smoke for sandbox + publish paths; cost report per sandbox run.

Acceptance: docs reflect code exactly (overview/threat-model/runbook diffs in
the same PRs as behaviour); architect UAT script (Appendix A) passes on the
demo profile.

## Cross-cutting acceptance (the milestone is done when…)

1. A maintainer creates an agent from simple text; a reader cannot.
2. An invalid/unsafe draft is rejected deterministically with reasons.
3. Sandbox evidence exists before approval; approval by a second person publishes.
4. The published agent executes **only** through the existing dispatcher/JobWorker
   with budgets, audit and telemetry — no new runtime path.
5. Disable and rollback work without redeploy; versions are immutable.
6. Cross-tenant access, self-publish, and budget-escape attempts all fail closed
   under test.
7. Kernel remains generic: no overlay/domain names in kernel additions.
8. Existing suites (unit + golden-path CI) green on every PR; no behaviour
   change to existing task paths except additive registrations.

## Out of scope (deferred, separately approved phases)

- Reader-originated agent requests (maintainer conversion workflow).
- Connector workers (REST first; MCP only as allowlisted, schema-bound,
  audited adapter workers — read-only by default).
- Code-generating builder (draft WorkerSpec + tests as a reviewed PR).
- Multi-IdP registry / SAML (follows the kernel auth roadmap).
- Semantic answer caching for agents (exact-answer cache rules unchanged).

## Appendix A — Architect UAT script (run at #8 gate)

1. Maintainer pastes a plain-text use case → clarifying questions or valid draft.
2. Sandbox shows a cited answer **and** a correct refusal; costs visible.
3. Second person (admin/owner) approves → agent invokable by reader.
4. Reader invokes; monitor shows usage/tokens/audit for that version.
5. Malicious draft (foreign source / over-budget / injection text) rejected.
6. Creator attempts self-publish → denied (SoD).
7. Admin disables → invocation denied; rollback → prior version serves again.
8. Cross-tenant invocation attempts denied throughout.

## Appendix B — Phase 0 decision log (fill at freeze)

| # | Decision | Default proposed | Decided (date/initials) |
|---|---|---|---|
| D1 | MVP templates | `qa_retrieval`, `summarise`, `extract_structured` | 2026-12-20 (AT) |
| D2 | Studio scopes | §#2 mapping (maintainer create/test/read; publish admin/owner) | 2026-12-20 (AT) |
| D3 | Separation of duties | Creator ≠ approver enforced; break-glass audited, off by default | 2026-12-20 (AT) |
| D4 | First consumer tenant | One overlay tenant; kernel ships no domain templates | ☐ |
| D5 | Creation Agent model tier (POC) | Deployment tier config; free/local for POC, pilot provider per residency decision | ☐ |
| D6 | Publish gate strictness | Below-threshold sandbox cannot enter `pending_approval` | 2026-12-20 (AT) |

## Appendix C — Architectural-review remediation backlog (added 2026-12-21)

Source: independent architectural review (10 gaps/risks) checked against
`main` @ `fa807f1`. PR #78 closed Milestone 12 item #8 only; it did **not**
close the review items below. Status is as verified on 2026-12-21. Items are
sequenced for coding-agent PRs with architect review; nothing here authorises
a behaviour change to existing paths without its own item acceptance.

| # | Review item | Status on `main` | Planned fix | Gate |
|---|---|---|---|---|
| R1 | `__version__` footgun (`0.1.0` vs pyproject `0.4.0`) | **Fixed** - `__init__.py` now derives `__version__` from distribution metadata (pyproject fallback, mirroring `api._package_version`); drift test in `test_version_single_source.py` | Derive `__version__` from `importlib.metadata` (pyproject fallback for source trees, mirroring `api._package_version`); add a test asserting `__version__` == distribution/pyproject version so drift fails CI | Before next release tag |
| R2 | pgvector integration test opt-in (`TEST_PGVECTOR_DSN` unset in CI) | **Fixed** - dedicated `pgvector-integration` CI job (`pgvector/pgvector:pg17` service, trust auth, `TEST_PGVECTOR_DSN` set) runs the live test on every PR; DSN-gated skip retained for local runs | Add pgvector service to the PR CI job (or a dedicated integration job + nightly) and set `TEST_PGVECTOR_DSN`; keep the DSN-gated skip for local runs | Before next release tag |
| R3 | OIDC `email_verified` default `False` | **Fixed** - accelerator validation fails closed for oidc/hybrid without `OIDC_REQUIRE_EMAIL_VERIFIED=true`, unless the explicit `ACCELERATOR_ALLOW_UNVERIFIED_OIDC_EMAIL=true` documented-risk override is set (loud startup warning); regulated preset behaviour unchanged; plumbing in `.env.example`/Compose/docs | Accelerator validation: when `auth_mode` is `oidc`/`hybrid`, require `OIDC_REQUIRE_EMAIL_VERIFIED=true` unless an explicit documented-risk override is set; keep preset behaviour. Update `.env.example`/Compose/docs in the same PR (plumbing checklist) | Before regulated pilot |
| R4 | Single-host topology (SQLite app DB, shared volume) | **Known limit, correctly labelled** — overview/topologies already state single-host golden path; scale-out is roadmap | No code change in this backlog. Client material must say “single-host pilot topology”, never HA/scale-out. Revisit only with a funded multi-host requirement (shared transactional stores + gateway limiting) | Standing non-claim |
| R5 | Soft token budgets only (unmeasured usage never blocks) | **Fixed (visibility)** — dashboard aggregates now carry `calls_with_usage`/`total_calls`/`completeness_ratio` in summary and per-task-type rows, surfaced in the monitor UI; soft-cap semantics untouched (unmeasured rows still never block) | Keep soft semantics; add completeness visibility (calls with usage / total calls) to monitor aggregates so operators see blind spots. Pair with provider-side caps in deployment guidance; do not market as hard spend guarantees | P1 |
| R6 | One model endpoint; no task/tenant routing | **Partially outdated** — generator/critic models are separately configurable (`GENERATOR_MODEL`/`CRITIC_MODEL`) on one endpoint/key; Studio `model_tier` is an unconsumed alias | Roadmap: tier aliases behind the existing provider seam (small/main/strong), difficulty/verifier-failure escalation, per-tier budgets. No gateway dependency until multi-provider routing is proven necessary. `model_tier` consumption at publish is already tracked in §#8 residuals | Roadmap (bake-off first) |
| R7 | No kernel response cache (ADR 0002 parked) | **Correctly parked** — repeat-rate telemetry ships in kernel; exact-answer cache exists only in the India overlay | No kernel build until measured repeat rate crosses the ADR threshold (≈10–15%) or a client SLA requires it. Keep ADR revisit trigger; do not market overlay caching as a kernel capability | Roadmap (evidence-gated) |
| R8 | Dependency drift (`requirements.txt` → generated `requirements-api.txt` → dynamic pyproject deps) | **Guarded** — generator + `--check` drift test in CI (`test_requirements_api_matches_generator`) | No action beyond keeping the drift test. Note the manually maintained `[dev]` extras as the remaining drift surface in deploy docs if not already stated | Closed (monitor) |
| R9 | Prompt-injection fixtures are plumbing-only | **Correctly labelled** — fixtures are explicitly never resistance proof (Milestone 6 #7) | Before any safety claim: adversarial golden set against the selected production model, with measured refusal/attack-success rates. Until then keep the non-claim wording | Before safety claims |
| R10 | No conventional-commit enforcement | **Fixed (note)** — commit-message convention documented in `CONTRIBUTING.md` + PR-template checkbox; deliberately not tool-enforced at pilot stage | Optional: add a commit-message convention note to CONTRIBUTING/PR template. Do not block releases on tooling enforcement (commitizen etc.) at pilot stage | P2 / optional |

Sequencing: R1 + R2 before the next release tag; R3 before any regulated
pilot; R5 visibility with the next monitor touch; R6/R7 evidence-gated;
R4/R8/R9 standing disciplines; R10 optional. Each fix lands as its own PR
with the plumbing checklist where settings change.

### Pick-up queue for the coding agent (verified 2026-12-21)

**Start here — read this subsection first.** Work the queue top-down, **one PR
per item**, each against `main`, architect review before merge. Update this
table's Status cell in the same PR that lands the fix (never mark Fixed ahead
of merge). Kernel stays generic (no overlay/domain names); any new setting
follows the plumbing checklist (settings → `.env.example` → Compose
passthrough → accelerator validation → docs) in the same PR.

| Order | Item | Next action (exact) | Acceptance evidence |
|---|---|---|---|
| 1 | **R2 landing** (code DONE, not on `main`) | The R2 change (`16e125f`, CI job + Appendix-C Fixed row) was merged by PR #81 into branch `fix/r1-version-single-source` (merge commit `444b9d7`) — it is **not** on `main` (R1 `801a3c0` is). Land it: open PR `fix/r1-version-single-source → main` (expected diff vs `main`: `.github/workflows/ci.yml` +37 and the R2 row only), **or** cherry-pick `16e125f` onto a fresh `fix/r2-pgvector-ci` branch targeting `main`. Then delete both `fix/r1-*`/`fix/r2-*` branches. | `git merge-base --is-ancestor 16e125f main` passes; `pgvector integration (live)` check green on `main`; R2 row already reads Fixed — no second docs edit needed |
| 2 | **R3 accelerator OIDC gate** | In `config.py` accelerator validation: when `auth_mode ∈ {oidc, hybrid}`, require `oidc_require_email_verified is True` unless an explicit documented-risk override env is set (name it in the PR; audit-log the override). Keep `regulated-enterprise` preset forcing `True` (already unrelaxable via stake file). Plumbing: `.env.example` + `deploy/compose.yaml` default + overview/threat-model note in the same PR | Startup-error tests for oidc/hybrid×accelerator without the flag and with override; existing auth/stake tests green; docs state the requirement |
| 3 | **R5 monitor completeness** | Extend monitor aggregates (`storage/request_metrics.py` dashboard read) with per-tenant/task usage-completeness: `calls_with_usage`, `total_calls`, `completeness_ratio`; keep soft-cap semantics untouched. Surface in existing monitor payload; no new endpoint | Aggregate unit tests (mixed measured/unmeasured rows); existing budget tests unchanged |
| 4 | **R10 commit convention** (optional, batched with any docs PR) | One-paragraph convention note in `CONTRIBUTING.md` + PR template line (`feat(M12#n): …` style). No tooling enforcement | Docs-only diff |

**Parked — do not pick up without a separate approval/evidence gate:**
R4 single-host (standing non-claim), R6 tier routing (bake-off first; consume
`model_tier` at publish per §#8 residuals), R7 kernel response cache (ADR 0002
repeat-rate trigger), R8 dependency drift (done, monitor only), R9 real-model
adversarial eval (required before any injection-resistance claim).

**Current verified state (2026-12-21):** R1 Fixed on `main` (PR #80) · R2 code
complete on stranded branch, awaiting step 1 above · R3/R5/R10 open (queue
2–4) · R4/R6/R7/R8/R9 parked/standing. No open PRs at time of writing.
