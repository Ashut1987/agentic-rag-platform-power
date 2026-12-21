# Milestone 5 — Enterprise Pilot Hardening (P0 Remediation Plan)

- Status: Proposed (created 2026-12-10, from external critic review)
- Implementation update (2026-12-10): G1–G4 implemented on
  `feature/pilot-hardening` — accelerator Compose profile + first-boot
  script + codified smoke (`scripts/smoke-accelerator.ps1`, live-passed
  incl. cross-tenant negatives), human RBAC scopes + fail-closed
  accelerator profile, structured critic with bounded fallback retry,
  and tenant FinOps token telemetry. Remaining: formal load/security
  campaigns and multi-host gateway limiting.
- Review-remediation update (2026-12-10): G2 documentation truth pass
  complete (README scope/topologies/RBAC/known-limits, architecture
  overview, repository guide, threat model rewritten against shipped
  code); scope gates restored to AND semantics with job reads gated on
  `jobs:read` only (monitor/ingestor denied); `retrieve_answer` now
  surfaces the malformed-critic warning with `critic_passed=null`;
  `start-accelerator.ps1` forces the accelerator topology, defaults
  rate limiting on, refuses the default Postgres password, and seeds
  the tenant before ingest. Feature freeze lifted with G2.
- Baseline: `main` @ `6c74e61` (PR #17 + #18 merged; 151 unit tests green)
- Target: **8.5/10 enterprise-grade POC** — a controlled, consultant-led,
  private pilot repeatable for a second client with evidence, not heroics.
- Explicit non-targets: internet-facing multi-tenant SaaS, autonomous
  self-service onboarding, multi-region active-active.

## Definition of Done ("enterprise-grade POC")

1. A security reviewer can read the README, architecture overview, and threat
   model and get the same system the code implements.
2. A platform engineer can deploy the secure topology with one command/profile
   and verify it with smoke + isolation tests.
3. A client sponsor gets measured evidence: retrieval quality on a golden set,
   p95 latency, critic outcomes, repeat-query rate, and cost/query.
4. Tenant isolation is demonstrated by negative tests, not asserted in prose.
5. Every external claim in sales material maps to shipped code or an ADR.

## Where the critic snapshot has already moved (verified 2026-12-10)

The review was written against an earlier branch snapshot. Already landed
since: Postgres-backed rate limiting (`RATE_LIMIT_STORE=postgres`),
repeat-query-rate telemetry, ONNX embedding default + ONNX reranker for
`bge-reranker-base`, split API/UI images, tenant-scoped telemetry, terminal
job payload purge. The P0 items below are the *remaining* gaps.

## P0-1 — Golden-path deployment (platform engineering) · Effort: L

`deploy/compose.yaml` still ships only `api` + `ui`; worker, Postgres/
pgvector, RLS, and auth wiring exist in code but not in the deployment a
client would run.

- Add an `accelerator` Compose profile: `api`, `ui`, `worker` (`agentic-rag-worker`),
  `postgres` (pgvector image, hc `pg_isready`), healthchecks + internal network.
- Pass through/document: `AUTH_MODE`, `AUTH_JWT_SECRET`, `APP_DB_FILE`,
  `POSTGRES_DSN`, `VECTOR_STORE`, `RATE_LIMIT_STORE`, `RATE_LIMIT_PER_MINUTE`,
  `JOB_PAYLOAD_RETENTION_DAYS`, OIDC variables.
- First-boot initialisation (`scripts/start-accelerator.ps1`, mirroring
  `start-demo.ps1`): pgvector roles (`postgres-init.sql` as owner) → ingest as
  owner → DML grants to `rag_app` → RLS (`postgres-rls.sql`) → stack up.
- Label today's Pinecone + host llama + SQLite Compose path the **demo profile**;
  accelerator profile is the documented default for client pilots.
- Reconcile profiler: it can recommend `bge-reranker-v2-m3` (sentence-transformers
  backend) which the slim Docker API image cannot load — selector warns for
  Docker deployments until an ONNX path exists for that model.

**Acceptance:** `docker compose --profile accelerator up` healthy;
smoke proves login/API-key auth → tenant-scoped query → async job via worker →
tenant-scoped telemetry row; tenant B token cannot read tenant A jobs/corpus.

## P0-2 — Documentation truth pass · Effort: M

README "Current scope" still lists shipped features (tracing, jobs, auth) as
future work; repository guide omits `auth/`, `jobs/`, `profiling/`,
`evaluation/`, `providers/pgvector_store.py`, `storage/jobs.py|prune.py`;
overview/threat-model predate the kernel.

- Rewrite README scope + Supported topologies table (demo vs accelerator vs future scale-out).
- Rewrite architecture overview: ports/adapters, tenant routing, profile
  lifecycle, staged promotion, job lifecycle, trust boundaries.
- Update repository guide file map completely.
- Rewrite threat model: assets, trust boundaries, indirect prompt injection via
  documents, PII in chunks/prompts/job payloads, tenant isolation, model-endpoint
  trust, retention/deletion, residual risks.

**Acceptance:** a reviewer following only the docs reaches the same topology the
code runs; no doc calls a shipped feature "future work".

## P0-3 — Real RBAC scopes for humans · Effort: M

JWT/OIDC principals and the worker principal currently receive blanket
`scopes={"*"}`; only API keys are scoped. Membership roles are free text.

- Closed role enum validated at write time: `owner`, `admin`, `ingestor`, `maintainer`, `reader`, `monitor`.
- Role→scope mapping (documented, tested):

  | Role | Scopes |
  |---|---|
  | owner/admin | `*` (tenant-scoped) |
  | ingestor | `tasks:create`, `tasks:read`, `jobs:cancel`, `tenants:ingest` |
  | maintainer | `tasks:create`, `tasks:read`, `jobs:cancel`, `tenants:ingest`, `monitor:read` (ingestor + monitor:read) |
  | reader | `tasks:create`, `tasks:read`, `jobs:read` |
  | monitor | `monitor:read`, `tasks:read` |

- Worker principal gets only the scopes recorded on the job at enqueue time
  (store `scopes` on the job row), never `*`.
- Negative tests: reader cannot cancel jobs; non-monitor cannot read
  monitoring; suspended/expired API key rejected.

**Acceptance:** scope matrix documented and test-covered (least-privilege regressions pass).

## P0-4 — Fail-closed enterprise defaults · Effort: M

`AUTH_MODE=disabled`, rate limiting off, memory limiter, and the
`local-token-bypass` LLM key default are loopback-dev conveniences.

- Accelerator profile requires `AUTH_MODE != disabled` (Compose interpolation
  `${VAR:?error}` + app startup validation when `PROFILE=accelerator`), and a
  non-zero `RATE_LIMIT_PER_MINUTE` with `RATE_LIMIT_STORE=postgres|sqlite`.
- Keep loopback-dev defaults, but label them **dev only** in README/.env.example.
- Singleton settings/AuthService in app lifespan (`app.state`), removing
  per-request `load_settings()` + schema-init in dependencies.

**Acceptance:** misconfigured accelerator deployment refuses pilot traffic with
an actionable error; no per-request DB schema initialisation in the hot path.

## P0-5 — Structured critic output + LLM FinOps hooks · Effort: M

Compare generation already binds a JSON schema; both critics (graph and
compare workflows) still free-prompt + regex-parse (`parse_critic_verdict`).

- Bind critic calls to `response_format` json_schema with fallback to the
  current prompt+parse when an endpoint rejects schema binding (local
  llama.cpp compatibility), one bounded retry on malformed output.
- Malformed-after-retry ≠ evidence failure: record `critic_passed=None`
  ("not measured") + warning instead of a user-facing rejection.
- Adversarial malformed-output fixtures in tests.
- Aggregate OTEL token usage into tenant-scoped telemetry (tokens in/out,
  model, task type) via a per-request usage accumulator; dashboard gains
  tokens-by-task. Currency budgets stay roadmap — never claim them until shipped.
- Document honestly: one configured OpenAI-compatible generator+critic today;
  model routing is a P1 design item.

**Acceptance:** schema-valid critic verdicts in tests incl. adversarial fixtures;
tenant telemetry answers "tokens and latency by task this week".

## Claims Register (use verbatim in consulting material)

**Approved — shipped in code:** bounded typed workflows with citations and
critic refusal; tenant-isolated namespaces/profiles; hybrid pgvector retrieval
with RRF (Pinecone dense fallback); profile-driven chunking/embedding/reranking
with pinned revisions; profiler → advisory delta → offline evaluation; durable
async jobs (leases, retries, idempotency, cancellation, payload purge);
selectable auth (disabled-dev/local Argon2id+JWT/OIDC/API keys/hybrid);
tenant-scoped telemetry; opt-in OpenTelemetry with token-usage spans; ONNX
embedding/reranker paths; split API/UI images; versioned workers/pipelines
with per-worker governance and a conformance kit shipped in the kernel
package; master dispatcher routing by task + tenant stake with per-job
budgets, dead-lettering, `job_events` audit, cron scheduling and health
alerts; overlay applications compose kernel workers/pipelines without
kernel edits, demonstrated by the reference spike (Milestone 10);
Governed Agent Studio (Milestone 12): versioned checksummed AgentSpec
registry with immutable versions, draft-only Creation Agent with
deterministic validators, budgeted sandbox evaluation with persisted
evidence and a strict publish gate, publish/disable/rollback lifecycle
with creator≠approver separation of duties, and Studio API/UI/CLI —
published agents execute only through the existing
dispatcher/`JobWorker`.

**Qualified — deployment-dependent:** "scales via decoupled API/worker/inference"
(single-host accelerator profile today; multi-host is roadmap topology);
"private/VPC, zero retention" (deployment/provider terms per client, not a code
guarantee); "data residency" (namespace isolation shipped; region is ops choice).

**Prohibited until measured/shipped:** percentage token/latency savings;
semantic response caching (ADR 0002); LLM routing by task/tenant; per-tenant
currency budgets; "production-ready", user-count proofs, certifications;
multi-host scale-out; tool/credential brokering; dynamic or YAML-defined
worker loading (workers/pipelines/sources are registered in code only —
Milestone 10 non-claims, unchanged); Studio reader-originated agent
requests, connector/MCP adapter workers, a code-generating agent
builder, and multi-IdP/SAML for the Studio (all deferred behind
separate approvals — Studio templates are declarative and allowlisted).

## Sequencing & Gates

| Gate | Exit criteria |
|---|---|
| G1 Golden path | Accelerator Compose profile healthy; smoke + isolation tests green |
| G2 Docs truth | README/overview/guide/threat model match code; claims register adopted |
| G3 RBAC + fail-closed | Role scopes enforced; enterprise profile refuses disabled auth |
| G4 Structured critic + FinOps | Schema-bound critic; tenant token/latency reporting |

**Feature freeze until G2:** no new platform capabilities — only P0 fixes and
pilot-validation instrumentation (golden sets, repeat-rate, load results).

## Pilot Validation Metrics (collect per client)

Onboarding elapsed time (corpus received → first cited answer); Recall@5/nDCG@5
on a client golden set (≥30 questions) before/after profile delta; critic
pass/reject and unsupported-claim rates in a reviewed sample; p50/p95 latency
(sync + async); repeat-query rate (ADR 0002 cache input); tokens/query and
cost/query by task type (once FinOps telemetry lands); tenant-isolation
negative-test results.
