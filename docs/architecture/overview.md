# Architecture overview

This document describes the system as shipped in this repository: bounded
typed workflows over profile-driven retrieval, selectable authentication,
tenant-isolated corpora, durable async jobs, and tenant-scoped telemetry.
For the file-by-file map see the [repository guide](./repository-guide.md);
for assets and trust boundaries see the [threat model](../security/threat-model.md).

## Repository boundaries

```text
src/agentic_rag_platform/
  api.py                 HTTP transport, auth dependencies, lifecycle singletons
  ui.py                  Streamlit client (login-gated when auth is enabled)
  config.py              Typed settings; accelerator profile validates fail-closed
  retrieval_profiles.py  Profile registry loading (bootstrap-general default)
  domain/                Typed task contracts (tasks) and retrieval profiles
  application/           Bounded workflow registry and orchestration
  providers/             Ports and adapters: VectorStore, Embedding, LLM, Reranker
  retrieval/             RetrievalService, LangGraph graph, critic, tenant routing
  ingestion/             Document parsing, chunkers, staged ingestion
  auth/                  Store, passwords, tokens, OIDC, rate limiting, CLI
  jobs/                  Durable job worker (lease/heartbeat execution)
  profiling/             Corpus fingerprinting and advisory profile selection
  conformance.py         Shipped worker conformance kit (assert_* helpers + dummy specs)
  evaluation/            Offline retrieval-quality harness (Recall@k/MRR/nDCG)
  observability/         OpenTelemetry tracing + per-request LLM token accumulator
  storage/               App-DB job queue, request metrics, namespace prune
tests/
  unit/                  Deterministic tests with mocked external services
  integration/           Live pgvector test (skipped unless TEST_PGVECTOR_DSN set)
  fixtures/              Golden set for offline retrieval evaluation
docs/
  architecture/          Overview, repository guide, strategies, pilot plan
  adr/                   Material architecture decisions (layout, response cache)
  runbooks/              POC demo and backup/restore procedures
deploy/
  compose.yaml           Demo and accelerator Compose profiles
  postgres-init.sql      Least-privilege Postgres roles and rate-limit table
  postgres-rls.sql       Row-level security policies for the pgvector store
scripts/
  start-demo.ps1         Demo-profile first boot
  start-accelerator.ps1  Accelerator first boot (forces topology, seeds tenant)
  smoke-accelerator.ps1  Golden-path smoke with cross-tenant negatives
```

The `src` layout prevents the checkout root from masking packaging/import
errors. HTTP, task contracts, orchestration, retrieval, ingestion, auth,
jobs, and storage have separate ownership boundaries.

## Ports and adapters

Kernel behaviour sits behind small provider ports in `providers/`:

| Port | Adapters | Notes |
|---|---|---|
| `VectorStore` | Pinecone (`vector_store.py`), pgvector (`pgvector_store.py`) | pgvector also implements hybrid keyword search for RRF fusion; Pinecone deployments use dense-only retrieval |
| `EmbeddingProvider` | HuggingFace / ONNX exports (`embeddings.py`) | Pinned model revisions; allowlist enforced by profile hard constraints |
| `LLMProvider` | OpenAI-compatible endpoint (`llm.py`) | One configured generator/critic endpoint per deployment today |
| `RerankerProvider` | Lexical overlap, cross-encoder, ONNX (`reranking.py`) | `bge-reranker-v2-m3` (sentence-transformers) is a local-only path, absent from the slim Docker image |
| `Chunker` | Token-aware recursive chunking (`ingestion/chunkers.py`) | Chunk size capped by the embedding model's input limit |

Adapters are selected by the active retrieval profile, never by ad-hoc
flags at call sites.

## Profile-driven retrieval flow

1. Settings select a versioned `RetrievalProfile` (`bootstrap-general` is
   the shipped default: token-aware 384/48 chunks, `multilingual-e5-small`
   embeddings, dense candidate-20 → lexical final-5 within an ~1,800-token
   context budget). Client profiles use `extends:` deltas only; platform
   hard constraints (embedding/reranker allowlists, pinned revisions,
   token caps) always apply and are never client-overridable.
2. `RetrievalService` executes the profile: embed query → candidate search
   (dense, plus keyword candidates fused with reciprocal-rank fusion where
   the store supports it) → rerank → parent-context expansion → bounded
   context assembly.
3. The LangGraph workflow (`retrieval/graph.py`) generates an answer, then
   a critic verifies groundedness/relevance against the retrieved context.
   Critic calls bind a JSON-schema response format where the endpoint
   supports it, with one bounded plain-prompt retry on malformed output.
   Malformed-after-retry is recorded as unverified (`critic_passed=null`
   plus a warning) — a parse failure is never presented as an evidence
   failure, and never presented as a pass either.
4. Changing the embedding model or chunking requires re-ingestion into a
   new staged namespace; the previous active corpus stays live until the
   staged corpus validates. Quality of a candidate profile is measured
   offline with the evaluation harness against a golden set.

## Tenant routing and isolation

- Authenticated principals carry tenant, role-derived scopes, and user
  identity into workflow state. Tenant selection (`X-Tenant-Id` or a
  single-membership account) is required in auth-enabled modes.
- Each tenant's corpus lives in a derived namespace (`<base>-<slug>`)
  with a DB-stored tenant profile and an active-corpus manifest entry.
  A stamped-profile mismatch between request and corpus fails explicitly
  instead of silently querying with the wrong dials.
- Telemetry rows are tenant-scoped; monitoring reads require the
  `monitor:read` scope and return only the principal's tenant rows.
- The accelerator topology adds Postgres least-privilege roles
  (`rag_owner` for ingest/DDL, `rag_app` for runtime DML) and RLS
  policies as defence in depth behind the application-level tenant filter.

## Job lifecycle

Async work runs through a DB-backed queue in the app DB:

1. `POST /api/v1/tasks/async` enqueues a job with the submitter's scopes
   persisted on the job row and an optional per-tenant idempotency key.
2. The worker (`jobs/worker.py`) claims jobs under a lease with heartbeat
   renewal, rebuilds a principal from the persisted job scopes (never a
   blanket wildcard), and executes the registered workflow.
3. Transient failures retry with exponential backoff up to `max_attempts`;
   deterministic task errors are terminal. Expired leases from crashed
   workers are reclaimed. Cancellation is cooperative via
   `POST /api/v1/jobs/{id}/cancel` (`jobs:cancel` scope).
4. Job list/get require the `jobs:read` scope: readers (and tenant
   owners/admins) can inspect results; monitor and ingestor roles cannot.
5. Execution records tenant-scoped telemetry (status, latency, task type,
   retrieved/citation counts, critic outcome, LLM tokens by task) and an
   audit trail in `job_events` (queued/claimed/started/step/retry/
   budget_blocked/terminal transitions, actor-stamped, metadata only;
   `GET /api/v1/jobs/{id}/events`). Jobs whose transient retries exhaust
   land in the distinct terminal `dead_lettered` status (deterministic
   failures stay `failed`); events are purged 30 days after each job's
   payload-retention window.
   Terminal job payloads/results are purged after the configured
   retention period. When `TENANT_DAILY_TOKEN_CAP` is set, the submit
   path and the worker re-check the tenant's reported usage for the UTC
   day before spending more (soft budget: unmeasured usage is surfaced
   in telemetry but never blocks alone).

## Worker and pipeline model (Milestone 7)

Existing execution units are registered as **versioned workers**
(`domain/workers.py`): a `WorkerSpec` declares name/version, kind
(`script|model|llm|hybrid`), Pydantic input/output schemas, a handler,
and governance metadata (`timeout_s`, `max_retries`, `budget_class`,
`tenant_scoped`). Registries are bounded and code-only — duplicate
`(name, version)` registrations are rejected, and there is no dynamic
loading or YAML-defined behaviour.

- **Graph workers** (`retrieval/graph_workers.py`): the seven
  LangGraph node methods (`intent_routing`, `retrieval`, `rerank`,
  `generator`, `critic`, `rewrite`, `reject`) registered with DTO
  adapters that preserve partial state-update semantics.
- **Pipeline compiler** (`retrieval/pipeline.py`): a `PipelineSpec`
  is ordered worker refs + edges + conditional routes keyed by named
  code predicates. `compile_pipeline` resolves every worker and
  predicate up front (unknown names fail at compile time) and builds
  the `StateGraph` through the same `_trace_node` instrumentation.
  `build_graph`/`build_retrieval_graph` are compiled defaults
  (answer pipeline with the `critic_route` predicate; retrieval-only
  pipeline for extract/compare). Worker names are unique within a
  pipeline even across versions — the LangGraph node key is the name.
- **Workflow-step workers** (`application/workers.py`): extraction
  generation/validation, comparison generation, and markdown
  rendering, composed by the workflow handlers via `execute_worker`.
- **Governance** (`domain/workers.py:run_worker`): every execution
  runs under its spec timeout (async directly, sync via threadpool),
  bounded retries for timeout/connection-class failures only
  (validation/evidence failures never retry), and a `worker.<name>`
  span carrying duration, outcome, attempts, and per-worker token
  delta. A conformance kit ships inside the kernel package
  (`agentic_rag_platform.conformance`, Milestone 10 #1; re-exported
  by `tests/conformance/` for in-repo consumers) and demonstrates
  registering a new worker/pipeline following only these contracts;
  overlay applications import it from the installed wheel instead
  of copying the helpers.

## Master dispatcher (Milestone 8)

The job worker is the master dispatcher. At claim time it resolves,
in order: tenant **stake** (persisted on the tenant row — preset,
data classification, retention; NULL = deployment global), a
**route** (`jobs/dispatcher.py`: pure `(task_type, stake_preset) →
pipeline` table, task-default fallback, unknown presets fail closed
terminally), and a **job budget** (deadline/token/`max_llm_calls`
from stake-preset defaults overriding deployment settings; checked
in `run_worker` before LLM/hybrid workers and recorded per worker —
expired-before-start jobs fail terminally with a budget reason).
Execution still goes through the workflow registry handlers by
default (sync API path unchanged); a non-default stake route for
`retrieve_answer` executes the routed compiled pipeline instead.

Around that core: **dead-lettering** (transient retries exhausted →
distinct terminal `dead_lettered` status, queryable via
`?status=dead_lettered`), the **`job_events` audit trail**
(actor-stamped lifecycle transitions, `GET /api/v1/jobs/{id}/events`,
metadata only, purged 30 days after payload retention), a
**scheduler** (`scheduled_jobs` table + worker poller materialising
due cron schedules idempotently with skip-missed policy; admin via
`agentic-rag-worker schedules` CLI only), and **health alerts**
(lease-spike, stall, and zero-output detectors emitting structured
warnings plus an optional metadata-only webhook that can never block
execution). Routing remains deterministic software — by task and
stake only, never LLM-chosen.

## Overlay application pattern (Milestone 10)

An overlay application lives in its own repository and imports this
kernel as a package — the kernel is never forked per application.
Overlay applications compose kernel workers/pipelines without kernel
edits, demonstrated by the reference spike (`examples/overlay-spike/`).

An external overlay repo wires up as follows, all in code (no dynamic
or YAML-loaded behaviour, no LLM-chosen routing, no plugin loading):

1. **Workers** — define handlers with Pydantic input/output DTOs and
   register them as versioned `WorkerSpec`s in a `WorkerRegistry`
   (`domain/workers.py`). Governance (timeout, transient-only retries,
   budget class, tenant context, span/token attribution) comes from
   `run_worker`; conformance is checked with the shipped kit:
   `from agentic_rag_platform.conformance import assert_worker_contract, ...`
   (the `assert_*` set is a versioned compatibility surface).
2. **Pipelines** — compose workers in a `PipelineSpec` and compile
   with `compile_pipeline` (`retrieval/pipeline.py`); conditional
   routes are named code predicates resolved at compile time.
3. **Routing** — register stake routes on the dispatcher
   (`Dispatcher.register_route(task_type, stake_preset, pipeline,
   version)` in `jobs/dispatcher.py`); resolution stays a pure
   function of task + stake, and unknown presets fail closed.
4. **Sources** — declare listing sources in the overlay's own sources
   YAML and load them with `load_sources` (`ingestion/sources.py`).
   Canonical `SourceSpec` fields: `name`, `listing_urls`,
   `parser`, `schedule`, `doc_types`, `enabled` (listing URLs are
   secret-free http(s); the `parser` value names an overlay worker).
   `register_source_schedules` turns enabled specs into idempotent
   scheduler entries that materialise `ingest_source` jobs per fire.
5. **Ingestion/evaluation** — reuse the kernel staged ingestion
   workers (`ingestion/framework.py`) and the offline evaluation
   harness unchanged; site-specific fetching/parsing stays in
   overlay workers.

The spike exercises exactly this path end to end in CI
(`tests/unit/test_overlay_spike.py`: sources → scheduler →
dispatcher → compiled parser/rules pipeline → kernel ingestion →
evaluation) with zero kernel diff for app behaviour. If a future
overlay needs a kernel capability it does not have, that capability
lands generically in the kernel as its own change — never as an
app-shaped fork. Explicit non-claims remain: multi-host scale-out,
tool brokering/credential brokering, and dynamic loading.

## Agent Studio control plane (Milestone 12)

The Studio is an optional control plane *on* the kernel above — clients'
trained maintainers create bounded agents, but nothing about runtime
execution changes: the deterministic dispatcher/`JobWorker` remains the
only runtime master, and a published agent is an ordinary governed
worker (`agent_invoke` task) with budgets, audit, and telemetry.

- **Control plane (authoring):** a draft-only Creation Agent
  (`application/agent_creation.py`) turns plain text/template choice
  into a structured `AgentSpec` draft or clarifying questions; a
  deterministic validator pipeline (schema → allowlists → source
  existence → content policy → budget ceilings → evaluation coverage)
  rejects unsafe drafts with field-level reasons. Drafts advance
  `draft → validating → sandbox → pending_approval → published` in the
  app-DB registry (`storage/agents.py`): versions are immutable and
  checksummed, edits are new versions.
- **Sandbox gate:** the sandbox runner compiles the draft in an
  isolated registry under a hard cumulative budget and persists
  per-version evidence (answers as digests unless payload logging is
  opted in, citations, refusal/verifier outcomes, tokens, latency,
  cost class). Entering `pending_approval` requires the latest run for
  that checksum to have passed (strict gate, Phase 0 D6).
- **Publishing:** a second person (creator ≠ approver; publish/disable
  scopes are owner/admin-only in the MVP mapping) publishes via the
  lifecycle service (`application/agent_publishing.py`): re-validate →
  compile-on-publish to tenant-qualified worker/pipeline refs → flip
  the current pointer → audit. Disable evicts immediately and flips DB
  status; rollback moves the pointer to a prior published version and
  recompiles it. The Studio API (`/api/v1/agents`), Streamlit Agent
  Studio view, and `agentic-rag-agents` CLI are thin, scope-gated
  surfaces over the same service.
- **Coherence across processes:** compiled registries are in-process
  state, so store-bound dispatch verifies *published + current
  pointer* against the app DB on every invocation and lazily hydrates
  misses by compiling the published current version; worker startup
  hydrates all current published agents. The sandbox uses its own
  runner-owned registry, evicted after each run.
- **Overlay fit:** the kernel ships no domain templates, sources, or
  golden cases — overlays supply those (tenant sources, evaluation
  cases, template parameterisation) while staying generic in kernel
  code (the no-domain-names invariant). MVP templates are declarative
  and allowlisted (`qa_retrieval`, `summarise`, `extract_structured`);
  there is no arbitrary code generation, no unapproved connectors/MCP,
  and no LLM-chosen routing anywhere in the plane.

## Supported topologies

| Topology | Services | Vector store / app DB | Auth posture | Use |
|---|---|---|---|---|
| Demo | `api`, `ui` (Compose default profile) | Pinecone + local files / SQLite | `AUTH_MODE=disabled` loopback defaults | Local evaluation on one machine |
| Accelerator | `api`, `ui`, `worker`, `postgres` (pgvector) | pgvector / SQLite app DB in shared volume | Fail-closed: auth on, rate limiting on with shared Postgres limiter store, OIDC `email_verified` required for oidc/hybrid (documented-risk override available) | Consultant-led client pilot on one host (golden path) |
| Scale-out (roadmap) | Multi-host behind a gateway | Shared transactional stores for app DB, limiter, metrics | Gateway-enforced limits; OIDC expected | Design direction; single-host state is a documented limit today |

## Quality and operations

Pull requests run a Python-version test matrix, lint/format checks,
package builds, Bandit, dependency audit, secret scanning, and CodeQL.
Tagged releases build non-root split `api`/`ui` images (the API image is
torch-free; ONNX is the default embedding/reranker runtime), attach
SBOM/provenance, publish to GHCR, and add a build-provenance attestation.
Cloud deployment remains environment-specific and must use protected
environments and short-lived identity rather than static cloud keys. See
the [GitHub branching strategy](./branching-strategy.md), the
[POC demo runbook](../runbooks/poc-demo.md),
[backup/restore](../runbooks/backup-restore.md), and the
[Agent Studio rehearsal runbook](../runbooks/studio-rehearsal.md).
