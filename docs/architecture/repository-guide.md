# Repository guide

This guide explains where application code, operational configuration, and
delivery controls live in the repository. For runtime and extension
boundaries, see the [architecture overview](./overview.md).

## Top-level files

| Path | Purpose |
|---|---|
| `README.md` | Project summary, setup, API examples, shipped scope, supported topologies, and known limits |
| `NOTICE` | Licence statement (all rights reserved; evaluation viewing welcome) |
| `pyproject.toml` | Python package metadata (base deps = generated `requirements-api.txt`; `[dev]` full stack, `[test]` lean torch-free), CLI entry points, and tool configuration |
| `requirements.txt` | Runtime dependency ranges used by the package and container |
| `Dockerfile` | Split non-root `api` (torch-free) and `ui` image targets |
| `config/retrieval-profiles.yaml` | Versioned retrieval-profile registry (`bootstrap-general` default) |
| `SECURITY.md` | Vulnerability reporting and security expectations |
| `CONTRIBUTING.md` | Local development and contribution workflow |
| `.env.example` | Names and safe defaults for local environment variables; copy to ignored `.env` |
| `.gitignore` | Excludes local secrets, data, model files, state, and build artifacts |
| `.dockerignore` | Prevents local-only content from entering the Docker build context |
| `.secrets.baseline` | Baseline for detecting newly introduced secrets |
| `.pre-commit-config.yaml` | Local formatting, file hygiene, and secret checks |
| `.python-version` | Preferred Python version for version managers |
| `.editorconfig` | Shared editor whitespace and newline settings |
| `.gitattributes` | Git text and line-ending normalization |

## Application package

Application code is under `src/agentic_rag_platform/`. The `src` layout
keeps imports representative of an installed package rather than relying
on the repository root being on `sys.path`.

| Path | Responsibility |
|---|---|
| `api.py` | FastAPI app: health/readiness, auth dependencies with AND scope checks, legacy query endpoint, typed task endpoints, async job endpoints, monitoring |
| `ui.py` | Streamlit chat client with login gate when the API requires auth |
| `config.py` | Central typed settings; `DEPLOYMENT_PROFILE=accelerator` validates fail-closed at startup |
| `retrieval_profiles.py` | Retrieval-profile registry loading and validation |
| `domain/tasks.py` | Request, response, citation, and result schemas for `retrieve_answer`, `extract`, `compare` |
| `domain/profiles.py` | Versioned retrieval-profile contracts and hard constraints |
| `domain/workers.py` | WorkerSpec contract, WorkerRef, bounded WorkerRegistry, per-job budget context; delegating `run_worker`/`is_transient_error` compatibility wrappers |
| `application/worker_execution.py` | Worker execution governance (timeout/threadpool, transient retries, budget check, span/token attribution) — canonical `run_worker` implementation |
| `application/workflows.py` | Explicit bounded workflow registry; handlers compose workflow-step workers |
| `application/workers.py` | Workflow-step workers (extraction/comparison generation, schema validation, rendering, intake guard) and shared payload/validation helpers |
| `providers/vector_store.py` | `VectorStore` port and Pinecone adapter |
| `providers/pgvector_store.py` | pgvector adapter with hybrid keyword search for RRF fusion |
| `providers/embeddings.py` | Embedding provider port; HuggingFace and ONNX adapters with pinned revisions |
| `providers/llm.py` | OpenAI-compatible LLM provider construction |
| `providers/reranking.py` | Reranker port; lexical, cross-encoder, and ONNX adapters |
| `retrieval/service.py` | Profile-driven retrieval execution (candidates, fusion, rerank, expansion) |
| `retrieval/graph.py` | LangGraph generation/critic workflow; schema-bound critic with bounded fallback; nodes resolved via the graph worker registry |
| `retrieval/graph_workers.py` | Graph-node WorkerSpecs wrapping ProductionAgentGraph node methods (DTO adapters) |
| `retrieval/pipeline.py` | PipelineSpec/registry and the LangGraph compiler; compiled default pipelines + named route predicates |
| `retrieval/query_planner.py` | Deterministic query-planning utilities (intent sub-query formation, rewrite evidence-gap fallback) |
| `retrieval/embeddings.py` | Lazy embedding wrapper used by the graph |
| `ingestion/service.py` | Ingest entry point: resolves tenant context, then composes the staged workers; re-exports load/vector helpers |
| `ingestion/framework.py` | Staged ingestion workers (load → chunk → embed → upsert → activate) and their DTOs |
| `ingestion/sources.py` | SourceSpec contract + sources-file loader + scheduler registration for overlay listing sources |
| `ingestion/chunkers.py` | Token-aware recursive chunker implementations |
| `auth/store.py` | App DB schema: tenants (incl. Milestone 8 stake columns), users, memberships, closed role enum + role→scope mapping, API keys, refresh sessions, tenant profiles/corpus |
| `auth/service.py` | Principal resolution for disabled/local/OIDC/API-key modes; role-derived scopes |
| `auth/passwords.py` | Argon2id password hashing |
| `auth/tokens.py` | HS256 JWT access tokens and rotating refresh sessions |
| `auth/oidc.py` | JWKS-based OIDC verification and just-in-time user linking |
| `auth/rate_limit.py` | Rate limiters: in-memory, SQLite, and shared Postgres store |
| `auth/cli.py` | `agentic-rag-auth` provisioning CLI (tenants, users, API keys) |
| `jobs/worker.py` | `agentic-rag-worker`: lease/heartbeat job execution with job-scoped principal, stake-aware claim-time routing, and telemetry |
| `jobs/dispatcher.py` | Pure (task_type × stake preset) → pipeline routing table with fail-closed unknown presets |
| `jobs/health.py` | Health alert detectors (lease spike / stall / zero-output) and log+webhook emission that never blocks execution |
| `profiling/fingerprint.py` | Corpus signal extraction for the profiler |
| `profiling/models.py` | Profiler requirement/result models |
| `profiling/selector.py` | Advisory profile-dial recommendation (`agentic-rag-profile-corpus`) |
| `evaluation/models.py`, `evaluation/runner.py` | Offline retrieval-quality harness: Recall@k, MRR, nDCG, latency (`agentic-rag-evaluate`) |
| `observability/tracing.py` | OpenTelemetry spans, LLM payload opt-in, per-request token usage accumulator |
| `storage/jobs.py` | DB-backed durable job queue (leases, idempotency, persisted scopes, dead-letter + `job_events` audit, payload/event purge) |
| `storage/schedules.py` | `scheduled_jobs` store: cron schedules materialised idempotently into jobs by the worker poller (skip-missed) |
| `storage/request_metrics.py` | Tenant-scoped request/job telemetry and dashboard aggregates (incl. token totals) |
| `storage/active_namespace.py` | Active-corpus manifest adapter (demo profile) |
| `storage/prune.py` | Stale staging-namespace cleanup |
| `deployment.py` | Shared deployment core facade (Milestone 11 #3a): re-exports the full surface below and keeps the `-m agentic_rag_platform.deployment` CLI (used by ps1/sh wrappers, onboard CLI, CI) |
| `deployment_env.py` | Deployment env handling: env-file loading, secret merge, forced-topology env building, accelerator validation, model probe, `DeploymentError` |
| `deployment_compose.py` | Compose provisioning: compose subprocess helpers, seeding/ingest, Postgres+RLS, stack startup, `start_accelerator` |
| `deployment_smoke.py` | Accelerator smoke client (`run_smoke`) |
| `deployment_ci.py` | CI golden path (`ci_golden_path`, fake-model fixture, ephemeral project/secrets) |
| `onboarding.py` | `agentic-rag-onboard` facade (Milestone 11 #3b): re-exports stages/evidence surface, keeps `run_onboard` + CLI `main` |
| `onboarding_stages.py` | Onboarding config, resumable ledger, stage list, and `OnboardRun` stage implementations |
| `onboarding_evidence.py` | Redacted evidence pack builder (`build_evidence_pack`), delegated to by `OnboardRun._evidence_pack` |
| `stake_profile.py` | StakeProfile contract, built-in presets, env generation, settings resolver |
| `conformance.py` | Shipped worker conformance kit (`assert_*` helpers + dummy specs, versioned compatibility surface) — overlay repos import it from the installed wheel |

The workflow registry is intentionally bounded in code. Adding a task
means defining its typed contract, implementing and registering its
workflow, then covering it with tests; it does not create an unbounded
autonomous agent.

## Tests

| Path | Purpose |
|---|---|
| `tests/unit/test_core.py` | Core config, graph routing, and critic verdict parsing |
| `tests/unit/test_tasks.py` | Task schemas, registry routing, workflow outputs, malformed-critic warnings |
| `tests/unit/test_auth.py` | Password/JWT/OIDC/API-key auth, role scopes, AND scope semantics, job-read gate, fail-closed profile validation, rate limiters |
| `tests/unit/test_tenant_isolation.py` | Tenant routing, namespace derivation, cross-tenant denial |
| `tests/unit/test_graph_cache_bounds.py` | One AppDbStore per graph (init once), locked/bounded tenant+limiter caches, concurrent resolution, lazy eviction |
| `tests/unit/test_login_throttle_logging_purge.py` | Login per-IP throttle + trusted-proxy IP, lifespan request_id logging, mixed-offset purge comparisons |
| `tests/unit/test_version_single_source.py` | OpenAPI==package version, README diagram == docs/assets source, lockfile decision present |
| `tests/unit/test_jobs.py` | Durable queue: leases, retries, idempotency, cancellation, persisted scopes, worker telemetry |
| `tests/unit/test_profiles.py` | Profile registry, inheritance, and hard constraints |
| `tests/unit/test_retrieval_service.py` | Hybrid retrieval, RRF fusion, reranking, parent expansion |
| `tests/unit/test_pgvector_store.py` | pgvector adapter behaviour with a doubled connection |
| `tests/unit/test_profiling.py` | Corpus profiler and selector recommendations |
| `tests/unit/test_evaluation.py` | Golden-set evaluation metrics |
| `tests/unit/test_request_metrics.py` | Telemetry recording, dashboard aggregates, token totals |
| `tests/unit/test_tracing.py` | Span attributes and LLM usage accounting |
| `tests/unit/test_workers.py` | WorkerSpec contract validation, registry semantics, WorkflowStep worker-ref backward compatibility |
| `tests/unit/test_graph_workers.py` | Graph/workflow worker registration, substitution seams, tenant propagation through workers |
| `tests/unit/test_pipeline.py` | PipelineSpec validation, compile-time failures, compiled routing equivalence (valid/retry/reject, retrieval-only) |
| `tests/unit/test_query_planner.py` | Query-planner pure functions, planner worker registration, graph-node composition (intent/rewrite fallback) |
| `tests/unit/test_verifiers.py` | Verifier workers: source-key normalization, verdict-shape checks, citation consistency |
| `tests/unit/test_ingestion_framework.py` | Staged ingestion workers (load/chunk/embed/upsert/activate), substitution seam, end-to-end composition with fakes |
| `tests/unit/test_overlay_spike.py` | Reference spike end to end: sources → scheduler → dispatcher routing → pipeline → ingestion → evaluation |
| `tests/unit/test_sources.py` | SourceSpec validation (secret-free URLs, cron, duplicates), loader, scheduler registration/materialisation |
| `tests/unit/test_worker_governance.py` | Per-worker timeout/retry policy, span + token-delta attribution, TaskExecutionError mapping, graph timeout propagation |
| `tests/unit/test_worker_execution_layering.py` | run_worker lives in application layer; domain.wrapper delegates and the domain module stays observability-free |
| `tests/conformance/` | Re-export shim over `agentic_rag_platform.conformance` keeping the in-repo import path (canonical home is the shipped package module) |
| `tests/unit/test_worker_conformance.py` | Conformance-kit consumer tests on dummy workers + external-style worker/pipeline proof |
| `tests/unit/test_stake_persistence.py` | Tenant stake persistence (store/CLI/migration) and per-tenant purge retention |
| `tests/unit/test_dispatcher.py` | Stake routing resolution, fail-closed unknown presets, worker claim-time routing to dummy pipelines |
| `tests/unit/test_job_budgets.py` | Per-job budget resolution/checks, mid-pipeline exhaustion, worker deadline failures, preset defaults |
| `tests/unit/test_job_events.py` | Job lifecycle event sequences (success/retry/dead-letter/budget-blocked), events endpoint scoping, event purge |
| `tests/unit/test_scheduler.py` | Schedule due/materialise semantics (fake clock), idempotent firing, CAS advancement, skip-missed, worker poller integration |
| `tests/unit/test_health_alerts.py` | Alert detectors (fake clocks), webhook emission/failure isolation, worker stall/spike/zero-output integration |
| `tests/unit/test_intake_guard.py` | Intake guard validation (no-leak errors), worker claim-time deterministic failure, scheduler-template blocking |
| `tests/unit/test_deployment.py` | Deployment-core env forcing/validation, fake-model heuristics, smoke-client flow |
| `tests/unit/test_deployment_facade.py` | Deployment facade identity (re-exported objects) + `-m deployment ci-golden-path` CLI preservation |
| `tests/unit/test_deployment_config.py` | Compose api/worker environment parity via the shared env anchor |
| `tests/unit/test_stake_profile.py` | StakeProfile presets, regulated floors, precedence, settings resolution |
| `tests/unit/test_onboarding.py` | Onboard approval gate, ledger resume, evidence-pack redaction |
| `tests/unit/test_onboarding_facade.py` | Onboarding facade identity + module CLI preservation |
| `tests/unit/test_prompt_injection_fixtures.py` | Prompt-injection plumbing regression fixtures (labelled not resistance proof) |
| `tests/unit/test_prune.py` | Namespace prune safety rules |
| `tests/integration/test_pgvector_live.py` | Live pgvector round-trip; runs only when `TEST_PGVECTOR_DSN` is set |
| `tests/fixtures/golden-set.json` | Reviewable question/expected-source set for offline evaluation |

Tests use mocks for external services; they must not require Pinecone or
Postgres credentials, private documents, or a running model (the single
live integration test is opt-in via `TEST_PGVECTOR_DSN`).

## Deployment, scripts, and documentation

| Path | Purpose |
|---|---|
| `deploy/compose.yaml` | Demo profile (`api`/`ui`) and accelerator profile (`api`/`ui`/`worker`/`postgres` pgvector) with full env passthrough and loopback-only ports |
| `deploy/postgres-init.sql` | Least-privilege roles (`rag_owner`/`rag_app`), pre-provisioned `rate_hits` table |
| `deploy/postgres-rls.sql` | Row-level security policies for tenant tables |
| `deploy/README.md` | Deployment overview, profiles, dependency-locking decision, and production caveats |
| `docs/assets/architecture.mmd` | Canonical architecture & I/O diagram source (embedded identically in README) |
| `scripts/start-demo.ps1` | Demo-profile first boot (Pinecone + host model server) |
| `scripts/start-accelerator.ps1` | Accelerator golden-path first boot: forces `DEPLOYMENT_PROFILE=accelerator` + pgvector, defaults rate limiting on, refuses the default Postgres password, seeds the tenant, ingests as owner, applies grants/RLS, starts the stack |
| `scripts/smoke-accelerator.ps1` | End-to-end accelerator smoke: login → tenant query → async job via worker → tenant telemetry → cross-tenant negatives |
| `scripts/load_test.py` | Local load-check helper |
| `scripts/fake_model_server.py` | Deterministic fake OpenAI-compatible model fixture for CI/smoke (no host llama-server) |
| `scripts/generate_requirements_api.py` | Generates `requirements-api.txt` from `requirements.txt` (denylist: streamlit/torch stack); `--check` drift guard |
| `scripts/start-accelerator.sh`, `scripts/smoke-accelerator.sh` | Bash wrappers over the shared Python deployment core |
| `docs/architecture/overview.md` | Ports/adapters, profile-driven retrieval, tenant routing, job lifecycle, worker/pipeline/dispatcher model, overlay application pattern, Agent Studio control plane, topologies |
| `examples/overlay-spike/` | Disposable reference overlay spike (fixture sources, parser+rules workers, pipeline, composition root) — contract proof, not a product |
| `docs/architecture/repository-guide.md` | This file and codebase map |
| `docs/architecture/chunking-embedding-retrieval-strategy.md` | Chunking/embedding/retrieval strategy decisions |
| `docs/architecture/pilot-hardening-plan.md` | Milestone 5 gates G1–G4, claims register, pilot metrics |
| `docs/architecture/milestone-6-plan.md` | Milestone 6 delivered scope (#7→#6→#5a→#3→#5b→#1→#2→#4), claims updates, carried limits |
| `docs/architecture/milestone-11-plan.md` | Milestone 11 scope: behaviour-preserving refactor (requirements generation, run_worker layering, god-module splits, orjson re-check, golden-path duration) |
| `docs/architecture/milestone-12-plan.md` | Milestone 12 scope: Governed Agent Studio — AgentSpec contract/registry, studio scopes, declarative template handlers + compiler, draft-only Creation Agent + validators + sandbox, publish/disable/rollback, Studio API/UI (control plane; runtime stays the existing dispatcher) |
| `docs/architecture/remediation-goals.md` | Measurable goals and acceptance criteria per milestone |
| `docs/architecture/branching-strategy.md` | Branch, pull-request, protection, and release flow |
| `docs/adr/0001-src-layout-and-release.md` | Package layout and release-boundary decision |
| `docs/adr/0002-response-cache-strategy.md` | Response-cache decision: parked pending measured repeat rates |
| `docs/security/threat-model.md` | Assets, trust boundaries, threats, mitigations, explicit non-claims |
| `docs/runbooks/poc-demo.md` | Build, deploy, verify, and present a local POC |
| `docs/runbooks/backup-restore.md` | Backup and restore procedures for pilot data |
| `docs/runbooks/studio-rehearsal.md` | Agent Studio rehearsal: create → sandbox → approve → invoke → disable/rollback, plus failure drills |
| `docs/reports/sample-evaluation-report.md` | Stamped sample evaluation report over the synthetic demo corpus |
| `.github/workflows/ci.yml` | Python-version matrix, lint, tests, package checks, container configuration validation |
| `.github/workflows/security.yml` | Dependency review/audit, Bandit, secret scanning, container scanning |
| `.github/workflows/codeql.yml` | CodeQL analysis |
| `.github/workflows/release.yml` | Tag-triggered GHCR container publication with SBOM, provenance attestation, and GitHub Release |
| `.github/dependabot.yml` | Scheduled dependency and GitHub Actions update proposals |
| `.github/CODEOWNERS` | Default code ownership |
| `.github/pull_request_template.md` | Pull request description and validation checklist |

The release workflows publish images; they deploy to no cloud
environment. Compose is a controlled single-host deployment for demo and
consultant-led pilots, published with the known limits in the README.

## Local-only data and state

The following paths are created or populated locally and are not intended
for Git:

- `.env`: credentials and local settings; start from `.env.example`
  (`.env.accelerator-smoke` is a git-ignored variant for the accelerator smoke).
- `data_source/`: approved documents to ingest; the Compose API mounts
  this directory read-only.
- `.state/`: local active-corpus manifest when running outside Compose.
- `models/`: optional local model files; these are not distributed with
  the application.
- Compose named volumes: `corpus-state` (app DB, request metrics, active
  namespace), `embedding-cache` (Hugging Face/ONNX model cache), and
  `pgdata-accelerator` (pgvector data for the accelerator profile).

Do not add real credentials, proprietary documents, or model weights to
the repository. Review [SECURITY.md](../../SECURITY.md) before using
sensitive data.
