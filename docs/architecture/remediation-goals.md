# Corrective feedback remediation goals

This document turns the corrective feedback in
[`code-review-fix-compose-ui-healthcheck.md`](../code-review-fix-compose-ui-healthcheck.md)
into measurable goals. It is intentionally small: the application stays a
bootstrap platform with a bounded workflow registry, and new task types are
added only when a concrete need appears.

## Principles

1. **Measure the change, not the intention.** Every goal has a baseline, a
   target, and an automated verification.
2. **Preserve the bootstrap boundary.** Phase 1 does not add autonomous agents,
   durable job storage, or new task types. It makes the existing three
   workflows correct and reusable.
3. **Make future agents additive.** The retrieval-only executor introduced in
   Phase 1 is the reusable tool future workflows should call instead of running
   the full answer/critic graph for every task.
4. **Use proxy metrics where production telemetry is not yet available.**
   LLM-call counts, timeout coverage, and test outcomes are deterministic and
   can be measured in CI before runtime dashboards are populated.

## Baseline and target

Baseline values come from the code paths in the reviewed commit. Targets are
the values Phase 1 must verify in unit tests.

| ID | Change | Metric | Baseline | Target | Verification |
| --- | --- | --- | --- | --- | --- |
| H1 | `compare` uses retrieval-only per source | Full answer/critic graph runs per compare request | 2 | 0 | Spy executor asserts the full graph is never called |
| H1 | `compare` uses retrieval-only per source | LLM calls per compare request (typical first pass) | 6 (2 × generation + 2 × critic + comparison generation + critic) | 2 (comparison generation + critic) | Generator/critic mocks counted by a unit test |
| H1 | `compare` uses retrieval-only per source | LLM calls per compare request (one rewrite, worst case) | 12 | 2 | The full graph is never invoked, so its rewrite path cannot run |
| H2 | Timeout budget covers worst case | `REQUEST_TIMEOUT_SECONDS / worst_case_llm_seconds` | 120 / 210 = **0.57** | **≥ 1.0** (default 300 / 210 = **1.43**) | Unit test plus a startup warning when the ratio is below 1.0 |
| H3 | Extraction uses a retrieval query and dedicated prompt | Retrieval query sent to the embedding/graph layer | Whole extraction instruction | The user's query only | Spy retrieval executor asserts the query |
| H3 | Extraction uses a retrieval query and dedicated prompt | LLM calls per extract request | 2 (generation + critic) | 1 (extraction generation) | Generator/critic mocks counted by a unit test |
| H4 | Ingestion keeps distinct source paths | Identical-content, distinct-source compare | `422` | `200` with evidence from both sources | Unit test with two files containing the same text |
| H4 | Chunk indexes are document-relative | First chunk index of each document | Global sequence; second document may start at N | `0` for every document | `_make_vectors` unit test |
| H5 | Index dimension follows the model | Mismatched index handling | Hardcoded `384`; no validation | Derived dimension; explicit `ConfigurationError` on mismatch | Unit test for dimension discovery and mismatch |
| H6 | Index readiness precedes upsert | First upsert after `create_index` | Immediate | After `status.ready == true` | Unit test for the readiness helper |
| M1 | Telemetry is best-effort | HTTP status when metrics storage fails | `500` | `200`; warning logged | API test with `record_request` patched to raise |
| M4 | Readiness reports the corpus | `/ready` includes `active_corpus` | Pinecone + model only | Pinecone + model + active corpus | Unit test for the readiness helper |
| M5 | Query schema is strict | Unknown query field | Silently ignored, `200` | `422` validation error | `QueryRequest` unit test |

## Value added in Phase 1

| Metric | Before | After | Delta |
| --- | --- | --- | --- |
| Typical LLM calls per compare request | 6 | 2 | **-66.7%** |
| Worst-case LLM calls per compare request | 12 | 2 | **-83.3%** |
| Full answer/critic graph runs per compare request | 2 | 0 | **-100%** |
| Extraction LLM calls per request | 2 | 1 | **-50%** |
| Timeout coverage (`timeout / worst case`) | 0.57 | 1.43 | **+151%** |
| Identical-source comparison | Fails with `422` | Succeeds | **New capability** |
| Citation chunk indexes | Corpus-global | Document-relative | **Stable, meaningful citations** |
| Telemetry outage impact | Can fail a successful request | Request succeeds, warning logged | **Availability improvement** |

These are proxy metrics. Once the app has enough production traffic, replace
them with measured latency, `504` rate, compare success rate, and dashboard
corpus metrics from the telemetry store.

## Phase 1 scope (this implementation)

Implemented together with this document:

- Retrieval-only graph and registry wiring for `extract` and `compare`.
- Dedicated extraction prompt; retrieval uses the user's query.
- Timeout budget check and higher default request timeout.
- Per-source ingestion (identical content retained unless explicitly
  deduplicated).
- Per-document chunk indexes.
- Embedding-dimension discovery and index-dimension validation.
- Pinecone index readiness polling before upsert.
- Best-effort telemetry writes.
- Active-corpus readiness signal.
- Strict `QueryRequest` extra-field validation.

## Phase 2 (completed 2026-12-08)

The remaining review findings were implemented on `feature/phase2-backlog`:

- M2/M3: `retrieved_chunk_count` (pre-dedup) and `critic_passed` are
  recorded consistently across the query and task routes; task handlers
  report both signals (critic outcomes included, failures included via
  `TaskExecutionError` telemetry attributes).
- M6: telemetry pruning runs at startup and on a scheduled loop
  (`TELEMETRY_PRUNE_INTERVAL_SECONDS`, default daily); dashboard
  aggregates and recent requests are computed with SQL
  aggregation + `LIMIT` instead of fetching every row.
- M7: ingestion batches through `embed_documents()` (with a per-chunk
  fallback for providers without a batch method).
- M8: the embedding model lazy-loads on first use
  (`LazyHuggingFaceEmbeddings`), so API startup no longer downloads or
  loads it; `/ready` reports `embeddings` availability.
- M9: workflow-step declarations are integrity-enforced at registration
  (unique non-blank step names; registration mode must match the mode
  derived from declared steps). Internal graph-node execution is not
  step-instrumented; steps remain declared phases.
- M10: monitoring endpoints require `X-API-Key` when
  `MONITORING_API_KEY` is configured (constant-time comparison; a startup
  warning is logged when unset). The UI sends the key when configured.
- Distributed tracing: OpenTelemetry spans cover HTTP/task entry points,
  workflow execution, every LangGraph node, and each LLM call with token
  usage and model attributes. Export is opt-in via
  `OTEL_EXPORTER_OTLP_ENDPOINT` (e.g. a local collector, Phoenix, or
  LangSmith's OTLP endpoint); prompt/response payloads are captured only
  when `TRACE_LLM_PAYLOADS=true` (truncated), preserving the
  metadata-only default.
- L1–L9: UI title/subtitle/placeholder are environment-configurable and
  the UI loads `.env`; any unrated assistant answer can be rated;
  `start-demo.ps1` stops a llama-server it started on failure paths;
  the Dockerfile healthcheck honors `API_PORT`; compare Markdown renders
  per-source values; lexical reranking follows the rewritten query;
  log records carry the contextual `request_id`; `MONITORING_API_URL`
  and the new keys are documented in `.env.example`.

Adding a new workflow remains a deliberate act: define the typed contract,
implement the handler, register it (mode-consistent steps), and cover it
with tests.

## How to verify

Run the unit suite:

```powershell
python -m pytest -q
```

The Phase 1 goals are covered by:

- `tests/unit/test_tasks.py` — retrieval-only compare/extract behavior, LLM
  call counts, telemetry failure handling.
- `tests/unit/test_core.py` — timeout budget, query strictness, ingestion
  identity, dimension discovery, index readiness, and `/ready` corpus
  reporting.
- `tests/unit/test_request_metrics.py` — telemetry aggregation remains intact.

When model telemetry is available, add these dashboard checks:

1. Compare success rate and `504` rate should improve or remain flat.
2. Average LLM latency per compare request should fall.
3. No increase in unsupported-claim or critic-rejection rate after removing
   the generic graph critic from extraction.

## Verification results (2026-12-07)

Measured on the implementation in this change set:

| Check | Command | Result |
| --- | --- | --- |
| Unit suite | `python -m pytest -q` | **34 passed** |
| Lint | `ruff check src tests` | **All checks passed** |
| Security static analysis | `bandit -c pyproject.toml -r src` | **No issues identified** |

The test suite asserts the Phase 1 targets directly:

- `compare` invokes only the retrieval executor and makes exactly one
  generator call and one critic call; the full answer/critic graph is never
  invoked.
- `extract` sends the user's query to retrieval, makes one generator call, and
  does not invoke the critic.
- `worst_case_llm_seconds()` returns `210` with the shipped defaults, and the
  default `REQUEST_TIMEOUT_SECONDS=300` exceeds it.
- Two sources with identical content are both indexed by default.
- Chunk indexes restart at `0` for each document.
- Embedding dimension is discovered and mismatches raise `ConfigurationError`.
- Index readiness is polled before upsert.
- A telemetry write failure leaves the HTTP response successful.
- `/ready` reports `active_corpus` as false when the active namespace has no
  vectors.
- `QueryRequest` rejects unknown fields.

## Verification results (Phase 2, 2026-12-08)

| Check | Command | Result |
| --- | --- | --- |
| Unit suite | `python -m pytest -q` | **43 passed** |
| Lint | `ruff check src tests` | **All checks passed** |
| Format | `ruff format --check src tests` | **20 files already formatted** |
| Security static analysis | `bandit -c pyproject.toml -r src` | **Exit 0, no issues** |

Phase 2 coverage additions: task telemetry signals
(`retrieved_chunk_count`/`critic_passed` on responses and failures),
SQL-side recent-request limiting and scheduled pruning, batched
embedding with fallback, lazy embedding construction (loads once on
first use), rewritten-query reranking, workflow declaration validation
(duplicate/blank steps, mode mismatch), monitoring API-key enforcement,
and request-ID log correlation.

## Milestone 3 — platform kernel (in progress)

Central `PlatformSettings` (`config.py`) replaces scattered environment
reads across the API, graph, ingestion, and storage layers, with
startup validation of timeout/port values. Provider seams are behind
ports in `providers/`: `VectorStore` (Pinecone adapter), `EmbeddingProvider`
(lazy HuggingFace adapter with dimension discovery), and `LLMProvider`
(OpenAI-compatible factory used for generator/critic models). This slice
is behavior-identical — the same Pinecone/HF/local-LLM stack, now
config-swappable. PR-A/PR-B (on `feature/platform-kernel-ports`) add
versioned retrieval profiles behind the same seams: typed
`RetrievalProfile` contracts (embedding allowlist catalog, token-cap and
dial validation), a YAML registry (`config/retrieval-profiles.yaml`,
selected by `RETRIEVAL_PROFILE`) shipping `bootstrap-general` as the
optimized default (the former char/MiniLM POC profile is retired),
`Chunker` strategies (recursive and structure-aware-lite) wired into
ingestion with profile metadata stamped on vectors, and profile-driven
candidate/final-k, score threshold, rerank mode, and context budget in
the graph; the embedding provider applies catalog query/passage prefixes
and normalization. PR-B extracts retrieval+rerank into a profile-driven
`RetrievalService` (graph nodes delegate; spans carry
`retrieval.profile`/`chunking.strategy`; stamped-vector profile
mismatches fail explicitly). PR-C adds the pgvector `VectorStore`
adapter (dense HNSW + Postgres full-text keyword leg behind the
optional `KeywordSearchStore` capability), hybrid dense+keyword
retrieval fused with reciprocal-rank fusion in `RetrievalService`
(dense-only fallback for Pinecone), a `RerankerProvider` port
(lexical baseline, lazy cross-encoder adapter for allowlisted BGE
rerankers), and BGE-M3 as an allowlisted embedding option — all
selected by profile/settings (`VECTOR_STORE=pgvector` +
`POSTGRES_DSN`), plus candidate-pool parent expansion for
structure-aware profiles in `RetrievalService` and a live
Postgres+pgvector integration test (`tests/integration/`, gated on
`TEST_PGVECTOR_DSN`). PR-D adds the offline evaluation sweep
(golden-set harness in `evaluation/` reporting Recall@k, candidate
recall, MRR, nDCG@k, hit rate, and latency percentiles over
`RetrievalService`, with a starter golden set in
`tests/fixtures/golden-set.json`), and the accelerator profiler MVP
(`profiling/`: deterministic corpus fingerprint + rules-based selector
emitting an advisory bootstrap-general delta with rationale, via
`agentic-rag-profile-corpus`). Remaining follow-ups: durable
async job execution; tenant isolation enforcement (per-tenant
namespaces/profiles with cross-tenant negative tests, DB-backed
active-corpus manifest) and production hardening (distributed corpus
state) remain follow-ups. Authentication (Milestone 4a/b, POC):
deployment-selectable `AUTH_MODE` (disabled | local | oidc | api_key |
hybrid) — Argon2id password users + HS256 JWT access/refresh rotation
and scoped hashed API keys in an app DB (`auth/` package,
`agentic-rag-auth` provisioning CLI), federated OIDC verification with
just-in-time user linking, scope enforcement on query/tasks/monitoring
endpoints, and ASSISTANT_API_KEY support in the UI. Default remains
disabled for loopback dev compatibility. Tenant isolation core (M4c):
per-tenant namespaces (`<base>-<slug>`), DB-stored tenant profiles and
active-corpus manifests, tenant-aware ingestion
(`agentic-rag-ingest --tenant-slug`) and graph routing
(principal propagated via contextvar into workflow state), with tenant
selection required in auth-enabled modes. Remaining at that point: telemetry
tenant scoping, UI login flow, Postgres RLS policies. Durable async jobs (M4d):
DB-backed jobs table + `agentic-rag-worker` (lease/heartbeat claims,
backoff retries, terminal task errors, expired-lease reclaim, cooperative
cancellation) with `POST /api/v1/tasks/async` (202, Idempotency-Key),
`GET /api/v1/jobs[/{id}]`, and cancel endpoints, tenant-scoped in
auth-enabled modes; the synchronous task path remains available.
Hardening follow-ups since: telemetry is tenant-scoped (tenant_id column
with in-place migration, tenant-filtered dashboard/ratings, principal
recorded by middleware), and terminal job payloads/results are scrubbed
after `JOB_PAYLOAD_RETENTION_DAYS` (worker-enforced purge). Final bits:
Streamlit login flow (probe /auth/me, form login, refresh-on-401, logout;
API-key mode unchanged), Postgres RLS policies on `document_chunks`
(`deploy/postgres-rls.sql`, per-transaction `app.tenant_namespace` set by
PgVectorStore; live-validated cross-namespace blocking), per-tenant/IP
rate limiting (`RATE_LIMIT_PER_MINUTE`, stricter login throttle), a
backup/restore runbook (`docs/runbooks/backup-restore.md`), and split
API/UI Docker images (multi-stage targets; UI image verified at 876MB
with no torch). Completed since: DB-backed (SQLite) shared rate limiting
for multi-process deployments (`RATE_LIMIT_STORE=sqlite`), repeat-query-rate
telemetry from hashed query fingerprints (ADR 0002 prerequisite — no prompt
text stored), an ONNX embedding provider (onnxruntime + tokenizers
mean-pooling; live-verified for the pinned e5-small export; default backend
for e5-small), and a lightweight concurrent load-smoke script
(`scripts/load_test.py`). Since then also landed: Postgres-backed shared
rate limiting (`RATE_LIMIT_STORE=postgres`) and a torch-free slim Docker API
image (765MB, all catalog embedding paths + base reranker on ONNX).
Remaining work is governed by the Milestone 5 pilot-hardening plan
([pilot-hardening-plan.md](./pilot-hardening-plan.md)): golden-path
accelerator deployment, documentation truth pass, human RBAC scopes,
fail-closed enterprise defaults, structured critic output + FinOps telemetry.

