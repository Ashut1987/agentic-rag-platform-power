# Agentic RAG Bootstrap Accelerator

AI-powered enterprise applications with operational excellence. Agentic RAG
kernel inside — automation, analytics, documents and audit, executed under
governance. **RAG, fine-tune or neither? Measured first. Cited always.**

> **License:** © 2026 Ashutosh Tiwari. All rights reserved — see
> [NOTICE](./NOTICE). Viewing for evaluation is welcome; reuse requires
> written permission.

## What it is

A governed bootstrap platform for building intelligent enterprise
applications: organisation-defined tasks spanning automation, computation,
analytics, compliance audit and document intelligence, assembled from
versioned workers behind a deterministic orchestrator. Requests arrive by
UI, API payload or schedule; workers use code, models, LLMs or tools only
where the task actually needs them — deterministic computation stays code,
language stays with models, numbers computed by scripts are narrated by
LLMs, never invented by them.

Every engagement starts with a measured adaptation assessment — prompt
engineering vs RAG vs fine-tuning spike on your tasks, scored on one golden
set — because the right technique is an empirical question, not a default.

**Who it is for:** CIOs/CTOs who need AI pilots that survive security review;
business leaders who want operational outcomes (automated collection and
reporting, analytics summaries, compliance evidence, faster cycle times);
compliance/risk teams who need tenant isolation, retention controls and an
evidence pack; platform teams who want a ports-and-adapters kernel they can
extend without forks; consulting partners who want a repeatable fixed-scope
pilot offer with a measured go/no-go gate.

## How it works

```mermaid
flowchart LR
  subgraph Intake["Intake"]
    UI["Streamlit UI<br/>login-gated chat"]
    Clients["API clients<br/>typed tasks"]
    Sched["Scheduler<br/>cron materialisation"]
  end
  subgraph API["API (FastAPI)"]
    Auth["Auth: scopes + tenant<br/>rate limits (per-IP and per-email)"]
    Submit["Submit sync / async<br/>idempotency + budgets"]
  end
  subgraph Core["Kernel orchestration"]
    Disp["Dispatcher<br/>task x stake routing"]
    Worker["JobWorker<br/>lease / heartbeat claims"]
    Registry["Workflow registry<br/>code-only registration"]
    Workers["Workers: script / model / LLM / hybrid<br/>timeout + retry governance"]
    Gen["Generator + schema-bound critic<br/>citations verified"]
  end
  subgraph Ports["Ports and adapters"]
    VS[("VectorStore<br/>pgvector / Pinecone")]
    EMB["Embeddings<br/>ONNX default"]
    LLM["LLM endpoint<br/>OpenAI-compatible"]
    RR["Reranker<br/>lexical / ONNX / cross-encoder"]
  end
  subgraph Stores["App DB"]
    Jobs[("Jobs + job_events audit")]
    Tenants[("Tenants / users / keys")]
    Tele[("Telemetry + token usage")]
  end
  Eval["Offline evaluation + evidence pack<br/>Recall@k / MRR / nDCG"]

  UI --> Auth
  Clients --> Auth
  Auth --> Submit
  Submit --> Jobs
  Sched --> Jobs
  Jobs --> Worker
  Worker --> Disp
  Disp --> Registry
  Registry --> Workers
  Workers --> Gen
  Workers -->|retrieve| VS
  Workers --> EMB
  Workers --> LLM
  Workers --> RR
  Gen -->|cited answer| Submit
  Workers --> Tele
  Eval -.->|golden gate| Registry
```

Diagram source: [`docs/assets/architecture.mmd`](./docs/assets/architecture.mmd)
(identical by test; edit both together).

The kernel ships three document reference pipelines — **retrieve_answer**
(grounded Q&A with citations), **extract** (unstructured documents to
validated structured JSON), and **compare** (document versions contrasted
against your criteria). Overlay applications add domain workers (fetching,
parsing, rules, analytics, formatting) in their own repos; the kernel
itself is never forked per application.

## What's shipped

| Capability | Status |
|---|---|
| Typed task API + durable async jobs (leases, retries, idempotency, cancellation) | Shipped |
| Versioned workers & pipelines (script/model/LLM/hybrid) with per-worker timeout/retry governance and token attribution | Shipped (Milestone 7) |
| Master dispatcher: claim-time routing by task + tenant stake, per-job budgets/deadlines, dead-letter + `job_events` audit, cron scheduling, health alerts | Shipped (Milestone 8) |
| Profile-driven retrieval (hybrid dense+keyword, RRF, reranking, parent expansion) with versioned, evaluation-locked profiles | Shipped |
| Corpus profiler (advisory dials, human approval) + offline evaluation gate (`--fail-under-recall`) | Shipped |
| Selectable auth (local Argon2id/JWT, OIDC, scoped API keys, hybrid), closed RBAC roles, tenant isolation + pgvector RLS | Shipped |
| Stake presets (`private-pilot`, `regulated-enterprise`) resolving deployment posture; fail-closed accelerator profile | Shipped |
| Golden-path deployment: one-command onboarding with human approval gate, redacted evidence pack, CI golden-path with fake-model fixture | Shipped |
| Kernel worker library (intake guard, query planner utilities, deterministic verifiers, staged ingestion framework) + conformance kit shipped in the kernel package | Shipped (Milestones 9–10) |
| Overlay application pattern: external apps compose kernel workers/pipelines/sources without kernel edits (reference spike in CI) | Shipped (Milestone 10) |
| Governed Agent Studio: versioned AgentSpec registry, draft-only Creation Agent + deterministic validators, sandbox-gated publish with creator≠approver, publish/disable/rollback lifecycle, Studio API/UI/CLI (control plane; runtime stays the existing dispatcher) | Shipped (Milestone 12) |
| Multi-host scale-out, response caching, LLM model routing, connectors/OCR | Roadmap - labelled as such throughout the docs, never claimed as shipped |

## Governance, tracing and cost

- **Tenant isolation first:** isolated namespaces, own retrieval profile,
  row-level security; identity from verified credentials, never the payload.
- **Least privilege:** closed roles (`owner`, `admin`, `ingestor`, `reader`,
  `monitor`) map to narrow scopes; job reads and monitoring are separated.
- **Fail-closed deployment:** the accelerator profile refuses to start with
  auth disabled, no rate limit, or default credentials.
- **Tracing:** Every request is traced end-to-end with OpenTelemetry — HTTP,
  workflow, each graph node, and each LLM call as linked spans carrying
  model, duration, and token usage. Payloads are off by default
  (metadata-only); prompt/response capture is opt-in and truncated, so
  tracing never becomes a data-leak channel.
- **Cost:** Token usage is metered per tenant and task type, with soft daily
  caps and per-job budgets (deadline, token and LLM-call limits from the
  stake preset) enforced at submit and at worker execution. Unmeasured usage
  is surfaced separately and never blocks alone — and we claim no savings
  percentages until your pilot workload measures them.
- **Review the details:** [architecture overview](./docs/architecture/overview.md) ·
  [threat model](./docs/security/threat-model.md) · supported topologies
  and known limits in the operator reference below.

## Quickstart (demo profile)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env   # then set PINECONE_API_KEY (demo) — see Operator reference
```

Then start a local OpenAI-compatible model server, ingest `./data_source`,
and run `agentic-rag-api` + the Streamlit UI (full commands below). For a
client pilot, use the accelerator profile instead:
`scripts/start-accelerator.ps1/.sh -StakeFile <your-stake.yaml>` or the
operator-run `agentic-rag-onboard` CLI.

---
## Operator reference

Everything below is the preserved operator/developer documentation:
setup, ingestion, APIs, profiles, authentication, jobs, current scope
(including supported topologies and known limits), and CI/CD.

## Repository structure

```text
src/agentic_rag_platform/
  api.py
  ui.py
  config.py           Central typed settings (validated at startup)
  domain/             Typed task contracts and retrieval profiles
  application/        Bounded workflow registry and orchestration
  providers/          VectorStore (Pinecone/pgvector) / Embedding / LLM / Reranker ports and adapters
  retrieval/          LangGraph workflow + RetrievalService (profile-driven)
  ingestion/          Document parsing, chunkers, and staged ingestion
  auth/                 App DB store, passwords, tokens, OIDC, rate limiting, provisioning CLI
  jobs/                 Durable job worker (lease/heartbeat execution)
  profiling/            Corpus fingerprinting and advisory profile selection
  evaluation/           Offline retrieval-quality harness (Recall@k/MRR/nDCG)
  observability/      OpenTelemetry tracing (OTLP export opt-in) + token usage accounting
  storage/            Job queue, request metrics, active-corpus manifest, namespace prune
tests/unit/           Deterministic tests with mocked external services
tests/fixtures/       Golden set for offline retrieval evaluation
config/               Retrieval-profile registry (bootstrap-general default)
scripts/              Demo/accelerator start scripts and accelerator smoke test
docs/                 Architecture, ADRs, runbooks, and threat model
deploy/               Demo + accelerator Compose profiles, Postgres init/RLS SQL
.github/workflows/    CI, security, CodeQL, and container release
```

For a full file-by-file map, see the
[repository guide](./docs/architecture/repository-guide.md). For commands to
build, deploy, test, and present the local POC, use the
[POC demo runbook](./docs/runbooks/poc-demo.md).
The [GitHub branching strategy](./docs/architecture/branching-strategy.md)
describes branch names, pull requests, protections, and releases.

## Requirements and setup

- Python 3.11, 3.12, or 3.13
- A vector store for the chosen topology: a Pinecone index/API key (demo
  profile) or Postgres with pgvector (accelerator profile)
- `llama-server` with an OpenAI-compatible `/v1` endpoint
- A local model file (not included in this repository)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Set `PINECONE_API_KEY` in `.env` (demo profile), or the `POSTGRES_*` /
auth variables for the accelerator profile (see `deploy/README.md`), then
start a local model server. For example:

```powershell
llama-server --model .\models\your-model.gguf `
  --host 127.0.0.1 --port 11435 --alias local-model `
  --ctx-size 2048 --gpu-layers 0 --threads 2
```

The default model endpoint is `http://127.0.0.1:11435/v1`. Configure
`GENERATOR_MODEL` and `CRITIC_MODEL` to match the server alias. Keep one
quantized model loaded and calls sequential on resource-constrained machines.

## Ingest documents

Put supported `.txt`, `.pdf`, and `.docx` files under `DATA_DIR` (default
`./data_source`), then run:

```powershell
agentic-rag-ingest
```

Ingestion creates a unique staging namespace, upserts stable document/chunk
vectors, verifies the staged vector count matches the uploaded count, then
atomically switches the active-corpus pointer (`ACTIVE_NAMESPACE_FILE` in
the demo profile; the app-DB tenant manifest in auth-enabled modes) to the
validated namespace. The previously active namespace is retained if staging
or validation fails; stale staging namespaces are pruned by the prune
utility. In the demo profile the manifest file must sit on storage shared
by all API instances; auth-enabled deployments track the active corpus in
the app DB instead (see Supported topologies).

Each supported source path is indexed separately by default so exact-source
comparison works even when two files contain identical text. Set
`INGEST_DEDUPLICATE_IDENTICAL_CONTENT=true` to keep only the first copy of
identical extracted content. Distinct content versions remain separate. Use
exact source filters or curate `DATA_DIR` when document versions should not be
mixed.

## Run the application

Start the API:

```powershell
agentic-rag-api
```

The Streamlit chat client remains available with:

```powershell
streamlit run src/agentic_rag_platform/ui.py
```

FastAPI provides `/health`, `/ready`, and interactive docs at `/docs`.
`/api/v1/query` remains available for existing chat clients.
The Streamlit sidebar includes a **Monitoring** view for request volume,
latency, errors, retrieval/citation counts, critic outcomes, and optional
helpfulness ratings. Telemetry stores metadata only (not prompts or responses)
and retains the latest 90 days in the Compose `corpus-state` volume.

## Typed task API

`POST /api/v1/tasks` accepts one of three registered task types. Each request is
validated against its task-specific schema; responses include an ID, completion
status, typed result, warnings, citations, artifact references, and the selected
output format. `json` is the default; `markdown` uses deterministic Python
rendering.

Retrieve an answer:

```json
{
  "task_type": "retrieve_answer",
  "query": "What evidence supports the project timeline?",
  "output_format": "json"
}
```

Extract requested fields:

```json
{
  "task_type": "extract",
  "query": "Find the project owner and delivery date",
  "fields": [
    {"name": "owner", "description": "Name of the project owner"},
    {"name": "delivery_date", "description": "Planned delivery date"}
  ],
  "output_format": "markdown"
}
```

Compare two exact source paths:

```json
{
  "task_type": "compare",
  "sources": ["plans/initial.txt", "plans/revised.txt"],
  "criteria": ["delivery date", "staffing"],
  "output_format": "json"
}
```

Unknown task types are rejected; workflows are registered in code rather than
created dynamically. Retrieval, extraction, and comparison are hybrid workflows:
Python validates and renders, while the configured model handles language and
semantic reasoning. Each registration declares its function-only, LLM-only, and
hybrid steps. Structured model outputs are schema-checked; invalid outputs fail
explicitly rather than being returned as successful results.

## Retrieval profiles (Milestone 3 PR-A)

Chunking, embedding, and retrieval are parameterized by a versioned
`RetrievalProfile` selected with `RETRIEVAL_PROFILE` (registry:
`config/retrieval-profiles.yaml`). The optimized default ships built in:

- `bootstrap-general` (default) — token-aware 384-token chunks (~12%
  overlap), multilingual-e5-small embeddings (query/passage prefixes
  applied by the provider), dense candidate-20 → lexical final-5 within
  an ~1,800-token context budget. The former char-sized/MiniLM POC
  behaviour is no longer shipped as a profile.

Clients override only the dials they provide (for example via a profile
that `extends: bootstrap-general` in their own registry file); unset
dials inherit, and platform hard constraints — the embedding-model
allowlist and the rule that chunks never exceed the embedding model's
input limit — always apply. Switching profiles that change the embedding
model or chunking requires a re-ingest (`agentic-rag-ingest`) into a new
staged namespace; the previous active corpus is retained until the new
one validates. Retrieval quality can be measured offline against a
golden set (Recall@k, MRR, nDCG, latency — no LLM generation involved):

```powershell
agentic-rag-evaluate --golden-file tests\fixtures\golden-set.json
```

For client onboarding, a corpus profiler recommends profile dials from
measured document signals plus optional structured requirement inputs
(advisory only — a human approves the delta, then evaluation validates):

```powershell
agentic-rag-profile-corpus --data-dir data_source --requirement client-requirement.yaml
```

See
[chunking/embedding/retrieval strategy](./docs/architecture/chunking-embedding-retrieval-strategy.md).

## Authentication (Milestone 4, POC)

Deployments choose an auth mode with `AUTH_MODE`: `disabled` (default,
loopback dev), `local` (Argon2id users in the app DB + JWT access/refresh
tokens), `oidc` (federated IdP via JWKS, just-in-time user linking),
`api_key` (scoped service keys only), or `hybrid` (local + OIDC). Provision
local tenants/users/keys with `agentic-rag-auth` (passwords are prompted,
raw API keys printed once). Human login is `POST /auth/login`; service
clients send `X-API-Key`. The Streamlit UI sends `ASSISTANT_API_KEY` when
set. Tenant isolation (M4c): ingest per tenant with
`agentic-rag-ingest --tenant-slug <slug>` into the derived
`<base>-<slug>` namespace using the tenant's DB-stored profile, with the
active corpus tracked in the app DB; authenticated requests are routed to
their tenant's namespace/profile/corpus, and tenant selection is required
in auth-enabled modes. Telemetry is tenant-scoped (monitoring reads
require `monitor:read` and return only the caller's tenant rows), and the
Streamlit UI provides a login form whenever the API has auth enabled.

Human roles are a closed enum validated at write time, mapped to
least-privilege scopes (scope checks are AND semantics — every required
scope must be held):

| Role | Scopes |
|---|---|
| `owner`, `admin` | `*` (tenant-wide) |
| `ingestor` | `tasks:create`, `tasks:read`, `jobs:cancel`, `tenants:ingest` |
| `reader` | `tasks:create`, `tasks:read`, `jobs:read` |
| `monitor` | `monitor:read`, `tasks:read` |

Job list/get require `jobs:read`, so `monitor` and `ingestor` principals
cannot read job results; cancellation requires `jobs:cancel`. API keys
carry their own explicit scope sets. The worker executes jobs with only
the scopes persisted on the job row at enqueue time — never a wildcard.

**Stake profiles (Milestone 6 #1)** let a client engagement declare its
deployment posture once instead of scattering env edits: built-in presets
`private-pilot` (local auth, accelerator topology, soft cap off) and
`regulated-enterprise` (OIDC with verified-email linking forced, 30-day
job retention, finite daily token cap), plus optional per-file overrides
(`config/stake-profile.example.yaml`, no secrets). Pass it with
`scripts/start-accelerator.ps1 -StakeFile <file>` or
`agentic-rag-onboard --stake-file <file>`. Precedence: platform hard
constraints > stake profile > retrieval-profile selection > generated
defaults; explicit env-file values override stake-generated ones. A stake
profile governs deployment dials only — retrieval dials stay owned by the
versioned, evaluation-locked retrieval profile.

## Durable async jobs (Milestone 4d)

Tasks can run asynchronously through a DB-backed queue: submit with
`POST /api/v1/tasks/async` (optional `Idempotency-Key` header) for a
`202` + job id, poll `GET /api/v1/jobs/{id}` (or list via `GET /api/v1/jobs`),
and cancel with `POST /api/v1/jobs/{id}/cancel`. A separate worker process
(`agentic-rag-worker`) claims jobs with leases/heartbeats, retries transient
failures with backoff up to `max_attempts`, treats deterministic task errors
as terminal, and reclaims expired leases from crashed workers. Jobs are
tenant-scoped in auth-enabled modes; payloads/results live in the app DB —
treat that database as sensitive at rest.

## Current scope

Shipped in this repository today:

- **Typed task API** — `retrieve_answer`, `extract`, and `compare` over
  cited, profile-driven retrieval, plus the legacy `/api/v1/query`.
  Workflows are composed from registered, versioned workers and
  pipelines (code-reviewed composition only — no dynamic loading) with
  per-worker timeout/retry governance and span/token attribution. The
  kernel worker library (intake guard, query planner, deterministic
  verifiers, staged ingestion framework) ships as the same contracts,
  with a conformance kit shipped in the kernel package
  (`agentic_rag_platform.conformance`). Overlay applications compose
  kernel workers/pipelines without kernel edits, demonstrated by the
  reference spike (`examples/overlay-spike/`, run end to end in CI);
  the real overlay application lives in its own repository.
  Critics bind a JSON-schema response format with one bounded plain
  retry; malformed-after-retry returns `critic_passed=null` with a
  visible warning instead of a false rejection.
- **Profile-driven retrieval** — versioned profiles (`bootstrap-general`
  default), hybrid pgvector retrieval with RRF fusion where supported,
  reranking and parent expansion, an offline evaluation harness
  (Recall@k/MRR/nDCG/latency against a reviewed golden set — the
  repository invents no ground-truth labels), and an advisory corpus
  profiler whose recommendations a human approves before evaluation.
- **Selectable authentication and tenant isolation** — `disabled`
  (loopback dev), `local` (Argon2id + JWT), `oidc` (JWKS federation),
  `api_key` (scoped service keys), or `hybrid`; closed role enum with
  least-privilege scopes; per-tenant namespaces, profiles, and active
  corpora; tenant-scoped telemetry with LLM token accounting.
- **Durable async jobs** — DB-backed queue with leases/heartbeats,
  backoff retries, per-tenant idempotency, cooperative cancellation,
  persisted submitter scopes, and terminal-payload purge.
- **Master dispatcher** — claim-time routing by task + persisted
  tenant stake (fail-closed on unknown presets), per-job budgets
  and deadlines (deadline/token/`llm_calls`, stake-preset defaults),
  dead-lettering with a `job_events` audit trail and events endpoint,
  cron scheduling via the worker poller (CLI-administered), and
  health alerts (lease-spike/stall/zero-output, optional webhook).
- **Deployment** — demo and accelerator Compose profiles (see below),
  first-boot scripts (PowerShell and bash wrappers over one shared
  Python deployment core), a codified accelerator smoke test, an
  operator-run `agentic-rag-onboard` CLI (seed → fingerprint →
  approval → ingest → evaluate → smoke → evidence pack), stake
  presets (`StakeProfile`), an automated CI golden path against a
  fake-model fixture, split torch-free `api` / `ui` Docker images
  (ONNX embedding/reranker defaults), opt-in OpenTelemetry tracing,
  and token-usage spans with tokens-by-task dashboards.

### Supported topologies

| Topology | Services | Vector store / app DB | Auth posture | Use |
|---|---|---|---|---|
| Demo | `api`, `ui` (Compose default profile) | Pinecone + local files / SQLite | `AUTH_MODE=disabled` loopback defaults | Local evaluation on one machine |
| Accelerator | `api`, `ui`, `worker`, `postgres` (pgvector) — `scripts/start-accelerator.ps1` | pgvector / SQLite app DB in shared volume | Fail-closed: auth on, rate limiting on with shared Postgres limiter store (`DEPLOYMENT_PROFILE=accelerator`) | Consultant-led client pilot on one host; the golden path |
| Scale-out (roadmap) | Multi-host behind a gateway | Shared transactional stores for app DB, limiter, and metrics | Gateway-enforced limits; OIDC expected | Design direction only — single-host state is the documented limit today |

### Known limits

- **Single-host state:** the app DB (auth, jobs, telemetry) is one
  SQLite file on a shared volume, and the demo active-corpus manifest
  is a local file. Multi-replica deployment needs shared transactional
  stores for those components, plus gateway-level limiting.
- **One model endpoint:** a single configured OpenAI-compatible
  endpoint serves generator and critic; there is no model routing by
  task or tenant.
- **No response cache:** exact-match/semantic response caching is
  parked by ADR 0002 until repeat rates are measured on real workloads
  (the repeat-query telemetry to measure them ships today).
- **Soft token budgets only:** `TENANT_DAILY_TOKEN_CAP` enforces a
  per-tenant daily cap on *reported* tokens (checked at submit and at
  worker execution, UTC day), plus optional per-job budgets
  (`JOB_DEADLINE_SECONDS`/`JOB_TOKEN_BUDGET`/`JOB_MAX_LLM_CALLS`,
  stake presets may override per tenant). Where an endpoint reports
  no usage, budgets cannot see that spend — unmeasured rows are
  surfaced in telemetry but never blocked on, so budgets are
  guardrails, not hard pre-spend guarantees.
- **Catalog constraints:** embedding/reranker choices come from a
  pinned allowlist; the `bge-reranker-v2-m3` sentence-transformers
  reranker is a local-only path absent from the slim Docker image.

Before using real documents, review data retention, access control, and
privacy requirements (see the [threat model](./docs/security/threat-model.md)).
Local data, model weights, and `.env` files are excluded from Git.

Run focused tests with:

```powershell
python -m pytest
```

## CI/CD and security

Pull requests run a Python-version test matrix, Ruff lint/format checks, Bandit,
dependency consistency checks, and package builds. Separate workflows run
dependency review, `pip-audit`, `detect-secrets`, Trivy image scans, and CodeQL.
GitHub Actions are pinned to full commit SHAs and Dependabot monitors Python,
Docker, and Actions updates.
Pre-commit hooks provide local YAML/TOML, private-key, formatting, and whitespace
checks.

Pushing a protected `vX.Y.Z` tag after verification builds and publishes the
non-root API image to GHCR with an SBOM, BuildKit provenance, and a GitHub
build-provenance attestation. This publishes an artifact; it does not deploy to
a cloud environment. Production deployment must add a protected GitHub
Environment, approvals, OIDC-based credentials, and provider-specific rollout
and rollback policy. See [SECURITY.md](./SECURITY.md), the
[architecture overview](./docs/architecture/overview.md), and
[deployment notes](./deploy/README.md).
