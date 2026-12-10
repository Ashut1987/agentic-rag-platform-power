# Agentic RAG Platform

An API-first document assistant with a bounded workflow registry. The initial
workflows support retrieval-grounded answers, structured extraction, and
document comparison. They reuse one configured local OpenAI-compatible model
endpoint and execute sequentially; they do not load a separate model per agent.

> **License:** © 2026 Ashutosh Tiwari. All rights reserved — see
> [NOTICE](./NOTICE). Viewing for evaluation is welcome; reuse requires
> written permission.

## Repository structure

```text
src/agentic_rag_platform/
  api.py
  ui.py
  config.py           Central typed settings (validated at startup)
  domain/             Typed task contracts
  application/        Bounded workflow registry and orchestration
  providers/          VectorStore (Pinecone/pgvector) / Embedding / LLM / Reranker ports and adapters
  retrieval/          LangGraph workflow + RetrievalService (profile-driven)
  ingestion/          Document parsing and staged ingestion
  observability/      OpenTelemetry tracing (OTLP export opt-in)
  storage/            Active-corpus manifest adapter
tests/unit/           Deterministic tests with mocked external services
docs/                 Architecture, ADRs, and threat model
deploy/               Local hardened Compose deployment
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
- A Pinecone index/API key
- `llama-server` with an OpenAI-compatible `/v1` endpoint
- A local model file (not included in this repository)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Set `PINECONE_API_KEY` in `.env`, then start a local model server. For example:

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
vectors, waits for Pinecone's namespace vector count to match the uploaded count,
then atomically switches `ACTIVE_NAMESPACE_FILE` to the validated namespace.
The previously active namespace is retained if staging or validation fails, and
old namespaces are not automatically deleted. The manifest file must be on
storage shared by all API instances; use a transactional shared store instead
before deploying multiple instances without shared local storage.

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
in auth-enabled modes. Telemetry tenant scoping and UI login are follow-ups.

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

## Current scope and next milestones

The task endpoint executes requests synchronously with a configured timeout.
Durable job storage, status/cancellation endpoints, human approval interrupts,
distributed active-corpus state, distributed tracing, authentication/tenant
isolation, and production deployment controls remain future work. The monitoring
critic rate is a proxy; retrieval quality still needs
a reviewed question/evidence fixture before measuring Recall@k, MRR, or nDCG;
the repository does not invent ground-truth labels. Before using real documents,
review data retention, access control, and privacy requirements. Local data,
model weights, and `.env` files are excluded from Git.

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
