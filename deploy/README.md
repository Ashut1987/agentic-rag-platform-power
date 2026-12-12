# Deployment

`compose.yaml` is a local, single-host deployment for development and controlled
POC use. It publishes only loopback ports and runs both containers as a non-root
user with a read-only root filesystem.

## Quick Windows demo startup

Set `PINECONE_API_KEY` and `LLAMA_MODEL_PATH` in the root `.env` file. The model
path should point to a local GGUF model file. Start Docker Desktop, then run
from the repository root:

```powershell
.\scripts\start-demo.ps1 -Build -Ingest
```

`-Build` builds the images; omit it on later starts to reuse existing local
images. `-Ingest` loads documents from `data_source/`; omit it on later starts
unless the documents have changed. The script starts `llama-server` in the
background when its endpoint is not already responding, starts the API and UI,
and waits for their health checks. It writes local model-server logs under
`.state/`.

For subsequent demo sessions, start Docker Desktop and run:

```powershell
.\scripts\start-demo.ps1
```

The UI opens at <http://127.0.0.1:8501> and API docs at
<http://127.0.0.1:8000/docs>. Use
`.\scripts\start-demo.ps1 -ModelPath 'C:\Models\your-model.gguf'` instead of
setting `LLAMA_MODEL_PATH` in `.env` if you prefer to pass the model path each
time.

1. Copy `.env.example` to `.env` and set `PINECONE_API_KEY`.
2. Set `LOCAL_MODEL_BASE_URL` in `.env` to
   `http://host.docker.internal:11435/v1` when the model server runs on the host.
3. Put permitted documents in the ignored `data_source/` directory.
4. Run `docker compose -f deploy/compose.yaml up --build`.
5. Ingest with `docker compose -f deploy/compose.yaml run --rm api agentic-rag-ingest`.

The Compose file persists the active-corpus manifest and Hugging Face embedding
cache in named volumes. The model server and Pinecone remain external dependencies.
Do not use this Compose file as a production deployment template without adding
authentication, network restrictions, managed secrets, backups, monitoring, and
an explicit data-retention policy.

The release workflow publishes to GHCR but does not change package visibility.
Review the package's access settings after its first release; keep it private
unless public distribution is intentional. Protect `v*` tags so only authorized
release maintainers can publish images.

The container installs CPU-only PyTorch because generation runs in the separate
model server; CUDA libraries are not needed in the API/UI image. Dependency
installation is kept in a separate Docker layer, so changing application source
does not reinstall the ML stack. The first build still downloads the Python
dependencies, while subsequent source-only builds should reuse that layer.

For a step-by-step build, verification, and stakeholder walkthrough, see the
[local POC demo runbook](../docs/runbooks/poc-demo.md).

## PostgreSQL/pgvector (optional backend)

Set `VECTOR_STORE=pgvector` and `POSTGRES_DSN` to use Postgres instead of
Pinecone (required for hybrid keyword retrieval). Use the least-privilege
two-role setup in [`postgres-init.sql`](./postgres-init.sql):

1. As a superuser on the application database, run the script with strong
   passwords supplied as psql variables (never committed):
   `psql -v owner_password='...' -v app_password='...' -f deploy/postgres-init.sql`.
2. Run a first ingest as `rag_owner` (its DSN in `POSTGRES_DSN`): this creates
   the table/indexes via `ensure_index` and promotes a staging namespace.
3. Grant the runtime role DML only:
   `GRANT SELECT, INSERT, UPDATE, DELETE ON document_chunks TO rag_app;`
4. Run the API with the `rag_app` DSN. Runtime sessions never execute DDL
   (`CREATE EXTENSION` happens only in the provisioning path), so the app
   role needs no superuser or CREATE rights. Namespace separation is logical
   (a `namespace` column), not a tenant security boundary — this platform
   remains single-tenant until the auth/tenant milestone.

### Golden-path accelerator profile

`deploy/compose.yaml` without a profile is the **demo profile** (Pinecone +
host llama-server + SQLite, loopback only). The **accelerator profile** is the
documented client-pilot topology:

```powershell
docker compose --profile accelerator up -d   # postgres + api + ui + worker
```

or the guided first-boot flow (roles → tenant ingest as owner → grants/RLS →
stack up): `.\scripts\start-accelerator.ps1 -TenantSlug acme`

It requires a reachable model endpoint, `AUTH_MODE != disabled` with
`AUTH_JWT_SECRET`, `POSTGRES_DSN` (runtime `rag_app` DSN) and
`POSTGRES_OWNER_DSN` (ingest/provisioning) in `.env` — see `.env.example`.
Worker and API share the app DB and embedding cache volumes; tenant data is
isolated by namespace + profile + DB manifest, with RLS as defense in depth
when `postgres-rls.sql` is applied by the start script.

Staged ingestion retains superseded namespaces; reclaim storage with the
prune CLI (dry-run by default, never deletes the active namespace):

```powershell
agentic-rag-prune-namespaces            # dry run: lists candidates
agentic-rag-prune-namespaces --execute  # deletes superseded staging namespaces
```

## Dependency locking decision (Milestone 11 #10)

**Decision: keep ranged requirements; no hashed lockfile for now.**
`requirements.txt` ranges flow into the generated
`requirements-api.txt` / `requirements-ui.txt` subsets (single
source of truth, drift-checked in CI). Freshness and CVE response
come from three mechanisms instead of a lock: (1) the Docker build
upgrades pip/setuptools/wheel after installing requirements (see
the `Dockerfile` header — requirements resolution can downgrade
setuptools, which Trivy flags) and applies Debian security updates
to the base layer; (2) `pip-audit` runs in CI on every PR (with the
tracked temporary orjson ignores, issue #25); (3) Dependabot
proposes dependency updates on a schedule, reviewed like any PR.

A generated hashed lock (e.g. pip-tools/uv output committed for the
images) was considered and deferred: it would duplicate the
range-update workflow and add regeneration churn to every
dependency PR, while the audit/upgrade path above already caught
the only live drift incidents so far (M8 #5 subset drift is now
structurally prevented by generation + parity tests).

**Revisit triggers:** a client/regulatory requirement for
byte-reproducible builds; a transitive-drift incident breaking
main despite green CI; a supply-chain compromise in the Python
ecosystem affecting our dependency set; or the requirements
generator (M11 #1) growing lock emission as a small extension.
