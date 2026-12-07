# Repository guide

This guide explains where application code, operational configuration, and
delivery controls live in the repository. For runtime and extension boundaries,
see the [architecture overview](./overview.md).

## Top-level files

| Path | Purpose |
| --- | --- |
| `README.md` | Project summary, setup, API examples, and current scope |
| `pyproject.toml` | Python package metadata, CLI entry points, and tool configuration |
| `requirements.txt` | Runtime dependency ranges used by the package and container |
| `Dockerfile` | Non-root API/UI image build |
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

Application code is under `src/agentic_rag_platform/`. The `src` layout keeps
imports representative of an installed package rather than relying on the
repository root being on `sys.path`.

| Path | Responsibility |
| --- | --- |
| `api.py` | FastAPI app, health/readiness endpoints, legacy query endpoint, and typed task endpoint |
| `ui.py` | Streamlit chat client for the compatible query API |
| `domain/tasks.py` | Request, response, citation, and result schemas for `retrieve_answer`, `extract`, and `compare` |
| `application/workflows.py` | Explicit workflow registry, request orchestration, output validation, and Markdown rendering |
| `retrieval/graph.py` | LangGraph retrieval, generation, and answer-quality workflow |
| `ingestion/service.py` | TXT/PDF/DOCX loading, chunking, embedding, Pinecone upsert, and staged namespace activation |
| `storage/active_namespace.py` | Active-corpus manifest adapter |

The workflow registry is intentionally bounded in code. Adding a task means
defining its typed contract, implementing and registering its workflow, then
covering it with tests; it does not create an unbounded autonomous agent.

## Tests and documentation

| Path | Purpose |
| --- | --- |
| `tests/unit/test_core.py` | Core API and retrieval behavior tests |
| `tests/unit/test_tasks.py` | Task schemas, registry routing, outputs, and staged ingestion tests |
| `docs/architecture/overview.md` | Runtime flow, repository boundaries, and scale path |
| `docs/architecture/repository-guide.md` | This file and codebase map |
| `docs/architecture/remediation-goals.md` | Measurable goals and acceptance criteria for review fixes |
| `docs/code-review-fix-compose-ui-healthcheck.md` | Review findings and remediation status |
| `docs/adr/0001-src-layout-and-release.md` | Decision record for package layout and release boundaries |
| `docs/security/threat-model.md` | Assets, trust boundaries, threats, and mitigations |
| `docs/runbooks/poc-demo.md` | Build, deploy, verify, and present a local POC |

Tests use mocks for external services; they should not require Pinecone
credentials, private documents, or a running model.

## Deployment and automation

| Path | Purpose |
| --- | --- |
| `deploy/compose.yaml` | Loopback-only local API and UI services, persistent named volumes, and container hardening |
| `deploy/README.md` | Deployment overview and production caveats |
| `.github/workflows/ci.yml` | Python-version matrix, lint, tests, package checks, and container configuration validation |
| `.github/workflows/security.yml` | Dependency review/audit, Bandit, secret scanning, and container scanning |
| `.github/workflows/codeql.yml` | CodeQL analysis |
| `.github/workflows/release.yml` | Tag-triggered GHCR image publication with SBOM and provenance |
| `.github/dependabot.yml` | Scheduled dependency and GitHub Actions update proposals |
| `.github/CODEOWNERS` | Default code ownership |
| `.github/pull_request_template.md` | Pull request description and validation checklist |

The release workflow publishes an image; it does not deploy to a cloud
environment. Compose is for a controlled single-host POC, not a production
deployment template.

## Local-only data and state

The following paths are created or populated locally and are not intended for
Git:

- `.env`: credentials and local settings; start from `.env.example`.
- `data_source/`: approved documents to ingest; the Compose API mounts this
  directory read-only.
- `.state/`: local active-corpus manifest when running outside Compose.
- `models/`: optional local model files; these are not distributed with the
  application.
- Compose named volumes: active-corpus state and the Hugging Face embedding
  cache.

Do not add real credentials, proprietary documents, or model weights to the
repository. Review [SECURITY.md](../../SECURITY.md) before using sensitive data.
