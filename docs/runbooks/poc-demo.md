# Local POC build, deploy, test, and demo runbook

This runbook builds and runs the API and Streamlit client locally with Docker
Compose, a Pinecone account, and a host-accessible OpenAI-compatible model
server. It finishes with an end-to-end stakeholder demonstration using synthetic
documents.

This is a controlled, single-host POC. Compose binds the UI and API to loopback
only. It does not provide authentication, tenant isolation, durable task
tracking, or a cloud deployment.

## 1. Prerequisites

- Windows with PowerShell, Docker Desktop running Linux containers, and Docker
  Compose v2.
- Python 3.11, 3.12, or 3.13 for local tests and command-line development.
- A Pinecone API key with permission to list/create indexes and upsert/query
  vectors. The default index is `agentic-rag-poc`, cosine metric, and default
  region `us-east-1`. Its dimension is derived from the configured embedding
  model (384 for the default `all-MiniLM-L6-v2`).
- An OpenAI-compatible model server reachable from the Docker containers. The
  example below uses `llama-server` on the host. Configure an available model
  file separately; model weights are not included here.
- Network access on first run to install dependencies and download the
  `all-MiniLM-L6-v2` embedding model.

If using an existing Pinecone index, its dimension must match the configured
embedding model and it must use the cosine metric. The ingestion command
validates the dimension and waits for a newly created index to become ready
before uploading vectors. Index creation requires suitable Pinecone permissions.

## 2. Configure secrets and services

From the repository root, create the ignored local environment file and edit it
without committing it:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
code .env
```

Set `PINECONE_API_KEY` to your own key. For the Compose demo, set
`LOCAL_MODEL_BASE_URL` to `http://host.docker.internal:11435/v1` (the Compose
fallback applies only when this variable is absent). Keep the same model alias
in `GENERATOR_MODEL` and `CRITIC_MODEL` unless the model server exposes distinct
aliases. Configure `PINECONE_REGION` if using a region other than `us-east-1`.
Do not leave the `127.0.0.1` value from `.env.example` when using Compose:
inside the API container, that address points back to the API container rather
than to a model server on Windows.

`HF_TOKEN` is not used to access the LLM. The embedding model
`all-MiniLM-L6-v2` is public, so Hugging Face can download it without a token;
the unauthenticated-request warning is informational unless you hit Hub rate
limits. The LLM is a separate service: this POC sends requests to the
OpenAI-compatible endpoint configured by `LOCAL_MODEL_BASE_URL`, with
`GENERATOR_MODEL` and `CRITIC_MODEL` selecting the served model alias. The
default `LOCAL_MODEL_API_KEY` is a local placeholder, not a Hugging Face token.
The GGUF LLM weights and model server are not bundled with this repository.

Start the model server in a separate PowerShell window. Substitute the path to
your permitted model file:

```powershell
llama-server --model .\models\your-model.gguf --host 0.0.0.0 --port 11435 --alias local-model --ctx-size 2048 --gpu-layers 0 --threads 2
```

Binding the model server to `0.0.0.0` makes it reachable from Docker Desktop.
Use a host firewall rule appropriate for your environment and do not expose
this demo endpoint to an untrusted network.

## 3. Prepare a safe demo corpus

Create two synthetic documents so retrieval, extraction, and comparison have
known evidence to show. These contain example data only:

```powershell
New-Item -ItemType Directory -Force .\data_source\roadmap | Out-Null
@'
Project Orion - initial plan
Owner: Jamie Rivera
Target launch: June 30, 2027
Budget: $100,000
'@ | Set-Content -Encoding utf8 .\data_source\roadmap\initial.txt
@'
Project Orion - revised plan
Owner: Jamie Rivera
Revised target launch: July 15, 2027
Budget: $110,000
Reason for change: additional accessibility testing
'@ | Set-Content -Encoding utf8 .\data_source\roadmap\revised.txt
```

Use approved, non-sensitive data if replacing the examples. Supported file types
are `.txt`, `.pdf`, and `.docx`. Keep the relative source paths handy: the
comparison task uses exact paths such as `roadmap/initial.txt`.

## 4. Validate configuration and build

Run these commands from the repository root:

```powershell
docker compose --env-file .env -f deploy\compose.yaml config --quiet
docker compose --env-file .env -f deploy\compose.yaml build
```

The first command validates Compose interpolation and configuration; it does not
contact Pinecone. The image build installs the application and runtime
dependencies but does not package model weights or documents.

## 5. Deploy and ingest

Start the API and UI:

```powershell
docker compose --env-file .env -f deploy\compose.yaml up -d
docker compose --env-file .env -f deploy\compose.yaml ps
```

Load the documents into a staging Pinecone namespace, validate the uploaded
vector count, and activate it:

```powershell
docker compose --env-file .env -f deploy\compose.yaml run --rm --no-deps api agentic-rag-ingest
```

The prior active namespace is retained if validation fails. The active-corpus
manifest and embedding cache live in Compose named volumes, so they persist
across container restarts.

## 6. Verify services and API

Check liveness and dependency readiness:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/ready
```

`/health` confirms that the API process responds. `/ready` checks configured
dependencies and should return `ready` before the demo. If it returns HTTP 503,
inspect the reported dependencies and check the model server, Pinecone
configuration, and container logs:

```powershell
docker compose --env-file .env -f deploy\compose.yaml logs --tail 100 api
docker compose --env-file .env -f deploy\compose.yaml logs --tail 100 ui
```

Open the UI at <http://127.0.0.1:8501> and the interactive API documentation at
<http://127.0.0.1:8000/docs>. Ask a question grounded in the synthetic corpus,
for example: “What is the revised launch date and why did it change?” The chat
client displays source paths when the answer includes citations.

You can also exercise the typed task API from PowerShell:

```powershell
$body = @{
    task_type = "retrieve_answer"
    query = "What is the revised launch date and why did it change?"
    source = "roadmap/revised.txt"
    output_format = "json"
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri http://127.0.0.1:8000/api/v1/tasks `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

The response includes the typed result, source citations, warnings, and task ID.
For comparison, use the two exact sources and criteria:

```powershell
$body = @{
    task_type = "compare"
    sources = @("roadmap/initial.txt", "roadmap/revised.txt")
    criteria = @("target launch", "budget", "reason for change")
    output_format = "markdown"
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
    -Uri http://127.0.0.1:8000/api/v1/tasks `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

For extraction, submit `task_type = "extract"` with a `fields` array, for
example `@(@{ name = "owner" }, @{ name = "launch_date" })`, and scope the
request with `source = "roadmap/revised.txt"`.

## 7. Run developer and CI checks

The unit tests use mocks and should run without Pinecone credentials or a running
model. In a separate local Python environment, install and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
ruff check .
ruff format --check .
bandit -c pyproject.toml -r src
python -m pip check
pip-audit
python -m build --sdist --wheel
```

GitHub Actions also validate the Python 3.11–3.13 matrix and container
configuration. Local Docker image validation requires Docker Desktop to be
running.

## 8. Stakeholder walkthrough

Suggested 10–15 minute demo:

1. **Frame the scope:** this is a document-grounded POC with three bounded task
   types—retrieve an answer, extract fields, and compare two sources. One
   configured model endpoint is reused; this is not an unbounded collection of
   independently running agents.
2. **Show the architecture:** open `/docs` and point out `/health`,
   `/ready`, `/api/v1/query`, and `/api/v1/tasks`.
3. **Show retrieval and citations:** ask the chat UI about the revised launch
   date and explain the result using its cited source.
4. **Show structured work:** submit the comparison example in `/docs` or from
   PowerShell and review the criteria, values, evidence paths, and rendered
   Markdown.
5. **Show a boundary:** ask for a fact absent from the sample documents and
   discuss the need to verify answers against citations. Do not present model
   output as guaranteed truth.
6. **Close with the roadmap:** durable task state, cancellation/approval,
   retrieval-quality evaluation, authentication, tenant isolation, and a
   production cloud deployment are not implemented yet.

Keep the demo on the host machine or share the screen. The Compose ports are
intentionally bound to loopback; exposing them to a wider network without
authentication is not a supported stakeholder deployment.

## 9. Stop the POC

Stop and remove the containers while preserving the named volumes:

```powershell
docker compose --env-file .env -f deploy\compose.yaml down
```

The command above preserves the active-corpus manifest and embedding cache for
the next run. Do not add `-v` unless you intentionally want to delete those
volumes and reset the local POC state.
