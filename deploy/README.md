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
