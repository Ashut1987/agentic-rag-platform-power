<#
.SYNOPSIS
  Golden-path accelerator deployment: Postgres/pgvector + API + worker + UI.

.DESCRIPTION
  Thin wrapper over the shared Python deployment core
  (`agentic_rag_platform.deployment`), which is also what the bash
  wrapper, the onboard CLI, and CI drive — provisioning logic lives in
  exactly one place. The core forces DEPLOYMENT_PROFILE=accelerator +
  VECTOR_STORE=pgvector, defaults rate limiting on, refuses the
  dev-only-change-me Postgres password, seeds the tenant before
  ingest, applies roles/grants/RLS, and waits for API health.

  Prerequisites: Docker Desktop (Linux containers) running, a reachable
  OpenAI-compatible model server (e.g. llama-server on the host, or
  scripts/fake_model_server.py), and a root .env with AUTH_MODE /
  AUTH_JWT_SECRET (local/hybrid), POSTGRES_DSN (rag_app runtime DSN),
  POSTGRES_OWNER_DSN, POSTGRES_PASSWORD and POSTGRES_DB set. See
  deploy/README.md.
#>
[CmdletBinding()]
param(
    [string]$TenantSlug = "acme",
    [switch]$Build,
    [switch]$SkipIngest,
    [string]$StakeFile = ""
)

Set-StrictMode -Version Latest
# NOTE: do not use Stop here — the Python core writes progress to stderr,
# which PowerShell would turn into a terminating NativeCommandError when
# output is redirected. Exit codes are propagated explicitly below.
$ErrorActionPreference = "Continue"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$python = $env:AGENTIC_RAG_PYTHON
if ([string]::IsNullOrWhiteSpace($python)) {
    $venvPython = Join-Path $repoRoot ".venv\Scripts\python.exe"
    $python = if (Test-Path -LiteralPath $venvPython) { $venvPython } else { "python" }
}
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$repoRoot\src;$env:PYTHONPATH" } else { "$repoRoot\src" }

$arguments = @(
    "-m", "agentic_rag_platform.deployment", "start-accelerator",
    "--env-file", (Join-Path $repoRoot ".env"),
    "--tenant-slug", $TenantSlug
)
if ($Build) { $arguments += "--build" }
if ($SkipIngest) { $arguments += "--skip-ingest" }
if (-not [string]::IsNullOrWhiteSpace($StakeFile)) { $arguments += @("--stake-file", $StakeFile) }

& $python @arguments
exit $LASTEXITCODE
