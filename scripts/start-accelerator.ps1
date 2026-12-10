<#
.SYNOPSIS
  Golden-path accelerator deployment: Postgres/pgvector + API + worker + UI.

.DESCRIPTION
  1. Starts the pgvector Postgres service (accelerator profile).
  2. Applies least-privilege roles (deploy/postgres-init.sql).
  3. Ingests the tenant corpus as the owner role (one-off container).
  4. Grants the runtime role DML and applies RLS (deploy/postgres-rls.sql).
  5. Starts api/ui/worker and waits for API health.

  Prerequisites: Docker Desktop (Linux containers) running, a reachable
  OpenAI-compatible model server (e.g. llama-server on the host), and a
  root .env with AUTH_MODE/AUTH_JWT_SECRET (local/hybrid), POSTGRES_DSN
  (rag_app runtime DSN), POSTGRES_OWNER_DSN, POSTGRES_PASSWORD and
  POSTGRES_DB set. See deploy/README.md.
#>
[CmdletBinding()]
param(
    [string]$TenantSlug = "acme",
    [switch]$Build,
    [switch]$SkipIngest
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$envPath = Join-Path $repoRoot ".env"
$composePath = Join-Path $repoRoot "deploy\compose.yaml"

function Read-DotEnv {
    param([string]$Path)
    $values = @{}
    foreach ($line in Get-Content -LiteralPath $Path) {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') {
            $values[$Matches[1]] = $Matches[2]
        }
    }
    return $values
}

function Get-DsnPassword {
    param([string]$Dsn)
    if ($Dsn -match '://[^:/@]+:([^@]+)@') { return $Matches[1] }
    throw "Could not parse a password from a DSN (expected postgresql://user:password@host/db)."
}

if (-not (Test-Path -LiteralPath $envPath)) {
    Copy-Item -LiteralPath (Join-Path $repoRoot ".env.example") -Destination $envPath
    throw "Created .env from .env.example. Set AUTH_MODE, AUTH_JWT_SECRET, POSTGRES_* and LOCAL_MODEL_BASE_URL, then rerun."
}

$envValues = Read-DotEnv -Path $envPath
$authMode = [string]$envValues["AUTH_MODE"]
if ([string]::IsNullOrWhiteSpace($authMode) -or $authMode -eq "disabled") {
    throw "Accelerator profile requires AUTH_MODE != disabled (local, oidc, api_key, or hybrid). Set it in .env."
}
if ($authMode -in @("local", "hybrid")) {
    $secret = [string]$envValues["AUTH_JWT_SECRET"]
    if ($secret.Length -lt 32) {
        throw "AUTH_JWT_SECRET must be at least 32 characters for local/hybrid auth modes."
    }
}
$ownerDsn = [string]$envValues["POSTGRES_OWNER_DSN"]
$appDsn = [string]$envValues["POSTGRES_DSN"]
if ([string]::IsNullOrWhiteSpace($ownerDsn) -or [string]::IsNullOrWhiteSpace($appDsn)) {
    throw "Set POSTGRES_OWNER_DSN (ingest/provisioning) and POSTGRES_DSN (runtime rag_app) in .env."
}
$postgresDb = [string]$envValues["POSTGRES_DB"]
if ([string]::IsNullOrWhiteSpace($postgresDb)) { $postgresDb = "agentic_rag" }

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "Docker CLI was not found. Install Docker Desktop and ensure docker.exe is on PATH."
}
$dockerOs = & docker info --format '{{.OSType}}' 2>&1
if ($LASTEXITCODE -ne 0) {
    throw "Docker is unavailable. Start Docker Desktop and wait for its engine to be ready. $dockerOs"
}

# The accelerator stack still needs a model endpoint (host llama-server by default).
$modelBaseUrl = [string]$envValues["LOCAL_MODEL_BASE_URL"]
if ([string]::IsNullOrWhiteSpace($modelBaseUrl)) { $modelBaseUrl = "http://host.docker.internal:11435/v1" }
$probeUrl = $modelBaseUrl -replace "host\.docker\.internal", "127.0.0.1"
try {
    Invoke-WebRequest -Uri "$($probeUrl.TrimEnd('/'))/models" -UseBasicParsing -TimeoutSec 5 | Out-Null
} catch {
    throw "Model endpoint not reachable at $probeUrl. Start llama-server first, e.g.: llama-server --model .\models\your-model.gguf --host 127.0.0.1 --port 11435 --alias local-model --ctx-size 4096 --threads 4"
}

$composeArgs = @("compose", "--env-file", $envPath, "-f", $composePath, "--profile", "accelerator")

Write-Host "Starting Postgres (accelerator profile)..."
& docker @composeArgs up -d postgres
if ($LASTEXITCODE -ne 0) { throw "Failed to start postgres service." }

Write-Host "Waiting for Postgres..."
$ready = $false
for ($i = 0; $i -lt 60; $i++) {
    & docker exec agentic-rag-platform-postgres-1 pg_isready -U postgres -d $postgresDb 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { $ready = $true; break }
    Start-Sleep -Seconds 2
}
if (-not $ready) { throw "Postgres did not become ready. Inspect: docker compose --env-file .env -f deploy\compose.yaml --profile accelerator logs postgres" }

Write-Host "Applying least-privilege roles (postgres-init.sql)..."
$ownerPassword = Get-DsnPassword $ownerDsn
$appPassword = Get-DsnPassword $appDsn
Get-Content -LiteralPath (Join-Path $repoRoot "deploy\postgres-init.sql") -Raw |
    docker exec -i agentic-rag-platform-postgres-1 psql -q -U postgres -d $postgresDb -v owner_password=$ownerPassword -v app_password=$appPassword
if ($LASTEXITCODE -ne 0) { throw "postgres-init.sql failed." }

if (-not $SkipIngest) {
    Write-Host "Ingesting tenant '$TenantSlug' corpus as rag_owner..."
    & docker @composeArgs run --rm -e "POSTGRES_DSN=$ownerDsn" api agentic-rag-ingest --tenant-slug $TenantSlug
    if ($LASTEXITCODE -ne 0) { throw "Tenant ingestion failed. Create the tenant first: agentic-rag-auth create-tenant (via an api container) or check logs." }
}

Write-Host "Granting runtime DML + applying RLS..."
$grantSql = "GRANT SELECT, INSERT, UPDATE, DELETE ON document_chunks TO rag_app;"
& docker exec agentic-rag-platform-postgres-1 psql -q -U postgres -d $postgresDb -c $grantSql
if ($LASTEXITCODE -ne 0) { throw "GRANT failed." }
Get-Content -LiteralPath (Join-Path $repoRoot "deploy\postgres-rls.sql") -Raw |
    docker exec -i agentic-rag-platform-postgres-1 psql -q -U postgres -d $postgresDb
if ($LASTEXITCODE -ne 0) { throw "postgres-rls.sql failed." }

Write-Host "Starting accelerator stack (api, ui, worker, postgres)..."
if ($Build) {
    & docker @composeArgs up --build -d
} else {
    & docker @composeArgs up -d
}
if ($LASTEXITCODE -ne 0) { throw "Accelerator stack failed to start. Inspect logs with: docker compose --env-file .env -f deploy\compose.yaml --profile accelerator logs --tail 100 api worker" }

Write-Host "Waiting for API health..."
for ($i = 0; $i -lt 60; $i++) {
    try {
        $response = Invoke-WebRequest -Uri "http://127.0.0.1:8000/health" -UseBasicParsing -TimeoutSec 3
        if ($response.StatusCode -eq 200) { break }
    } catch { }
    Start-Sleep -Seconds 2
}
& docker @composeArgs ps
try {
    $readyResponse = Invoke-RestMethod -Uri "http://127.0.0.1:8000/ready" -TimeoutSec 30
    Write-Output "API readiness: $($readyResponse | ConvertTo-Json -Compress)"
} catch {
    Write-Warning "API started but /ready did not pass yet. Check logs: docker compose --env-file .env -f deploy\compose.yaml --profile accelerator logs --tail 100 api worker"
}

Write-Host ""
Write-Host "Accelerator demo UI:  http://127.0.0.1:8501"
Write-Host "API docs:           http://127.0.0.1:8000/docs"
Write-Host "Worker logs:        docker compose --env-file .env -f deploy\compose.yaml --profile accelerator logs -f worker"
Write-Host "Stop:               docker compose --env-file .env -f deploy\compose.yaml --profile accelerator down"
