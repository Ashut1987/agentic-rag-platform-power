[CmdletBinding()]
param(
    [string]$ModelPath,
    [switch]$Build,
    [switch]$Ingest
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
            $value = $Matches[2]
            if ($value.Length -ge 2 -and
                (($value.StartsWith('"') -and $value.EndsWith('"')) -or
                ($value.StartsWith("'") -and $value.EndsWith("'")))) {
                $value = $value.Substring(1, $value.Length - 2)
            }
            $values[$Matches[1]] = $value
        }
    }

    return $values
}

function Test-HttpEndpoint {
    param([string]$Url)

    try {
        Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3 | Out-Null
        return $true
    }
    catch {
        # A 401/403 means the server is up but requires an API key (llama-server
        # with --api-key); the unauthenticated probe must not wait forever.
        $response = $_.Exception.Response
        if ($response -and [int]$response.StatusCode -in @(401, 403)) {
            return $true
        }
        return $false
    }
}

function Quote-NativeArgument {
    param([string]$Value)

    return '"' + $Value.Replace('"', '\"') + '"'
}

if (-not (Test-Path -LiteralPath $envPath)) {
    Copy-Item -LiteralPath (Join-Path $repoRoot ".env.example") -Destination $envPath
    throw "Created .env from .env.example. Set PINECONE_API_KEY and LLAMA_MODEL_PATH in .env, then run this script again."
}

$envValues = Read-DotEnv -Path $envPath
$pineconeKey = [string]$envValues["PINECONE_API_KEY"]
if ([string]::IsNullOrWhiteSpace($pineconeKey) -or
    $pineconeKey -match "replace_with|your[_-]?key|placeholder") {
    throw "Set a valid PINECONE_API_KEY in the root .env file before starting the demo."
}

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "Docker CLI was not found. Install Docker Desktop and ensure docker.exe is on PATH."
}

$dockerOs = & docker info --format '{{.OSType}}' 2>&1
if ($LASTEXITCODE -ne 0) {
    throw "Docker is unavailable. Start Docker Desktop and wait for its engine to be ready. $dockerOs"
}
if (($dockerOs | Out-String).Trim() -ne "linux") {
    throw "Docker Desktop is not using Linux containers. Switch to Linux containers, then rerun this script."
}

$modelBaseUrl = [string]$envValues["LOCAL_MODEL_BASE_URL"]
if ([string]::IsNullOrWhiteSpace($modelBaseUrl)) {
    $modelBaseUrl = "http://127.0.0.1:11435/v1"
}
try {
    $modelUri = [System.Uri]$modelBaseUrl
}
catch {
    throw "LOCAL_MODEL_BASE_URL in .env must be an absolute HTTP(S) URL."
}
if (-not $modelUri.IsAbsoluteUri -or $modelUri.Scheme -notin @("http", "https")) {
    throw "LOCAL_MODEL_BASE_URL in .env must be an absolute HTTP(S) URL."
}

$modelPort = $modelUri.Port
$localModelHost = $modelUri.Host -in @("localhost", "127.0.0.1", "::1", "host.docker.internal")
$modelProbeUri = [System.UriBuilder]$modelUri
if ($modelUri.Host -eq "host.docker.internal") {
    $modelProbeUri.Host = "127.0.0.1"
}
$modelProbeUrl = $modelProbeUri.Uri.AbsoluteUri.TrimEnd("/") + "/models"

$composeModelUri = [System.UriBuilder]$modelUri
if ($localModelHost) {
    $composeModelUri.Host = "host.docker.internal"
}
$composeModelBaseUrl = $composeModelUri.Uri.AbsoluteUri.TrimEnd("/")
$llamaProcess = $null
$demoSucceeded = $false

if (-not (Test-HttpEndpoint -Url $modelProbeUrl)) {
    if (-not $localModelHost) {
        throw "The configured model endpoint is not responding: $modelProbeUrl"
    }

    if ([string]::IsNullOrWhiteSpace($ModelPath)) {
        $ModelPath = [string]$envValues["LLAMA_MODEL_PATH"]
    }
    if ([string]::IsNullOrWhiteSpace($ModelPath)) {
        throw "The LLM is not responding. Set LLAMA_MODEL_PATH in .env or pass -ModelPath to start llama-server."
    }
    if (-not [System.IO.Path]::IsPathRooted($ModelPath)) {
        $ModelPath = Join-Path $repoRoot $ModelPath
    }
    if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
        throw "Model file not found: $ModelPath"
    }

    $llamaServer = Get-Command llama-server -ErrorAction SilentlyContinue
    if (-not $llamaServer) {
        throw "llama-server was not found on PATH. Install llama.cpp or add llama-server.exe to PATH."
    }

    $modelAlias = [string]$envValues["GENERATOR_MODEL"]
    if ([string]::IsNullOrWhiteSpace($modelAlias)) {
        $modelAlias = "local-model"
    }

    $localModelApiKey = [string]$envValues["LOCAL_MODEL_API_KEY"]
    if ([string]::IsNullOrWhiteSpace($localModelApiKey)) {
        throw "LOCAL_MODEL_API_KEY must be set in .env to start llama-server securely."
    }

    $statePath = Join-Path $repoRoot ".state"
    New-Item -ItemType Directory -Path $statePath -Force | Out-Null
    $stdoutLog = Join-Path $statePath "llama-server.stdout.log"
    $stderrLog = Join-Path $statePath "llama-server.stderr.log"
    $llamaArguments = @(
        "--model $(Quote-NativeArgument $ModelPath)"
        "--host 127.0.0.1"
        "--port $modelPort"
        "--alias $(Quote-NativeArgument $modelAlias)"
        "--api-key $(Quote-NativeArgument $localModelApiKey)"
        "--ctx-size 2048"
        "--gpu-layers 0"
        "--threads 2"
    ) -join " "

    $llamaProcess = Start-Process `
        -FilePath $llamaServer.Source `
        -ArgumentList $llamaArguments `
        -RedirectStandardOutput $stdoutLog `
        -RedirectStandardError $stderrLog `
        -WindowStyle Hidden `
        -PassThru

    Write-Host "Started llama-server (PID $($llamaProcess.Id)); waiting for the model endpoint..."
    $modelReady = $false
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        if ($llamaProcess.HasExited) {
            throw "llama-server exited during startup. Check $stderrLog"
        }
        if (Test-HttpEndpoint -Url $modelProbeUrl) {
            $modelReady = $true
            break
        }
        Start-Sleep -Seconds 3
    }
    if (-not $modelReady) {
        Stop-Process -Id $llamaProcess.Id -Force -ErrorAction SilentlyContinue
        throw "llama-server did not become ready (stopped PID $($llamaProcess.Id)). Check $stdoutLog and $stderrLog"
    }
}

$dockerComposeArgs = @(
    "compose"
    "--env-file"
    $envPath
    "-f"
    $composePath
)

$previousModelBaseUrl = [Environment]::GetEnvironmentVariable("LOCAL_MODEL_BASE_URL", "Process")
$env:LOCAL_MODEL_BASE_URL = $composeModelBaseUrl
try {
    & docker @dockerComposeArgs config --quiet
    if ($LASTEXITCODE -ne 0) {
        throw "Docker Compose configuration validation failed. Check .env and deploy\compose.yaml."
    }

    if ($Build) {
        Write-Host "Building and starting the API and UI..."
        & docker @dockerComposeArgs up --build -d
    }
    else {
        Write-Host "Starting the API and UI using existing local images..."
        & docker @dockerComposeArgs up --no-build -d
    }
    if ($LASTEXITCODE -ne 0) {
        if (-not $Build) {
            throw "Compose could not start the existing images. Build them with: .\scripts\start-demo.ps1 -Build"
        }
        throw "Docker Compose failed to start the services. Inspect Docker Desktop and Compose output."
    }

    Write-Host "Waiting for API and UI health checks..."
    $servicesReady = $false
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        $apiReady = Test-HttpEndpoint -Url "http://127.0.0.1:8000/health"
        $uiReady = Test-HttpEndpoint -Url "http://127.0.0.1:8501/_stcore/health"
        if ($apiReady -and $uiReady) {
            $servicesReady = $true
            break
        }
        Start-Sleep -Seconds 2
    }
    if (-not $servicesReady) {
        & docker @dockerComposeArgs ps
        throw "API/UI did not become healthy. Inspect logs with: docker compose --env-file .env -f deploy\compose.yaml logs --tail 100 api ui"
    }

    if ($Ingest) {
        Write-Host "Ingesting documents from data_source..."
        & docker @dockerComposeArgs run --rm --no-deps api agentic-rag-ingest
        if ($LASTEXITCODE -ne 0) {
            throw "Document ingestion failed. Check the command output and API logs."
        }
    }

    & docker @dockerComposeArgs ps
    if (Test-HttpEndpoint -Url "http://127.0.0.1:8000/ready") {
        Write-Host "API readiness check passed."
    }
    else {
        Write-Warning "The API/UI are running, but /ready did not pass. Check Pinecone, the active corpus, and API logs."
    }

    Write-Host ""
    Write-Host "Demo UI:  http://127.0.0.1:8501"
    Write-Host "API docs: http://127.0.0.1:8000/docs"
    Write-Host "Stop API/UI with: docker compose --env-file .env -f deploy\compose.yaml down"
    if ($llamaProcess) {
        Write-Host "Stop the LLM server with: Stop-Process -Id $($llamaProcess.Id)"
    }
    $demoSucceeded = $true
}
finally {
    if ($llamaProcess -and -not $demoSucceeded -and -not $llamaProcess.HasExited) {
        Stop-Process -Id $llamaProcess.Id -Force -ErrorAction SilentlyContinue
        Write-Host "Stopped llama-server started by this script (PID $($llamaProcess.Id)) after failure."
    }
    if ($null -eq $previousModelBaseUrl) {
        Remove-Item Env:\LOCAL_MODEL_BASE_URL -ErrorAction SilentlyContinue
    }
    else {
        $env:LOCAL_MODEL_BASE_URL = $previousModelBaseUrl
    }
}
