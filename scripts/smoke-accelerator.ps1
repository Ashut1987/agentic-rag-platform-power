<#
.SYNOPSIS
  Golden-path smoke test for a running accelerator stack.

.DESCRIPTION
  Thin wrapper over the shared Python smoke client in
  `agentic_rag_platform.deployment`. Proves end-to-end: tenant login,
  tenant-scoped sync query, async job via the worker, tenant telemetry,
  and cross-tenant negatives (globex cannot read acme's job and gets
  no acme corpus sources). LLM-backed queries are slow on CPU models;
  with the fake model fixture they complete in seconds.
#>
[CmdletBinding()]
param(
    [string]$BaseUrl = "http://127.0.0.1:8000",
    [Parameter(Mandatory = $true)][string]$AcmeEmail,
    [Parameter(Mandatory = $true)][string]$AcmePassword,
    [Parameter(Mandatory = $true)][string]$GlobexEmail,
    [Parameter(Mandatory = $true)][string]$GlobexPassword,
    [int]$JobTimeoutSeconds = 300
)

# Continue (not Stop): the Python core writes progress to stderr, which
# redirected output would otherwise turn into a terminating error.
# Exit codes are propagated explicitly below.
$ErrorActionPreference = "Continue"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$python = $env:AGENTIC_RAG_PYTHON
if ([string]::IsNullOrWhiteSpace($python)) {
    $venvPython = Join-Path $repoRoot ".venv\Scripts\python.exe"
    $python = if (Test-Path -LiteralPath $venvPython) { $venvPython } else { "python" }
}
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$repoRoot\src;$env:PYTHONPATH" } else { "$repoRoot\src" }

& $python -m agentic_rag_platform.deployment smoke `
    --base-url $BaseUrl `
    --acme-email $AcmeEmail --acme-password $AcmePassword `
    --globex-email $GlobexEmail --globex-password $GlobexPassword `
    --job-timeout-seconds $JobTimeoutSeconds
exit $LASTEXITCODE
