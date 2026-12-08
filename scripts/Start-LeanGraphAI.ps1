param([switch]$SkipBuild)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root
if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) { $env:Path += ';C:\Program Files\nodejs' }
if (-not $SkipBuild) {
    Push-Location (Join-Path $root 'apps/frontend')
    try { npm.cmd run build; if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' } }
    finally { Pop-Location }
}
if (-not (Test-Path 'apps/frontend/dist/index.html')) { throw 'Frontend must be built first.' }
Write-Host 'LeanGraphAI: http://127.0.0.1:8000 (local-only, one worker, generation opt-in)'
uv run --locked --offline python -m uvicorn apps.backend.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log --no-proxy-headers
if ($LASTEXITCODE -ne 0) { throw 'Application server failed.' }
