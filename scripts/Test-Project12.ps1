param([switch]$RealEngine,[switch]$Browser)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root
if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) { $env:Path += ';C:\Program Files\nodejs' }
$previousReal = $env:RUN_LEANGRAPH_REAL_APP
try {
    if ($RealEngine) { $env:RUN_LEANGRAPH_REAL_APP='1' } else { Remove-Item Env:RUN_LEANGRAPH_REAL_APP -ErrorAction SilentlyContinue }
    uv run --locked --offline python -m pytest tests -q
    if ($LASTEXITCODE -ne 0) { throw 'Python regression tests failed.' }
} finally {
    if ($null -eq $previousReal) { Remove-Item Env:RUN_LEANGRAPH_REAL_APP -ErrorAction SilentlyContinue } else { $env:RUN_LEANGRAPH_REAL_APP=$previousReal }
}
Push-Location (Join-Path $root 'apps/frontend')
try {
    npm.cmd run build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    npm.cmd run test
    if ($LASTEXITCODE -ne 0) { throw 'Frontend unit tests failed.' }
    if ($Browser) {
        npm.cmd run test:e2e
        if ($LASTEXITCODE -ne 0) { throw 'Browser integration tests failed.' }
    }
} finally { Pop-Location }
Write-Host 'Requested verification suite passed.'
