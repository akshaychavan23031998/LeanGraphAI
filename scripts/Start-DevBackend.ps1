$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
uv run --locked --offline python -m uvicorn apps.backend.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log --no-proxy-headers
if ($LASTEXITCODE -ne 0) { throw 'Backend failed.' }
