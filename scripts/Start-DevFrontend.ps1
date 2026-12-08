$ErrorActionPreference = 'Stop'
if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) { $env:Path += ';C:\Program Files\nodejs' }
Set-Location (Join-Path $PSScriptRoot '../apps/frontend')
npm.cmd run dev
if ($LASTEXITCODE -ne 0) { throw 'Frontend failed.' }
