param([switch]$AllowNetwork, [switch]$RealEngine, [string]$TransferRoot)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location $repo
try {
    $argsList = @()
    if ($AllowNetwork) { $argsList += '--allow-network' }
    if ($RealEngine) { $argsList += '--real' }
    if ($TransferRoot) { $argsList += @('--transfer-root', $TransferRoot) }
    & uv run --no-sync --offline --no-python-downloads python -I scripts/project13_distribution.py @argsList
    if ($LASTEXITCODE -ne 0) { throw 'Distribution verification failed; inspect the external report.' }
} finally { Pop-Location }
