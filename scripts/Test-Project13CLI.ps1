param([switch]$EmptyOnly, [string]$TransferRoot)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $repo
if (-not $TransferRoot) { $TransferRoot = Join-Path (Split-Path $repo -Parent) 'LeanGraphAI_CONTEXT_TRANSFER' }
$transfer = [IO.Path]::GetFullPath($TransferRoot)
if ($transfer -eq $repo -or $transfer.StartsWith(($repo + [IO.Path]::DirectorySeparatorChar), [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Use an external test-workspace directory, not the repository.'
}
New-Item -ItemType Directory -Path $transfer -Force | Out-Null
$empty = Join-Path $transfer ('Project13_CLI_Empty_' + [guid]::NewGuid().ToString('N'))
$iris = Join-Path $transfer ('Project13_CLI_Iris_' + [guid]::NewGuid().ToString('N'))

function Invoke-CLIJson {
    param([Parameter(Mandatory=$true)][string[]]$CliArgs)
    # Do not merge stderr into stdout: progress/model logs are diagnostics.
    $lines = @(& uv run --locked --offline leangraph-ai @CliArgs --json)
    if ($LASTEXITCODE -ne 0) { throw 'CLI command failed; review diagnostics above.' }
    if ($lines.Count -ne 1) { throw 'Expected exactly one JSON stdout line.' }
    $envelope = $lines[0] | ConvertFrom-Json
    if ($envelope.ok -ne $true) { throw 'CLI returned a non-success envelope.' }
    # Wrap to preserve list and boolean values without PowerShell enumeration.
    return ,$envelope
}
function Assert-CLI {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw $Message }
}

$banner = @(& uv run --locked --offline leangraph-ai)
if ($LASTEXITCODE -ne 0) { throw 'Legacy banner failed.' }
Assert-CLI (($banner.Count -eq 2) -and ($banner[0] -match '^LeanGraphAI v') -and ($banner[1] -eq 'Less compute. Connected knowledge.')) 'Legacy CLI banner changed.'
$doctor = (Invoke-CLIJson -CliArgs @('doctor')).result
$emptyInit = (Invoke-CLIJson -CliArgs @('init','--workspace',$empty)).result
Assert-CLI (($emptyInit.document_count -eq 0) -and ($emptyInit.workspace_revision -eq 0) -and (-not $emptyInit.worker_running)) 'Unexpected empty workspace state.'
$emptyAnswer = (Invoke-CLIJson -CliArgs @('ask','Who is the project owner?','--workspace',$empty)).result
Assert-CLI (($emptyAnswer.status -eq 'unresolved') -and ($emptyAnswer.llm_calls -eq 0) -and ($emptyAnswer.tokens -eq 0)) 'Empty corpus must abstain without generation.'
$tool = (Invoke-CLIJson -CliArgs @('tools','calculate','multiply','6','7','--workspace',$empty)).result
Assert-CLI (($tool.status -eq 'ok') -and ($tool.output.value -eq 42)) 'Calculator did not return 42.'
$agent = (Invoke-CLIJson -CliArgs @('agents','run','Multiply 6 by 7 then multiply previous result by 2','--workspace',$empty)).result
Assert-CLI (($agent.status -eq 'completed') -and ($agent.outputs.step_2.value -eq 84)) 'Agent did not return 84.'
$history = (Invoke-CLIJson -CliArgs @('history','list','--workspace',$empty)).result
$historyCount = if ($null -eq $history) { 0 } else { @($history).Count }
Assert-CLI ($historyCount -eq 0) 'Unexpected saved history.'
$emptyFinal = (Invoke-CLIJson -CliArgs @('status','--workspace',$empty)).result
Assert-CLI (-not $emptyFinal.worker_running) 'New status process unexpectedly owns an active worker.'
$summary = [ordered]@{
    legacy_banner = $banner
    doctor = $doctor
    empty_workspace = $empty
    empty_answer_status = $emptyAnswer.status
    calculator = $tool.output.value
    agent_final = $agent.outputs.step_2.value
    empty_saved_history = $historyCount
    empty_passed = $true
    iris = $null
}
if (-not $EmptyOnly) {
    $pdfs = @(Get-ChildItem (Join-Path $repo 'datasets/project11/transfer_pdfs') -Filter '*.pdf' -File | Sort-Object Name | ForEach-Object FullName)
    Assert-CLI ($pdfs.Count -eq 3) 'Expected three committed Iris fixture PDFs.'
    $null = Invoke-CLIJson -CliArgs @('init','--workspace',$iris)
    $indexed = (Invoke-CLIJson -CliArgs (@('ingest','--workspace',$iris) + $pdfs)).result
    Assert-CLI (($indexed.revision -eq 1) -and (@($indexed.documents).Count -eq 3)) 'Iris ingestion failed.'
    $answer = (Invoke-CLIJson -CliArgs @('ask','Who is the project owner?','--workspace',$iris)).result
    Assert-CLI (($answer.status -eq 'answered') -and ($answer.answer -eq 'Nora Hale') -and ($answer.llm_calls -eq 0) -and ($answer.tokens -eq 0) -and (@($answer.citations).Count -gt 0)) 'Iris answer or evidence check failed.'
    foreach ($cite in $answer.citations) {
        $verified = (Invoke-CLIJson -CliArgs @('documents','verify-source',$cite.document_id,$cite.content_hash,'--workspace',$iris)).result
        Assert-CLI (($verified.verified -eq $true) -and ($verified.content_hash -eq $cite.content_hash)) 'Original source digest check failed.'
    }
    $search = (Invoke-CLIJson -CliArgs @('search','Who is the project owner?','--mode','vector','--revision','1','--workspace',$iris)).result
    Assert-CLI (($null -ne $search.retrieval) -and (@($search.retrieval.evidence).Count -gt 0) -and ($search.answer.llm_calls -eq 0)) 'Diagnostic retrieval failed.'
    $graph = (Invoke-CLIJson -CliArgs @('graph','stats','--workspace',$iris)).result
    Assert-CLI (($graph.workspace_revision -eq 1) -and ($graph.node_count -gt 0) -and ($graph.chunk_count -gt 0)) 'Graph statistics unavailable.'
    $irisHistory = (Invoke-CLIJson -CliArgs @('history','list','--workspace',$iris)).result
    $irisHistoryCount = if ($null -eq $irisHistory) { 0 } else { @($irisHistory).Count }
    Assert-CLI ($irisHistoryCount -eq 0) 'Unexpected Iris history.'
    $summary.iris = [ordered]@{
        workspace = $iris
        documents = @($indexed.documents).Count
        revision = $indexed.revision
        answer = $answer.answer
        status = $answer.status
        route = $answer.selected_route
        llm_calls = $answer.llm_calls
        tokens = $answer.tokens
        citations = $answer.citations
        cited_sources_verified = $true
        retrieval_evidence_count = @($search.retrieval.evidence).Count
        graph = $graph
        saved_history_count = $irisHistoryCount
        passed = $true
    }
}
$summary['smoke_test_passed'] = $true
$summary | ConvertTo-Json -Depth 20
Write-Host 'Project 13 CLI smoke test passed. External workspaces retained.' -ForegroundColor Green
