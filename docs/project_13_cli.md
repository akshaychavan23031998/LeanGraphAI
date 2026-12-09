# Project 13 Batch 3 — Functional command-line interface

Phases 13.8–13.9. Starting checkpoint: commit 47 (`8c3dc36f4890c6d96f94970cb55bad66a04639c9`), tag `checkpoint/project-13-batch-2`. The Windows baseline is 1,860 passing automated tests, a standalone real-PDF SDK example and a targeted original HTTP bounded-proof check. This batch adds the terminal interface; it does not change the SDK, runtime, inference algorithms, frontend, package version, dependency list or lockfile.

## Architecture and design

```mermaid
flowchart TD
    PS[PowerShell or shell] --> CLI[leangraph-ai console entry point]
    CLI --> PARSE[argparse validation and explicit workspace]
    PARSE -->|help/version/doctor| LOCAL[Lightweight local response]
    PARSE --> SDK[Public LeanGraphAI SDK]
    SDK --> SESSION[RuntimeSession and exclusive workspace ownership]
    SESSION --> W[Existing spawned worker]
    W --> STORE[SQLite manifest, PDFs, Chroma, graph, local models]
    W --> RESULT[Typed SDK result or sanitized SDK exception]
    RESULT --> CLOSE[Close SDK session before reporting success]
    CLOSE --> OUT[Human output or JSON result + exit code]
```

The console entry point in `pyproject.toml` is unchanged (`leangraph-ai = "leangraph_ai:main"`). `python -m leangraph_ai.cli` is also supported. No arguments prints the historical two-line banner and exits 0. Help and version are text outputs even when `--json` is present; `doctor` supports JSON. The standard-library `argparse` parser is lazy and does not initialize the SDK for help/version/doctor or parse errors.

Every operational command opens **one** public `LeanGraphAI` instance, invokes the corresponding public method and closes it. There is no HTTP call, additional inference implementation, CLI daemon, implicit model download or automatic history persistence. The CLI is not a new concurrency mechanism. The SDK/runtime owns all existing resource and validation checks. Use a dedicated workspace; an independent web process or SDK cannot hold the same workspace concurrently. Independent workspaces can still compete for RAM.

A command is a fresh process, so workers are not retained between commands. The authoritative manifest and PDFs persist, but a new worker may rebuild derived stores on an inference/graph/Inspector call. `status`, document listing and model registration listing are manifest-only. For repeated warm queries prefer a long-lived SDK session or the web application. A status response reports the current CLI session, not a remote server's worker. No new latency or accuracy improvement is claimed.

## Quick start on Windows

Run the following from the provisioned LeanGraphAI repository in PowerShell. All commands below are **implemented** after installation of Batch 3. `uv run --locked --offline` uses the existing locked Python 3.12 environment. PDF indexing requires the previously cached MiniLM and pinned dependencies. No PowerShell command contains raw Python statements.

```powershell
$transfer = "E:\AI-Engineering\LeanGraphAI_CONTEXT_TRANSFER"
$cli = Join-Path $transfer ("CLI_Demo_" + [guid]::NewGuid().ToString('N'))
uv run --locked --offline leangraph-ai
uv run --locked --offline leangraph-ai --help
uv run --locked --offline leangraph-ai --version
uv run --locked --offline leangraph-ai doctor --json
uv run --locked --offline leangraph-ai init --workspace "$cli" --json
uv run --locked --offline leangraph-ai status --workspace "$cli"
uv run --locked --offline leangraph-ai tools calculate multiply 6 7 --workspace "$cli"
uv run --locked --offline leangraph-ai agents run "Multiply 6 by 7 then multiply previous result by 2" --workspace "$cli" --json
```

The calculator returns 42 and the deterministic agent returns 84. An empty workspace correctly abstains from document questions. `doctor` checks Python version, import discoverability, and whether an Ollama executable is discoverable; it does not verify dependency versions, model cache, provider connectivity, available RAM or an actual workspace, and does not load models. Treat it as a diagnostic hint, not a health certification.

### Real PDF workflow

Use the existing three synthetic Iris fixtures in the checkout. Do not use a real application's active workspace while it is open.

```powershell
$pdfs = @(Get-ChildItem datasets\project11\transfer_pdfs -Filter *.pdf -File | ForEach-Object FullName)
if ($pdfs.Count -ne 3) { throw "Expected three Iris PDFs." }
uv run --locked --offline leangraph-ai ingest --workspace "$cli" $pdfs --json
if ($LASTEXITCODE -ne 0) { throw "Ingestion failed." }
uv run --locked --offline leangraph-ai documents list --workspace "$cli"
uv run --locked --offline leangraph-ai ask "Who is the project owner?" --workspace "$cli"
uv run --locked --offline leangraph-ai search "Who is the project owner?" --mode vector --revision 1 --workspace "$cli" --json
uv run --locked --offline leangraph-ai graph stats --workspace "$cli"
```

Expected from the previously verified SDK test: three documents at revision 1, answer Nora Hale with a source citation and zero LLM calls, and graph/retrieval diagnostics. These are expected CLI results until the new target-machine integration run verifies them. In PowerShell, preserve paths with spaces by quoting them or using an array of path strings.

## Command reference

`--workspace PATH` and `--json` can appear before the command, at its group level or at the leaf command; the last explicitly supplied workspace wins. Operational commands require an explicit workspace. Only `init` may initialize a new directory; other commands reject a missing workspace rather than accidentally create it. Reopening a valid workspace via `init` does not reset it. Unrelated nonempty directories are refused by the SDK. Use `--help` on a command/group for exact argument syntax. The tables omit the common workspace/JSON options.

| Command | Operation |
|---|---|
| `init` | Create or reopen an explicit workspace |
| `status` | Manifest status without worker startup |
| `ingest PDF [PDF ...]` (alias `add`) | Atomic PDF batch (SDK's 20 PDFs/25 MiB combined limit) |
| `documents list` | List manifest IDs and metadata |
| `documents snapshot` | List documents plus revision |
| `documents replace ID PDF --yes` | Replace one manifest document |
| `documents remove ID --yes` | Remove one manifest document |
| `documents verify-source ENGINE_ID HASH` | Validate active cited PDF hash and size, without exporting bytes |
| `rebuild --yes` | Explicitly rebuild derived indexes |
| `ask QUESTION [--mode auto\|vector\|graph\|hybrid]` | Answer with citations and diagnostics |
| `search QUERY [--mode MODE] [--revision N] [--top-k N] [--min-similarity F]` | Deterministic answer and diagnostic retrieval |
| `graph` or `graph show [--revision N]` | Bounded graph projection |
| `graph stats` | Graph node/edge/evidence/chunk counts |
| `graph item node\|edge ID [--revision N]` | Individual graph element |
| `graph traverse START TARGET [--direction outgoing\|incoming\|both] [--max-hops N] [--revision N]` | Bounded relationship traversal |
| `inspector` or `inspector overview [--revision N]` | Indexed source/collection overview |
| `inspector page ID PAGE [--offset N] [--limit N] [--revision N]` | Explicit extracted page text |
| `inspector chunks ID [--offset N] [--limit N] [--revision N]` | Chunk metadata/pagination |
| `inspector chunk CHUNK_ID [--revision N]` | Explicit chunk detail/text |
| `inspector embedding CHUNK_ID [--revision N]` | Explicit embedding vector and metadata |
| `inspector vectors [--offset N] [--limit N] [--revision N]` | Vector record metadata |
| `models` or `models list` | Local registrations |
| `models installed` | Loopback Ollama installed inventory, no downloads |
| `models register NAME [--role fast\|balanced\|reasoning] [--priority N] [--enabled\|--disabled]` | Register/update a model, not install it |
| `models remove NAME --yes` | Remove registration only |
| `tools` or `tools list` | Built-in tool specifications |
| `tools calculate OP LEFT RIGHT` | Calculator; OP is add/subtract/multiply/divide |
| `tools execute NAME [--arguments-json JSON\|--arguments-file FILE]` | Built-in tool with a JSON argument object |
| `tools execute-json --arguments-json JSON` (or `--arguments-file FILE`) | Complete validated JSON tool request |
| `agents run TASK` (alias `agent run`) | Existing bounded deterministic agent |
| `evaluate [--suite transfer\|development\|new_questions\|tools]` | Supported repository evaluator |
| `evaluation runs` | List retained evaluation IDs |
| `evaluation report ID` | Read retained report |
| `history list` | Read explicitly saved answers |
| `history clear --yes` | Clear saved chat, not documents |
| `doctor` | Workspace-free environment discovery |

`ID` for document replacement/removal/Inspector refers to the manifest ID; source verification uses the engine document ID from a **citation** and its SHA-256 hash. Graph IDs come from graph projections. Chunk IDs come from Inspector. `--revision` is an optional consistency guard, not a way to access historical document versions. `--yes` confirms explicit mutations; there are no interactive prompts. Registering a model is itself an explicit update and does not require `--yes`. `search` uses the existing SDK Inspector diagnostic retrieval; its `top_k` is diagnostic only, not a new inference policy. `ask --allow-generation` explicitly authorizes local generation (requires suitable registered installed local model); `--save-history` explicitly persists answer/source text. Both are false by default. `--show-evidence` optionally includes evidence text in human `ask`/`search` output. The existing extended bounded-proof route still requires generation authorization even if it uses zero LLM calls.

For PowerShell 5.1, prefer the calculator convenience command or a UTF-8 arguments file rather than inline JSON quoting. For a generic tool call:

```powershell
$argsFile = Join-Path $transfer ("CLI_Tool_" + [guid]::NewGuid().ToString('N') + ".json")
@{ operation = 'multiply'; left = 6; right = 7 } | ConvertTo-Json -Compress | Set-Content -LiteralPath $argsFile -Encoding UTF8
uv run --locked --offline leangraph-ai tools execute calculate --arguments-file "$argsFile" --workspace "$cli" --json
```

The CLI reads at most 8 KiB of UTF-8 JSON input, accepts a PowerShell UTF-8 BOM, rejects duplicate keys for argument objects, and delegates full tool validation to the SDK. Only `calculate`, `list_documents`, `ask_documents` and supported built-in agent tasks are available; no shell/tool injection, arbitrary handlers or arbitrary executable/dataset paths are exposed. `evaluate transfer` uses existing public repository fixtures; other suites require their exact public fixture documents and the repository resources. An installed package without those resources returns a controlled evaluation-unavailable error. See [SDK guide](project_13_sdk.md) for remaining bounds.

## Output and exit codes

Human output is the default: answer/status/reason, citation metadata and route counters; retrieved source passages are omitted by default for ask/search. Other human operations return concise structured metadata, with raw page/chunk/embedding data only where explicitly requested. Actual answers, graph metadata, tool/agent results and saved reports can contain document-derived facts. Terminal control characters in answer/metadata are escaped. `--json` explicitly returns the full SDK data, including evidence, so treat captured output as potentially private. No JSON output is automatically stored by the CLI. Shell history, terminal logs, redirected files and explicit saved history are under the operator's control.

Successful operations emit one JSON object on stdout when `--json` is supplied:

```json
{"ok":true,"command":"tools calculate","result":{"name":"calculate","status":"ok","output":{"value":42},"elapsed_ms":0.1,"error":"","output_json":"{\"value\":42}"}}
```

The latency in this example is illustrative. `result` is the public SDK's `to_dict()` (or a list/scalar result) without inventing answer fields. Aliases report the canonical command. `ok` indicates command execution, not factual correctness. A valid unresolved/conflicting/ambiguous answer has exit 0, `ok:true`, and the actual result status. A tool/agent returning a rejected/non-completed structured result has exit 6, `ok:false` and its result on stdout; exceptions have no stdout result, and a sanitized error object is emitted on stderr. Runtime diagnostics can precede that error on stderr. Read stdout separately; do **not** combine streams (`2>&1`) when parsing JSON. Help/version/banner are text, not JSON results. The process redirects Python and native stdout during execution (and the Windows standard output handle); a Windows child with unavailable inherited diagnostic handles may omit logs. OS-native diagnostic isolation and actual installed Windows launcher behavior are checked by the target-machine tests. Third-party logs may contain local paths; do not assume they are sanitized.

| Exit | Meaning |
|---:|---|
| 0 | Completed operation, including valid abstention |
| 2 | Invalid command/input or missing explicit confirmation |
| 3 | Workspace ownership/session/revision or other conflict |
| 4 | Missing workspace, document/source/report or file |
| 5 | Local resource/model/worker/timeout/evaluation-resource failure |
| 6 | Unexpected operation failure or returned tool/agent rejection |
| 7 | Explicit source digest verification mismatch after SDK read |
| 130 | Interrupted operation; inspect state before retrying |

A mutation may already have been committed when an output/cleanup failure occurs. Do not blindly retry; inspect manifest state and preserve the existing ownership/rollback rules. CLI JSON errors have fixed public messages (no raw parser inputs or SDK exception tracebacks), for example `{"ok":false,"error":{"code":"workspace_in_use","message":"Workspace already in use. Close the other owner or use a separate workspace."}}`. No successful result is emitted until the SDK context manager exits normally.

## Verification

```powershell
uv run --locked --offline python -m pytest tests/test_project13_batch3.py -q
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Test-Project12.ps1 -RealEngine -Browser
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Test-Project13CLI.ps1
```

Stop the original application before running these tests to avoid resource contention. The new CLI suite tests dispatch of the public SDK methods, strict flags, exit codes, explicit mutations, missing workspaces, private error handling, typed serialization, no-argument compatibility, actual subprocess/empty-workspace behavior, native/stdout reservation, source digest verification, ownership exclusion, calculator, agents, registration and package-only execution. Two cases run only with `RUN_LEANGRAPH_REAL_APP=1`: real Iris CLI ingestion/retrieval/SDK parity and real transfer evaluation/report roundtrip. They require existing model cache and public fixtures. The supplied PowerShell smoke script uses new external isolated workspaces, checks each command's exit code and exactly one stdout JSON line, verifies cited source hashes and prints a summary without retrieved PDF passages. It retains those workspaces for inspection. Use `-EmptyOnly` to omit real PDF ingestion.

Target expectation if every case passes: 117 new CLI test cases, giving 1,969 Python tests, 7 frontend tests and 1 browser integration test = 1,977 automated tests (not including the smoke script). The default new-file run expects 115 passed and two intentionally skipped; the full real-engine run should enable both. The build environment's selected regression uses Linux/Python 3.13 and an import-only ChromaDB substitute where needed; it cannot certify Windows native handle behavior, real-model retrieval or an installed wheel. See the distribution README for exact executed counts. The Batch 3 baseline was tested through independent installed-wheel workflows. Batch 4 adds repeatable wheel/sdist verification and three-interface parity; final target-machine results are pending. Project 14 handles public packaging/distribution. No changes are made to the intelligence research backlog or accuracy claims.

## Installed CLI verification (Batch 4)

See the [distribution guide](project_13_distribution.md) for a clean installation outside the checkout, model-cache provisioning and `scripts/Test-Project13Distribution.ps1 -RealEngine`. The verifier checks the actual installed entry point, module help, JSON stdout, empty-workspace lifecycle and the standalone SDK example in both wheel and sdist environments. The full regression suite enables the new real HTTP/SDK/CLI parity case. Neither the package nor the verifier includes or downloads generative models.
