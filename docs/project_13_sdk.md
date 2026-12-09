# Project 13 Batch 2 — Public Python SDK

Baseline: `c2104882e91aa098ba9bc58805ed255b93a3bb02`, tag `checkpoint/project-13-batch-1`.

This batch implements Phases 13.5–13.7. The actual public `LeanGraphAI` class now exists. The SDK is synchronous, local and server-independent, but uses exactly the same package-owned runtime, workspace manifest, spawned worker, validated inference and source-backed results as the existing application. Batch 2 was verified on Windows at commit `8c3dc36f4890c6d96f94970cb55bad66a04639c9` with 1,860 automated tests. Batch 3 adds a [functional CLI](project_13_cli.md) over this SDK; the no-argument `leangraph-ai` banner remains unchanged.

## Architecture

```mermaid
flowchart TD
    PY[Python caller] --> SDK[LeanGraphAI SDK]
    CLI[Batch 3 CLI adapter] --> SDK
    HTTP[FastAPI + LocalGuard] --> SES[RuntimeSession for ask and lifetime]
    HTTP --> W[Workspace for other guarded HTTP operations]
    SDK --> C[Shared input contracts + SDK result/error mapping]
    C --> SES
    SES --> W
    W --> M[SQLite manifest + content-addressed PDFs + OS lock]
    W --> P[Spawned isolated worker]
    P --> R[Existing document, RAG, graph, tools, agents and Inspector]
    P --> E[Existing repository-backed evaluator when requested]
```

All SDK workspace operations use `RuntimeSession.operation()` or its shared `ask()` method. They serialize against one worker connection. The public API never accepts a worker operation name, raw workspace object, arbitrary model provider, tool handler, executable path or evaluation dataset. The HTTP adapter remains unchanged in this batch. It retains HTTP-only host/origin/body and busy guards. SDK methods apply the same shared validation for body contracts, explicit type and size checks for non-HTTP operations, and the underlying workspace and engine checks. SDK calls do not write HTTP telemetry rows; the answer/Inspector diagnostics are available directly in the results. Opt-in saved history uses the same existing history implementation. No intelligence logic, HTTP route, dependency version, lockfile, database schema or frontend is changed.

## Run the SDK from PowerShell

Use the already provisioned Python 3.12/uv environment. No model pulls or new dependency installation are required for an empty workspace. PDF indexing needs the existing cached MiniLM model and pinned dependencies. In this repository, the existing integration-test PDFs are public synthetic fixtures.

**Run Python scripts with `uv run --locked --offline python ...`. Do not paste Python statements directly into PowerShell.** Do not start spawned workers from an interactive Python prompt on Windows. Use a script with a main guard (see below).

To test the SDK without touching the original web application's workspace, use a new external directory. In PowerShell:

```powershell
$transfer = "E:\AI-Engineering\LeanGraphAI_CONTEXT_TRANSFER"
$demo = Join-Path $transfer ("Project13_SDK_Smoke_" + [guid]::NewGuid().ToString('N'))
$pdfs = @(Get-ChildItem datasets\project11\transfer_pdfs -Filter *.pdf | ForEach-Object FullName)
if ($pdfs.Count -ne 3) { throw "Expected the three existing Iris fixture PDFs." }
uv run --locked --offline python examples\36_sdk.py --workspace "$demo" --pdf $pdfs --question "Who is the project owner?" --expect-answer "Nora Hale"
if ($LASTEXITCODE -ne 0) { throw "SDK smoke test failed." }
```

The example indexes only the explicitly supplied PDFs, prints answer/citation metadata and graph, retrieval, tool, agent and history summaries, and closes the worker. It refuses a nonempty workspace to prevent accidental changes to the normal application data. The optional expected answer turns the example into a simple smoke check. Retain the external workspace if useful; it is not part of the source commit. The expected Iris answer is historical integration-test evidence, not a newly measured result until the example is run locally.

For an empty-workspace smoke test, omit `--pdf` and `--expect-answer`; an unresolved question is expected, but calculation and the deterministic arithmetic agent must work. The example requires no FastAPI server or browser.

## Python example (save as a `.py` file)

```python
from multiprocessing import freeze_support
from pathlib import Path
from leangraph_ai import LeanGraphAI, SDKConfig, SDKError


def main():
    root = Path('my_isolated_workspace')
    try:
        with LeanGraphAI(root, config=SDKConfig(default_mode='auto')) as sdk:
            # Explicit mutation. Do not re-add an already indexed PDF.
            if not sdk.list_documents():
                sdk.ingest(Path('my_documents/report.pdf'))
            result = sdk.ask('Who owns the project?')
            print(result.status, result.answer)
            for citation in result.citations:
                print(citation.filename, citation.page_number)
            # Serialize only fields present in the actual worker response.
            print(result.to_dict())
    except SDKError as exc:
        print(exc.code, str(exc))


if __name__ == '__main__':
    freeze_support()
    main()
```

The example above requires your own actual PDF path; `examples/36_sdk.py` is the ready-to-run example using supplied paths.

## Public operations

| Method | Typed result / behavior |
|---|---|
| `LeanGraphAI(workspace, config=None)` | Explicit workspace path; acquires ownership, initializes manifest, does not start worker or load models |
| `status()` | Manifest-only `StatusResult`; no worker start |
| `list_documents()` | List of `DocumentInfo` |
| `document_snapshot()` | `DocumentResult` with current revision and complete manifest |
| `ingest(path_or_bytes, filename=None)` / `add_document` | `DocumentResult`; bytes need an explicit safe PDF filename |
| `ingest_many([paths or DocumentInput(...)])` / `add_documents` | Atomic batch `DocumentResult` |
| `replace_document(id, source, filename=None)` | New source version, same manifest ID; candidate verified before publication |
| `remove_document(id)` / `rebuild()` | `DocumentResult`; new revision on publication |
| `read_source(document_id, content_hash)` | Verified original PDF bytes for active citation; no internal path returned |
| `ask(question, mode=None, allow_generation=False, save_history=False)` | `AnswerResult`, including status, exact citations, evidence, routes, counters and available inference diagnostics |
| `chat_history()` / `clear_history()` | Explicitly load saved answers / clear them; default ask never saves history |
| `search(query, mode=None, revision=None, top_k=None, min_similarity=None)` | `SearchResult`: deterministic answer plus Inspector's independent diagnostic vector retrieval and diagnostics |
| `graph(revision=None)` | Bounded `GraphResult` projection (nodes/edges and truncation indicator); evidence not loaded in projection |
| `graph_stats()` | Exact current graph and chunk counts, not projection counts |
| `graph_item('node' or 'edge', id, revision=None)` | Detailed graph element and evidence |
| `traverse(start_id, target_id, direction='outgoing', max_hops=4, revision=None)` | Bounded shortest-path traversal, with completeness and stopping diagnostics |
| `inspect_overview`, `inspect_page`, `inspect_chunks`, `inspect_chunk`, `inspect_embedding`, `inspect_vectors` | Revision-aware, bounded existing Inspector results; no arbitrary storage reads |
| `models()` / `list_models()` | Persisted registrations, no local-provider query |
| `installed_models()` | Existing Ollama inventory query on loopback; no download |
| `register_model('name', role=..., enabled=..., priority=...)` or `register_model(ModelSpec(...))` | Registered `ModelRegistration`; no implicit generation, pulling or availability guarantee |
| `remove_model(name)` | Remaining registrations; never deletes a model from Ollama |
| `tools()` | Available built-in tool schemas |
| `execute_tool(name, arguments)` / `execute_tool_json(call)` | `ToolResult`; built-in allowlist and bounded finite JSON only |
| `run_agent(task)` / `agents(task)` | `AgentResult`; existing deterministic, bounded agent grammar, no arbitrary tools or LLM planning |
| `evaluate(suite='transfer')` | Existing repository-backed evaluation, `EvaluationResult`; supported suites transfer/development/new_questions/tools |
| `evaluation_runs()` / `evaluation_report(run_id)` | Retained run IDs / verified saved report |
| `close()` | Idempotent; context-manager exit closes; failure retains ownership for retry |

Methods are flat, intentionally small public contracts. This supersedes earlier illustrative nested interfaces such as `engine.documents.list()` or `engine.graph.stats()`. `list_documents()` uses manifest IDs; `Citation.document_id` is an engine source ID. Use the manifest ID for replace/remove and the citation ID/hash pair for `read_source`.

### Configuration and results

`SDKConfig` is a frozen Pydantic input with `default_mode='auto'`, `search_top_k=8` (1–20), `search_min_similarity=0.25` (−1 to 1). Mode is one of auto/vector/graph/hybrid. `None` for the per-call mode/search defaults selects the configured default. Generation and history are explicitly per-call strict booleans, never globally enabled by config. The package exposes `LeanGraphAI`, `SDKConfig`, `DocumentInput`, `ModelSpec`, and `SDKError` lazily at the top level. Other typed results/errors are exported from `leangraph_ai.sdk`. The historical top-level `EmbeddingResult` still describes embedding-engine output; `leangraph_ai.sdk.EmbeddingResult` describes Inspector stored-vector output.

Results are Pydantic models with typed fields, frozen field assignment and JSON-compatible copies of nested data. Additive diagnostics are retained. `result.to_dict()` or `result.model_dump_json(exclude_unset=True)` preserves the fields that were actually returned. Do not mistake empty/default counters in an absent diagnostic field for measured work. For `SearchResult`, `retrieval` is `None` for an empty corpus; the nested `answer` is a separate deterministic Inspector answer, not a generation request. `top_k` controls the independent diagnostic search, not the answer engine. Graph projections omit evidence (`evidence is None`); detail calls load it. Use `workspace_revision` and optional `revision=` to guard multi-call inspection; a mutation can change the revision between calls. Model changes don't change the document revision. Answer publication and abstention rules remain those of the intelligence engine, not the SDK serializer.

### Errors and lifecycle

SDK method failures use fixed sanitized messages and stable `SDKError.code` values (do not parse the text). The specialized classes exported by `leangraph_ai.sdk` are:

| Code | Class |
|---|---|
| invalid_input | `SDKValidationError` |
| workspace_in_use | `SDKWorkspaceInUseError` |
| session_closed | `SDKClosedError` |
| conflict | `SDKConflictError` |
| revision_conflict | `SDKRevisionConflictError` |
| not_found | `SDKNotFoundError` |
| resource_limit | `SDKResourceLimitError` |
| model_unavailable | `SDKModelUnavailableError` |
| operation_timeout | `SDKTimeoutError` |
| worker_unavailable | `SDKWorkerUnavailableError` |
| evaluation_unavailable | `SDKEvaluationUnavailableError` |
| operation_failed | `SDKOperationError` |

Pydantic's own `SDKConfig(...)` and `ModelSpec(...)` constructors may raise `ValidationError` before a SDK method is called. An unresolved/conflicting/ambiguous answer or a rejected/unsupported tool/agent result is a structured result when the underlying engine returns one, not necessarily an exception. `SDKOperationError` can also mean a result did not match the public contract after a mutation; inspect status before retrying rather than assuming rollback. Calls block and serialize within one SDK session. A second independently opened instance (including the web application) is rejected by the OS workspace lock. Never share the raw internal workspace or Pipe, and do not pickle/fork an open client. Only one workspace operation at a time is supported. Multiple independent workspaces can still contend for system RAM; preserve local resource limits and avoid simultaneous heavyweight operations.

The SDK refuses unrelated nonempty directories and redirected managed top-level paths. This is a trusted local-user interface, not a hostile filesystem sandbox or authentication boundary. Use a dedicated directory and trusted local PDFs. Existing limits are 20 documents, 25 MiB per PDF, 250 MiB workspace total, 20 PDFs/25 MiB combined per atomic batch, 16 model registrations, 1,024-character questions/tasks, bounded graph traversal/Inspector pagination, and the existing tool/agent/model budgets. PDF paths are read with a size cap; arbitrary streams are not accepted. The tool input uses primitive finite values and an 8,192-byte budget, with the existing registry validating exact argument schemas. Results can contain private evidence; do not upload or log them unintentionally. The client never automatically saves question text, generates answers, downloads models or sends data to a cloud service.

The existing evaluator is repository-dependent. It needs `examples/35_evaluation.py`, `datasets/project11`, and the applicable verified public fixtures. A package-only install without them returns `SDKEvaluationUnavailableError` before starting a worker. Do not pass arbitrary code/dataset paths. The evaluator persists its own local reports as before. A small lifecycle correction retains the dedicated evaluator handle on cleanup failure so another corpus worker or workspace owner cannot proceed unsafely. This is not a new evaluator or a change to inference logic.

## Verification and remaining work

Baseline commit 46 was verified locally with 1,752 Python, 7 frontend and 1 browser test (1,760 total). Batch 2 adds 100 collected test cases: 98 default contract/process tests and two opt-in real PDF/evaluation integration cases. At the commit 47 checkpoint, the target Windows Python 3.12.16 run passed 1,852 Python tests (all 100 new cases, including the two opt-in cases), seven frontend tests, one real browser integration test and a successful production build, totaling 1,860 automated tests. The empty SDK workspace and three-PDF Iris SDK examples passed; the Iris answer was Nora Hale with zero LLM calls and a verified cited-source hash. The original HTTP battery-capacity bounded proof also returned 72 kWh twice with zero LLM calls at revision 3. These are targeted compatibility observations, not a new full accuracy benchmark. Installed-wheel execution and fresh held-out evaluation remain unverified. The existing full regression script sets `RUN_LEANGRAPH_REAL_APP=1` via `-RealEngine`.

The Batch 3 baseline was tested through independent wheel installations; formal Batch 4 distribution verification is still required. See [distribution guide](project_13_distribution.md) and [consumer evidence](project_13_consumer_findings.md). Public release preparation remains Project 14. The existing paraphrase sensitivity was observed in the Batch 1 smoke tests: "What is the installed battery capacity?" abstained after citation rejection (one LLM call), while "What is the nominal capacity of the installed battery?" returned 72 kWh with zero LLM calls. The two exact numeric parity cases passed. Whether the paraphrase failed before relocation was not independently established. Semantic question normalization, paraphrase robustness evaluation and citation-aware generation remain intelligence research, not SDK fixes. Generation authorization is still required for the existing extended bounded-proof path even when the actual answer uses zero LLM calls.

## Installed-package verification (Batch 4)

Use the public SDK from a separate non-editable Python 3.12 installation. The [distribution guide](project_13_distribution.md) contains explicit model-cache provisioning, installed examples and the guarded wheel/sdist verifier. A missing local MiniLM cache is a controlled model-availability failure; generation and history remain opt-in. The SDK example must use a Windows main guard and `freeze_support()`. Keep one workspace owner and close it before opening the same workspace through another interface. The wheel excludes repository-only evaluation fixtures and the original web app.
