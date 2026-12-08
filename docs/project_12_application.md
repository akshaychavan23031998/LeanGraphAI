# Project 12 — Local intelligent document application

Current experimental application baseline: `90b571c6b7412e0d4b2ac18c96be7a8118b84da9` (Batch 4, 8 December 2026). The original implementation was based on `912b96b1cf964ba36ce66f5c3e04bc3fd54d02f9`.

The application has passed 1,717 automated tests on the target Windows machine. See [verification](project_12_verification.md), [adaptive inference](adaptive_inference.md), [research](project_12_research.md) and [closure](project_12_closure.md). The single-user loopback-only scope remains unchanged.

## Quick start (Windows PowerShell)

From the repository root, with the Project 12 foundation already installed:

```powershell
$env:Path += ';C:\Program Files\nodejs'
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Test-Project12.ps1 -RealEngine -Browser
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Start-LeanGraphAI.ps1 -SkipBuild
```

Open http://127.0.0.1:8000. Keep port 8000 free during tests. Ctrl+C stops the server and its worker. The `-SkipBuild` option assumes the successful verification build. Normal start builds the frontend; it does not start Ollama, WSL or other servers. For development use `Start-DevBackend.ps1` and `Start-DevFrontend.ps1` in separate terminals; the latter listens at 127.0.0.1:5173 and proxies `/api` to the backend. No new dependencies or model downloads are required beyond the committed foundation. Use `npm.cmd ci` and `uv sync --locked` only if the installed dependencies are missing. Online package retrieval is needed in that case; regular startup uses `uv run --locked --offline`.

## Architecture

```mermaid
flowchart TD
    UI[React + TypeScript + Tailwind] -->|Same-origin HTTP| API[FastAPI /api/v1]
    API --> GUARD[Loopback host and origin checks / single-operation admission]
    GUARD --> APP[Workspace service]
    APP --> MANIFEST[(Application SQLite manifest / history / telemetry)]
    APP --> PDF[(Content-addressed PDF files)]
    APP -->|Spawned worker, bounded request| WORKER[Existing LeanGraphAI APIs]
    WORKER --> DOC[DocumentEngine + IndexEngine]
    DOC --> VECTOR[(Chroma + MiniLM)]
    DOC --> GRAPH[(SQLite graph + deterministic extraction / resolution)]
    VECTOR --> HYBRID[HybridEngine + IntelligentRAGEngine]
    GRAPH --> HYBRID
    HYBRID --> TOOLS[ToolSession + AgentEngine]
    HYBRID -. Explicit opt-in .-> LLM[Local Ollama]
    WORKER --> EVAL[Project 11 evaluator / separate evaluation process]
    EVAL --> REPORTS[(Evaluation history and reports)]
```

The application imports the existing library instead of copying its algorithms. The local app directory defaults to `data/app` and is independent of previous `data/uploads`, evaluation and experimental stores. `LEANGRAPH_APP_DIR` may point to a **dedicated** directory. Do not point it at unrelated folders or expose the application over a network. Only one backend process and one trusted user are supported. The OS advisory lock rejects a second server on the same workspace. No telemetry is sent to an external service.

### Persistence and consistency

- `app.sqlite3` contains an authoritative manifest (application revision, stable application document IDs, filename/hash/size/app version, indexed page/chunk counts, source ID), model registrations, bounded optional chat history and payload-free request telemetry. This is a single workspace, not multi-tenant storage.
- `uploads/<sha256>/<filename>` contains the exact published source bytes. Plain portable filenames only. Duplicated content or case-insensitive filename conflicts are rejected. Upload is bounded to 20 PDFs, 25 MiB per file or batch, 250 MiB total. The existing engine retains its limits on pages, chunks, graph size and text. Scanned-only or encrypted files may be rejected; no OCR is performed.
- `scratch/worker-*` contains derived DocumentRegistry, IndexRegistry, Chroma, graph and cache stores. For mutation, stop the old worker; rebuild all proposed documents in a new process; verify index and graph integrity; atomically publish the manifest in SQLite. On failure discard the candidate and retain the old manifest. The previous worker is rebuilt lazily on next access. No query can observe a half-published graph/vector corpus through this application. The strategy deliberately rebuilds rather than adding a cross-store transaction to the core library. It is not a generic transactional guarantee for direct library callers. A rebuild can be slow for large corpora; restart rebuilds derived indexes from source. App document versions are distinct from the derived engine's per-snapshot version (often 1); citations are bound to the original filename, document ID, SHA-256 and span. Old citations fail closed after replacement/deletion. Rebuild explicitly if moving the workspace changes derived document IDs. Do not edit stored source files manually.
- Windows native Chroma handles are isolated inside the spawned worker; the parent joins or terminates it before cleanup. Cleanup is best effort; if antivirus locks remain, close the server before deleting abandoned `data/app/scratch/worker-*` folders. The application bounds retained scratch directories. Hard-kill recovery and Windows-specific process cleanup still require target verification.
- Chat history is off by default; opt-in stores up to 30 answers, including retrieved evidence, in SQLite (1 MiB per record). Clear it from the Assistant UI. Deleting a PDF does not clear earlier opted-in messages. SQLite deletion is logical, not forensic secure erase. Questions are independent, not conversational LLM context. No raw query/answer in the separate telemetry table; latest 500 events retained. SQLite file sizes can exceed retained logical bytes.
- Evaluation is isolated from current retrieval. Iris public fixtures are included. Cedar suites require exact public Cedar source hashes uploaded to the app workspace; the evaluator selects only those named files, copies verified bytes and uses existing Project 11 adapters. One round per UI run; the existing CLI remains available for other evaluation configurations. Evaluation history and JSON/Markdown reports are local under `data/app/evaluation`; comparisons only for comparable reports. Running evaluation stops the active corpus worker, which is rebuilt on next query.

### Model and resource policy

Default: no generative inference, no auto downloads, CPU MiniLM using the local cache, two embedding threads, one admitted API operation, exact cache on and approximate semantic cache off. Graph extraction uses general deterministic rules without the Cedar benchmark vocabulary. As a result, this application is not expected to reproduce Cedar's vocabulary-assisted development score. It preserves conservative abstention and known generalization limitations. The snapshot rebuild uses existing embedding identity (`unspecified` revision); pinned embedding identity across arbitrary model updates remains a core follow-up.

Users can register/enable/disable/remove local Ollama model names. Discovery is explicit and only at `127.0.0.1:11434`. The optional Assistant generation route uses the enabled `fast` role with lowest priority value, verifies local model metadata, rejects cloud-tagged names and uses the existing evidence validator, RAM guard, context and token limits. No model is automatically selected or pulled. Local Ollama itself is a separate trusted process; disable its cloud features/network if strict offline operation is required. Only Qwen 1.5B / 3B are intended for laptop validation; registration of other installed local models is not a guarantee of resource suitability. The balanced/reasoning roles are stored but not selected by this app's current chat route. Agent tasks use the deterministic planner only; model proposals and explicit execution approval remain available in the core but are not exposed in this UI. Actual local Qwen 1.5B and 3B generation was evaluated on the target machine; the final Batch 4 live runs used 1.5B. Other models remain unverified. See [research](project_12_research.md).

### Security scope

Loopback-only supported startup, explicit host checks against localhost/127.0.0.1/[::1] on supported ports, origin and cross-site checks, mutation header, no cross-origin API allowance, JSON/multipart body limits, single-operation admission (409 busy), strict JSON and Pydantic schemas, filename restrictions, content hash checks, bounded worker timeouts, no arbitrary shell/file/network tools, private response caching disabled. The production UI uses a restrictive local CSP and no external runtime fonts/CDN. FastAPI Swagger UI is disabled to avoid CDN fetches; OpenAPI JSON is at `/openapi.json`. API paths and evaluation inputs are fixed. This is not authenticated or public-network-ready; local programs and the local OS user are trusted. Do not use `--host 0.0.0.0`. A request can fail/timeout if resource limits are exceeded; no background job queue, multi-user authorization, streaming SSE or request cancellation. All server operations are synchronous, with visible frontend busy state.

## Pages

| Page | Actual integration |
|---|---|
| Overview | Published document/chunk/graph counts, RAM snapshot, worker state, extraction warnings |
| Documents | Atomic PDF batch upload, single replace, delete, rebuild, PDF viewing |
| Assistant | Vector/graph/hybrid/auto routes, support vs context, paths, citations, trace, optional history and generation |
| Graph | Cytoscape map, node/edge evidence, bounded shortest-path traversal (1000 node / 3000 edge visual projection) |
| Retrieval playground | Same question across four routes; exact cache may warm later routes |
| Tools | Actual registry schemas and strict JSON execution; read-only allowlisted functions |
| Agents | Deterministic task planning/execution, observations and outputs |
| Models | Local registry persistence and explicit installed-model discovery |
| Evaluation | Existing Project 11 deterministic suites, route scores, report export and regression comparison |
| Observability | Latest measured API latency and known execution counters; sampled worker RSS where available |
| Settings | Effective read-only limits and privacy notes |

UI uses locally authored reusable primitives with Tailwind, not the shadcn CLI or generated shadcn components. React Query provides server-state caching, Zustand stores ephemeral UI state, React Router uses hash navigation so the built app can be served directly from FastAPI, Cytoscape/Recharts/PDF.js are lazy-loaded. UI errors and unresolved evidence are displayed explicitly. Dependency versions/lockfiles are preserved from foundation; only scripts and config change.

## API reference

All routes below start `/api/v1`. For POST/PUT/DELETE use `X-LeanGraphAI: local`. JSON requests use `Content-Type: application/json`; upload uses multipart `file` or `files`.

| Method | Route | Input/result |
|---|---|---|
| GET | `/health`, `/settings`, `/overview` | Status / limits / resource counts |
| GET | `/documents` | App revision and manifest |
| POST | `/documents`, `/documents/batch` | `file` / multiple `files` |
| PUT | `/documents/{id}` | Replacement `file` |
| DELETE | `/documents/{id}` | Remove document |
| POST | `/documents/rebuild` | Rebuild current corpus |
| GET | `/sources/{document_id}/{sha256}` | Original PDF bytes, exact active source |
| POST | `/ask` | question, mode, allow_generation=false, save_history=false |
| POST | `/compare` | question; four deterministic routes |
| GET / DELETE | `/history` | Saved chat / clear |
| GET | `/graph` | Bounded graph projection |
| GET | `/graph/{node-or-edge}/{id}` | Evidence for graph element |
| POST | `/traverse` | start_id, target_id, direction, max_hops |
| GET | `/tools` | Actual registered schemas |
| POST | `/tools/execute`, `/tools/execute-json` | name + arguments, or raw call string |
| POST | `/agents/run` | task (supported deterministic patterns) |
| GET / PUT / DELETE | `/models` | Registrations; upsert model or `?name=...` |
| GET | `/models/installed` | Explicit Ollama discovery |
| GET | `/evaluation`, `/evaluation/{run_id}` | Report IDs / report with comparison |
| POST | `/evaluation/run` | suite: transfer, development, new_questions, tools |
| GET | `/observability` | Bounded operation telemetry |

PowerShell smoke test (with application running):

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/health'
Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/tools/execute' -Method Post -Headers @{'X-LeanGraphAI'='local'} -ContentType 'application/json' -Body '{"name":"calculate","arguments":{"operation":"multiply","left":6,"right":7}}'
```

Expected calculator output `value: 42`. An empty workspace should abstain without generation. Start with bundled Iris PDFs in `datasets/project11/transfer_pdfs` or your synthetic Cedar PDFs. On the UI, ask `Who is the project owner?` with the Iris corpus and verify the actual source; Project 11 reported this exact test as a correct answer, but it is a test expectation here, not a verified result for the new application yet.

## Verification and release gates

`tests/test_project12_app.py`: workspace/HTTP contracts with a deliberately fake worker, plus actual spawned empty-worker IPC. `tests/test_project12_real_app.py`: opt-in actual cached MiniLM/Chroma/graph integration and evaluation. `npm run test`: frontend API and evidence UI tests. `npm run test:e2e`: isolated browser/real backend and PDF integration; no existing application data used. `npm run lint`: frontend static lint check (run independently). Run all old tests as well. Browser tests require an already built frontend and free port 8000. Test scripts preserve prior settings and use a temp workspace for browser tests.

The original implementation environment lacked the exact locked dependencies; those historical limitations are recorded in [verification](project_12_verification.md). Subsequent target-machine execution passed 1,709 Python tests, seven frontend tests, one real-engine browser test and the production build. The final live benchmarks recorded 76% strict / 80% reviewed Horizon factual accuracy and 70.59% Lantern factual accuracy. These results do not establish production readiness, broad generalization, lint success, or multi-platform compatibility.

### Batch 4 intelligence behavior

Generation authorization is a request-level permission, not a command to call a model. The app's authorized Auto path can use the new bounded active-catalog proof recovery without calling Ollama. The route preserves legacy graph/literal success, scope checks, conflict/ambiguity guards, exact citations and resource limits. Passage windows preserve neighboring sentences for eligible generation paths. No persistent graph schema or extraction rewrite is part of Batch 4. Stored graph coverage can therefore differ from the relationships that can be established at question time. See [adaptive inference](adaptive_inference.md) for detailed routing and scope.
