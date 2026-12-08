# Project 12.25–12.30 — Indexing and retrieval inspector

> Historical implementation record. The final Batch 4 Windows application suite has since passed 1,717 automated tests. See [current verification](project_12_verification.md) and [adaptive inference](adaptive_inference.md). The Inspector remains deterministic; its independent diagnostic retrieval is not identical to generation-time retrieval. The earlier test counts and overlay instructions below refer to the original Inspector checkpoint, not the current release installation.

This update is based on the exact `LeanGraphAI_source_phase_12_24.zip` snapshot (321 entries, archive integrity verified). The user's pre-update Windows regression run reported 1,415 passed, including the two opt-in real application tests. This is the baseline, not evidence that the new Inspector passes the complete suite.

## What's implemented

| Phase | Implementation |
| --- | --- |
| 12.25 | Revision-aware local Inspector endpoints, dedicated worker dispatch, bounded record access, existing host/origin guards |
| 12.26 | Source PDF pages, exact extracted text slices, paginated chunks, token count, source offsets, overlap in characters, configured token overlap, source viewer |
| 12.27 | Actual Chroma vector records, metadata, model, dimensions, full embedding on demand, L2 norm, float32 payload size, graph summary |
| 12.28 | Answer route, graph paths and literal proof, answer-time vector retrieval, independent diagnostic query, exact source citations and similarity |
| 12.29 | Captured candidate threshold/top-k dispositions, reranking components, factual extraction, validation, abstention and citation membership; separate per-passage checks |
| 12.30 | New unit/API and real integration tests, expanded browser test, actual application-profile fallback A/B benchmark using existing evaluator |

## Architecture

```mermaid
flowchart TD
    UI[Inspector page] --> API[FastAPI local guard]
    API --> WS[Workspace revision and worker]
    WS --> W[Isolated Runtime]
    W --> I[Inspector]
    I --> PDF[Hash-verified PDF loader]
    I --> C[Active source chunk catalog]
    I --> V[Published Chroma records]
    I --> G[Graph projection]
    I --> A[HybridEngine answer]
    A --> CAP[Ephemeral retrieval and pipeline capture]
    I --> D[Independent diagnostic search after answer]
    CAP --> UI
    D --> UI
```

Existing `Workspace.call` and the request-wide `LocalGuard` serialize access. `main.py` checks the expected manifest revision before and after dispatch. No changes to workspace publication, storage schema, dependency locks or model selection are needed. The existing graph page remains the detailed source/evidence viewer.

## API contract

Prefix: `/api/v1/inspector`. Requests are local-only. Except overview, every endpoint requires a revision, obtained from overview. A stale revision returns 409; unknown records return 404; out-of-range pagination/invalid inputs return 422. Source page/chunk IDs are different from app document IDs: document endpoints use the app manifest ID, chunk endpoints use the actual chunk ID. No arbitrary path parameter is accepted.

| Method | Endpoint | Parameters |
| --- | --- | --- |
| GET | `/overview` | Active revision, manifest metadata, index statistics/configuration |
| GET | `/documents/{doc_id}/pages/{page}` | `revision`, `offset` (0–2M), `limit` (1–32K chars) |
| GET | `/documents/{doc_id}/chunks` | `revision`, `offset` (0–10K), `limit` (1–20) |
| GET | `/chunks/{chunk_id}` | `revision` |
| GET | `/chunks/{chunk_id}/embedding` | `revision` |
| GET | `/vectors` | `revision`, `offset`, `limit` (1–20) |
| GET | `/graph` | `revision`; existing capped projection (1,000 nodes, 3,000 edges) |
| POST | `/retrieve` | JSON `question`, `revision`, `mode`, `top_k` (1–20), `min_similarity` (-1–1) |

POST requires `X-LeanGraphAI: local`, consistent with other application operations. `allow_generation` and extra keys are forbidden. All API responses use existing no-store behavior. Page offsets are Python Unicode code point offsets into the extracted PDF page, not PDF glyph coordinates or JavaScript UTF-16 positions. Blank pages are represented as empty text because the underlying loader omits them from `LoadedDocument.pages`.

## Data integrity and limitations

- Page text is re-read by the same PDF loader from the exact content-addressed file; hash and indexed chunk spans are checked. Re-reading a page currently parses the whole bounded PDF, not just one page. It does not re-embed or mutate the document manifest.
- Vector inspection uses the actual active Chroma collection and published batch IDs, checks metadata and exact text against the chunk catalog, and fetches embeddings only on request. This intentionally uses the existing Chroma provider's private collection interface in a small adapter; a future provider/API change may require adapting it. `float32_bytes` is the uncompressed numeric payload size, not on-disk index size. `embedding_revision` may be `unspecified` in the existing application index.
- Chunk overlap is measured in characters, not inferred token overlap. The configured token overlap is shown separately. Graph projection has existing limits; it is not a complete graph export.
- Retrieval inspection executes the real deterministic answer first and captures actual vector retrieval in memory, then runs a separate adjustable diagnostic search. A literal/graph answer can use zero embeddings while the independent diagnostic search uses an embedding. The diagnostic cutoff does not change the answer engine's configuration. Exact-cache hits cannot recover the raw rejected candidates from the previous search. Inspecting may warm the normal cache; this is not a cold-cache measurement.
- Pipeline events are context-local, capped at 64 per capture, candidate details capped at 100, retrieval captures at four. They are not added to persistent observability/history. Source text is returned only through local guarded APIs. Diagnostics include actual filtering, reranking and fact/validator decisions when those branches execute; per-passage fact checks are a separate analysis, not an invented causal explanation of every rejected passage. This does not trace every internal LLM prompt/context step (generation is disabled) or every graph/literal rejection. Non-cited evidence is not necessarily incorrect.
- Existing retrieval and graph answer semantics are intentionally unchanged by diagnostics. The code does not guarantee a correct answer for every paraphrase or PDF. It does not solve all limitations of the prior regex fact extractor. No general real-world accuracy claim is made.
- The first Inspector call can start a disposable worker if needed. Do not run another application instance simultaneously. A stale revision should be resolved using Refresh revision, not by bypassing the check.

## Install and verify

Stop the running backend and frontend (Ctrl+C in their terminals). Keep Ollama and Open WebUI stopped. The overlay installer checks current source hashes against the supplied baseline before copying, creates a backup of replaced source files, and does not touch `.git`, `.venv`, `node_modules`, `data`, model caches or databases. It aborts on local conflicts rather than silently overwriting them. Full source ZIP is available for review or a separate clean directory; do not replace the repository directory wholesale.

From your project root:

```powershell
uv run --locked --offline pytest tests/test_project12_inspector.py tests/test_project12_diagnostics.py -q --tb=short -rs
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/Test-Project12.ps1 -RealEngine -Browser
Push-Location apps/frontend
npm.cmd run lint
Pop-Location
```

The real lifecycle test now checks the actual 384-dimensional stored embedding, PDF/chunk exact equality, captured retrieval and no model calls. The existing browser test now includes the Inspector, PDF text, embedding display and query inspection. These tests require the locked local dependencies and cached MiniLM. Do not assume a new test count before execution. The supplied Windows baseline had 1,415 passing tests; this package adds 11 pytest cases and expands the existing real application and browser tests, so the anticipated collected total is 1,426 if all prior tests remain unchanged.

## Comparative benchmark

Use the same app ingestion and retrieval pipeline as production, without fixture-specific vocabulary. A separate spawned worker builds a disposable index using the existing PDF fixture manifest. Both arms use the same current extraction rules, graph and vector index, deterministic RAG, no semantic/exact cache, no LLM and an identical scoring dataset. The benchmark compares `auto_vector_fallback=False` versus `True`, including Vector/Graph/Hybrid/Auto routes, source validity, accuracy, abstention, evidence-page metrics, wall latency, resource counters and case-level regressions. Warmup and arm order are explicitly documented; this is not a rigorous randomised timing study. The existing Project11 benchmark uses different profiles; its results are not a matched historical baseline for the entire 12.21–12.24 upgrade.

```powershell
# Fast first benchmark: checked-in Iris fixtures
uv run --locked --offline python -m benchmarks.benchmark_project12_app --suite transfer --rounds 1
# All three RAG suites: needs the original six hash-matching Cedar PDFs
uv run --locked --offline python -m benchmarks.benchmark_project12_app --suite all --root data/uploads --rounds 1
# Optional strict quality gate: fails if any formerly passing case regresses
uv run --locked --offline python -m benchmarks.benchmark_project12_app --suite transfer --rounds 1 --fail-on-regression
```

Reports are saved to `data/evaluation/project12_app/<suite>/<run_id>/`, with separate Markdown/JSON reports for each arm and a comparison JSON. Reports contain scores and case identifiers, not raw document text. A result with wrong or missed answers can still be a legitimate measured benchmark; nonzero execution/provenance errors and unknown/nonzero model counters fail the runner. `--fail-on-regression` additionally rejects previously passing cases becoming non-passing. Do not compare exact timing across machines without controlling hardware/cache/load. No benchmark values are fabricated or included as results.

## Manual smoke test

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/Start-LeanGraphAI.ps1
```

Open `http://127.0.0.1:8000` directly. If upgrading a previously published workspace, use Documents → Rebuild indexes once if prompted by the existing identity checks. Open Indexing Inspector. Select a PDF, check extracted text, chunk offsets, and a real stored vector. Choose Retrieval and try `Who is the project owner of Project Cedar?` if the Cedar corpus is installed. Expected from the source fixture: Mira Rao, with a source citation; this must be measured, not assumed. Also test a missing finance director and a decimal threshold. Compare modes and note actual route and model counters. Stop application before running browser tests to free port 8000.

## Verification in the package creation environment

- Uploaded source archive: integrity check passed, 321 entries.
- `tests/test_project12_app.py tests/test_project12_inspector.py`: 27 passed (20 prior contract tests + 7 Inspector tests), under the container's available Python 3.13 / FastAPI environment.
- Python compilation: passed for modified backend/retrieval/RAG, benchmark and test files.
- TypeScript syntax transpilation: passed for modified TS/TSX files using available global TypeScript, not a complete type-check, lint, build or browser run.
- Not run here: full locked Python suite, 4 new diagnostics tests (Chroma dependency unavailable), real MiniLM/Chroma integration, locked Node dependency build/lint/Vitest/Playwright, actual comparative benchmark. These require your local environment. The package is an implementation candidate, not a verified production release.
