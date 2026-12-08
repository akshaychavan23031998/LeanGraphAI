# Project 12 — Verification record

## Current checkpoint (8 December 2026)

Implementation commit `90b571c6b7412e0d4b2ac18c96be7a8118b84da9`, tag `checkpoint/phase-12.32-batch-4`. All 11 intended implementation files were committed; the local and remote main branch matched and the working tree was clean following the push.

### Actual target-machine execution

| Check | Observed result |
|---|---|
| Baseline installer verification | 328 baseline files; 11 approved replacement/new files |
| Installed verification before commit | 331 source files |
| New Batch 4 tests | 114 passed in 3.77 s (included in full suite) |
| Full Python tests | 1,709 passed in 112.77 s; one warning |
| Production TypeScript/Vite build | Passed (1.65 s build reported) |
| Frontend Vitest | 7 passed |
| Playwright real-engine browser test | 1 passed (26.3 s total) |
| Total unique tests in requested full suite | 1,717 passed; zero failures |
| Offline context and proof replay | Completed, no model calls |
| Horizon live benchmark | Valid, complete, 30 questions |
| Lantern live benchmark | Valid, complete, 40 questions |
| Original app restoration | Startup successful on loopback port 8000 |

The browser test exercised upload, answer, source, tools, agent, graph and remove. The Python suite was executed with `-RealEngine`; the browser runner uses an isolated backend. The earlier 114-test targeted run is not added again to the 1,717 total. The Starlette/httpx deprecation warning and MiniLM unexpected `embeddings.position_ids` load notice did not fail these runs. No dependency changes are justified by those notices alone.

### Re-run application checks

Stop the local backend before browser tests, then run from the repository root:

```powershell
uv run --locked --offline python -m pytest tests/test_phase12_32_batch4a.py tests/test_phase12_32_batch4.py -q --tb=short
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/Test-Project12.ps1 -RealEngine -Browser
```

Frontend lint is a separate check (`npm.cmd run lint` from `apps/frontend`); no final lint result was supplied. Do not infer lint success from build or Vitest. The benchmark methodology and historical runner checkpoint restrictions are in [research](project_12_research.md).

## Historical implementation verification (preserved)

The following original record predates Batch 4 and is retained for traceability. Its candidate status and pending checks are historical, not current release status.


Base: foundation archive for commit `912b96b1cf964ba36ce66f5c3e04bc3fd54d02f9`.

## Checks actually executed in implementation environment

- Inspected the supplied foundation archive and source APIs.
- `PYTHONPATH=src:. python -m pytest tests/test_project12_app.py tests/test_project12_real_app.py -q --disable-warnings`: **20 passed, 2 skipped in 1.92s**.
- The contract suite uses a fake corpus worker for document publication, failure recovery, filename validation, request guards, persistence, history and telemetry. It also uses a real spawned empty worker for IPC, actual calculator execution, strict tool JSON rejection and actual dependent arithmetic agent execution.
- Two real-document tests skipped by explicit environment gate: cached MiniLM/Chroma/GraphRAG lifecycle and Iris evaluation.
- Python compileall: successful for new backend and tests.
- TypeScript syntax transpilation (available TypeScript 5.8.3): 25 files, zero syntax diagnostics. This is not a TypeScript project type check or a frontend build.
- `node --check` for browser test launcher: successful.
- `npm ci --offline --ignore-scripts --no-audit --no-fund`: could not complete because npm cache lacks the locked dependencies (ENOTCACHED for zwitch). The user's existing Windows installation contains the correct dependencies.

Available environment: Python 3.13.5, FastAPI 0.128.2, Pydantic 2.13.5, HTTPX 0.28.1, Node 22.16.0. The foundation targets Python 3.12 and newer locked dependencies. No Chroma, transformers or sentence-transformers available here. The original 1,220 regression tests passed on the user's machine before the application changes; not rerun here.

## Required target-machine verification

Run `scripts/Test-Project12.ps1 -RealEngine -Browser` from the repo root. It runs all Python tests (including the opt-in real corpus tests), actual Vite TypeScript/build checks, Vitest unit tests and Playwright browser integration. Run `npm.cmd run lint` in `apps/frontend` separately. Verify startup and inspect the real UI after successful tests. Keep Ollama/WSL/Open WebUI stopped for the deterministic suite. Separately validate Qwen 1.5B/3B optional generation only if explicitly needed. Do not mark Project 12 complete or commit the implementation until failures have been addressed.

This is a complete initial application implementation candidate within the documented local single-user scope, not a verified release. No actual browser tests, full-stack benchmark, real Qwen validation or new accuracy improvements are claimed.
