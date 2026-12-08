# Project 12 implementation verification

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
