# Project 13 Batch 1 — Shared runtime foundation

Baseline: `13724f2143af49e938396462e2890859d366bb26` (Project 12 complete).

## Scope

The workspace owner, worker supervisor, spawned inference runtime and Inspector implementation now live under `src/leangraph_ai/runtime`. The existing HTTP app remains the web adapter. There is exactly one implementation of each relocated module. The four legacy backend modules alias the corresponding package module (not a second implementation or a star import), preserving import and monkeypatch identity. The console entry point and top-level package exports remain unchanged. The public `LeanGraphAI` class and functional CLI are deferred to Batches 2 and 3.

```mermaid
flowchart TD
    HTTP[FastAPI + LocalGuard] --> S[RuntimeSession]
    SDK[Future SDK] --> S
    CLI[Future CLI via SDK] --> S
    S --> W[Workspace owner + SQLite manifest]
    W --> P[Worker supervisor + spawn/Pipe]
    P --> R[Runtime + Inspector]
    R --> E[Existing core intelligence modules]
    C[Shared Pydantic contracts] --> HTTP
    C --> S
```

## Internal boundaries

- `contracts.py`: relocated HTTP body models; exact validation and defaults retained. HTTP-specific host/origin, request size, JSON duplicate-key checks and nonblocking busy responses stay in `LocalGuard`.
- `session.py`: explicit workspace path, context manager, single-operation admission for trusted non-HTTP callers, serialized shared ask and idempotent close. Same-thread reentrancy is rejected. A shutdown failure denies further work until close can be retried. This is an internal interface; do not expose the raw `operation()` workspace to public callers.
- `workspace.py`: same manifest, file layout, limits, integrity checks and worker supervisor. Close retains the lock when stopping the child fails rather than releasing ownership prematurely.
- `worker.py`: same inference and dispatch implementation; package-owned spawn target and corrected evaluation resource lookup only.
- `inspector.py` and `inspector_benchmark.py`: preserve existing snapshot and benchmark contracts in the package.
- `resources.py`: source checkout evaluation resources remain repository-only. Installed packages without examples/datasets return a controlled missing-resource error. Full evaluation packaging is deferred.
- `errors.py`: legacy AppError status contract and internal session/ownership/resource errors.

The FastAPI lifespan constructs a session and keeps its legacy internal `app.state.workspace` reference for existing callers. HTTP ask shares the session ask implementation, including persisted model registrations, workspace revision and opt-in history. HTTP telemetry remains in the existing `tracked` adapter. Other existing HTTP endpoints continue using the workspace behind LocalGuard; they are not yet exposed as validated standalone SDK methods. Do not mix direct raw Workspace access and session operations. A second independent owner of a workspace is rejected by the original OS lock. The session must be closed explicitly or through a context manager. Windows spawn callers use a script with a main guard, not an interactive Python prompt.

## Validation and evidence

New regression cases cover alias identity, shared schemas, validation failures, import side effects, unchanged CLI output, ownership, context cleanup, reentrancy, serialized threads, shutdown failure and retry, history/ask parity using fake workers, candidate rollback, actual empty-workspace spawn, worker start failure, dead-worker recovery, cross-process locking and package-only source execution outside the checkout. No intelligence algorithms, frontend, dependency declarations, lockfile or storage schema were changed.

The 1,717 passing Project 12 tests are the historical baseline. Batch 1 must pass the local Windows full real-engine and browser regression before checkpointing. Empty-corpus real-process tests are not equivalent to real PDF/model evaluation. The package-only source execution check is not a wheel build. Source archives exclude evaluation datasets, so local real transfer evaluation is especially important after relocating the worker. Previous frozen benchmark runners that require older source hashes are not directly reusable without an updated harness.

## Future work

Batch 2 adds the supported public SDK, typed results, public errors and validated operation interfaces. Batch 3 extends `leangraph-ai` through that SDK. Batch 4 verifies installable wheels and end-to-end parity and completes developer documentation. Keep the original workspace exclusive to its web application while testing other instances against isolated workspaces. No new dependency or generation default change is planned for Batch 1.
