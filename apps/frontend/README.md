# LeanGraphAI web application

React + TypeScript + Vite, with local FastAPI proxy. See
[Project 12 application documentation](../../docs/project_12_application.md).

- `npm.cmd run dev` starts loopback frontend on port 5173 (backend on 8000).
- `npm.cmd run build` type-checks and builds static assets.
- `npm.cmd run test` runs the unit suite.
- `npm.cmd run test:e2e` starts an isolated backend and tests the actual app; build first and stop other servers on port 8000.
- `npm.cmd run lint` runs ESLint.

The normal application is served by FastAPI at http://127.0.0.1:8000. No cloud endpoints, external UI assets or model downloads are required for deterministic execution.


## Verified application checkpoint

Batch 4 (`90b571c`) passed the Windows production build, seven Vitest tests and one real-engine browser integration test. The complete verification script is `scripts/Test-Project12.ps1 -RealEngine -Browser` from the repository root. See [current verification](../../docs/project_12_verification.md). Optional local generation is authorized per Assistant request; it is not required for deterministic answers. Frontend lint is separate and has not been claimed as verified in the final checkpoint.
