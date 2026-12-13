# Changelog

## 0.1.1 — Docker distribution preparation

- Added a reproducible multi-stage Docker image for Linux/amd64 with the API, compiled web UI, SDK and CLI.
- Added persistent `/data` workspace and `/cache` model-cache volumes.
- Added explicit `LEANGRAPH_OLLAMA_URL` support for an external local Ollama service; the default remains loopback and generation remains opt-in.
- Clarified the SQLite + NumPy vector backend and current security state.
- Prepared GHCR publication metadata and current release documentation. Public publication is owned by Project 15 Prompt 3.

## 0.1.0 — First experimental release candidate

- Local PDF ingestion, semantic retrieval, bounded graph and source-backed reasoning.
- Optional local Ollama generation with validation and resource guards.
- Public Python SDK, CLI, tools and deterministic agents.
- Independent wheel and sdist verification on Windows/Python 3.12.
- Project 13 baseline: 1,999 automated tests passed. Public release artifacts must pass their own checks.
- Known limitations: numerical and contextual extraction, graph coverage, Qwen compatibility, and cross-project ambiguity. No production-readiness claim.

## Controlled release preparation

- Documented four unresolved ChromaDB 1.5.9 advisories and the trusted-local-use boundary.
- Recorded existing configuration isolation, persistence-path validation, residual uncertainty and Project 15 scope.
- No vulnerability was marked fixed and no release exception was activated.
