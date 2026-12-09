# Project 13 — Framework Distribution and Integration Closure

**Project:** LeanGraphAI  
**Version:** 0.1.0  
**Closure date:** December 9, 2026  
**Release maturity:** Experimental  
**Verified baseline:** c6831f87b5e5b2b7f15a5935ab468778ad3cd974

## 1. Objective

Project 13 converts the existing LeanGraphAI intelligence engine into a reusable Python framework with a shared runtime, public SDK, functional CLI and independently installable distributions.

## 2. Implementation batches

| Batch | Scope | Status |
|---|---|---|
| 1 | Shared runtime and workspace lifecycle | Implemented and verified |
| 2 | Public Python SDK | Implemented and verified |
| 3 | Functional CLI | Implemented and verified |
| 4 | Distribution, integration and developer documentation | Implemented and verified |

All twelve planned Project 13 phases have their implementation and verification work completed. Git closure is performed separately after review.

## 3. Final regression results

Executed on Windows using Python 3.12.16 and UV 0.13.13.

| Verification | Result |
|---|---|
| Python regression | 1,991 passed |
| Frontend tests | 7 passed |
| Browser integration | 1 passed |
| Total automated tests | 1,999 passed |
| Failed tests | 0 |
| Python test duration | 476.98 seconds |
| Frontend build | Passed |
| Real-engine verification | Enabled and passed |

The Python suite emitted one Starlette TestClient deprecation warning. The browser engine emitted the previously observed MiniLM position_ids loading notice. Neither prevented successful verification.

Verification command:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Test-Project12.ps1 -RealEngine -Browser
```

## 4. Distribution verification

Verification command:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Test-Project13Distribution.ps1 -RealEngine -AllowNetwork
```

Results:

- Overall verification: passed.
- All 47 recorded commands exited successfully.
- Wheel and sdist independently installed into separate environments.
- Both installations imported the package from site-packages outside the repository.
- Both installations passed empty-workspace and real Iris PDF SDK smoke tests.
- Dependency compatibility checks passed.
- Missing model-cache behavior was verified using the wheel installation.
- Both distribution archives contained 129 regular files and matching normalized hashes for 125 Python package files.
- Repository status remained unchanged during distribution verification.

### Verified artifacts

Wheel:

- Filename: leangraph_ai-0.1.0-py3-none-any.whl
- Size: 250083 bytes
- SHA-256: 345425b1f559fbd96437e3724783acc0ec2681ff18b5306ccef728087c7b92a1

Source distribution:

- Filename: leangraph_ai-0.1.0.tar.gz
- Size: 201537 bytes
- SHA-256: 76c20254bc0848c62c1cf3677c91e94ca5b0ab7dbcb8a36e916bfcb2cd25dfab

These artifacts are Project 13 verification artifacts, not the final public release artifacts. Release metadata or licensing changes require rebuilding and revalidating the distributions.

## 5. Independent consumer verification

The framework was independently installed and exercised on a second Windows laptop without cloning the original source repository.

The consumer verified:

- Installed SDK and CLI.
- Local MiniLM embeddings.
- PDF ingestion and vector retrieval.
- Source-backed deterministic answers.
- Calculator and deterministic agent execution.
- Independent browser application integration.
- Optional local LLM invocation.
- Resource guard behavior and recovery.
- Cross-document ambiguity detection.
- Missing-information abstention.
- Workspace persistence and restart.
- Disabled chat history persistence.

The additional Atlas experiment met five of six selected acceptance criteria, including three of four factual answer questions. All three post-restart functional checks met their expected outcomes.

These are small constructed evaluations, not general framework accuracy benchmarks.

## 6. Known limitations

The following limitations remain documented engineering backlog items:

- Numerical fact extraction and entity-qualified property questions.
- Contextual generative answer validation.
- Qwen thinking-model and provider compatibility.
- Graph relationship extraction completeness.
- Entity classification and project disambiguation.
- Actionable resource-limit diagnostics.
- Repeated model initialization across separate CLI processes.

These issues were intentionally kept outside the packaging closure scope. Citation validation, resource protections and local-only defaults were not weakened to improve test outcomes.

## 7. Compatibility and verification boundaries

The complete real-engine distribution and regression acceptance was performed on Windows with Python 3.12.

The independent consumer also used Windows and Python 3.12.

Universal wheel naming does not establish full operating-system compatibility. Linux and macOS real-engine acceptance remain unverified.

The regression count measures successful automated tests, not general AI accuracy, comprehensive security coverage or production readiness.

## 8. Documentation

See:

- project_13_distribution.md
- project_13_sdk.md
- project_13_cli.md
- project_13_consumer_findings.md

## 9. Closure decision

Project 13's scoped framework distribution and integration requirements have passed verification.

LeanGraphAI is ready to proceed to Project 14 as an experimental framework, subject to public release licensing, metadata, dependency and security review, publication authentication and final artifact verification.

Public PyPI publication is not part of Project 13 closure.