# Project 13 Batch 4 — Distribution verification and developer onboarding

LeanGraphAI 0.1.0 is an experimental, local-first Python framework. This guide describes the implemented distribution verification workflow; it does not certify that a particular build passed until `verification.json` and the target-machine regression output are reviewed. Project 14 owns public release decisions and publishing.

## Supported environment and assets

- Python `>=3.12,<3.13`; the recorded Windows tests used CPython 3.12.16 (x86-64) and uv 0.13.13.
- Wheel filename `leangraph_ai-0.1.0-py3-none-any.whl` describes the package's pure-Python code, not the platform support of all native dependencies. Windows is the tested platform; other platforms need independent verification.
- Use the repository's `uv.lock` to constrain runtime dependencies. The wheel does not contain dependencies or model weights. A fresh install may need internet access and substantial disk space for PyTorch, ChromaDB and their dependencies.
- The default embedding model is `sentence-transformers/all-MiniLM-L6-v2` (CPU, 384 dimensions, two threads). Model weights are separately provisioned, not bundled. Runtime loading is local-only.
- The resource guard uses a minimum 3 GiB available system RAM and a maximum utilization threshold of 80% (at or above the threshold is rejected). Real indexing/generation may require more headroom. Do not bypass these limits to force a test to pass.
- Ollama and registered local models are optional for explicit generative requests. No local generative LLM is needed for the core deterministic Iris tests. CPU-only PyTorch can coexist with GPU-backed Ollama.

## Build and verify both distributions

Run from the original repository on the target Windows machine with the existing locked environment, cached MiniLM, and original app stopped. No other process should own the test workspaces. The verifier does not install into the development environment or modify Git.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Test-Project13Distribution.ps1 -RealEngine
```

By default, uv dependency/build resolution is offline. If a required package or build backend is not cached, inspect the failure report, then explicitly permit network access for package provisioning only:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Test-Project13Distribution.ps1 -RealEngine -AllowNetwork
```

Omit `-RealEngine` only for the package-only smoke check. That run reports `package_only_passed`, not complete distribution acceptance. No automatic model downloads are authorized in either mode; child processes have Hugging Face and Transformers offline flags set. `-TransferRoot` optionally selects a different external output parent.

The script creates a unique external `Project13_Distribution_*` directory in `LeanGraphAI_CONTEXT_TRANSFER`, including:

- `dist/`: exactly one wheel and one sdist (plus any uv-generated ignore file).
- `locked-runtime.txt`: runtime dependency constraints exported with `uv export --locked --offline --no-dev --no-emit-project --no-hashes`. These constrain versions; they are not a hash-locked offline wheelhouse. Build backend is separately constrained to `uv_build==0.13.13`.
- `SHA256SUMS.txt`: hashes of both distribution archives.
- `wheel/venv` and `sdist/venv`: independent, non-editable installations. Each starts without LeanGraphAI; sdist is installed from the actual tarball rather than from the sibling wheel. uv may use its existing dependency/build cache.
- `verification.json`: command outcomes, exact input hashes, artifact inventory, package-file hashes, dependency constraints, installed-package provenance and checks. Separate numbered stdout/stderr logs include tool diagnostics. Failure and timeout are recorded; inspect retained environments before retrying. Do not upload private local logs without review.
- Copies of the existing public synthetic Iris fixture PDFs and SDK example; these are external test inputs, not packaged resources.

Archive checks verify metadata, Python bounds, runtime dependency declarations, entry point, exact package source inventory, safe regular-file members, wheel `RECORD` SHA-256/size records, and source bytes (text line-ending normalization only). The allowlist intentionally rejects unrelated application, evaluation, private corpus, model and database files. Future legitimate package data or licensing files require a reviewed update to the allowlist.

Both environments verify dependency compatibility (`uv pip check`), installed version and `direct_url.json` provenance, package hashes, isolated imports from `site-packages`, lightweight public imports, generated CLI entry point, module invocation, doctor, empty-corpus abstention, calculator 42, deterministic agent 84, empty history, ownership release and the standalone SDK example. `-RealEngine` additionally runs the real Iris SDK smoke for both installs and a controlled missing-model-cache rejection in the wheel environment using separate empty cache paths. The latter checks a typed `model_unavailable` error and an unchanged workspace, not a packet-level network audit. The original model cache is never moved or deleted.

A passing real report must have `status: passed`, both `installations.wheel.status` and `installations.sdist.status` equal to `passed`, both `real_iris` true, and `installations.wheel.missing_cache` true. `doctor` alone does not prove model availability or provider health. A blocked real run is not a pass.

## Install locally as an independent consumer

Example PowerShell from a **new external consumer directory**, after copying the verified wheel and its constraints file there. Use an already provisioned Python 3.12; do not replace system Python. The distribution name is `leangraph-ai`, the import is `leangraph_ai`, and the executable is `leangraph-ai`.

```powershell
uv venv --python 3.12.16 --no-python-downloads .venv
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
uv pip install --python "$python" --no-python-downloads --constraint .\locked-runtime.txt .\leangraph_ai-0.1.0-py3-none-any.whl
uv pip check --python "$python"
& "$python" -I -c "import leangraph_ai; print(leangraph_ai.__file__); print(leangraph_ai.__version__)"
```

For the sdist, use a different new virtual environment and replace the final installation argument with `.\leangraph_ai-0.1.0.tar.gz`; supply `--build-constraints .\build-constraints.txt` copied from the verifier output. Add `--offline` only when all required dependency/build artifacts are already cached. The verifier automates both paths. No public PyPI availability is asserted.

### Explicit one-time embedding provisioning (online)

Run only when a normal local-only load fails because the model is not cached. This is a deliberate external download of public model files; do not send private documents to a model hub. Use the same user/cache environment for subsequent runtime execution.

```powershell
& "$python" -I -c "from sentence_transformers import SentenceTransformer; m=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu',local_files_only=False,trust_remote_code=False); print(m.get_embedding_dimension())"
```

Verify local-only execution separately:

```powershell
& "$python" -I -c "from sentence_transformers import SentenceTransformer; m=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu',local_files_only=True,trust_remote_code=False); print(m.encode(['local smoke'],normalize_embeddings=True).shape)"
```

Expected shape `(1, 384)`. The model revision is not bundled or immutable-pinned by the distribution; record the resolved cache revision for controlled research. Cache symlink warnings on Windows may increase disk use but do not inherently prevent loading. The previously observed `embeddings.position_ids UNEXPECTED` message was nonfatal in successful consumer tests; actual smoke outcomes remain authoritative.

### Installed CLI quick start

```powershell
$cli = Join-Path (Get-Location) '.venv\Scripts\leangraph-ai.exe'
$workspace = Join-Path (Get-Location) 'new_workspace'
& "$cli" --version
& "$cli" doctor --json
& "$cli" init --workspace "$workspace" --json
& "$cli" tools calculate multiply 6 7 --workspace "$workspace" --json
& "$cli" ask 'Who is the project owner?' --workspace "$workspace" --json
```

With an empty workspace the last question is unresolved, not an application error. Index a text-based PDF with `ingest <path>` when the model is cached. Source reads use the engine `document_id` and `content_hash` returned in citations, not the shorter manifest ID. See [CLI contracts](project_13_cli.md).

### Installed SDK and consumer application

Save the following as a Python file in the consumer project and run with the installed interpreter. Do not paste Python statements directly into PowerShell. Use a fresh workspace, and never share ownership of an active workspace between two SDK/CLI/HTTP processes.

```python
from multiprocessing import freeze_support
from pathlib import Path
from leangraph_ai import LeanGraphAI, SDKError


def main():
    root = Path(__file__).resolve().parent / 'sdk_workspace'
    try:
        with LeanGraphAI(root) as sdk:
            # For a fresh real-PDF example: sdk.ingest(Path('your.pdf'))
            answer = sdk.ask('Who is the project owner?', allow_generation=False,
                             save_history=False)
            print(answer.to_dict())
            print(sdk.execute_tool('calculate', {
                'operation': 'multiply', 'left': 6, 'right': 7,
            }).output)
            for cite in answer.citations:
                source_bytes = sdk.read_source(cite.document_id, cite.content_hash)
                # Use the verified source bytes locally; do not log private text.
                print(cite.filename, len(source_bytes))
    except SDKError as exc:
        print(exc.code, str(exc))
        raise SystemExit(1)


if __name__ == '__main__':
    freeze_support()
    main()
```

A synchronous single-user local application may maintain one SDK instance for its lifespan, serialize operations through that instance and close it at shutdown. For a browser adapter, bind only to loopback, enforce host/origin and request-size limits, escape rendered source text, and expose generation only with explicit consent. Do not return raw private errors or persist history by default. The original HTTP application/frontend and independent Studio prototype are not part of the installed Python wheel. Repository-only evaluation suites intentionally return `evaluation_unavailable` when fixtures are absent. Do not expose the SDK or local web application on a public network; production security is not established.

## Troubleshooting

| Symptom | Action |
|---|---|
| Python 3.11 or 3.13 rejected | Use a separate Python 3.12 environment; keep existing Python installations. |
| Offline resolution missing a package | Keep the lock; run verifier with `-AllowNetwork` or provision the missing dependency cache explicitly. |
| `model_unavailable` | Provision MiniLM explicitly; verify local-only encoding under the same account/cache. For LLMs, check Ollama inventory/health and registration. |
| `resource_limit` | Check free RAM and utilization; close unrelated applications and unload unused models. Do not adjust guard thresholds for acceptance. |
| `workspace_in_use` | Gracefully close the current owner, or choose another workspace. Do not delete the lock file to bypass ownership. |
| Unresolved or conflict | Read the `status`, `reason`, retrieved evidence and accepted citations. Relevant evidence may exist even when extraction or validation cannot accept it. |
| CLI JSON parse failure | Capture stdout separately from stderr; progress logs are not the JSON envelope. |
| sdist build fails | Check build-backend cache and exact build constraint; do not silently substitute the tested sibling wheel. |

## Final regression and closure gates

```powershell
uv run --locked --offline python -m pytest tests/test_project13_distribution.py tests/test_project13_batch4.py -q
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Test-Project13Distribution.ps1 -RealEngine -AllowNetwork
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Test-Project12.ps1 -RealEngine -Browser
```

The targeted default test run includes the archive checks and model-free three-interface contracts; its one opt-in real parity test is skipped unless `RUN_LEANGRAPH_REAL_APP=1`. The final regression command enables it. Existing Batch 1–3 tests retain the more detailed lifecycle, failed candidate publication, source integrity, resource-error mapping, Windows spawn, evaluation and CLI transport coverage. The new parity tests use separate workspaces and compare semantic results rather than UUIDs/timestamps/latency.

Record exact output, test counts, failures, skips, artifact hashes and Git diff in a closure report before marking Project 13 complete. Existing [consumer evidence and limitations](project_13_consumer_findings.md) are a separate baseline record, not a substitute for this run. Public publication requires a separate release gate (license/metadata decision, registry identity and availability, authenticated publishing and clean-install verification). Do not publish before those gates are reviewed.
