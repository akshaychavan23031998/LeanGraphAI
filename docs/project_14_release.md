# Project 14 — Release gates

Baseline: commit ffa7ce08882b631b276426a843d43d38aa3b2a4d. Apache-2.0 approved by maintainer, subject to third-party rights. No intelligence changes or dependency upgrades in this patch. Package is not published by installing this patch.

Root Remediation Batch 1 replaces the vulnerable ChromaDB runtime dependency with SQLite + NumPy exact local search. The four historical Chroma advisories are not patched in Chroma; they are removed from the default runtime dependency graph. Existing Chroma persistence is detected and rejected with explicit reindex guidance rather than silently overwritten. Final audit, distribution rebuild and full regression remain required.

## Local verification before committing

1. Check `uv lock --check` (do not regenerate blindly). Run `uv run --locked --offline python -m pytest tests/test_project13_distribution.py tests/test_project14_release.py -q`.
2. Review tracked files and history for secrets, private data, third-party material and required notices; review dependency/model licenses and attribution. Enable private vulnerability reporting if available. No automated check proves these are clean.
3. Export runtime requirements externally: `uv export --locked --no-dev --no-emit-project --no-hashes --format requirements-txt --output-file ../LeanGraphAI_CONTEXT_TRANSFER/release-runtime.txt`. Run `uvx --python 3.12 pip-audit --no-deps --disable-pip -r ../LeanGraphAI_CONTEXT_TRANSFER/release-runtime.txt` (network). Review failures and skipped packages; do not ignore vulnerabilities blindly. Review frontend dependencies separately with `npm audit` from apps/frontend. Review dependency license metadata (e.g. `uv pip list` and installed dist-info license files); model weights are not redistributed.
4. Run `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/Test-Project13Distribution.ps1 -RealEngine -AllowNetwork`. Check both installations and hashes. Run `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/Test-Project12.ps1 -RealEngine -Browser`. Use actual test counts, not projected counts.
5. Commit only approved changes; retain external verification reports. Check PyPI name again. No reserved name guarantee.

## Trusted Publishing

Configure GitHub repository Settings / Environments / New environment `pypi`. Restrict deployment branches to `main` only (not all branches or tags); require independent approval if available, otherwise use the explicit manual gate. Enable Actions if needed. PyPI pending publisher: project `leangraph-ai`, owner `akshaychavan23031998`, repository `LeanGraphAI`, workflow `publish.yml`, environment `pypi`.

Push reviewed release commit. Actions / Verify and publish LeanGraphAI / Run workflow on main. Paste exact full reviewed commit SHA, leave publish unchecked. Inspect build, audit, tests, artifact checks and Twine output. No upload to PyPI occurs in this mode. The workflow rebuilds on Linux using pinned build backend; local Windows tests do not certify the Linux runtime. The build uses version tags for GitHub-owned actions and a commit SHA for PyPA publish; review and pin all action refs and release tooling before enabling publication if required by policy. Audit results are platform/registry dependent and not a comprehensive security assessment.

Only after all local gates and dry-run gates pass, dispatch again with the identical reviewed commit SHA and `publish` checked. This builds and validates new artifacts and transfers only those artifacts into a separate OIDC-authorized job. Review final hashes in the run; the uploaded files are the CI-built artifacts, not the previous Windows verification binaries. No password or permanent PyPI token needed. A changed main SHA, failing build/audit/test or environment protection stops publishing. Do not bypass failures. Public uploads cannot be replaced under the same filename/version; if partial failure inspect PyPI before retrying.

## After publication

Confirm PyPI project/version and artifact hashes against the successful workflow. Fresh Python 3.12 environment: install `leangraph-ai==0.1.0` from PyPI without source checkout, verify CLI/SDK and real local PDF ingestion. Document actual results, tag `v0.1.0`, create GitHub release and close Project 14. Do not claim release or public install until verified.

## Batch C acceptance status

Gitleaks 8.30.1 maintainer logs: history and 387-file pre-Batch-C source snapshot both exit 0, no leaks detected. Rescan final source after edits. The four Chroma advisories remain under investigation; no VEX exclusion is approved. Third-party metadata review is incomplete. The raw audit still blocks publication. See model and dependency inventory documents.

## Controlled v0.1.0 release preparation

This branch prepares documentation and an independent risk-acceptance proposal for the existing RC2 implementation. It does not change runtime behavior, dependency versions, `pyproject.toml`, `uv.lock`, or the active fail-closed publishing workflow.

The raw audit for `chromadb==1.5.9` reports five entries representing four distinct unresolved advisories. No fixed versions were reported. The absence of a Chroma HTTP server lowers exposure but does not establish universal non-applicability, particularly for persisted configuration and downstream deployment. Publication requires a separate security-owner decision; this branch activates no exception. A proposed temporary acceptance expires 2027-01-10 and must be reassessed on dependency, source, supported-interface, deployment or threat-boundary change.
