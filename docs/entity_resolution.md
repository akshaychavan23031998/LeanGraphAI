# Entity resolution — Phase 8.5.1

Read-only foundation for deciding whether a source mention refers to an existing graph identity.

## Contracts

- ResolutionRequest contains a validated extraction request, exact source mention and caller-supplied candidate nodes.
- ResolutionConfig bounds candidates to 64 by default (hard maximum 512), enables aliases, disables similarity and context by default.
- ResolutionCandidate records a candidate ID, match method and score.
- ResolutionResult validates matched, ambiguous and unresolved decisions. Only a unique exact or enabled alias match can be selected. All supplied nodes are checked for collisions, even if omitted from the provider ranking.
- BaseResolutionProvider defines a replaceable read-only resolution interface.

## Safety and limitations

Same namespace and entity type are mandatory. Source spans and IDs are revalidated using extraction schemas. Similarity/context scores are suggestions only, even when enabled. Scores are not calibrated probabilities. A unique normalized name does not prove real-world identity; candidate completeness and trusted alias provenance are caller responsibilities. Do not truncate candidate lists and then claim uniqueness. No actual matching algorithm, graph mutation, alias persistence, reference resolution, new node creation, or graph integration exists in this phase. Context support will require a separate evidence contract before selection is enabled. Existing GraphStoreError and ExtractionMetrics are reused to avoid changing existing interfaces. Model inference is disallowed at this stage. Provider metrics are self-reported, not sandbox enforcement.

## Verification

Run `uv run --offline pytest tests/test_resolution_schemas.py -v`, the full suite, and `uv run --offline python examples/24_resolution_foundation.py`. The example constructs manual decisions, not automatic resolution results. Local results pending.
