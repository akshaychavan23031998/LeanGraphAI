# PDF relationship coverage diagnostics and conservative improvements

## Verified baseline (December 7, 2026)

Commit `bc7e3ee`: 16 diagnostic tests passed in 2.96 s; full suite 775 passed in 20.68 s.
The six-PDF diagnostic returned 9 CHUNK_MATCH and 9 PAGE_RELATIONSHIP_MISSING.
No PAGE_ONLY_MATCH was observed. Tokenizer initialization: 10237.8298 ms.
No graph writes or model inference occurred. Changing the vector chunking strategy is not justified by this experiment.

## Confirmed causes

| Cause | Targets |
|---|---:|
| Structured fixture heading joined to clause | 2 |
| Implicit ownership | 2 |
| Coreference / implicit subject | 3 |
| Trailing document reference | 1 |
| Nested collection ownership plus heading | 1 |

The categories identify the principal blocker, not mutually independent causes.

## Changes in phase 8.4.6.3

- Split exact structured `PROJECT <UPPERCASE NAME> | FICTIONAL TEST FIXTURE` metadata lines into independent spans. No source characters or offsets are rewritten; headings are retained as spans. This is not general layout detection.
- Accept a narrowly formatted `described in <Title Case Reference>` suffix. This is a heuristic, not document-title verification.
- Accept explicit three-entity clauses of the form `A uses the B collection owned by C` with compatible endpoint types. Emit both `uses` and `owned_by` with the complete original clause as evidence.
- Preserve sentence-level unsafe-expression guards, exact source evidence, and candidate limits. No implicit references are resolved.
- Diagnostic reporting now recognizes emitted nested candidates before binary matching checks.

## Evaluation plan

Run all regression tests, the unchanged synthetic relationship benchmark, the six-PDF graph benchmark and the diagnostic script. Compare page-specific target recall against 9/18. A provisional target is 13/18, not a guaranteed result. Review additional page-triples (including the explicit project-to-collection use edge) against source evidence. Do not interpret the non-exhaustive target checklist as general precision or F1.

Five contextual targets remain deferred; some annotations may require correction. No claims are made about general PDF layout, semantic entailment, coreference or production accuracy. The existing embedding chunker, graph persistence and document registry are unchanged.

Runtime results pending local verification.
