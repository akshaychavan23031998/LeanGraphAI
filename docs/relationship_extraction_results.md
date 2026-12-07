# Deterministic Relationship Extraction — Verified Results

## Development Phase

Phase 8.4.4 — Deterministic Relationship Extraction

Verification date: December 7, 2026

## Automated Tests

| Test Suite | Result |
|---|---:|
| Previous regression tests | 659 |
| New relationship extraction tests | 31 |
| Complete regression suite | 690 passed |
| Regression failures | 0 |
| New test execution duration | 3.34 seconds |
| Full regression duration | 20.41 seconds |

## Automatic Extraction Experiment

The experiment processed five synthetic sentences.

| Metric | Result |
|---|---:|
| Entity mentions | 10 |
| Unique entity names | 6 |
| Expected relationships | 5 |
| Extracted relationships | 4 |
| Missed relationships | 1 |
| End-to-end latency | 1.7596 ms |
| Embedding calls | 0 |
| Generation tokens | 0 |
| Source validation | PASS |

## Extracted Relationships

| Subject | Predicate | Object |
|---|---|---|
| Cedar Search | owned_by | Mira Rao |
| Cedar Search | contains | RAG Pipeline |
| RAG Pipeline | uses | cedar_manuals |
| Cedar-Mini | maintained_by | Dev Sen |

## Extracted Knowledge Graph

```mermaid
graph TD
    A[Cedar Search] -->|owned_by| B[Mira Rao]
    A -->|contains| C[RAG Pipeline]
    C -->|uses| D[cedar_manuals]
    E[Cedar-Mini] -->|maintained_by| F[Dev Sen]
    D -.->|missed: uses| E
```

The dotted relationship was expected but was not
extracted by the current implementation.

These are source-validated relationship candidates,
not yet persisted graph records.

## Accuracy Benchmark

The evaluation used ten labeled synthetic cases.

| Metric | Result |
|---|---:|
| Evaluation cases | 10 |
| True positives | 5 |
| False positives | 0 |
| False negatives | 2 |
| Precision | 100.00% |
| Recall | 71.43% |
| F1 score | 83.33% |

## Case-Level Results

| Case | TP | FP | FN |
|---|---:|---:|---:|
| 1 | 1 | 0 | 0 |
| 2 | 1 | 0 | 0 |
| 3 | 1 | 0 | 0 |
| 4 | 1 | 0 | 0 |
| 5 | 1 | 0 | 0 |
| 6 | 0 | 0 | 0 |
| 7 | 0 | 0 | 0 |
| 8 | 0 | 0 | 0 |
| 9 | 0 | 0 | 1 |
| 10 | 0 | 0 | 1 |

## Missed Relationships

### Subject Modifier

Source:

The cedar_manuals collection uses Cedar-Mini.

Expected:

cedar_manuals --[uses]--> Cedar-Mini

The current binary grammar does not support
this subject type modifier.

### Predicate Variation

Source:

The RAG Pipeline relies on Cedar-Mini.

Expected:

RAG Pipeline --[depends_on]--> Cedar-Mini

The current predicate rules do not support
the expression "relies on".

Both limitations should be addressed before
the final six-PDF evaluation.

## Performance Benchmark

| Metric | Result |
|---|---:|
| Timed extraction requests | 1000 |
| Median latency | 0.3435 ms |
| P95 latency | 0.8091 ms |

The implementation requires no embedding
or generative language model inference.

## Entity and Relationship Comparison

| Metric | Entity | Relationship |
|---|---:|---:|
| Precision | 100.00% | 100.00% |
| Recall | 76.92% | 71.43% |
| F1 score | 86.96% | 83.33% |
| Median latency (ms) | 0.1258 | 0.3435 |
| P95 latency (ms) | 0.2805 | 0.8091 |

The two benchmarks use separate synthetic
evaluation datasets and measure different tasks.

## Limitations

- Small synthetic evaluation dataset.
- Limited English-language grammar.
- No general semantic entailment validation.
- No cross-sentence coreference resolution.
- No coordinated relationship extraction.
- Subject modifiers remain partially unsupported.
- Predicate vocabulary remains limited.
- Confidence scores are not calibrated.
- Peak memory consumption was not measured.
- Real PDF extraction accuracy remains unverified.
- Graph ingestion is not yet implemented.
- Corpus synchronization is not yet implemented.

## Conclusion

Deterministic relationship extraction is
operational within the tested development scope.

All 690 regression tests passed.

The next phase introduces source-validated
PDF-to-graph ingestion using existing document
processing and graph storage interfaces.
