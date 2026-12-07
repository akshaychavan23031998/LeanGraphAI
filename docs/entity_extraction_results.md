# Deterministic Entity Extraction — Verified Results

## Development Phase

Phase 8.4.3 — Deterministic Entity Extraction

Verification date: December 7, 2026

## Automated Tests

| Test Suite | Result |
|---|---:|
| Sentence splitter tests | 12 passed |
| Entity extraction tests | 25 passed |
| Combined new tests | 37 passed |
| Complete regression suite | 659 passed |
| Regression failures | 0 |
| New test execution time | 3.17 seconds |
| Full regression execution time | 19.33 seconds |

## Automatic Extraction Experiment

Source text:

Mira Rao owns Cedar Search. The RAG Pipeline
uses the cedar_manuals collection and the
Cedar-Mini embedding model.

| Entity | Type | Source Span | Confidence |
|---|---|---|---:|
| Mira Rao | person | 0:8 | 0.85 |
| Cedar Search | project | 14:26 | 1.00 |
| RAG Pipeline | component | 32:44 | 0.80 |
| cedar_manuals | collection | 54:67 | 0.90 |
| Cedar-Mini | model | 87:97 | 0.85 |

Confidence values are heuristic scores,
not calibrated probabilities.

| Metric | Result |
|---|---:|
| Extracted entities | 5 |
| Extracted relationships | 0 |
| End-to-end latency | 1.7293 ms |
| Source validation | PASS |

## Extraction Accuracy Benchmark

The benchmark evaluated ten labeled synthetic cases.

| Metric | Result |
|---|---:|
| Evaluation cases | 10 |
| True positives | 10 |
| False positives | 0 |
| False negatives | 3 |
| Precision | 100.00% |
| Recall | 76.92% |
| F1 score | 86.96% |

### Case-Level Results

| Case | TP | FP | FN |
|---|---:|---:|---:|
| 1 | 2 | 0 | 0 |
| 2 | 2 | 0 | 0 |
| 3 | 1 | 0 | 0 |
| 4 | 1 | 0 | 0 |
| 5 | 0 | 0 | 0 |
| 6 | 0 | 0 | 1 |
| 7 | 0 | 0 | 2 |
| 8 | 1 | 0 | 0 |
| 9 | 2 | 0 | 0 |
| 10 | 1 | 0 | 0 |

### Missed Entities

| Entity | Expected Type |
|---|---|
| OpenAI | organization |
| Bob Jones | person |
| Paris | location |

The conservative rules did not recognize these
entities in their tested contexts.

## Performance Benchmark

| Metric | Result |
|---|---:|
| Timed extraction requests | 1000 |
| Median latency | 0.1258 ms |
| P95 latency | 0.2805 ms |
| Model calls | 0 |
| Generation tokens | 0 |

## Extraction Pipeline

```mermaid
flowchart TD
    A[Document Chunk] --> B[Sentence Splitter]
    B --> C[Contextual Rules]
    B --> D[Custom Vocabulary]
    C --> E[Entity Candidates]
    D --> E
    E --> F[Overlap Resolution]
    F --> G[Source Span Validation]
    G --> H[Extraction Result]
```

## Limitations

- Evaluation uses a small synthetic dataset.
- Precision and recall do not represent general NER accuracy.
- Rule-based confidence scores are not calibrated.
- Unfamiliar entities may be missed.
- English-language contextual rules have limited coverage.
- Real PDF extraction accuracy is not yet measured.
- Relationship extraction is not implemented in this phase.
- Entity resolution is not implemented in this phase.
- Peak memory consumption was not measured.
- Production-scale throughput remains unverified.

## Conclusion

Deterministic entity extraction is operational
within the tested development scope.

All 659 regression tests passed.

The next phase introduces deterministic
relationship extraction from source-validated
entity mentions.
