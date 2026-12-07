# Six-PDF Graph Extraction — Baseline Results

## Phase 8.4.6

Verification date: December 7, 2026

## Automated Tests

| Metric | Result |
|---|---:|
| Previous regression tests | 738 |
| New PDF relationship tests | 21 |
| Complete regression suite | 759 passed |
| Failed tests | 0 |
| Full regression duration | 20.62 seconds |

## Synthetic Relationship Benchmark

| Metric | Before | After |
|---|---:|---:|
| True positives | 5 | 7 |
| False positives | 0 | 0 |
| False negatives | 2 | 0 |
| Precision | 100% | 100% |
| Recall | 71.43% | 100% |
| F1 | 83.33% | 100% |
| Median latency (ms) | 0.3435 | 0.3626 |
| P95 latency (ms) | 0.8091 | 0.7684 |

## Six-PDF Evaluation

| Document | Chunks | Mentions | Candidates |
|---|---:|---:|---:|
| AI Fundamentals | 5 | 14 | 0 |
| Knowledge Graphs | 5 | 26 | 7 |
| LLM Fundamentals | 4 | 24 | 2 |
| Machine Learning | 4 | 13 | 1 |
| RAG Architecture | 6 | 17 | 1 |
| Vector Databases | 5 | 11 | 0 |
| Total | 29 | 105 | 11 |

## Target Relationship Coverage

| Metric | Result |
|---|---:|
| Page-specific targets | 18 |
| Matched targets | 9 |
| Missed targets | 9 |
| Target recall | 50% |
| Additional page-triples | 0 |

The target checklist is not exhaustive.

General extraction precision and F1 cannot
be established from this evaluation.

Multiple candidates can correspond to the
same page-specific target relationship.

## Stage-Level Performance

| Stage | Duration (ms) |
|---|---:|
| First PDF processing | 10555.8712 |
| Total document processing | 10765.5591 |
| Extraction | 41.1593 |
| Ingestion including extraction | 330.0050 |
| Other ingestion overhead | 288.8457 |

Extraction and ingestion timings overlap
and should not be added as independent stages.

Cold initialization appears to dominate
document processing time.

The exact initialization bottleneck remains
unverified.

## Resource Usage

- Embedding calls: 0
- Vector queries: 0
- Generative LLM calls: 0
- Generation tokens: 0
- New dependencies: None

## Persistence Verification

- Repeated ingestion: PASS
- SQLite integrity: PASS
- Database reopening: PASS
- Chunk provenance: PASS
- Temporary snapshot cleanup: PASS

## Outstanding Issues

- Implicit subject resolution.
- Nested ownership expressions.
- Sentence and chunk boundary handling.
- Complex sentence relationship extraction.
- Entity aliases and coreference.
- Target annotation review.
- Peak memory measurement.

## Conclusion

All 759 regression tests passed.

The synthetic relationship benchmark achieved
100% precision, recall and F1.

The actual PDF corpus achieved 50% target recall.

Phase 8.4.6 remains under improvement.

These measurements are a development baseline,
not a production accuracy guarantee.
