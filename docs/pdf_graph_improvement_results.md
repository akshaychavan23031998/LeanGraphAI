# PDF Graph Extraction — Coverage Improvement Results

## Phase

Phase 8.4.6.3 — Conservative Extraction Improvements

Verification date: December 7, 2026

## Automated Tests

| Metric | Result |
|---|---:|
| Previous regression tests | 775 |
| New improvement tests | 26 |
| New tests passed | 26 |
| Existing extraction tests passed | 105 |
| Complete regression suite | 801 passed |
| Failed tests | 0 |
| New test duration | 2.88 seconds |
| Full regression duration | 28.75 seconds |

## Synthetic Relationship Benchmark

| Metric | Result |
|---|---:|
| True positives | 7 |
| False positives | 0 |
| False negatives | 0 |
| Precision | 100% |
| Recall | 100% |
| F1 score | 100% |
| Timed requests | 1000 |
| Median latency | 0.3757 ms |
| P95 latency | 0.6308 ms |

These results apply to the synthetic benchmark only.

## Actual PDF Evaluation

| Document | Chunks | Mentions | Candidates |
|---|---:|---:|---:|
| AI Fundamentals | 5 | 14 | 0 |
| Knowledge Graphs | 5 | 26 | 9 |
| LLM Fundamentals | 4 | 24 | 2 |
| Machine Learning | 4 | 13 | 2 |
| RAG Architecture | 6 | 17 | 3 |
| Vector Databases | 5 | 11 | 0 |
| Total | 29 | 105 | 16 |

## Coverage Improvement

| Metric | Baseline | Current |
|---|---:|---:|
| Page-specific targets | 18 | 18 |
| Matched targets | 9 | 13 |
| Missed targets | 9 | 5 |
| Target recall | 50% | 72.22% |
| Additional page-triples | 0 | 1 |

Absolute recall improvement: 22.22 percentage points.

Relative recall improvement: 44.44%.

The original target checklist is not exhaustive.

General PDF extraction precision and F1 remain
unverified.

## Additional Prediction Review

Additional relationship:

Project Cedar --[uses]--> cedar_manuals

Source: rag_architecture.pdf, page 1.

Evidence:

Project Cedar uses the cedar_manuals collection
owned by Lina Bose.

Review result: Explicitly supported.

The additional prediction is not a false positive.

## Persistent Graph Statistics

| Metric | Result |
|---|---:|
| Nodes | 19 |
| Unique edges | 11 |
| Evidence records | 120 |
| Graph corpus version | 0 |

## Performance

| Stage | Duration (ms) |
|---|---:|
| First PDF processing | 12523.9043 |
| Total document processing | 12980.0829 |
| Extraction | 84.6965 |
| Ingestion including extraction | 565.3224 |
| Other ingestion overhead | 480.6259 |
| Isolated tokenizer initialization | 11347.8013 |

Extraction latency overlaps with ingestion latency.

The tokenizer initialization measurement was
obtained from a separate diagnostic run.

Tokenizer initialization remains a significant
cold-start cost.

## Diagnostics

| Classification | Count |
|---|---:|
| CHUNK_MATCH | 13 |
| PAGE_RELATIONSHIP_MISSING | 5 |
| PAGE_ONLY_MATCH | 0 |

Full-page extraction did not recover any
additional targets.

No change to embedding chunk size or overlap
is justified by these diagnostic results.

## Verification

- Repeated ingestion: PASS
- SQLite integrity: PASS
- Database reopening: PASS
- Chunk provenance: PASS
- Temporary snapshot cleanup: PASS

## Model Resource Usage

| Metric | Result |
|---|---:|
| Embedding calls | 0 |
| Vector queries | 0 |
| Generative LLM calls | 0 |
| Generation tokens | 0 |

## Remaining Limitations

- Contextual ownership resolution.
- Definite noun phrase coreference.
- Ambiguous pronoun references.
- Entity alias resolution.
- Fixture-specific heading detection.
- Incomplete target annotations.
- No held-out PDF evaluation.
- Peak memory usage remains unmeasured.
- Graph corpus synchronization remains pending.

## Engineering Decision

Preserve the conservative extraction baseline.

Do not introduce unsupported relationships merely
to improve the target recall metric.

Defer contextual entity resolution to Phase 8.5.

## Conclusion

All 801 regression tests passed.

The six-PDF corpus achieved 72.22% target recall,
with one additional explicitly supported prediction.

The deterministic extraction and graph ingestion
pipeline is operational within its tested scope.

No generative model inference is required.
