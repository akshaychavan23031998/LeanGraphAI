# Entity Resolution — Verified Results

## Phase

Phase 8.5 — Entity Resolution

Verification date: December 7, 2026

## Implementation Coverage

- 8.5.1: Resolution schemas and interfaces
- 8.5.2: Exact identity and alias matching
- 8.5.3: Similarity-based candidate matching
- 8.5.4: Context-aware reference resolution
- 8.5.5: Graph integration and conflict handling
- 8.5.6: Six-PDF evaluation

All planned subphases passed runtime verification.

## Automated Tests

| Metric | Result |
|---|---:|
| Previous regression tests | 840 |
| New tests | 57 |
| New tests passed | 57 |
| Complete regression suite | 897 |
| Failed tests | 0 |
| New test duration | 3.77 seconds |
| Full regression duration | 29.06 seconds |

## Exact and Alias Resolution

| Scenario | Result |
|---|---|
| Normalized exact match | PASS |
| Registered alias | PASS |
| Competing exact identities | Ambiguous |
| Unknown entity | Unresolved |
| Similarity-only candidate | Unresolved |

Similarity suggestions do not authorize automatic
entity selection or graph merging.

## Performance Benchmark

| Metric | Exact/alias | Exact plus lexical |
|---|---:|---:|
| Requests | 1000 | 1000 |
| Median latency (ms) | 0.0309 | 0.0355 |
| P95 latency (ms) | 0.0427 | 0.1165 |

Latency excludes candidate retrieval and request
construction.

## Six-PDF Evaluation

| Metric | Explicit | Contextual |
|---|---:|---:|
| Documents | 6 | 6 |
| Chunks | 29 | 29 |
| Entity mentions | 105 | 105 |
| Relationship candidates | 16 | 18 |
| Unique nodes | 19 | 19 |
| Unique edges | 11 | 13 |
| Evidence records | 120 | 122 |
| Target matches | 13 | 15 |
| Target recall | 72.22% | 83.33% |
| Graph corpus version | 0 | 0 |

## Recovered Relationships

### Relationship 1

cedar_manuals --[uses]--> Cedar-Mini

Source: knowledge_graphs.pdf, page 2.

### Relationship 2

RAG Pipeline --[uses]--> Cedar-Mini

Source: rag_architecture.pdf, page 1.

Both relationships are supported by bounded
adjacent-sentence context.

Original antecedents and target mentions are
preserved in source evidence.

## Recall Improvement

| Stage | Matched targets | Recall |
|---|---:|---:|
| Initial PDF extraction | 9/18 | 50% |
| Improved relationship extraction | 13/18 | 72.22% |
| Contextual resolution | 15/18 | 83.33% |

Phase 8.5 recovered two additional targets.

Overall improvement from the initial baseline
is 33.33 percentage points.

The target checklist is not exhaustive.

This is development-corpus target recall, not
general extraction accuracy or held-out recall.

## Processing Performance

Shared document processing: 12039.4329 ms.

Explicit graph ingestion: 564.8917 ms.

Contextual graph ingestion timings by document:

| Document | Ingestion (ms) |
|---|---:|
| AI Fundamentals | 75.1433 |
| Knowledge Graphs | 224.6019 |
| LLM Fundamentals | 149.1820 |
| Machine Learning | 56.8966 |
| RAG Architecture | 93.0526 |
| Vector Databases | 71.2572 |

Total contextual ingestion calculated from
the reported per-document timings: 670.1336 ms.

These are individual benchmark measurements,
not statistically controlled latency comparisons.

## Verification

- NetworkX integration tests: PASS
- SQLite integration tests: PASS
- Ambiguous identity rejection: PASS
- Registered alias handling: PASS
- Competing ownership preservation: PASS
- Repeated ingestion: PASS
- Database integrity: PASS
- Database reopening: PASS
- Node and edge chunk provenance: PASS
- Temporary snapshot cleanup: PASS

Existing project stores remained untouched.

## Model Resource Usage

- Embedding calls: 0
- Vector queries: 0
- Generative LLM calls: 0
- Generation tokens: 0
- New dependencies: None

## Remaining Limitations

- Three original relationship targets remain unresolved.
- Implicit ownership is not automatically inferred.
- Arbitrary pronoun resolution is unsupported.
- Similarity scores cannot authorize graph merges.
- Candidate completeness remains a caller responsibility.
- Registered aliases require trusted provenance.
- Graph corpus synchronization remains pending.
- Whole-document transactional replacement is pending.
- Peak memory usage remains unmeasured.
- Held-out evaluation remains pending.

## Engineering Decision

Preserve source-grounded relationships and abstain
from ambiguous identity or ownership decisions.

Do not force target recall to 100% by inventing
unsupported relationships.

## Conclusion

Phase 8.5 passed runtime verification using the
actual Windows environment and production tokenizer.

All 897 regression tests passed.

Contextual entity resolution improved PDF target
recall from 72.22% to 83.33%.

The graph now contains 19 nodes and 13 unique
directed relationships.

Proceed to Phase 8.6: bounded multi-hop traversal.
