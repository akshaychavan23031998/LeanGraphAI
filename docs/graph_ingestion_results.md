# PDF-to-Graph Ingestion — Verified Results

## Development Phase

Phase 8.4.5 — PDF-to-Graph Ingestion

Verification date: December 7, 2026

## Automated Tests

| Metric | Result |
|---|---:|
| Previous regression tests | 690 |
| New ingestion tests | 48 |
| Complete regression suite | 738 passed |
| Regression failures | 0 |
| Ingestion test duration | 4.10 seconds |
| Regression test duration | 19.65 seconds |

## Available PDF Corpus

| Document | Size (bytes) |
|---|---:|
| ai_fundamentals.pdf | 5893 |
| knowledge_graphs.pdf | 5644 |
| llm_fundamentals.pdf | 5672 |
| machine_learning.pdf | 5748 |
| rag_architecture.pdf | 5772 |
| vector_databases.pdf | 5778 |
| Total | 34507 |

## Actual PDF Ingestion Experiment

The experiment processed ai_fundamentals.pdf
using the existing document processing engine
and deterministic extraction providers.

| Metric | Result |
|---|---:|
| Chunks | 5 |
| Entity mentions | 18 |
| Relationship candidates | 0 |
| Graph nodes | 6 |
| Graph edges | 0 |
| Unique evidence records | 18 |
| Graph corpus version | 0 |
| End-to-end latency | 50929.6280 ms |

## Persistence Verification

| Check | Result |
|---|---|
| Repeated ingestion | PASS |
| SQLite integrity | PASS |
| Database reopening | PASS |
| Temporary database cleanup | PASS |

The experiment reported that existing project
databases remained unchanged.

## Resource Consumption

| Metric | Result |
|---|---:|
| Embedding calls | 0 |
| Vector queries | 0 |
| Generative LLM calls | 0 |
| Generation tokens | 0 |

Document processing uses the existing local
tokenizer for token-aware chunking.

## Pipeline

```mermaid
flowchart TD
    A[Actual PDF] --> B[Document Processing]
    B --> C[5 Document Chunks]
    C --> D[18 Entity Mentions]
    C --> E[0 Relationship Candidates]
    D --> F[Graph Ingestion]
    E --> F
    F --> G[6 Nodes]
    F --> H[0 Edges]
    F --> I[18 Evidence Records]
    G --> J[Persistent SQLite Graph]
    H --> J
    I --> J
```

## Important Findings

The ingestion infrastructure successfully
processed and persisted source-backed entities.

However, no relationship candidates were
extracted from the tested PDF.

This indicates an unresolved relationship
extraction coverage limitation for this document.

The current result is not sufficient for
meaningful multi-hop GraphRAG reasoning.

The end-to-end execution time was approximately
50.93 seconds.

Individual document processing, tokenizer,
extraction and graph insertion timings were
not recorded separately in this experiment.

The performance bottleneck remains unverified.

## Current Limitations

- Actual PDF relationship coverage remains low.
- Six-document extraction accuracy is unmeasured.
- Entity resolution uses normalized names and types.
- Complete document ingestion is not atomic.
- Corpus synchronization is not implemented.
- Automatic stale evidence removal is not implemented.
- Graph corpus version remains zero.
- Peak memory consumption was not measured.
- Stage-level latency profiling is pending.

## Next Steps

1. Inspect actual PDF sentences and entity mentions.
2. Identify unsupported relationship patterns.
3. Extend deterministic extraction conservatively.
4. Add positive and negative regression cases.
5. Measure individual pipeline stage latencies.
6. Evaluate all six PDF documents.
7. Verify expected relationships against original evidence.
8. Measure relationship precision, recall and F1.

## Conclusion

Phase 8.4.5 ingestion infrastructure is
functionally verified.

All 738 regression tests passed.

Actual PDF relationship extraction requires
further improvement before Phase 8.4 can
be considered complete.
