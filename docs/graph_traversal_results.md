# Graph Traversal — Verified Results

## Phase

Phase 8.6 — Bounded Multi-Hop Graph Traversal

Verification date: December 7, 2026

## Environment

- Windows
- Python 3.12.16
- pytest 9.2.0
- Existing local CPU-only environment
- No additional dependencies

## Implementation Coverage

- 8.6.1: Traversal schemas and configuration
- 8.6.2: Bounded BFS and DFS
- 8.6.3: Shortest path and multi-hop queries
- 8.6.4: Predicate filtering and traversal direction
- 8.6.5: Evidence aggregation and cycle prevention
- 8.6.6: Resource limits and deterministic ranking
- 8.6.7: Six-PDF evaluation and benchmarks

## Automated Tests

| Metric | Result |
|---|---:|
| Previous regression tests | 897 |
| New traversal tests | 77 |
| New tests passed | 77 |
| Complete regression suite | 974 |
| Failed tests | 0 |
| Full regression duration | 28.85 seconds |

## Synthetic Branching Graph

| Metric | Result |
|---|---:|
| Nodes | 74 |
| Edges | 136 |
| Evidence records | 136 |
| Valid paths | 64 |
| Total measured requests | 180 |

## Graph Construction

| Backend | Build time (ms) |
|---|---:|
| NetworkX | 35.1944 |
| SQLite | 306.4367 |

## Traversal Performance

| Backend | Algorithm | Median (ms) | P95 (ms) |
|---|---|---:|---:|
| NetworkX | BFS | 2.8424 | 5.3668 |
| NetworkX | DFS | 3.0020 | 4.3132 |
| NetworkX | Shortest BFS | 3.2559 | 4.9908 |
| SQLite | BFS | 25.2916 | 34.2396 |
| SQLite | DFS | 26.4028 | 67.4277 |
| SQLite | Shortest BFS | 23.8878 | 30.9375 |

Each algorithm/backend combination was measured
over 30 requests.

Graph construction is excluded from traversal
latency measurements.

## Traversal Resource Counters

| Metric | BFS | DFS |
|---|---:|---:|
| Expanded paths | 73 | 73 |
| Examined edges | 136 | 136 |
| Returned paths | 64 | 64 |
| Peak queued paths | 64 | 15 |

DFS reduced peak queued paths by 76.56% in the
measured branching workload.

This does not establish total RAM savings.

## Six-PDF Evaluation

| Metric | Result |
|---|---:|
| Documents | 6 |
| Chunks | 29 |
| Graph nodes | 19 |
| Graph edges | 13 |
| Evidence records | 122 |
| Relationship target matches | 15/18 |
| Relationship target recall | 83.33% |
| Graph corpus version | 0 |

## Structured Query Evaluation

| Metric | Result |
|---|---:|
| Positive cases | 10/10 |
| No-path cases | 5/5 |
| Total cases | 15/15 |
| Repeated requests | 300 |
| Median latency (ms) | 1.7112 |
| P95 latency (ms) | 3.8657 |
| Total expansions | 840 |
| Total examined edges | 980 |
| Peak queued paths | 3 |

Query latency includes entity lookup, traversal
and validation.

These measurements apply to structured queries
on the development fixture.

They do not establish natural-language QA accuracy.

## Document and Graph Processing

| Stage | Duration (ms) |
|---|---:|
| Document processing | 12534.0348 |
| Graph ingestion | 533.5138 |

These stages are excluded from warm traversal
query latency.

## Multi-Hop Validation

Four-hop route:

Cedar Search
  --contains--> RAG Pipeline
  --uses--> cedar_manuals
  --uses--> Cedar-Mini
  --maintained_by--> Dev Sen

Three-hop route:

Cedar Search
  --contains--> RAG Pipeline
  --uses--> Cedar-Mini
  --maintained_by--> Dev Sen

Both structured routes passed.

Original source evidence is retained for each edge.

## Safety and Correctness

- NetworkX and SQLite parity: PASS
- BFS and DFS parity: PASS
- Shortest path validation: PASS
- Predicate filtering: PASS
- Reverse traversal: PASS
- Original directed edge preservation: PASS
- Cycle prevention: PASS
- Namespace isolation: PASS
- Conflicting owner preservation: PASS
- Resource budget enforcement: PASS
- Concurrent mutation detection tests: PASS
- Database integrity: PASS
- Database reopening: PASS
- Source provenance: PASS
- Read-only traversal: PASS
- Temporary snapshot cleanup: PASS

Incomplete searches are explicitly marked.

A no-path result means no path was found within
the requested graph scope and traversal constraints.

It does not prove that a relationship does not
exist in the real world.

## Model Resource Usage

| Resource | Calls |
|---|---:|
| Embedding calls | 0 |
| Vector queries | 0 |
| Generative LLM calls | 0 |
| Generation tokens | 0 |

## Remaining Limitations

- Natural-language query parsing is not implemented.
- Graph and vector retrieval are not yet integrated.
- Graph corpus synchronization remains pending.
- Three extraction targets remain unresolved.
- Evaluation uses a development corpus.
- Held-out accuracy is not established.
- Peak RAM usage is not measured.
- Resource counters are not strict memory or
  execution-time guarantees.
- Concurrent mutation detection is optimistic,
  not a transactional graph read snapshot.

## Conclusion

All 974 regression tests passed on the actual
Windows environment.

All 15 structured six-PDF traversal cases passed.

The engine supports bounded, evidence-preserving,
deterministic multi-hop graph traversal.

No generative model inference is required.

Proceed to Phase 8.7: Hybrid Graph and Vector
Retrieval.
