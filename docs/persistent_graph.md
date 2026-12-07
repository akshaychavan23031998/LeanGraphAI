# LeanGraphAI Persistent Knowledge Graph

## Objective

Implement persistent knowledge graph storage
with transactional consistency, source provenance,
resource limits and restart recovery.

The SQLite backend implements the existing
BaseGraphStore interface without requiring
language model inference.

## Architecture

```mermaid
flowchart TD
    A[Application] --> B[BaseGraphStore]
    B --> C[NetworkXGraphStore]
    B --> D[SQLiteGraphStore]
    C --> E[In-Memory MultiDiGraph]
    D --> F[SQLite Database]
    F --> G[Nodes and Aliases]
    F --> H[Directed Relationships]
    F --> I[Evidence Records]
    F --> J[Persistent Graph Metadata]
```

## Development Environment

| Component | Configuration |
|---|---|
| Operating system | Windows 10 |
| Python | 3.12.16 |
| NetworkX | 3.7 |
| SQLite | 3.54.1 |
| Usable RAM | 15.87 GiB |
| Additional dependencies | None |

## Database Design

| Table | Responsibility |
|---|---|
| graph_state | Schema version, revision and counters |
| graph_nodes | Entity metadata |
| graph_edges | Directed relationships |
| node_names | Indexed entity names and aliases |
| graph_evidence | Deduplicated source evidence |
| node_evidence | Node-to-evidence associations |
| edge_evidence | Edge-to-evidence associations |

## Transactional Storage

SQLite provides:

- WAL journaling.
- FULL synchronous durability settings.
- Foreign key enforcement.
- Atomic graph mutations.
- Transaction rollback.
- Cascade deletion.
- Persistent graph revisions.
- Incremental node and edge counters.
- Indexed entity and relationship queries.

The SQLite database is the authoritative
persistent graph storage.

## Concurrency Management

The backend uses per-instance RLock synchronization
and SQLite transactions.

Concurrent database initialization originally
produced intermittent database-locked errors
during WAL configuration.

The corrected implementation introduces:

- Existing journal mode detection.
- Bounded retries for transient lock errors.
- Retry backoff.
- Busy timeout management.

The complete concurrency stress test passed
20 consecutive iterations without reported failures.

This verification does not establish correctness
under every possible concurrency workload.

## Regression Bug Resolution

Two issues were identified during development.

### WAL Initialization Race

Simultaneous connections attempted to configure
the same SQLite database journal mode.

The initialization retry mechanism addressed
the observed race condition.

### Integrity Verification Regression

A replacement source file accidentally omitted
the generator iteration over edge records.

This caused seven regression test failures.

The missing iteration was restored.

The complete regression suite subsequently passed.

## Automated Test Results

Verification date: December 7, 2026

| Test Suite | Result |
|---|---:|
| Graph schema tests | 40 passed |
| NetworkX graph tests | 55 passed |
| SQLite graph tests | 52 passed |
| Combined graph tests | 147 |
| Concurrency stress iterations | 20/20 |
| Complete regression suite | 528 passed |
| Failed regression tests | 0 |
| Regression duration | 19.84 seconds |

## Final Persistence Experiment

| Metric | Actual Result |
|---|---:|
| Nodes | 5 |
| Logical edges | 4 |
| Unique evidence records | 5 |
| Graph revision | 5 |
| Evidence payload | 223 bytes |
| Initialization latency | 12.9854 ms |
| Insertion latency | 9.1355 ms |
| Reopen latency | 4.7522 ms |
| Ownership lookup latency | 0.3767 ms |
| Separate process latency | 2940.1781 ms |
| Open database footprint | 387096 bytes |
| Closed database footprint | 77824 bytes |

The experiment created a synthetic knowledge graph,
closed its original database connection and opened
the database from a separate Python process.

The recovered graph preserved all expected nodes,
relationships, evidence and revision metadata.

### Demonstrated Graph

```mermaid
graph TD
    A[Atlas Search] -->|contains| B[RAG Pipeline]
    B -->|uses| C[Vector Database]
    C -->|uses| D[Embedding Model]
    B -->|owned_by| E[Alice Smith]
```

### Verified Query

Question: Who owns the RAG Pipeline?

Answer: Alice Smith.

Evidence: The RAG Pipeline is owned by Alice Smith.

Source: synthetic_persistent_demo.txt

This was a structured relationship lookup over
manually constructed synthetic graph records.

It was not unrestricted natural language reasoning
or automatic PDF knowledge extraction.

### Persistence Verification

| Check | Result |
|---|---|
| Database integrity | PASS |
| Separate process recovery | PASS |
| Duplicate insertion | PASS |
| Cascade deletion | PASS |
| Deletion persistence | PASS |

## Backend Performance Comparison

The following benchmark results were measured
before the final initialization and integrity fixes.

Both backends used identical synthetic chain graphs.

### Insertion Latency

| Nodes | NetworkX (ms) | SQLite (ms) |
|---|---:|---:|
| 100 | 17.5832 | 177.9826 |
| 500 | 309.2204 | 858.3564 |
| 1000 | 776.2858 | 1819.4806 |

### Triple Insertion Throughput

| Nodes | NetworkX / sec | SQLite / sec |
|---|---:|---:|
| 100 | 5630.37 | 556.23 |
| 500 | 1613.74 | 581.34 |
| 1000 | 1286.90 | 549.06 |

### Median Relationship Lookup

| Nodes | NetworkX (ms) | SQLite (ms) |
|---|---:|---:|
| 100 | 0.0057 | 0.0885 |
| 500 | 0.0057 | 0.1101 |
| 1000 | 0.0054 | 0.0784 |

### SQLite Persistent Disk Footprint

| Nodes | Open (KiB) | Closed (KiB) |
|---|---:|---:|
| 100 | 4311.47 | 352.00 |
| 500 | 5531.98 | 1404.00 |
| 1000 | 6868.01 | 2736.00 |

The open database footprint includes WAL
and shared-memory files.

### Process Memory Snapshots

| Nodes | NetworkX RSS (MiB) | SQLite RSS (MiB) |
|---|---:|---:|
| 100 | 78.01 | 79.37 |
| 500 | 81.08 | 82.07 |
| 1000 | 82.53 | 84.25 |

These are process RSS snapshots from sequential
benchmark runs, not isolated peak memory measurements.

### Benchmark Verification

| Metric | Result |
|---|---:|
| NetworkX verified lookups | 4500 |
| SQLite verified lookups | 4500 |
| Total verified lookups | 9000 |
| Backend parity | 3/3 datasets |
| Persistent recovery | 3/3 datasets |

## Performance Observations

NetworkX provides faster graph lookup and insertion
within the tested dataset sizes.

SQLite provides persistent storage and transactional
durability with additional serialization and disk
transaction overhead.

SQLite insertion throughput remained approximately
stable across the tested dataset sizes.

NetworkX insertion throughput declined as graph
size increased.

Repeated NetworkX edge counting remains a suspected
bottleneck requiring profiling.

## Model Independence

Graph storage and the demonstrated relationship
queries required:

- Zero embedding calls.
- Zero vector queries.
- Zero generative LLM calls.
- Zero generation tokens.

The existing BYOM architecture remains unchanged.

## Testing Commands

```powershell
uv run --offline pytest tests/test_sqlite_graph_store.py -q
uv run --offline pytest tests/ -q
```

## Experiment Commands

```powershell
uv run --offline python examples/17_persistent_graph.py
```

## Benchmark Commands

```powershell
uv run --offline python benchmarks/benchmark_persistent_graph.py
```

## Current Limitations

- Synthetic benchmark datasets are simple chains.
- Production-scale capacity remains unverified.
- SQLite reuses private NetworkX validation methods.
- Shared backend-independent validation is future work.
- Association-specific chunk provenance needs hardening.
- Batch transaction optimization remains pending.
- Integrity checks do not establish factual entailment.
- Crash and power-loss recovery were not directly tested.
- Graph corpus synchronization remains unimplemented.
- Automatic stale evidence removal remains pending.
- Automatic PDF knowledge extraction remains pending.
- Multi-hop graph reasoning remains pending.

## Conclusion

Phase 8.3 is functionally verified within
the tested development scope.

Persistent graph storage, transaction rollback,
evidence merging, concurrency handling and restart
recovery are operational.

The next phase introduces automatic entity
and relationship extraction from documents.
