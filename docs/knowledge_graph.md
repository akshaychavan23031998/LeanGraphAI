# LeanGraphAI Knowledge Graph

## Objective

Introduce structured entity relationships alongside
semantic vector retrieval.

The graph layer supports explicit relationships,
source provenance and configurable graph storage,
with future bounded multi-hop reasoning.

Generative language model inference is optional
and is not required for graph storage operations.

## Architecture

```mermaid
flowchart TD
    A[Documents] --> B[Entity and Relationship Extraction]
    B --> C[Graph Schemas]
    C --> D[BaseGraphStore Interface]
    D --> E[NetworkX Graph Store]
    D --> F[SQLite Persistent Storage]
    E --> G[Graph Traversal]
    F --> G
    G --> H[Hybrid GraphRAG Retrieval]
    H --> I[Validated Answer]
```

This represents the target architecture.

Phase 8.1 implemented schemas and the abstract
graph storage interface.

Phase 8.2 introduces the in-memory NetworkX backend.

SQLite persistence, document extraction, multi-hop
traversal and GraphRAG integration remain pending.

## Core Schemas

| Schema | Responsibility |
|---|---|
| GraphNode | Identified entity |
| GraphEdge | Directed relationship |
| GraphEvidence | Source evidence |
| GraphTriple | Subject, predicate and object |
| GraphPath | Ordered connected relationships |
| GraphStats | Graph statistics |
| BaseGraphStore | Backend-independent storage contract |
| NetworkXGraphStore | In-memory graph backend |
| GraphConfig | Graph resource limits |

## Entity Identity

Node identifiers use SHA-256 fingerprints of:

- Namespace
- Entity type
- Identity key

The default identity key is the normalized name.

Explicit identity keys can distinguish entities
with identical names.

Default name-based identity is not full entity
resolution and must not be treated as proof that
two mentions refer to the same real-world entity.

## Relationship Identity

Edge identifiers include:

- Namespace
- Source entity identifier
- Normalized predicate
- Target entity identifier

Relationships are directed.

Different predicates between the same entities
produce different logical relationships.

Identical logical relationships can merge
compatible supporting evidence.

## Evidence Provenance

Every graph edge requires at least one source
evidence record.

Evidence preserves:

- Document identifier
- Filename
- Document version
- Content fingerprint
- Page number
- Chunk identifier
- Exact character offsets
- Original evidence text

Evidence identifiers are independent of temporary
citation labels such as S1 and P1.

Schema validation checks structure and offset
consistency. It does not independently verify
evidence against original document bytes.

## Namespace Isolation

Cross-namespace relationships are rejected.

Namespaces provide logical identity separation.

Namespaces alone are not an authorization or
multi-tenant security mechanism.

## Confidence

Graph edge confidence ranges from 0 to 1.

Confidence is caller-supplied metadata, not a
calibrated probability of factual correctness.

When compatible relationships are merged,
the maximum supplied confidence is retained.

This is a storage policy, not a statistical
confidence aggregation method.

## Graph Storage Interface

BaseGraphStore defines operations for:

- Node insertion and retrieval
- Edge insertion and retrieval
- Atomic triple insertion
- Exact entity name and alias lookup
- Incoming and outgoing relationships
- Node and edge deletion
- Graph statistics
- Resource cleanup

## Technology Selection

- NetworkX 3.7 for graph computation.
- SQLite for future persistent graph storage.
- ChromaDB for existing vector retrieval.

NetworkX was originally available as a transitive
dependency in the local environment.

Phase 8.2 declares NetworkX 3.7 as a direct
runtime dependency.

## Phase 8.1 - Verified Experimental Results

Benchmark date: December 6, 2026

### Development Environment

| Component | Configuration |
|---|---|
| Operating system | Windows 10 |
| Python | 3.12.16 |
| NetworkX available | 3.7 |
| Usable system RAM | 15.87 GiB |
| Available RAM before testing | 8.35 GiB |
| Generative model servers | Stopped |

### Automated Test Results

| Test Suite | Result | Duration |
|---|---:|---:|
| Graph schema tests | 40/40 | 2.64 seconds |
| RAG integration tests | 17/17 | 2.40 seconds |
| Complete regression suite | 421/421 | 21.87 seconds |
| Failed tests | 0 | - |

### Foundation Experiment

| Metric | Actual Result |
|---|---:|
| Entities | 5 |
| Relationships | 4 |
| Path hops | 3 |
| Path evidence sources | 3 |
| Construction latency | 0.2836 ms |
| Embedding calls | 0 |
| Vector queries | 0 |
| Generative LLM calls | 0 |

### Demonstrated Knowledge Graph

```mermaid
graph TD
    A[Atlas Search] -->|contains| B[RAG Pipeline]
    B -->|uses| C[Vector Database]
    C -->|uses| D[Embedding Model]
    B -->|owned_by| E[Alice Smith]
```

### Verified Phase 8.1 Capabilities

- Deterministic entity identifiers.
- Namespace-aware entity identity.
- Explicit entity disambiguation.
- Directed relationship identifiers.
- Multiple predicates between entities.
- Mandatory relationship evidence.
- Document version and offset validation.
- Connected graph path validation.
- Evidence deduplication.
- Backend-independent graph storage contract.

### Regression Bug Resolution

The initial regression suite produced
414 passed tests and 7 failures.

The failures originated from an incorrectly
indented IntelligentRAGConfig field.

The configuration fix restored the field and
removed a redundant CacheConfig definition.

The fix was committed separately as 11e9394.

After correction, all 421 tests passed.

### Performance Limitations

The foundation construction latency measures
manually constructed synthetic graph schemas.

It does not measure automatic graph traversal,
PDF extraction, persistent storage or GraphRAG
retrieval.

The experiment does not establish graph
performance at production scale.

### Phase 8.1 Conclusion

Phase 8.1 was completed and committed as 7f81d55.

## Phase 8.2 - NetworkX Graph Store

### Internal Architecture

```mermaid
flowchart TD
    A[Graph Store Operations] --> B[RLock]
    B --> C[Record Validation]
    C --> D[Evidence and Identity Merge]
    D --> E[Resource Capacity Checks]
    E --> F[Mutation]
    F --> G[NetworkX MultiDiGraph]
    F --> H[Entity Name and Alias Index]
    F --> I[Relationship ID Index]
    F --> J[Revision and Byte Accounting]
    F -->|Unexpected insertion failure| K[Rollback]
```

### Graph Type

NetworkX MultiDiGraph supports:

- Directed relationships.
- Multiple predicates between the same entities.
- Self-referencing relationships.
- Incoming and outgoing relationship lookup.

The underlying graph is private to the store.

Applications should use the public storage API
rather than mutate NetworkX internals directly.

### Node Management

Nodes can be inserted and retrieved by ID.

Repeated compatible nodes merge aliases
and supporting evidence.

Conflicting identity metadata and conflicting
nonempty descriptions are rejected.

Name and alias searches use normalized text.

Ambiguous aliases return multiple candidates
rather than arbitrarily selecting one entity.

### Edge Management

Both endpoints must exist before standalone
edge insertion.

Edges must use canonical relationship identifiers.

Cross-namespace relationships are rejected.

Repeated compatible relationships merge evidence
rather than creating duplicate logical edges.

### Atomic Triple Insertion

A triple contains its subject, relationship
and object.

The store prepares and validates all records
before changing graph state.

Capacity validation occurs before mutation.

Ordinary unexpected insertion failures trigger
rollback of affected records and index rebuilding.

The implementation does not provide crash-durable
transactions or guarantees under fatal process
failure or memory exhaustion.

### Thread Safety

Public storage operations are protected by RLock.

This provides synchronization inside a single
Python process.

It does not provide multiprocessing synchronization
or distributed graph transactions.

### Resource Limits

| Setting | Default |
|---|---:|
| Maximum nodes | 10000 |
| Maximum edges | 30000 |
| Maximum aliases per node | 32 |
| Maximum evidence records per node or edge | 64 |
| Maximum evidence text payload | 64 MiB |
| Maximum description characters | 4096 |

These are configurable development limits,
not measured hardware capacity guarantees.

Evidence byte accounting counts UTF-8 text
payload bytes separately for each stored record.

Python object overhead, graph indexes, temporary
allocations and citation metadata are not included.

### Revision Management

The local graph revision increases after a
successful state-changing mutation.

Idempotent insertions do not increase revision.

The graph corpus version remains zero until
document-index synchronization is implemented.

Graph revision must not be treated as the PDF
index corpus version.

### Evidence Statistics

Graph statistics count unique evidence identities.

Evidence bytes count payloads stored in each
record, including repeated references across
different records.

Statistics collection scans graph records and
is not a constant-time operation.

### Deletion Behavior

Deleting an edge preserves its endpoint nodes.

Deleting a node removes all incident edges.

Name indexes, relationship indexes and evidence
byte accounting are updated accordingly.

### Resource Cleanup

Closing the store clears its in-memory graph
and indexes.

Repeated close calls are permitted.

Other public operations reject access to
a closed store.

## Testing

Run graph schema tests:

```bash
uv run --offline pytest tests/test_graph_schemas.py -v
```

Run graph engine tests:

```bash
uv run --offline pytest tests/test_graph_store.py -v
```

Run the entire regression suite:

```bash
uv run --offline pytest tests/ -q
```

## Demonstrations

Phase 8.1 foundation:

```bash
uv run --offline python examples/15_knowledge_graph.py
```

Phase 8.2 graph engine:

```bash
uv run --offline python examples/16_graph_engine.py
```

Both demonstrations use synthetic records.

The graph engine demonstration executes actual
storage operations and direct relationship queries.

It does not parse unrestricted natural language
or automatically extract facts from PDFs.

## Graph Store Benchmark

```bash
uv run --offline python benchmarks/benchmark_graph_store.py
```

Default dataset sizes:

- 100 nodes
- 500 nodes
- 1000 nodes

The benchmark measures:

- Graph insertion latency.
- Triple insertion throughput.
- Entity lookup latency.
- Relationship lookup latency.
- Graph statistics latency.
- Evidence payload size.
- Process RSS snapshots.
- Available system RAM.
- Query correctness.

Synthetic chain graphs do not represent every
real-world graph topology.

RSS snapshots include process allocations and
do not establish peak graph memory usage.

Fixture preparation is excluded from graph
insertion latency.

The initial implementation uses NetworkX graph
counts during insertion capacity checks.

Insertion scaling should be measured before
claiming suitability for large graphs.

## Phase 8.2 Verification

Implementation is ready for local verification.

Measured test counts, execution latencies and
memory results will be recorded after testing.

No benchmark results are claimed before execution.

## Implementation Roadmap

- [x] 8.1 Graph schemas and storage contract
- [ ] 8.2 NetworkX graph engine verification
- [ ] 8.3 Persistent SQLite graph storage
- [ ] 8.4 Entity and relationship extraction
- [ ] 8.5 Entity resolution and deduplication
- [ ] 8.6 Bounded multi-hop traversal
- [ ] 8.7 Hybrid vector and graph retrieval
- [ ] 8.8 GraphRAG integration and evaluation

## Current Limitations

- In-memory graph data is volatile.
- Automatic entity extraction is not implemented.
- Entity identity resolution is preliminary.
- Evidence structure does not establish truth.
- Source verification against PDFs remains pending.
- Conflicting factual relationships are not resolved.
- Persistent graph storage is not implemented.
- Graph corpus synchronization is not implemented.
- Automatic multi-hop traversal is not implemented.
- Natural language graph routing is not implemented.
- GraphRAG is not integrated with the RAG engine.
- Resource limits do not guarantee a process RAM cap.

## Model Independence

The existing model-independent BYOM architecture
remains unchanged.

No generative language model is required for graph
schema operations or graph storage operations.

No additional model weights, GPU, external graph
database server or paid API tokens are required.


## Phase 8.2 - Verified Benchmark Results

Benchmark date: December 6, 2026

### Automated Tests

| Metric | Result |
|---|---:|
| Graph schema tests | 40 passed |
| Graph engine tests | 55 passed |
| Combined graph tests | 95 passed |
| Complete regression suite | 476 passed |
| Regression duration | 22.67 seconds |
| Failed tests | 0 |

### Graph Engine Experiment

| Metric | Result |
|---|---:|
| Nodes | 5 |
| Logical edges | 4 |
| Unique evidence records | 5 |
| Graph revision | 5 |
| Evidence payload | 223 bytes |
| Insertion latency | 1.6424 ms |
| Alias lookup latency | 0.0509 ms |
| Ownership lookup latency | 0.0774 ms |
| Embedding calls | 0 |
| Vector queries | 0 |
| Generative LLM calls | 0 |
| Generation tokens | 0 |

The structured ownership query correctly
returned Alice Smith with supporting evidence.

Duplicate triple insertion preserved graph state.

Cascade deletion produced four remaining nodes,
two edges and two evidence records.

### Performance Benchmark

| Metric | 100 Nodes | 500 Nodes | 1000 Nodes |
|---|---:|---:|---:|
| Insertion latency (ms) | 17.7309 | 182.7088 | 689.3833 |
| Triples per second | 5583.47 | 2731.12 | 1449.12 |
| Statistics latency (ms) | 1.2820 | 5.4297 | 12.3214 |
| Alias lookup median (ms) | 0.0038 | 0.0031 | 0.0029 |
| Alias lookup p95 (ms) | 0.0082 | 0.0037 | 0.0033 |
| ID lookup median (ms) | 0.0013 | 0.0012 | 0.0011 |
| Relationship median (ms) | 0.0065 | 0.0055 | 0.0053 |
| Relationship p95 (ms) | 0.0142 | 0.0060 | 0.0057 |
| Evidence payload (KiB) | 3.56 | 18.79 | 37.83 |

The pasted terminal output for the final
benchmark dataset was partially truncated.

The 1000-node dataset identification is inferred
from the configured sizes and evidence count.

### Resource Measurements

| Metric | 100 Nodes | 500 Nodes |
|---|---:|---:|
| RSS before insertion | 77.92 MiB | 78.80 MiB |
| RSS after queries | 78.16 MiB | 79.77 MiB |
| Observed RSS increase | 0.24 MiB | 0.97 MiB |

Available system RAM remained approximately
8.16 to 8.17 GiB.

The 1000-node process RSS was not available
in the supplied terminal output.

These measurements are process snapshots,
not peak memory measurements.

### Performance Observations

Lookup latency remained approximately stable
across the tested synthetic chain graphs.

Insertion latency increased approximately
38.88 times between the 100-node and
1000-node datasets.

Repeated NetworkX edge-count calculations
are a potential insertion bottleneck.

Profiling and incremental edge-count
optimization remain future work.

### Verification Limitations

- Benchmark graphs are synthetic chains.
- Evidence records are manually constructed.
- No automatic document extraction was tested.
- No multi-hop reasoning was tested.
- No production-scale capacity is established.
- Some benchmark output was truncated.
- Persistent storage remains unimplemented.

### Phase Conclusion

Phase 8.2 is functionally verified.

All 476 automated regression tests passed.

Implementation commit: 6c0a9ff

The next phase introduces transactional
SQLite graph persistence.
