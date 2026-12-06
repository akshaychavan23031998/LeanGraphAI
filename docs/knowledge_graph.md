# LeanGraphAI Knowledge Graph

## Objective

Introduce structured entity relationships alongside
semantic vector retrieval.

The graph layer aims to support explicit relationships,
source provenance and bounded multi-hop reasoning
without requiring generative model inference.

## Architecture

```mermaid
flowchart TD
    A[Documents] --> B[Entity and Relationship Extraction]
    B --> C[Graph Schemas]
    C --> D[Graph Storage Interface]
    D --> E[NetworkX Graph Engine]
    D --> F[SQLite Persistent Storage]
    E --> G[Graph Traversal]
    F --> G
    G --> H[Hybrid GraphRAG Retrieval]
    H --> I[Validated Answer]
```

This is the target architecture. Phase 8.1 implements
only the graph schemas and storage interface.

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

## Entity Identity

Node identifiers use SHA-256 fingerprints of:

- Namespace
- Entity type
- Identity key

The default identity key is the normalized entity name.

Explicit identity keys can distinguish entities
with identical names.

Default name-based identity is not full entity
resolution and must not be treated as proof that
two mentions represent the same real-world entity.

## Relationship Identity

Edge identifiers include:

- Namespace
- Source entity identifier
- Normalized predicate
- Target entity identifier

Relationships are directed.

Different predicates between the same entities
produce different edge identifiers.

Future storage implementations will merge
compatible evidence for identical relationships.

## Evidence Provenance

Every graph edge requires at least one
source evidence record.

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
citation display labels such as S1 and P1.

Schema validation checks evidence structure and
offset consistency. It does not independently
verify evidence against original document bytes.

## Namespace Isolation

Cross-namespace relationships are rejected.

Namespaces provide logical identity separation.

Namespaces alone are not an authorization or
multi-tenant security mechanism.

## Confidence

Graph edges support confidence values from 0 to 1.

Confidence is caller-supplied metadata, not a
calibrated probability of factual correctness.

The default value does not prove source reliability.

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

Concrete backend behavior will be implemented
in the next checkpoints.

## Technology Selection

- NetworkX for graph computation.
- SQLite for persistent graph storage.
- ChromaDB for existing vector retrieval.

NetworkX 3.7 is already available in the local
development environment.

Phase 8.1 does not import or require NetworkX.
A direct dependency will be declared before
implementing the NetworkX backend.

## Resource Requirements

- No additional model weights
- No GPU requirement
- No external graph database server
- No additional dependencies in Phase 8.1
- Zero embedding calls for schema operations
- Zero generative LLM calls

## Testing

```bash
uv run --offline pytest tests/test_graph_schemas.py -v
```

## Demonstration

```bash
uv run --offline python examples/15_knowledge_graph.py
```

The demonstration uses manually constructed
synthetic entities, relationships and evidence.

It does not extract facts from real PDFs or
perform automatic graph traversal.

## Implementation Roadmap

- [x] 8.1 Graph schemas and storage contract
- [ ] 8.2 NetworkX in-memory graph engine
- [ ] 8.3 Persistent SQLite graph storage
- [ ] 8.4 Entity and relationship extraction
- [ ] 8.5 Entity resolution and deduplication
- [ ] 8.6 Bounded multi-hop traversal
- [ ] 8.7 Hybrid vector and graph retrieval
- [ ] 8.8 GraphRAG integration and evaluation

## Current Limitations

- Graph schemas do not perform graph search.
- Entity identity resolution is preliminary.
- Evidence structure does not establish factual truth.
- Source verification against PDFs remains pending.
- Automatic extraction is not implemented.
- Persistent graph storage is not implemented.
- Graph corpus synchronization is not implemented.
- Conflicting relationships require future handling.
- GraphRAG is not integrated with the RAG engine.

## Model Independence

The existing model-independent BYOM architecture
remains unchanged.

No generative language model is required for the
graph foundation or its automated tests.

## Phase 8.1 — Verified Experimental Results

Benchmark date: December 6, 2026

### Development Environment

| Component | Configuration |
|---|---|
| Operating system | Windows 10 |
| Python | 3.12.16 |
| NetworkX available | 3.7 |
| Installed usable RAM | 15.87 GiB |
| Available RAM before testing | 8.35 GiB |
| Generative model servers | Stopped |

### Automated Test Results

| Test Suite | Result | Duration |
|---|---:|---:|
| Graph schema tests | 40/40 | 2.64 seconds |
| RAG integration tests | 17/17 | 2.40 seconds |
| Complete regression suite | 421/421 | 21.87 seconds |
| Failed tests | 0 | — |

### Knowledge Graph Foundation Experiment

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

### Verified Capabilities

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

The initial full regression suite produced
414 passed tests and 7 failures.

All seven failures originated from an incorrectly
indented IntelligentRAGConfig field.

The configuration fix restored the field and
removed a redundant CacheConfig definition.

The fix was committed separately as 11e9394.

After correction, all 421 tests passed.

### Performance Limitations

The construction latency measures manually
constructed synthetic graph schemas.

It does not measure automatic graph traversal,
PDF extraction, graph database queries,
persistent storage or GraphRAG retrieval.

The experiment does not establish graph
performance at production scale.

### Phase Conclusion

Phase 8.1 is completed within its defined scope.

The next phase introduces the NetworkX
in-memory directed multigraph implementation.

No additional language models are required.
