
# LeanGraphAI Vector Store

## Overview

The vector store provides persistent local storage
and semantic retrieval of document embeddings.

It connects the LeanGraphAI embedding engine with
SQLite + NumPy through a database-independent interface. ChromaDB is not a runtime dependency.

## Architecture

```mermaid
flowchart TD
    A[Input Documents] --> B[VectorStoreEngine]
    B --> C[EmbeddingEngine]
    C --> D[MiniLM Embedding Provider]
    D --> E[Vector Records]
    E --> F[BaseVectorStore]
    F --> G[SQLiteVectorStore]
    G --> H[(SQLite vectors.sqlite3)]

    Q[User Query] --> B
    B --> C
    C --> I[Query Embedding]
    I --> G
    G --> J[HNSW Similarity Search]
    J --> K[Ranked Search Results]
```

## Default Configuration

| Property | Value |
|---|---|
| Database | SQLite + NumPy |
| Version | Schema version 1 |
| Storage | Persistent local |
| Index | Deterministic exact scan |
| Distance | Cosine |
| Default embedding model | all-MiniLM-L6-v2 |
| Default embedding dimensions | 384 |
| Default top_k | 5 |
| Maximum write batch | 256 |
| HNSW threads | 2 |
| Automatic Chroma embeddings | Disabled |
| Generative LLM required | No |

## Supported Operations

| Operation | Description |
|---|---|
| add | Insert new records |
| upsert | Insert or update records |
| search | Vector similarity retrieval |
| get | Retrieve records by ID |
| delete | Delete records by ID |
| count | Count stored records |
| info | Inspect collection configuration |

## Usage

```python
from pathlib import Path

from leangraph_ai.config import VectorStoreConfig

from leangraph_ai.vector_store import (
    Document,
    VectorStoreEngine,
)

config = VectorStoreConfig(
    persist_directory=Path("data/vector_db"),
    collection_name="my_documents",
)

with VectorStoreEngine(config=config) as engine:

    engine.upsert_documents([
        Document(
            id="doc-001",
            text="Artificial intelligence is useful.",
            metadata={
                "category": "technology",
            },
        )
    ])

    results = engine.search(
        "What is AI?",
        top_k=3,
    )

    for result in results:
        print(result.text)
        print(result.similarity)
```

## Metadata Filtering

```python
results = engine.search(
    query="How does technology work?",
    top_k=5,
    where={
        "category": "technology"
    },
)
```

## Distance and Similarity

ChromaDB uses cosine distance for the configured collection.

LeanGraphAI converts distance to cosine similarity:

    similarity = 1 - distance

Cosine similarity ranges from -1 to +1.

These values are not probabilities or confidence scores.

## Persistence

The development database is stored under:

    data/vector_db/

Benchmark databases are stored under:

    data/benchmarks/vector_store/

The entire data directory is excluded from Git.

The installed package defaults to:

    ~/.leangraph-ai/vector_db/

## Embedding Compatibility

Every collection stores:

- Embedding model name
- Embedding dimensions
- Embedding revision identifier
- Distance metric
- Framework storage schema version

Collections with incompatible metadata are rejected.

Changing embedding models or model revisions requires
a new collection or re-embedding the existing documents.

An unspecified revision does not guarantee that two
model weight versions are identical.

## Automated Tests

```bash
uv run --offline pytest tests/test_vector_store.py -v
```

Run all project tests:

```bash
uv run --offline pytest tests/ -v
```

## Practical Experiment

```bash
uv run --offline python examples/03_vector_database.py
```

## Performance Benchmark

```bash
uv run --offline python benchmarks/benchmark_vector_store.py
```

The benchmark uses synthetic vectors to isolate
database performance from embedding generation.

Measured metrics include:

- Database initialization
- Insertion latency
- Write throughput
- Mean search latency
- Median search latency
- P95 search latency
- Disk usage
- Process CPU utilization
- Process RSS memory
- Available system memory

## Known Limitations

- Current implementation targets sequential execution.
- Multi-batch writes are not globally atomic.
- ChromaDB metadata updates may preserve unspecified keys.
- HNSW retrieval is approximate.
- Model revisions must be supplied accurately by callers.
- Full embedding fingerprints are not implemented.
- Search results do not guarantee factual correctness.
- Metadata currently supports scalar values only.
- Memory measurements are snapshots, not peak measurements.
- Multi-user authorization is not implemented.
- Encryption at rest is not implemented.
- Database backup and recovery workflows are pending.
- Benchmark results are workload-specific.

## Future Improvements

- Semantic search service
- Hybrid retrieval
- Exact and semantic caching
- PDF ingestion
- Document chunking
- Source citation tracking
- Embedding fingerprint validation
- Cross-document retrieval
- Knowledge graph integration
- GraphRAG
- Resource-aware indexing


## Verified Performance Benchmark

Benchmark date: December 6, 2026

### Environment

- Intel Core i5-7200U
- 2 physical CPU cores
- 4 logical CPU cores
- 16 GB RAM
- Windows 10
- CPU-only execution
- ChromaDB 1.5.9
- Python 3.12.16
- Vector dimensions: 384
- Distance metric: cosine
- Maximum write batch: 256

### Automated Test Results

| Metric | Result |
|---|---:|
| Vector database tests | 36 passed |
| Vector database test duration | 9.38 seconds |
| Total regression tests | 67 passed |
| Regression test duration | 9.61 seconds |
| Failed tests | 0 |

### End-to-End Integration

The MiniLM embedding engine was successfully
integrated with persistent ChromaDB storage.

Verified operations:

- Document insertion
- Document upsert
- Semantic similarity search
- Metadata-filtered search
- Retrieval by ID
- Document update
- Document deletion
- Persistence across Python process restarts
- Embedding compatibility validation

### Real Model Integration Performance

| Metric | Run 1 | Run 2 |
|---|---:|---:|
| Documents written | 7 | 7 |
| Ingestion latency | 506.02 ms | 303.84 ms |
| End-to-end search latency | 65.34 ms | 29.93 ms |

The ingestion and search measurements exclude
initial model loading.

### Synthetic Vector Database Benchmark

| Total Records | New Records | Insert Latency | Write Throughput |
|---:|---:|---:|---:|
| 100 | 100 | 450.93 ms | 221.76 vectors/sec |
| 500 | 400 | 773.37 ms | 517.21 vectors/sec |
| 1000 | 500 | 1556.60 ms | 321.21 vectors/sec |

### Search Latency

| Total Records | Mean | Median | P95 |
|---:|---:|---:|---:|
| 100 | 9.43 ms | 7.90 ms | 16.24 ms |
| 500 | 4.47 ms | 4.28 ms | 5.61 ms |
| 1000 | 5.84 ms | 4.05 ms | 12.26 ms |

### Database Storage

| Total Records | Raw Vectors | Database Disk Size |
|---:|---:|---:|
| 100 | 0.15 MiB | 0.59 MiB |
| 500 | 0.73 MiB | 1.59 MiB |
| 1000 | 1.46 MiB | 4.31 MiB |

### Resource Usage

| Metric | Result |
|---|---:|
| Database initialization | 846.58 ms |
| Initial process RSS | 67.57 MiB |
| Final process RSS | 100.45 MiB |
| Initial available system RAM | 7.92 GiB |
| Final available system RAM | 7.88 GiB |
| Embedding model loaded during synthetic benchmark | No |
| Generative LLM calls | 0 |

### Persistence Verification

The first demonstration process inserted seven
documents and deleted one.

The second process successfully reopened the same
database and found six existing documents.

Physical database files and HNSW index files were
also verified.

### Observed Limitations

- Top-K retrieval can return weakly relevant documents.
- Minimum relevance thresholds are not yet implemented.
- Upsert operations may retain unspecified metadata keys.
- Explicit metadata replacement is pending.
- Benchmark measurements are from a single session.
- Synthetic vectors do not establish real-world retrieval quality.
- Memory measurements are snapshots, not continuous peaks.
- Database benchmark excludes embedding model memory.
- Concurrent write safety is not yet verified.
- Model revision labels are not full model fingerprints.

### Conclusion

Persistent CPU-only vector storage and retrieval are
functional on low-resource hardware.

All 67 automated regression tests passed.

The next milestone is semantic search, relevance
filtering and intelligent caching.
