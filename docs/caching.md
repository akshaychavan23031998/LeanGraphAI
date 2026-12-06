
# LeanGraphAI Intelligent Retrieval Cache

## Overview

The intelligent cache reduces repeated computation
during document retrieval.

The initial implementation supports exact caching
and optional approximate semantic caching.

SQLite provides local persistent cache storage.

No Redis server or paid API is required.

## Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Build Scoped Cache Key]
    B --> C{Exact Cache Hit?}
    C -->|Yes| D[Return Cached Results]
    C -->|No| E[Generate Query Embedding]
    E --> F{Eligible Semantic Cache Hit?}
    F -->|Yes| G[Rerank Cached Candidates]
    G --> H{Enough Relevant Results?}
    H -->|Yes| I[Return Approximate Results]
    H -->|No| J[ChromaDB Retrieval]
    F -->|No| J
    J --> K[Relevance Filtering]
    K --> L[Persist Cache Entry]
    L --> M[Return Fresh Results]
```

## Exact Cache

An exact cache hit requires an identical query
and matching retrieval context.

The lookup does not require a new query embedding
or vector database similarity search.

## Semantic Cache

Semantic cache entries contain query embeddings
and candidate document embeddings.

A sufficiently similar query may reuse a cached
candidate set.

Candidate scores are recalculated against the
current query embedding.

Semantic reuse is approximate and may miss
documents outside the cached candidate set.

It is disabled by default and requires explicit
request-level opt-in.

Approximate semantic responses are not promoted
into exact cache entries.

## Cache Scope

Cache entries are isolated by:

- Database namespace
- Collection name
- Corpus version
- Embedding model
- Embedding revision
- Embedding dimensions
- Principal identifier
- Metadata filters
- Top-K
- Similarity threshold
- Candidate search configuration
- Cache schema version

The cache scope is not a replacement for
authentication or authorization.

## Configuration

| Property | Default |
|---|---|
| Cache enabled | True |
| Exact cache enabled | True |
| Semantic cache enabled | False |
| Semantic similarity threshold | 0.97 |
| TTL | 3600 seconds |
| Maximum active entries | 1000 |
| Semantic scan limit | 256 |

## Cache Invalidation

After changing indexed documents, callers must
invalidate the old cache scope and use an updated
corpus version before serving new queries.

Example:

```python
cache.invalidate()
```

A new CacheEngine instance should be created with
the updated corpus version.

TTL alone does not guarantee data freshness.

Automatic mutation tracking will be implemented
during document ingestion and version management.

## Resource Behavior

| Execution Path | Query Embedding | Vector Search |
|---|---|---|
| Exact hit | No | No |
| Semantic hit | Yes | No |
| Cache miss | Yes | Yes |

Preparing semantic cache entries requires an
additional candidate embedding batch.

The current vector engine may load its embedding
model during initialization to discover dimensions.
Zero inference on an exact cache hit does not mean
that cold application startup is model-free.

## Persistence

Development cache location:

    data/cache/retrieval_cache.sqlite3

Benchmark cache location:

    data/benchmarks/cache/

The complete data directory is excluded from Git.

## Security and Privacy

Cache files contain query text, document results
and potentially document embeddings.

The initial local implementation does not provide
encryption at rest or multi-user access control.

Private cache databases must not be shared or
committed to source control.

SHA-256 cache identifiers provide deterministic
keys, not encryption of stored content.

## Known Limitations

- Semantic similarity does not guarantee equivalent intent.
- Cached candidates may omit newly relevant documents.
- Corpus versions must be maintained by callers.
- Entry limits are not strict disk-byte limits.
- SQLite may retain allocated pages after deletion.
- Semantic cache preparation has additional compute cost.
- Semantic cache scanning is bounded but linear.
- Cache entries are not encrypted.
- Concurrent corpus mutation is not yet supported.
- Model fingerprints are not yet automatically verified.
- Cache backend errors may fall back to normal retrieval.

## Automated Testing

```bash
uv run --offline pytest tests/test_cache.py -v
```

## Demonstration

```bash
uv run --offline python examples/05_intelligent_cache.py
```

## Performance Benchmark

```bash
uv run --offline python benchmarks/benchmark_cache.py
```

## Future Improvements

- Automatic corpus version tracking
- Mutation-driven invalidation
- Query intent compatibility checks
- Cache admission policies
- Byte-based cache capacity
- Secure multi-user isolation
- Optional Redis backend
- Verified answer caching
- Cache quality evaluation
- End-to-end resource monitoring



## Baseline Performance Benchmark

Benchmark date: December 6, 2026

### Environment

- Intel Core i5-7200U
- 2 physical CPU cores
- 4 logical CPU cores
- 16 GB installed RAM
- Windows 10
- HDD-based persistent storage
- MiniLM embedding model
- ChromaDB 1.5.9
- Python SQLite

### Baseline Automated Tests

| Module | Passed |
|---|---:|
| Embeddings and similarity | 31 |
| Vector database | 36 |
| Semantic search | 20 |
| Intelligent cache | 31 |
| Total | 118 |

Total regression test duration: 11.17 seconds.

### Baseline Retrieval Performance

| Path | Mean Latency | Median Latency |
|---|---:|---:|
| Normal retrieval | 19.19 ms | 20.56 ms |
| Exact SQLite cache | 97.33 ms | 99.10 ms |
| Semantic cache | 16.01 ms | 15.11 ms |

The baseline exact cache avoided embedding generation
and vector similarity searches but was approximately
4.82 times slower than normal retrieval.

A likely contributing factor was updating the
last_accessed timestamp during every SQLite cache hit.

The individual causes were not independently isolated.

### Baseline Resource Usage

- Process RSS: 475.94 MiB
- Available system RAM: 7.47 GiB
- Cache database size: 36 KiB
- Generative LLM calls: 0

## Tiered Cache Optimization

The optimized cache introduces two storage levels.

```mermaid
flowchart TD
    A[Search Request] --> B[TieredCache]
    B --> C{L1 Memory Hit?}
    C -->|Yes| D[Return Cached Results]
    C -->|No| E{L2 SQLite Hit?}
    E -->|Yes| F[Promote to L1]
    F --> D
    E -->|No| G[Semantic Cache or Retrieval]
    G --> H[Persist to L2]
    H --> I[Populate L1]
    I --> J[Return Results]
```

### L1 Memory Cache

- Python OrderedDict
- Access-based LRU eviction
- TTL expiration
- Configurable maximum entry count
- Configurable estimated payload-byte budget
- Default capacity: 128 entries
- Default payload budget: 16 MiB
- Defensive copying of cached results
- Thread-safe individual memory operations
- No disk access on warm exact hits

### L2 Persistent Cache

- SQLite
- WAL journal mode
- Read-only exact-cache lookup
- TTL expiration
- Write-recency eviction
- Parameterized SQL
- Persistence across process restarts

The previous strict access-time LRU behavior is
intentionally replaced with write-recency eviction
for persistent entries.

### Resource Management

Only exact retrieval payloads are promoted into L1.

Semantic query embeddings and candidate embedding
matrices remain in persistent storage.

The memory byte budget estimates serialized payload
size, rather than total Python object memory.

### Consistency and Invalidation

Explicit scope invalidation through TieredCache
removes matching entries from both storage levels.

Cache entries retain their original expiration time
when promoted from L2 to L1.

L1 and L2 have independent capacity limits.

An unexpired L1 entry may remain reusable after
capacity-based eviction from L2.

Corpus version changes require a new cache scope.

The implementation currently targets one application
process managing the cache.

Multiple independent application instances must not
assume that their L1 caches are automatically coherent.

### Benchmark Commands

```bash
uv run --offline python benchmarks/benchmark_tiered_cache.py
```

### Optimization Targets

| Metric | Baseline | Target |
|---|---:|---:|
| Warm exact cache median | 99.10 ms | Below 1 ms |
| Persistent cache median | 99.10 ms | Below 20 ms |
| Exact-hit embedding calls | 0 | 0 |
| Exact-hit vector queries | 0 | 0 |

Targets require runtime verification.

### Remaining Limitations

- Automatic corpus version tracking is pending.
- Multiple-process L1 invalidation is not implemented.
- Cache writes and corpus mutations are not one transaction.
- Estimated memory limits are not strict RSS limits.
- SQLite WAL files can temporarily increase disk usage.
- Semantic cache correctness requires evaluation.
- Cache contents are not encrypted.
- Model fingerprints are not automatically verified.



## Verified Tiered Cache Performance

Benchmark date: December 6, 2026

### Hardware and Environment

- Intel Core i5-7200U
- 2 physical CPU cores
- 4 logical CPU cores
- 16 GB installed RAM
- Windows 10
- CPU-only execution
- HDD-based persistent storage
- Python 3.12.16
- ChromaDB 1.5.9
- all-MiniLM-L6-v2 embedding model

### Automated Test Results

| Module | Passed |
|---|---:|
| Embeddings and similarity | 31 |
| Vector database | 36 |
| Semantic search | 20 |
| Intelligent cache | 31 |
| Memory cache | 16 |
| Tiered cache | 16 |
| Total | 150 |

Total regression test duration: 14.73 seconds.

Failed tests: 0.

### Tiered Cache Benchmark

Each execution path was measured using 20 requests
against the same existing document collection.

| Execution Path | Mean | Median | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Normal retrieval | 19.1499 ms | 18.9421 ms | 14.9080 ms | 24.0115 ms |
| Optimized SQLite | 1.7845 ms | 1.6718 ms | 1.4850 ms | 3.1991 ms |
| Tiered L2 hit | 2.0097 ms | 1.9595 ms | 1.7021 ms | 2.6087 ms |
| Tiered L1 hit | 0.1995 ms | 0.1950 ms | 0.1010 ms | 0.3983 ms |

### Measured Performance Improvements

- L1 speed ratio versus normal retrieval: 97.14x
- L1 latency reduction versus normal retrieval: 98.97%
- Optimized SQLite speed ratio: 11.33x
- Exact-hit embedding calls: 0
- Exact-hit vector similarity queries: 0
- Cached output consistency: PASSED

All exact cache paths returned matching document
IDs, text, metadata and similarity scores.

### Baseline Comparison

| Metric | Original | Optimized |
|---|---:|---:|
| SQLite median latency | 99.10 ms | 1.6718 ms |
| Warm exact-cache latency | 99.10 ms | 0.1950 ms |

The original and optimized measurements were
recorded in different benchmark sessions.

### Repeated Original Benchmark

| Execution Path | Mean | Median |
|---|---:|---:|
| Normal retrieval | 17.93 ms | 17.96 ms |
| Exact cache | 0.34 ms | 0.32 ms |
| Semantic cache | 18.79 ms | 16.22 ms |

Observed exact-cache speed ratio: 56.97x.

Semantic cache preparation latency: 244.71 ms.

Semantic cache hits: 20 out of 20 requests.

The semantic cache avoids vector database queries,
but still requires query embedding generation.

Its performance advantage depends on the workload.

### Resource Consumption

| Metric | Result |
|---|---:|
| Combined process RSS | 470.86 MiB |
| Available system RAM | 7.56 GiB |
| L1 cache entries | 1 |
| Estimated L1 payload | 850 bytes |
| Configured L1 capacity | 128 entries |
| Configured L1 payload budget | 16 MiB |
| Persistent cache files | 24 KiB |
| Generative LLM calls | 0 |

### Optimization Target Verification

| Target | Actual | Status |
|---|---:|---|
| Warm cache below 1 ms | 0.1950 ms | PASSED |
| Persistent cache below 20 ms | 1.6718 ms | PASSED |
| Zero exact-hit embedding calls | 0 | PASSED |
| Zero exact-hit vector queries | 0 | PASSED |
| Regression suite | 150 passed | PASSED |
| Cached output consistency | Identical | PASSED |

### Benchmark Limitations

- Benchmarks use a small demonstration collection.
- Repeated queries represent warm-cache workloads.
- Model initialization is excluded from retrieval latency.
- Memory measurements are snapshots, not peak measurements.
- Serialized payload size does not represent total Python memory.
- Performance results are hardware and workload dependent.
- Semantic cache accuracy requires broader evaluation.
- Automatic corpus mutation invalidation remains pending.
- Multiple-process L1 cache coherence remains pending.

### Conclusion

The tiered cache successfully reduces repeated
retrieval computation and latency.

Removing SQLite access-time writes and introducing
a bounded in-memory LRU cache substantially improved
observed exact-cache performance.

The implementation preserves persistent storage,
TTL expiration, scoped cache invalidation and
exact retrieval result consistency.

All 150 automated tests passed.

Project 6 and its performance optimization
milestone are complete.
