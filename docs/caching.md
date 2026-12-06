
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