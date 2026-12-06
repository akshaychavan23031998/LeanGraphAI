
# LeanGraphAI Multi-document Indexing and Retrieval

## Overview

The indexing module connects PDF document processing
with persistent vector storage.

It publishes successfully indexed document versions,
retrieves evidence from multiple PDF documents and
constructs source citations.

## Architecture

```mermaid
flowchart TD
    A[PDF Documents] --> B[DocumentEngine]
    B --> C[Token-Aware Chunks]
    C --> D[IndexEngine]
    D --> E[Stage Index Batch]
    E --> F[MiniLM Embeddings]
    F --> G[ChromaDB]
    G --> H[Verify Stored IDs]
    H --> I[Publish Index Registry]
    I --> J[Indexed Corpus Generation]
    J --> K[DocumentSearch]
    K --> L[Tiered Retrieval Cache]
    L --> M[Evidence and Citations]
```

## Configuration

| Property | Default |
|---|---|
| Collection | leangraph_pdf_documents |
| Maximum indexed documents | 100 |
| Maximum active chunks | 10000 |
| Indexing batch size | 32 |
| Search Top-K | 8 |
| Minimum similarity | 0.25 |

## Indexing Lifecycle

New documents are processed into chunks and assigned
a unique staging batch.

All vectors must be written and their IDs verified
before publishing the batch in the index registry.

Failed or retired batches are recorded for cleanup.

The indexed corpus generation advances only when
an index batch is published or a document is removed.

## Search Consistency

DocumentSearch restricts vector retrieval to active
published index batch IDs.

Unpublished and retired vectors are excluded.

Retrieved citations are validated against the active
document index manifest.

Direct low-level vector store searches do not provide
these publication guarantees.

## Cache Freshness

Cache keys include the index registry identity and
the published corpus generation.

Publishing or removing a document changes the
generation and prevents old cache entries from
being reused.

Old persistent cache entries remain subject to TTL
expiration and capacity eviction.

## Citations

Each evidence chunk contains:

- Citation identifier
- Document ID
- Filename
- Page number
- Document version
- Content fingerprint
- Chunk identifier
- Character offsets
- Retrieved text
- Similarity score

A citation identifies retrieved source text.
It does not establish that a generated claim is correct.

## Storage

Development index registry:

    data/indexing/registry.sqlite3

PDF vector collection:

    leangraph_pdf_documents

Document retrieval cache:

    data/cache/document_search.sqlite3

All private data directories remain excluded from Git.

## Testing

```bash
uv run --offline pytest tests/test_indexing.py -v
uv run --offline pytest tests/test_document_search.py -v
uv run --offline pytest tests/ -v
```

## Demonstration

```bash
uv run --offline python examples/07_multi_document_search.py
```

## Benchmark

```bash
uv run --offline python benchmarks/benchmark_document_search.py
```

## Known Limitations

- Single-process sequential index ownership is required.
- SQLite publication and ChromaDB writes are not one
  distributed transaction.
- Pending vector batches support cleanup and retry.
- Vector ID verification is not a full integrity audit.
- Index capacity limits apply to active published chunks.
- Temporary staging may consume additional disk space.
- Full model fingerprint verification remains pending.
- Document filtering is not an authorization mechanism.
- Deletion removes indexed evidence, not the original PDF.
- Source registry and indexed registry are separate.
- Top-K retrieval may not cover every relevant document.
- Multi-hop reasoning and generation are not implemented.
- Old cached data may remain on disk until eviction.
- Encryption and multi-user access control are pending.

## Next Phase

Context construction, model-provider abstraction,
local Ollama generation and grounded RAG responses.



## Verified Multi-document Indexing Benchmark

Benchmark date: December 6, 2026

### Environment

- Intel Core i5-7200U
- 2 physical CPU cores
- 4 logical CPU cores
- 16 GB installed RAM
- Windows 10
- Python 3.12.16
- CPU-only execution
- ChromaDB 1.5.9
- all-MiniLM-L6-v2
- SQLite persistent registries and cache

### Automated Test Results

| Module | Passed |
|---|---:|
| Previous regression tests | 185 |
| Index registry | 17 |
| Multi-document search | 16 |
| Total | 218 |

Total regression duration: 17.04 seconds.

Failed tests: 0.

### Indexed Corpus

| Metric | Result |
|---|---:|
| PDF documents | 6 |
| PDF pages | 18 |
| Published chunks | 29 |
| Physical vector records | 29 |
| Embedding dimensions | 384 |
| Indexed corpus generation | 6 |
| Initial indexing embedding calls | 6 |
| Generative LLM calls | 0 |

### Indexing Performance

| Document | Initial | Unchanged |
|---|---:|---:|
| ai_fundamentals.pdf | 1450.68 ms | 14.26 ms |
| knowledge_graphs.pdf | 968.12 ms | 13.81 ms |
| llm_fundamentals.pdf | 861.68 ms | 13.88 ms |
| machine_learning.pdf | 850.21 ms | 13.38 ms |
| rag_architecture.pdf | 998.91 ms | 14.31 ms |
| vector_databases.pdf | 966.00 ms | 14.08 ms |
| Total | 6095.60 ms | 83.72 ms |

The second execution detected all six documents
as unchanged.

No new chunks were indexed and no additional
indexing embedding calls were required.

The indexed corpus generation remained 6.

### Multi-document Retrieval

| Query Topic | Documents | Evidence Chunks |
|---|---:|---:|
| Artificial intelligence | 3 | 4 |
| Embeddings and vector databases | 5 | 8 |
| RAG architecture | 6 | 8 |
| Knowledge graphs | 3 | 8 |
| Project Cedar technologies | 6 | 8 |
| Single-document filtered search | 1 | 2 |

### Retrieval Performance

Each benchmark path was measured over 20 requests.

| Execution Path | Mean | Median |
|---|---:|---:|
| Normal retrieval | 26.6779 ms | 26.4088 ms |
| Warm exact cache | 2.2271 ms | 2.1368 ms |

Observed speed ratio: 12.36x.

Observed latency reduction: 91.91%.

### Exact Cache Verification

- Requests: 20
- Cache hits: 20
- Embedding calls: 0
- Vector similarity queries: 0
- Generative LLM calls: 0

Persistent exact cache reuse was also observed
during a separate execution of the example.

### Verified Capabilities

- Persistent multi-document indexing
- Document version-aware vector publication
- Unchanged document detection
- Multi-document semantic retrieval
- Document-specific retrieval filters
- Page-level citations
- Generation-scoped cache freshness
- Persistent exact cache reuse
- Simulated indexing failure recovery
- Staged vector exclusion
- Document update and deletion cache isolation
- Zero-LLM evidence retrieval

### Benchmark Limitations

- The corpus contains six small synthetic PDFs.
- Results do not establish large-scale performance.
- Model initialization is excluded from warm latency.
- Retrieval coverage is not equivalent to answer accuracy.
- Similarity scores are not factual confidence scores.
- Failure recovery was tested using simulated failures.
- Full abrupt-process termination recovery is pending.
- Concurrent multi-process index ownership is unsupported.
- Grounded answer generation is not implemented yet.
- Multi-hop graph reasoning remains a future milestone.

### Conclusion

Phase 7.2 successfully connects document processing,
embedding generation, persistent vector storage,
semantic search, tiered caching and source citations.

All 218 automated regression tests passed.

The next milestone is model-independent local
RAG generation with evidence-aware context assembly.
