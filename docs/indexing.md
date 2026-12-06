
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
