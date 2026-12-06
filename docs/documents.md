
# LeanGraphAI Document Processing

## Overview

The document processing module converts local PDF
documents into structured, token-aware text chunks
with source provenance.

It supports document fingerprinting, duplicate
detection, document versioning and persistent
metadata management.

## Architecture

```mermaid
flowchart TD
    A[Local PDF] --> B[Read PDF Snapshot]
    B --> C[SHA-256 Fingerprint]
    C --> D{Registry Lookup}
    D -->|Unchanged| E[Skip Processing]
    D -->|Duplicate Content| F[Return Existing Record]
    D -->|New or Updated| G[PDF Text Extraction]
    G --> H[Page-Aware Token Chunking]
    H --> I[Document Chunks]
    I --> J[SQLite Registry]
    J --> K[Processing Result]
    K --> L[Future Vector Indexing]
```

## Dependencies

- pypdf 6.21.2
- Existing Transformers tokenizer
- Python SQLite
- Python hashlib

No new embedding or generative model is required.

## Default Configuration

| Setting | Default |
|---|---:|
| Maximum PDF size | 25 MiB |
| Maximum pages | 300 |
| Maximum extracted characters | 2000000 |
| Maximum registered documents | 100 |
| Maximum chunks per document | 2000 |
| Chunk size | 200 tokens |
| Chunk overlap | 40 tokens |
| Embedding sequence budget | 256 tokens |
| Tokenizer | all-MiniLM-L6-v2 |

## Document Identity

The document identifier is derived from the normalized
absolute source path.

SHA-256 of the file contents identifies its current
content fingerprint.

The processing signature identifies the configured
tokenizer and chunking configuration.

Changing the processing configuration requires
reprocessing the document.

## Document Lifecycle

| Operation | Behavior |
|---|---|
| New document | Create version 1 |
| Unchanged document | Skip extraction and chunking |
| Changed document | Increment document version |
| Duplicate content | Return existing document record |
| Force reprocessing | Reconstruct unchanged chunks |
| Delete document | Remove registry metadata |

Deleting registry metadata does not delete
the original source document.

## Corpus Version

The registry maintains a persistent corpus generation.

It increases when documents are created, updated
or removed.

Unchanged documents and duplicate detection do
not increase the corpus generation.

This generation currently represents the processed
document registry, not the indexed vector collection.

Index consistency and automatic cache invalidation
will be implemented during Phase 7.2.

## Token-Aware Chunking

Text is divided into overlapping token windows.

The tokenizer provides character offsets so that
chunks preserve the original extracted text.

Chunks do not cross PDF page boundaries.

Each chunk is retokenized to validate its token budget.

The initial tokenizer is configurable but must remain
compatible with the embedding model used for indexing.

## Chunk Provenance

Each chunk contains:

- Chunk ID
- Document ID
- Document version
- Content hash
- Filename
- PDF page number
- Chunk index
- Page-relative character offsets
- Token count
- Original extracted chunk text

Character offsets reference the extracted page text,
not the raw PDF bytes.

## Storage

Development PDF location:

    data/uploads/

Document metadata registry:

    data/documents/registry.sqlite3

Benchmark registries:

    data/benchmarks/documents/

All data directories are excluded from Git.

## Testing

```bash
uv run --offline pytest tests/test_documents.py -v
```

## Demonstration

```bash
uv run --offline python examples/06_document_processing.py
```

## Benchmark

```bash
uv run --offline python benchmarks/benchmark_documents.py
```

## Current Scope and Limitations

- Text-based PDFs only.
- OCR is not implemented.
- Encrypted PDFs are not supported.
- Complex table reconstruction is not implemented.
- PDF text extraction may not preserve visual reading order.
- Input size limits do not guarantee bounded parser memory.
- Untrusted PDF sandboxing is not implemented.
- Document identity is path-based.
- Moving a document changes its source identity.
- Duplicate files are not registered as separate aliases.
- Registry stores metadata, not full historical versions.
- Generated chunks are returned in memory.
- Unchanged chunks can be reconstructed by force reprocessing.
- Custom loader and tokenizer fingerprints are not automatic.
- Document registry and vector indexing are not yet coordinated.
- Concurrent document lifecycle operations are not supported.
- No authentication or encryption at rest.

## Next Phase

Multi-document vector indexing, retrieval,
source citations and automatic cache invalidation.



## Verified Document Processing Benchmark

Benchmark date: December 6, 2026

### Hardware and Environment

- Intel Core i5-7200U
- 2 physical CPU cores
- 4 logical CPU cores
- 16 GB installed RAM
- Windows 10
- Python 3.12.16
- pypdf 6.21.2
- all-MiniLM-L6-v2 tokenizer
- CPU-only execution
- HDD-based persistent storage

### Automated Test Results

| Metric | Result |
|---|---:|
| Document processing tests | 35 passed |
| Document test duration | 1.72 seconds |
| Complete regression suite | 185 passed |
| Regression test duration | 15.12 seconds |
| Failed tests | 0 |

### Test Dataset

The benchmark uses six original educational PDFs
containing interconnected fictional Project Cedar
facts for future RAG and GraphRAG experiments.

| Document | Pages | Chunks | File Size |
|---|---:|---:|---:|
| ai_fundamentals.pdf | 3 | 5 | 5893 bytes |
| knowledge_graphs.pdf | 3 | 5 | 5644 bytes |
| llm_fundamentals.pdf | 3 | 4 | 5672 bytes |
| machine_learning.pdf | 3 | 4 | 5748 bytes |
| rag_architecture.pdf | 3 | 6 | 5772 bytes |
| vector_databases.pdf | 3 | 5 | 5778 bytes |
| Total | 18 | 29 | 34507 bytes |

### Initial Document Processing

| Metric | Result |
|---|---:|
| Input PDFs | 6 |
| Successfully created documents | 6 |
| Failed documents | 0 |
| Total pages | 18 |
| Generated chunks | 29 |
| Total chunk tokens including overlap | 4116 |
| Initial corpus version | 0 |
| Final corpus version | 6 |
| Embedding inference calls | 0 |
| Generative LLM calls | 0 |

All six documents were successfully extracted
and registered.

No empty pages were reported during initial
document extraction.

### Persistent Registry Verification

The document processing example was executed
a second time against the same registry.

| Metric | Result |
|---|---:|
| Existing documents | 6 |
| Unchanged documents | 6 |
| Newly created documents | 0 |
| Updated documents | 0 |
| Newly generated chunks | 0 |
| Failed documents | 0 |
| Initial corpus version | 6 |
| Final corpus version | 6 |

All previously registered documents were recognized
without repeating text extraction or chunking.

### Warm Document Processing Benchmark

The tokenizer was initialized before measuring
individual document processing latency.

| Document | Processing Latency |
|---|---:|
| ai_fundamentals.pdf | 179.03 ms |
| knowledge_graphs.pdf | 174.27 ms |
| llm_fundamentals.pdf | 174.47 ms |
| machine_learning.pdf | 196.08 ms |
| rag_architecture.pdf | 173.00 ms |
| vector_databases.pdf | 182.95 ms |

### Performance Summary

| Metric | Result |
|---|---:|
| Tokenizer initialization | 10568.21 ms |
| Total warm processing time | 1079.79 ms |
| Mean document processing | 179.97 ms |
| Median document processing | 176.75 ms |
| Median unchanged detection | 11.28 ms |
| Observed median speed ratio | 15.67x |
| Observed latency reduction | 93.62% |

### Resource Consumption

| Metric | Result |
|---|---:|
| Initial process RSS | 39.32 MiB |
| Final process RSS | 384.68 MiB |
| Available system RAM | 8.09 GiB |
| Registry disk usage | 24 KiB |
| Embedding inference calls | 0 |
| Generative LLM calls | 0 |

### Verified Capabilities

- PDF text extraction
- SHA-256 content fingerprinting
- Page-aware token chunking
- Original extracted text preservation
- Source provenance metadata
- Persistent document registration
- Unchanged document detection
- Document version management
- Corpus generation tracking
- Duplicate content detection through automated tests
- Document deletion through automated tests
- Private data directory Git protection

### Benchmark Limitations

- The dataset contains six small text-based PDFs.
- Results do not establish large-document scalability.
- Memory measurements are snapshots, not peak measurements.
- Cold tokenizer initialization is excluded from warm timings.
- Tokenizer initialization incurs substantial library overhead.
- Unchanged detection still reads and hashes source files.
- OCR and scanned PDF processing are not implemented.
- Registry metadata does not persist full chunk bodies.
- Vector indexing is not yet connected to document processing.
- Registry corpus version does not yet represent a committed
  vector index generation.
- Concurrent document lifecycle operations remain unsupported.

### Conclusion

The document processing module successfully converts
local PDFs into structured token-aware chunks with
source provenance and persistent document metadata.

All 185 automated regression tests passed.

Phase 7.1 is complete.

The next milestone is multi-document vector indexing,
retrieval, citation construction and cache invalidation.
