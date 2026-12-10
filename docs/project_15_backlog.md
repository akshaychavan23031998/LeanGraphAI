# Project 15 — Root-Level Vector Storage Security and Architecture Improvements

Future milestone only; not implemented by Project 14.

## Security

- Resolve all four outstanding ChromaDB vulnerabilities and monitor official patched releases.
- Reassess persisted configuration, local filesystem boundaries and supported-platform dependency audit coverage.

## Architecture

- Evaluate the current vector-store abstraction, SQLite + NumPy and other maintained embedded alternatives.
- Compare exact and approximate nearest-neighbor retrieval, scalability, memory and storage requirements.
- Preserve public interfaces where feasible.

## Data compatibility

- Evaluate workspace migration while preserving document identifiers, embeddings and metadata where feasible.
- Provide safe migration or rebuild workflows with backup and rollback support.

## Performance and quality

- Benchmark retrieval, indexing, ingestion, memory on low-resource laptops and larger collections.
- Compare retrieval quality across candidate stores.

Additional functionality remains to be defined by the project owner. The eventual release may be 0.1.1, 0.2.0 or another version depending on compatibility impact; no date or version is committed.
