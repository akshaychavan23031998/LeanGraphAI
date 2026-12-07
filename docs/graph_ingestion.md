# Graph ingestion — Phase 8.4.5

## Goal

Connect the existing PDF processing, deterministic extraction and graph
storage components without embedding or language-model inference.

```mermaid
flowchart TD
    A[PDF] --> B[DocumentEngine: force reprocess]
    B --> C[Validate complete chunk set and metadata]
    C --> D[DeterministicRelationshipExtractor]
    D --> E[Validate source spans and resource bounds]
    E --> F[Construct namespace-scoped nodes and triples]
    F --> G[BaseGraphStore]
    G --> H[NetworkX]
    G --> I[SQLite]
```

## Contract

`GraphIngestionEngine.ingest(path)` requests complete chunks from the existing
processor. For a duplicate PDF, it reprocesses the canonical source path and
checks that the canonical record's identity, hash and version remain unchanged.
`ingest_processed(result)` accepts a trusted processor result for integration tests
or callers that already have chunks.

The engine validates chunk count, metadata, unique IDs, page bounds, and source
spans. It completes extraction and validates all candidates before writing graph
records. It rejects nonzero reported model, embedding or vector usage.

Node names use normalized case-folded whitespace-normalized text and entity type
within a namespace; original surface text is preserved in evidence. This is exact
name matching, not semantic entity resolution. Each mention contributes source
evidence to its node. Edge evidence is the extracted statement. Duplicate
occurrences are merged by the graph stores' existing identity rules.

## Important boundaries

- This is append-only ingestion into a fixed corpus snapshot. Use a fresh graph
  store when the corpus changes. A processor result explicitly marked `updated`
  is rejected; this is not a persistent stale-version detector. A retry after a
  registry update can be marked `reprocessed`, so callers must maintain snapshot
  consistency. The document processor may mutate its registry before graph writes.
- Only each triple is atomic. A storage failure may leave earlier nodes or
  triples committed. There is no document-wide rollback or cross-store transaction.
- No automatic stale evidence deletion or corpus synchronization.
- No semantic entity resolution, alias linking, or general entailment checking.
- Source validation checks the supplied chunks, not independently reread PDF bytes.
- Rule coverage remains limited, including subject suffixes and `relies on`.
- Metrics are trusted provider reports, not a sandbox. The built-in deterministic
  provider makes no model calls. PDF chunking uses the installed local tokenizer.
- The demo uses fresh temporary databases, never the existing RAG registry or graph.
- Tests and real PDF measurements remain pending local execution.

## Run

```powershell
uv run --offline pytest tests/test_graph_ingestion.py -v
uv run --offline pytest tests/ -q
uv run --offline python examples/21_graph_ingestion.py
```

Pass explicit PDF paths to ingest multiple documents in the same temporary graph.
The default demo uses one PDF found beneath `data/uploads`.
