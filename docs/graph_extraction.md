# LeanGraphAI Knowledge Extraction

## Phase 8.4.1 — Evidence provenance hardening

Before automatic PDF extraction, graph evidence must retain the exact source occurrence that supplied it.

### Previous behavior

Evidence identity included document ID, document version, content hash, page, character offsets and text. It excluded filename and chunk ID. Distinct overlapping chunks could therefore collapse to one evidence record. SQLite retained the first record's source metadata, even when a different relationship referenced the other occurrence.

### Updated behavior

Evidence identity version 2 includes the filename and chunk ID in addition to all previous identity fields. The temporary citation label is still excluded. Node IDs and edge IDs are unchanged.

```mermaid
flowchart TD
    A[Document page and text span] --> B[Chunk A]
    A --> C[Chunk B]
    B --> D[Evidence occurrence A]
    C --> E[Evidence occurrence B]
    D --> F[Graph relationship]
    E --> F
```

Distinct source occurrences remain distinct. Exact occurrences with different presentation labels still deduplicate, and SQLite preserves each association's label. Graph statistics now count distinct provenance-aware occurrences, not necessarily independent facts. Overlapping chunks can refer to the same underlying fact; they must not be counted as independent corroboration.

### SQLite compatibility

SQLite graph schema version is now 2. The table layout is unchanged, but the evidence identity format is incompatible with version 1. Opening an older graph database fails explicitly rather than mixing identity formats. No automatic migration or deletion occurs. Preserve old files and rebuild into a new database using original sources when needed. Previously discarded provenance cannot be recovered from the database alone.

### Verification

Run:

```powershell
uv run --offline pytest tests/test_graph_provenance.py -v
uv run --offline pytest tests/ -q
uv run --offline python examples/17_persistent_graph.py
```

New regression tests cover source identity, both storage backends, evidence merging, separate relationships, idempotency, path provenance, SQLite reopening, and rejection of legacy schema versions without deleting stored records.

Results are pending local verification. No new runtime dependencies or generative models are required.

### Remaining limitations

This change preserves structural source metadata; it does not establish that the source text actually occurs in the indexed PDF or that the text entails the graph relationship. Source validation against active document versions, stale evidence removal, extraction accuracy, entity resolution and bounded multi-hop traversal are future work. More distinct occurrences can consume additional evidence capacity. Schema version 1 databases are not migrated by this implementation.

## Phase 8.4 roadmap

- [ ] 8.4.1 Evidence provenance hardening and local verification
- [ ] 8.4.2 Extraction schemas and provider interface
- [ ] 8.4.3 Deterministic entity extraction
- [ ] 8.4.4 Deterministic relationship extraction
- [ ] 8.4.5 PDF-to-graph ingestion
- [ ] 8.4.6 Six-PDF evaluation
