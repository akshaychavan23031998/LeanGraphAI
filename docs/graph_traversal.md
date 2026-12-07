# Bounded Multi-Hop Graph Traversal

Phase 8.6.1–8.6.7, based on committed Phase 8.5 (`178f429`).

## Scope

- Validated traversal configuration, step constraints, paths and results.
- Deterministic bounded BFS and iterative DFS over the graph storage interface.
- Shortest-hop search using BFS, including equal-length alternatives.
- Outgoing, incoming and mixed-direction walks; predicate and destination-type constraints.
- Exact original edge evidence, deduplicated by evidence identity, and per-path cycle prevention.
- Bounded backend adjacency reads, resource counters, explicit incomplete results and stable path ranking.
- Synthetic backend parity and actual six-PDF structured query evaluation.

No model inference, embedding, vector search, graph writes or new runtime dependencies are required. The package does not translate natural-language questions into query plans or synthesize answers. Those are later integration responsibilities.

## Public API

```python
from leangraph_ai.traversal import (
    GraphTraversalEngine, TraversalConfig, TraversalRequest,
    TraversalStep, TraversalPath, TraversalResult,
)

# graph is an existing BaseGraphStore in a stable, trusted snapshot.
engine = GraphTraversalEngine(graph)
start = engine.resolve_node("Cedar Search", namespace="cedar", entity_type="project")
request = TraversalRequest(
    start_id=start.entity_id,
    namespace="cedar",
    steps=(
        TraversalStep("contains", target_type="component"),
        TraversalStep("uses", target_type="collection"),
        TraversalStep("uses", target_type="model"),
        TraversalStep("maintained_by", target_type="person"),
    ),
    config=TraversalConfig(max_hops=4),
)
result = engine.search(request)
if not result.complete:
    print("Incomplete search:", result.stop_reason)
elif not result.paths:
    print("No path in the requested graph scope")
elif len(result.endpoint_ids) != 1:
    print("Multiple endpoints; preserve alternatives for review")
else:
    print(result.paths[0].nodes[-1].name)
    for path in result.paths:
        for edge, direction in zip(path.edges, path.directions):
            print(edge.predicate, direction, edge.evidence)
```

The graph must already contain the extracted relationships and use the requested namespace. The example illustrates a structured query plan, not a hardcoded answer in the engine.

## Search semantics

- Resolve an exact name or registered alias only when it identifies one node in the selected namespace/type. Missing or competing names raise `GraphStoreError`. No lexical score automatically selects a node.
- `target_id` and `target_type`, when both supplied, are conjunctive conditions.
- With no target or explicit steps, enumerate nonzero-hop simple paths within the hop limit. With a target, a matching path terminates at its first qualifying endpoint. With a step sequence, only paths satisfying the entire sequence qualify.
- An unrestricted hop accepts all predicates or the provided `predicates` tuple. A `TraversalStep` specifies one predicate, direction and optional destination entity type. Step constraints replace global direction/predicate filters.
- Incoming traversal follows an original edge backwards. `TraversalPath.directions` preserves that orientation; `edge.source_id` and `edge.target_id` are never reversed or relabelled.
- Cycles and self-loops are excluded by per-path visited identities. Distinct routes through a shared node and parallel predicates remain distinct paths.
- BFS shortest-only mode examines a complete depth level before expanding it. All matching paths at the first qualifying depth are ranked. DFS cannot claim shortest-path proof.
- Rank by hop count ascending, weakest-edge confidence descending, original edge IDs and directions. Confidence is a ranking heuristic, not a probability that a conclusion is true.
- `result.evidence` deduplicates original source evidence by the existing `evidence_id`. Overlap across separate chunks retains their distinct provenance. Every path retains its original edges and the edge-to-evidence associations.
- `complete` means complete **within the query's stated graph scope and semantics**, not that all world facts were extracted. `shortest_proven` additionally requires a complete shortest-only search with at least one path. An empty complete result means no matching path in scope, not that a real-world relationship is false.
- When any resource budget prevents completion, `complete=False` and `stop_reason` describe the limit. Results are partial and cannot establish uniqueness, absence or globally best ranking. A caller must not render them as a definitive answer. An expansion interrupted by a budget discards its not-yet-enqueued children.

## Resource controls

| Limit | Default | Maximum |
|---|---:|---:|
| Hop depth | 4 | 12 |
| Expanded paths | 512 | 10000 |
| Examined edges | 4096 | 50000 |
| Queued paths | 512 | 4096 |
| Returned paths | 64 | 512 |
| Minimum edge confidence | 0.0 | 1.0 |

`BaseGraphStore.bounded_edges` is a new non-abstract compatible method. It returns an edge-ID-sorted prefix and supports a singleton predicate and incoming direction. NetworkX uses a bounded heap over existing edge references; SQLite applies SQL `LIMIT` before loading edge evidence payloads. Search requests the remaining edge budget plus one sentinel to detect incompleteness, shared across both directions. Existing unbounded methods and storage schema remain unchanged. Third-party backends inherit a fallback which may materialize full adjacency; override the method for native resource control.

The counters bound algorithmic work and queued/returned paths, not total heap bytes, query wall-clock time or database query planner scans. Backend graph limits still apply. High-degree NetworkX adjacency may be scanned to determine its sorted prefix. SQLite can still scan or sort rows to satisfy SQL ordering. Name lookup and node payload loading are not separately byte-budgeted. There is no strict RSS or time guarantee.

Native backend revisions are checked before and after a search. Observed changes cause an error rather than a mixed-revision answer. This is optimistic detection, not a transactional read snapshot spanning all calls. Use a stable snapshot/single-writer coordination; the name resolution call is separate from traversal. Third-party stores without a revision property require caller-provided consistency. Graph corpus synchronization and document replacement remain pending from Phase 8.5.

## Verification commands

```powershell
uv run --offline pytest tests/test_traversal.py tests/test_pdf_traversal_evaluation.py -v
uv run --offline pytest tests/ -q
uv run --offline python examples/28_graph_traversal.py
uv run --offline python benchmarks/benchmark_graph_traversal.py
uv run --offline python benchmarks/benchmark_pdf_traversal.py
```

The two new test files contain 77 cases. The previously verified Windows suite contains 897 tests, giving an expected total of 974. The full Windows regression suite must be run before committing this implementation.

## Sandbox validation (not Windows performance)

The local sandbox ran Python 3.13.5 rather than the repository's pinned Python 3.12 environment. An import-only ChromaDB shim permitted importing the unrelated retrieval package; no ChromaDB operations were exercised. The shim is not included in the deliverable. The relevant graph/extraction/resolution/document/traversal suite passed 628 tests, including all 77 new cases. This does not replace the full production regression suite.

### Synthetic branching benchmark

74 nodes, 136 directed edges, 64 distinct three-hop routes, 30 measured requests per mode and backend (180 requests total). Each synthetic edge has a source record. Timings include traversal and result validation, excluding construction and graph build.

| Backend | Search | Median (ms) | P95 (ms) | Peak queued paths |
|---|---|---:|---:|---:|
| NetworkX | BFS | 0.9271 | 1.0098 | 64 |
| NetworkX | DFS | 0.9349 | 0.9540 | 15 |
| NetworkX | Shortest BFS | 0.9701 | 0.9977 | 64 |
| SQLite | BFS | 6.3507 | 8.2616 | 64 |
| SQLite | DFS | 6.5606 | 7.5772 | 15 |
| SQLite | Shortest BFS | 6.3092 | 8.5888 | 64 |

Each search expanded 73 paths and examined 136 edges. All returned the same ranked paths. Backend parity, budget stopping, revision preservation and original evidence passed. These are sandbox timings, not measurements on the user's laptop. Peak queued paths is not peak process memory.

### Six-PDF diagnostic

The actual uploaded fictional PDFs were ingested into a fresh temporary SQLite graph using the existing deterministic `FakeTokenizer` for this isolated diagnostic. This differs from production MiniLM token boundaries. The production CLI uses the normal local tokenizer; no fake tokenizer is included in or used by the CLI benchmark.

- 18 diagnostic chunks; 19 nodes; 13 unique edges; 103 evidence records.
- 15/18 relationship targets matched (83.33% development coverage); no unexpected additional predictions beyond the reviewed Phase 8.5 extra.
- 15 independently annotated structured query cases passed (10 positive, 5 no-path), 20 rounds, 300 validated requests.
- Lookup, traversal and evidence validation median 0.6171 ms, P95 1.3131 ms; peak queued paths 3.
- Four-hop route and three-hop shortcut from Cedar Search to Dev Sen, reverse route, collection/pipeline/runtime ownership, predicate filtering and hop bounds passed.
- Source provenance, SQLite reopen, integrity, unchanged revision and cleanup passed.
- Zero embedding, vector-search and generative model calls/tokens.

The six-PDF benchmark uses committed vocabulary and the original 18-target annotations to verify the extraction baseline. Query plans and expected endpoints are test annotations; they never populate the graph. The actual production run should reproduce 29 chunks and the prior Phase 8.5 coverage, and pass all 15 query cases. These are development fixtures, not a held-out benchmark or evaluation of arbitrary natural-language answering. Three unresolved extraction targets remain outside supported graph traversal. The temporary evaluation databases are deleted; project data is untouched.
