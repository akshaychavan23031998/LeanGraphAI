# Entity resolution — Phase 8.5

## Design

Resolution is local-first, deterministic and separate from graph storage.
`ResolutionRequest` binds a source-validated `EntityMention` to a bounded set of
same-namespace, same-type `GraphNode` candidates. `ResolutionResult` independently
checks claimed exact and alias matches, forbids choosing an ambiguous identity,
and never authorizes a merge based solely on a soft score.

| Subphase | Implementation |
| --- | --- |
| 8.5.1 | Frozen request/result/config contracts and provider interface |
| 8.5.2 | `ExactEntityResolver` (canonical names and registered aliases) |
| 8.5.3 | `SimilarityEntityResolver` (bounded lexical suggestions) |
| 8.5.4 | `ContextualRelationshipExtractor` (adjacent definite references) |
| 8.5.5 | `ResolvingGraphIngestionEngine` (opt-in preflight and conflict reporting) |
| 8.5.6 | Paired six-PDF development evaluation |

## Public API

```python
from leangraph_ai.resolution import (
    ResolutionConfig, ResolutionRequest, ExactEntityResolver,
    SimilarityEntityResolver, ContextualRelationshipExtractor,
    ResolvingGraphIngestionEngine,
)

# source: existing ExtractionRequest; mention: EntityMention validated against it.
# candidates: complete eligible tuple of GraphNode records.
result = ExactEntityResolver().resolve(ResolutionRequest(source, mention, candidates))
ranked = SimilarityEntityResolver().resolve(ResolutionRequest(
    source, mention, candidates, ResolutionConfig(allow_similarity=True),
))
```

`selected_node` is present only for one eligible exact/alias match. The lexical
resolver first performs exact/alias matching, then (when explicitly enabled) ranks
unresolved candidates by 70% character-bigram Dice and 30% token Jaccard. The
score is a lexical ranking signal, not a calibrated identity probability. Ties
are sorted by ID; no lexical result selects an identity. Default threshold 0.65.

Resource defaults: 64 candidates, hard maximum 512, 64 aliases per candidate,
262,144 aggregate candidate name/alias characters. Oversized requests fail rather
than silently dropping a competitor. No embeddings, vector queries, model calls,
new dependencies or paid tokens are needed.

## Contextual relationships

Opt in by choosing `ContextualRelationshipExtractor(vocabulary, ...)` in place of
`DeterministicRelationshipExtractor`. A supplied `ResolutionConfig` with
`allow_context=False` disables the extension. No default extraction behavior is
changed. The context extension requires:

1. Adjacent, complete, supported statements inside the same original chunk, with
   no intervening paragraph break. A first sentence beginning at a nonzero
   chunk offset cannot serve as an antecedent, because it may be a fragment.
2. Exactly one compatible named antecedent in the preceding sentence and an
   explicit, already-extracted anchor fact: a collection used by an entity or a
   pipeline with explicit ownership. No resolution when entity extraction was
   truncated.
3. A definite reference `the collection` or `the pipeline` followed by `uses`
   and one named model with an approved suffix. A narrow coordinated retrieval
   phrase (retrieve up to N passages and attach document/page citations) is
   also supported. Other coordinated syntax is deliberately unsupported.
4. Complete combined evidence within the existing evidence-size limit. The
   candidate uses the actual antecedent mention and actual model mention; it
   never fabricates a mention or rewrites the source text. Its heuristic
   confidence is capped at 0.8 and is not a calibrated probability.

Example:

```
Atlas Pipeline uses atlas_docs. The collection uses Atlas-Mini embeddings.
```

The explicit first relationship and the additional `atlas_docs uses Atlas-Mini`
relationship are both retained. The latter cites the entire two-sentence span.
No permanent alias named `the collection` is created. Pronouns, implicit ownership,
unknown antecedents, cross-chunk or cross-page references, and general discourse
resolution remain unsupported. The grammar is narrow and development-corpus
informed, not a general-purpose coreference model.

## Graph integration

```python
provider = ContextualRelationshipExtractor(vocabulary, use_default_rules=False)
engine = ResolvingGraphIngestionEngine(document_engine, graph_store, provider,
                                      ingestion_config)
result = engine.ingest(pdf_path)
```

The legacy `GraphIngestionEngine` remains unchanged in behavior. The optional
subclass resolves recognized named mentions against the existing graph using
complete exact name/alias lookup, preserves the chosen canonical ID, and attaches
the exact new mention evidence. New identities use the existing scoped ID policy.
A candidate collision, disabled alias or limit violation fails during preflight,
before document writes. Distinct existing nodes are never merged or deleted.
Similarity suggestions are not used for ingestion. Competing ownership or
maintenance claims are retained and reported as warnings, not silently overwritten;
multiple owners may be legitimate. Existing evidence is preserved.

Single-writer snapshot contract: this is not a multi-writer transaction, and
resource/storage errors during writes can still leave earlier triples committed.
Use an isolated fresh snapshot for changed documents; corpus-version tracking,
old-evidence removal and transactional document replacement are not implemented.
The existing graph name policy can conflate homonyms if callers use a namespace
without adequate identity separation. Graph aliases must be trusted/caller-curated.

## Verification

```powershell
uv run --offline pytest tests/test_exact_resolver.py tests/test_similarity_resolver.py tests/test_context_resolver.py tests/test_resolution_graph_integration.py tests/test_pdf_resolution_evaluation.py -v
uv run --offline pytest tests/ -q
uv run --offline python examples/25_exact_entity_resolution.py
uv run --offline python examples/26_contextual_graph_resolution.py
uv run --offline python benchmarks/benchmark_exact_resolution.py
uv run --offline python benchmarks/benchmark_pdf_resolution.py
```

The paired benchmark processes the six PDFs once using the pinned local tokenizer,
then compares an explicit-only and opt-in contextual SQLite graph. Both are isolated
temporary snapshots, with repeat-ingestion, reopen, integrity, and exact node/edge
source checks. The original 18-target checklist is unchanged. The previously
reviewed extra triple is reported separately. Recall is a development coverage
metric, not exhaustive precision/F1, and the PDFs are not held out.

See `docs/entity_resolution_evaluation.md` for measured diagnostic results and
limitations. Run the production benchmark on the pinned Windows environment before
marking Phase 8.5 complete.
