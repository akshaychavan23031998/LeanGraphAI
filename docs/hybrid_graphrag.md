# Hybrid retrieval and integrated GraphRAG (phases 8.7–8.8)

## Architecture

```mermaid
flowchart TD
    Q[Question] --> P[Bounded query interpretation]
    P --> R[Execution route]
    R --> G[Exact graph entity lookup and typed path search]
    R --> V[Existing intelligent vector RAG]
    G --> F[Exact source-span validation and evidence fusion]
    V --> F
    F --> A[Validated answer or abstention]
    A --> E[Supporting citations, paths and execution counters]
```

The `leangraph_ai.hybrid.HybridEngine` combines the existing traversal engine
and `IntelligentRAGEngine`. It does not change either backend or install
additional dependencies. The default `auto` route performs no embedding or
generative inference when a supported graph template can be executed.

### Public usage

Construct the engine with a graph, existing intelligent vector RAG instance,
and a mapping of raw `DocumentChunk.id` to the corresponding immutable chunk.
The chunk catalog must cover the same complete published corpus used to build
the graph. The graph and index must remain unchanged for the engine's lifetime.

```python
from leangraph_ai.hybrid import HybridEngine

engine = HybridEngine(graph, vector_rag, chunks_by_id, namespace="default")
result = engine.ask("Who owns a named project?", mode="auto")
print(result.status, result.answer)
for citation in result.citations:
    print(citation.label)
```

The example is illustrative; the named project must be an existing exact
identity in the graph. No example answers are hardcoded in the engine.

| Mode | Policy |
|---|---|
| `graph` | Exact entity/registered alias, typed predicate path, no vector calls. |
| `vector` | Existing intelligent RAG, accept only validated factual answers. |
| `hybrid` | Compare graph and vector results for supported templates; merge exact spans. |
| `auto` | Supported graph grammar uses graph only; other questions use vector RAG. |

Unknown/ambiguous graph identities, conflicting endpoints, no-path results,
and incomplete searches cannot be silently converted to definitive facts.
A recognized graph query with no complete qualifying path is not replaced by
a vector guess. In forced hybrid mode, graph ambiguity, conflict or an
incomplete search short-circuits before vector work. The `auto` route does not
look for vector-side conflicts on a graph-only query. Conflict checks are
bounded to the selected routes and available graph/retrieved evidence.

### Query interpretation and multi-hop plans

Supported English patterns include direct owner/maintainer and model lookup,
project pipeline owner, collection owner through a pipeline, and embedding
model maintainer through direct model or collection paths. Multiple permitted
path templates are checked before accepting a single endpoint. The grammar is
intentionally narrow; entity linking uses exact names or registered aliases.
Pipeline and embedding descriptors are checked conservatively using node names
and the original model-use edge evidence. This is not a general semantic
parser, a subtype ontology, or unrestricted natural-language reasoning.

### Evidence and resource boundaries

- Each active raw chunk identity is matched against the vector registry's
  batch-prefixed stored IDs, document ID, filename, version and hash.
- Every returned graph/vector span must exactly match the original chunk text
  and its document/page/version/offset identity.
- Exact duplicate spans are merged; overlapping but non-identical spans remain
  separate. Graph proofs are listed first, then vector evidence. Graph proof
  is not assigned an artificial cosine similarity.
- Evidence is relabelled for presentation; `result.citations` includes only
  answer-support sources. `result.evidence` can include retrieval context.
  Paths retain their original graph evidence.
- The existing vector answer validator is reused. A response must contain
  recognized citations matching its validated source records. Extractive
  passages are not claimed as verified answers.
- Source catalog limits: 10,000 chunks and 64 MiB of UTF-8 text. Default fused
  evidence limits: 256 spans and 2 MiB of text. Exceeding evidence bounds raises
  `RetrievalError` rather than dropping mandatory proof.
- Traversal uses existing `TraversalConfig`; expansion/edge/path budgets are
  shared across alternative plans. Each plan is bounded by the frontier/hop
  limits. A budget stop means incomplete, not proof of absence.
- One hybrid engine serializes requests. Graph revision and published index
  snapshot are checked before/after each query. Stale state requires rebuilding.
- Existing exact vector cache can be enabled; the example disables approximate
  semantic reuse. No hybrid answer cache is introduced.
- No LLM by default. Optional generation is explicitly enabled through the
  existing intelligent vector RAG/BYOM path, not a new graph synthesis model.

The source catalog is a trusted caller input. The engine validates returned
proofs but does not establish graph-wide extraction completeness, alias truth,
semantic entailment of arbitrary manually inserted edges, or an atomic
cross-store publication transaction. Full corpus synchronization and graph
replacement remain separate future work. These are bounded logical resource
limits, not a hard wall-clock or total RAM guarantee.

## Execute on the production local environment

```powershell
uv run --offline pytest tests/test_hybrid_engine.py tests/test_hybrid_evaluation.py -v
uv run --offline pytest tests/ -q
uv run --offline python examples/30_hybrid_graphrag.py
uv run --offline python benchmarks/benchmark_hybrid_graphrag.py --rounds 3
```

The benchmark builds fresh temporary document, vector, cache and graph stores
from the six original PDFs under `data/uploads`. Existing project stores are
not modified. It uses the existing local MiniLM embedding provider and pinned
local tokenizer; no downloads or LLM calls. Model weight revision remains
unspecified in the existing embedding provider (the tokenizer revision is
pinned separately). It prints setup timings, per-question outcomes, median and
P95 query latency, graph/embedding/vector counters, and sampled Python-process
RSS. RSS is sampled every 10 ms and may miss true peaks. On Windows, Chroma
may keep temporary database file handles open; if cleanup leaves a directory,
the path is reported for removal after the process exits.

The example supports `--query`, `--mode`, and `--cache`. Optional generation
can be exercised separately with `--with-llm --model qwen2.5-coder:1.5b` (or
`qwen2.5-coder:3b`), only when that model is already installed and Ollama is
running. It is not needed for the benchmark or the graph route. The public API
continues to accept other configured BYOM providers through the existing RAG
engine, without bundled weights or automatic downloads.

## Evaluation design

23 independently annotated questions: 17 answerable factual questions (direct
and multi-hop), four unsupported/ambiguous questions requiring abstention, and
two retrieval-only source checks. All four modes receive identical questions.
The benchmark rotates execution order and disables caching for the comparison.
It records first-round case outcomes and latency/counters across all rounds.
Source hits measure presence of an annotated document/page, not a correct
synthesized answer. An answerable question that is refused is a missed answer;
a wrong non-abstaining answer is counted separately. No accuracy score is
hardcoded or used to alter retrieval decisions.

## Sandbox diagnostic (not production model performance)

A local diagnostic on the actual six PDF files used the existing fake
whitespace tokenizer, a hashed lexical embedding test provider, and an
in-memory vector backend in place of Chroma. Real document processing,
IndexEngine, DocumentSearch, graph ingestion, SQLite, traversal, intelligent
RAG validation and the new hybrid engine were exercised. The substitutes were
not included in the production package. This produced 18 diagnostic chunks,
19 nodes, 13 edges, and 15/18 extraction target matches. Production MiniLM
chunk counts and vector results must be measured on the user's environment.

| Mode | Correct facts / 17 | Correct abstentions / 4 | Wrong answers | Source hits / 2 | Query embeddings |
|---|---:|---:|---:|---:|---:|
| Vector | 4 | 4 | 0 | 1 | 23 |
| Graph | 11 | 4 | 0 | 0 | 0 |
| Hybrid | 15 | 4 | 0 | 1 | 23 |
| Auto | 15 | 4 | 0 | 1 | 10 |

All 92 diagnostic requests completed with zero generative LLM calls/tokens.
The two unanswered factual questions were the machine learning lead and
fictional graph owner, whose wording exceeds the current deterministic fact
extractor. One of two retrieval-only questions missed its annotated source.
This is development-fixture coverage, not held-out accuracy. The diagnostic
cannot establish MiniLM/Chroma accuracy, latency or memory usage. Real optional
Ollama inference was not executed in the sandbox. Existing user baseline:
974 previously verified tests. New tests in this bundle: 31.

## Remaining work beyond this implementation

Broader natural-language parsing, graph-seeded vector search, reciprocal-rank
or learned fusion, general entailment, held-out evaluation, persistent hybrid
answer caching, graph-wide completeness checks, and atomic synchronization
remain limitations/extensions. The package provides a working conservative
integration and comparative evaluation; close the milestone only after the
production regression suite and benchmark are verified. Do not infer universal
accuracy from a small development corpus.

## Corrective patch after Windows verification (December 7, 2026)

The initial production run passed 1,005 regression tests. On the six-PDF
fixture, vector/graph/hybrid/auto answered 3/11/14/14 of 17 factual questions,
with four correct abstentions and no wrong answers in every mode. Auto made
30 query embeddings versus 69 in forced hybrid (three rounds). Median query
latencies were 31.3797/6.7698/33.5246/12.0440 ms respectively. Query RSS sampled
peak was 542.35 MiB. These are pre-patch measurements, not post-patch claims.

Three unscoped role questions remained unanswered: project owner, machine
learning lead and fictional graph owner. Two literal statements use a
possessive subject ("Its ..."); the original extractor expects optional
"the" and relies on retrieved evidence. The project-owner miss also may
involve retrieval/passages. The exact cause of each production retrieval
miss is not established by the benchmark log alone.

### Bounded literal route

Auto/hybrid now optionally scan the active chunk catalog for complete literal
role statements matching a narrow unscoped `who is the ... owner/lead/...`
question. This is an additional deterministic retrieval route, not a graph
edge inference and not a change to the vector-only or graph-only baseline.
No corpus-specific answer or document name is embedded in the lookup.

- At most 1,000 chunks and 2,000,000 source characters; beyond that limit,
  skip the literal route rather than truncate the corpus.
- Require a period-terminated statement at a known in-chunk sentence boundary
  or page start. Soft line wraps are allowed. Require a multi-token person
  name and reject uncertain/negative values; differing literal values cause
  abstention. This is a narrow pattern, not arbitrary entailment/coreference.
- Unscoped possessive statements do not establish the owner of a named entity.
- Validate exact original source span and preserve the `literal` evidence
  channel. Forced hybrid compares vector answers and fuses evidence; a
  disagreement abstains. Auto does not search every route for conflicts.
- `literal_lookup_enabled=False` restores the earlier routing behavior.
- Report `literal_scan_chunks` separately from embeddings/vector calls.

### CLI cleanup

The example and comparative benchmark now launch a child process before
loading model/index dependencies. The parent creates and owns a dedicated
`leangraph-hybrid-cli-*` temporary directory. The worker uses that directory
for its own temporary files. After worker exit releases database handles,
the parent removes the directory and propagates the worker's exit code.
No shared Chroma system or existing persistent stores are reset or deleted.
The synthetic subprocess regression checks cleanup and nonzero exit-code
propagation. Actual Windows/Chroma handle release remains to be verified.
Direct library callers of `build_system` are not automatically isolated;
Chroma may retain handles in a long-lived process. Pre-existing leaked
folders from earlier runs are not removed by this patch.

### Diagnostic after patch

With substitute tokenizer and lexical vector backend (not production MiniLM
or Chroma), the same 23 questions produced 17/17 factual answers for both
hybrid and auto, four correct abstentions, zero wrong answers and zero LLM
calls. Auto used four query embeddings versus 23 in forced hybrid for one
round. Vector and graph baselines remained 4/17 and 11/17 respectively in this
substitute environment. One of two semantic source checks was still missed.
Production rerun is required. No held-out accuracy claim is made.

### Verification commands

```powershell
uv run --offline pytest tests/test_hybrid_engine.py tests/test_hybrid_evaluation.py tests/test_hybrid_role_lookup.py tests/test_hybrid_cli_isolation.py -q
uv run --offline python examples/30_hybrid_graphrag.py
uv run --offline python benchmarks/benchmark_hybrid_graphrag.py --rounds 3
```

The MiniLM load warning was not altered. The PowerShell native-command
stderr presentation issue can be avoided by running without `2>&1`; preserve
and check the actual exit code rather than treating progress output as failure.
