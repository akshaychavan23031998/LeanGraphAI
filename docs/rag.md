
# LeanGraphAI Retrieval-Augmented Generation

## Overview

LeanGraphAI connects persistent document retrieval
with optional local language model generation.

The system prioritizes deterministic execution,
resource efficiency, evidence provenance and
model independence.

## Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Execution Router]
    B -->|Metadata| C[Indexed Corpus Manifest]
    B -->|Content| D[DocumentSearch]
    D --> E[Generation-Scoped Retrieval Cache]
    E --> F[Retrieved Evidence]
    F -->|Empty| G[Abstain]
    F -->|Extractive| H[Source Passages]
    F -->|Synthesis| I[Context Builder]
    I --> J[Model Registry]
    J --> K[Resource Guard]
    K -->|Rejected| H
    K -->|Accepted| L[Model Provider]
    L --> M[Citation Identifier Validation]
    M -->|Invalid| H
    M -->|Valid| N[Generated Answer]
    C --> O[Response and Metrics]
    G --> O
    H --> O
    N --> O
```

## Execution Modes

| Mode | Behavior |
|---|---|
| auto | Route metadata, evidence or synthesis requests |
| extractive | Return retrieved source passages |
| generate | Request optional model-based synthesis |

Metadata operations do not require embeddings,
vector searches or generative models.

Extractive operations do not require a generative
language model.

Generation requires an enabled model registration
and sufficient available system resources.

## Default Configuration

| Setting | Default |
|---|---|
| Execution mode | auto |
| Default model role | fast |
| Retrieval top-K | 8 |
| Minimum similarity | 0.25 |
| Maximum context chunks | 5 |
| Maximum prompt bytes | 3200 |
| Context length | 4096 |
| Maximum output tokens | 256 |
| Prompt overhead reserve | 256 |
| Minimum available RAM | 3 GiB |
| Maximum RAM usage | 80 percent |
| Evidence fallback | Enabled |

## Context Assembly

Evidence is ranked by similarity.

The context builder suppresses duplicate chunks
and substantially overlapping passages from
the same document version and page.

Complete source passages are selected within
a conservative UTF-8 byte budget.

Original source offsets are preserved.

The byte budget is not an exact tokenizer count.

## Resource Admission

The resource guard checks available RAM and
system RAM utilization before RAG generation.

A rejected request can return source evidence
without calling the generative model.

Resource checks do not reserve memory and cannot
guarantee that inference will fit available RAM.

## Model Independence

Development uses Qwen 2.5 Coder 1.5B and 3B
through the existing Ollama provider.

Larger models are excluded from local development.

The core RAG engine uses model roles and the
provider-independent model registry.

Users can register, replace, disable or remove
their own supported models.

No model weights are bundled with LeanGraphAI.

## Citation Validation

Generated citation identifiers must correspond
to evidence actually supplied to the model.

Missing or unknown citation identifiers cause
the generated response to be rejected.

This validates citation identifier integrity,
not semantic entailment or claim correctness.

## Failure Handling

The engine supports evidence fallback for:

- Missing enabled model registrations
- Provider failures
- Insufficient system RAM
- Insufficient context budget
- Missing citation identifiers
- Unknown citation identifiers
- Output token limit termination

The engine does not silently switch to cloud
inference or automatically download models.

## Caching

Retrieval uses the existing generation-scoped
exact and tiered retrieval cache.

Approximate semantic cache reuse is disabled
in this initial RAG execution path.

Generated answers are not cached yet.

## Testing

```bash
uv run --offline pytest tests/test_rag.py -v
uv run --offline pytest tests/ -v
```

## Demonstration

```bash
uv run --offline python examples/09_multi_document_rag.py
```

## Zero-LLM Operation

```bash
uv run --offline python examples/09_multi_document_rag.py --no-llm
```

## Benchmark

```bash
uv run --offline python benchmarks/benchmark_rag.py
uv run --offline python benchmarks/benchmark_rag.py --with-llm
```

## Known Limitations

- Deterministic routing recognizes a limited set
  of predefined metadata and evidence requests.
- Extractive responses return source passages
  rather than guaranteed direct answers.
- Similarity scores do not establish answerability.
- Citation validation is syntactic.
- Prompt instructions cannot eliminate hallucinations
  or prompt injection.
- Exact model-specific token accounting is pending.
- Context selection can omit relevant information.
- Partial overlap between selected chunks may remain.
- Generated answer caching is not implemented.
- Model selection is role-based, not quality-based.
- Resource admission is a preflight snapshot.
- Generation locking is per engine/provider instance.
- Concurrent multi-process execution is unsupported.
- Full retrieval and answer quality evaluation is pending.
- Model registry persistence is pending.
- Multi-hop graph reasoning is a future milestone.




## Initial RAG Integration Benchmark

Benchmark date: December 6, 2026

### Automated Tests

- RAG unit tests: 30 passed in 2.46 seconds.
- Complete regression suite: 278 passed.
- Regression duration: 17.19 seconds.
- Failed automated tests: 0.

### Corpus

- Indexed PDF documents: 6
- PDF pages: 18
- Indexed chunks: 29
- Corpus generation: 6

### Execution Performance

Each non-generative path was measured over 20 requests.

| Execution Path | Without LLM | With LLM |
|---|---:|---:|
| Metadata median | 2.1709 ms | 1.9238 ms |
| Uncached retrieval median | 21.2232 ms | 20.1052 ms |
| Cached retrieval median | 2.4640 ms | 2.2738 ms |
| Cache speed ratio | 8.61x | 8.84x |

Cached evidence consistency passed.

Cached retrieval required zero embedding calls,
vector queries and generative LLM calls.

### Resource Measurements

| Metric | Without LLM | With LLM |
|---|---:|---:|
| Python process RSS | 438.28 MiB | 439.55 MiB |
| Available system RAM | 7.36 GiB | 6.70 GiB |
| System RAM usage | 53.6% | 57.8% |

These are final resource snapshots, not peak
memory measurements.

### Initial Model Quality Evaluation

Question:

Who is the project owner of Project Cedar?

Expected answer: Mira Rao.

Expected source: ai_fundamentals.pdf, page 1.

| Model | Actual Result | Quality |
|---|---|---|
| Qwen 1.5B | Insufficient evidence | Incorrect abstention |
| Qwen 3B | Neha Iyer | Incorrect factual answer |

The correct evidence was retrieved at rank 2.

The highest-ranked passage described model
runtime ownership instead of project ownership.

The 3B model supplied an existing citation
identifier but incorrectly interpreted its source.

Citation identifier validation did not detect
the factual grounding failure.

### Generation Benchmark

| Metric | Qwen 1.5B | Qwen 3B |
|---|---:|---:|
| Total latency | 13457.29 ms | 38231.73 ms |
| Total tokens | 655 | 723 |
| Generative calls | 1 | 1 |
| Correct answer | No | No |

### Verified Capabilities

- Deterministic metadata execution
- Zero-LLM evidence retrieval
- Persistent exact retrieval caching
- Local model execution
- Resource admission checks
- Missing citation rejection
- Unknown citation rejection
- Evidence fallback
- Model unloading
- Abstention for the unsupported revenue question

### Outstanding Quality Issues

- Semantic retrieval ranks related but incorrect
  ownership relationships highly.
- Small models can misinterpret source evidence.
- Correct evidence may be omitted during context assembly.
- Citation identifier validation does not verify
  factual support.
- False abstention remains possible.
- Prompt processing dominates generation latency.
- Generated answers are not cached.
- Embedding initialization is not fully lazy.

### Conclusion

Checkpoint 7.3.2 implementation is operational.

Performance and automated regression tests passed.

Answer quality remains insufficient.

Phase 7.3.3 will improve retrieval ranking,
evidence selection, deterministic extraction
and factual answer evaluation.

No larger model will be introduced.

The model-independent BYOM architecture remains
unchanged.
