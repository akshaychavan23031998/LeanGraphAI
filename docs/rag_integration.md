# LeanGraphAI Intelligent RAG Integration

## Objective

Integrate deterministic execution, hybrid evidence
ranking, precise passage selection and strict
answer-support validation into one RAG pipeline.

## Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Execution Router]
    B -->|Metadata| C[Corpus Manifest]
    B -->|Content| D[Retrieval Cache]
    D --> E[Vector Retrieval]
    E --> F[Hybrid Reranking]
    F --> G[Deterministic Fact Extraction]
    G -->|Supported| H[Direct Answer]
    G -->|Conflicting| I[Abstain]
    G -->|Unresolved| J[Precise Context Selection]
    J --> K[Optional Model Provider]
    K --> L[Answer Support Validator]
    L -->|Supported| M[Generated Answer]
    L -->|Rejected| N[Validated Fact or Evidence Fallback]
    C --> O[Final Response]
    H --> O
    I --> O
    M --> O
    N --> O
```

## Execution Policies

The original RAGEngine remains available.

IntelligentRAGEngine introduces an optional,
stricter execution policy.

| Mode | Behavior |
|---|---|
| auto | Prefer validated deterministic facts |
| extractive | Return original source evidence |
| generate | Request explicit model generation |

Generation must be enabled in the configuration.

## Deterministic Execution

Explicit factual questions can be answered without
generative model inference.

All retrieved candidates are inspected for
matching facts and detectable conflicts.

Trusted corpus scope is optional and must be
explicitly configured by the application.

## Context Optimization

Hybrid ranking combines semantic similarity,
lexical coverage and phrase coverage.

Sentence-level passages preserve original
document and character offsets.

Known supporting facts receive priority during
generation context assembly.

Hybrid ordering is preserved during context
selection.

## Answer Validation

Generated answers are checked against their
cited evidence and the original retrieval set.

Rejected answers may be replaced by a validated
deterministic fact or source evidence.

Complex answers that cannot be verified using the
supported explicit-fact patterns are not accepted
as verified generated answers.

## Metrics

The response records:

- Total execution latency
- Retrieval latency
- Reranking latency
- Passage selection latency
- Fact extraction latency
- Context assembly latency
- Answer validation latency
- Embedding calls
- Vector queries
- Generative model calls
- Generation token consumption
- Citation status
- Validation status

Generation calls and tokens remain recorded
when a generated answer is rejected and replaced.

## Evaluation

The evaluation framework compares expected
answers, source filenames and pages, execution
routes and inference budgets.

The test corpus contains fictional project facts.

Known failing cases remain in the evaluation
dataset to measure future improvements.

## Model Independence

The existing model registry and provider
interfaces remain unchanged.

Users can add, remove, replace or disable models.

Local development uses only:

- qwen2.5-coder:1.5b
- qwen2.5-coder:3b

No additional model weights are required.

## Testing

```bash
uv run --offline pytest tests/test_rag_integration.py -v
uv run --offline pytest tests/test_evaluation.py -v
uv run --offline pytest tests/ -v
```

## Demonstration

```bash
uv run --offline python examples/14_intelligent_rag.py --scope "Project Cedar"
```

## Benchmark

```bash
uv run --offline python benchmarks/benchmark_rag_quality.py
```

Explicit local generation benchmark:

```bash
uv run --offline python benchmarks/benchmark_rag_quality.py --with-llm
```

## Known Limitations

- Deterministic extraction supports limited patterns.
- General factual entailment is unsupported.
- Pronoun and entity resolution are incomplete.
- The graph owner question remains a known limitation.
- Strict validation may reject correct paraphrases.
- Complex generated answers may remain unverified.
- Conflict detection is limited to retrieved candidates.
- Trusted scope requires correct application configuration.
- Reranking does not recover missing vector candidates.
- Passage extraction may lose surrounding context.
- Prompt byte budgets are not exact token counts.
- Resource admission is a preflight snapshot.
- Generated answers are not cached.
- Quality context assembly reuses internal methods
  of the existing context builder.
- Evaluation uses a small development corpus,
  not an independent held-out quality benchmark.
- Runtime resource snapshots are not peak RAM usage.

## Next Milestone

Persistent knowledge graphs and GraphRAG.

Graph retrieval will investigate explicit entity
relationships, provenance-aware graph edges,
multi-hop queries and hybrid vector-graph retrieval.


## Final Verified RAG Integration Benchmark

Benchmark date: December 6, 2026

### Automated Tests

| Metric | Result |
|---|---:|
| Previous regression suite | 351 passed |
| New integration and evaluation tests | 25 |
| PDF whitespace regression tests | 5 |
| Final regression suite | 381 passed |
| Final regression duration | 22.76 seconds |
| Failed automated tests | 0 |

### Integration Bug and Resolution

The initial integration benchmark achieved only
37.50% expected outcome agreement.

The deterministic extractor retained leading
whitespace consumed by sentence boundary matching.

When extracted passages were validated again,
the leading whitespace prevented successful
fact extraction.

The fix introduced:

- Leading whitespace support in extraction patterns.
- Source span whitespace trimming.
- Exact character offset adjustment.
- Five additional regression tests.

After the fix, the evaluation pass rate
increased from 37.50% to 87.50%.

### Final Evaluation Results

| Question | Expected | Actual | Route | Result |
|---|---|---|---|---|
| Document count | 6 | 6 | Metadata | Pass |
| Project owner | Mira Rao | Mira Rao | Deterministic | Pass |
| Runtime owner | Neha Iyer | Neha Iyer | Deterministic | Pass |
| Storage owner | Lina Bose | Lina Bose | Deterministic | Pass |
| Pipeline owner | Arjun Mehta | Arjun Mehta | Deterministic | Pass |
| Graph owner | Arjun Mehta | Insufficient | Abstain | Fail |
| Annual revenue | Insufficient | Insufficient | Abstain | Pass |
| Finance director | Insufficient | Insufficient | Abstain | Pass |

### Quality Metrics

- Total evaluation cases: 8
- Passed: 7
- Failed: 1
- Overall pass rate: 87.50%
- Correct answerable cases: 5/6
- Correct ownership answers: 4/5
- Correct abstentions: 2/2
- False abstentions: 1
- Incorrect factual values returned: 0

These results apply to the synthetic development
corpus and do not establish general-purpose
RAG accuracy.

### Execution Performance

| Metric | Initial Run | Warm Cache |
|---|---:|---:|
| Mean latency | 48.1185 ms | 5.2604 ms |
| Embedding calls | 1 | 0 |
| Vector queries | 1 | 0 |
| Generative LLM calls | 0 | 0 |
| Generation tokens | 0 | 0 |
| Evaluation pass rate | 87.50% | 87.50% |

The initial run included one uncached retrieval.

The warm-cache run reused exact retrieval
results and required no model inference.

Application startup and embedding model
initialization are excluded from request latency.

### Warm Cache Latency

| Question | Latency |
|---|---:|
| Document count | 2.7583 ms |
| Project owner | 8.8535 ms |
| Runtime owner | 4.9250 ms |
| Storage owner | 5.9764 ms |
| Pipeline owner | 4.4663 ms |
| Graph owner | 4.3402 ms |
| Annual revenue | 5.5144 ms |
| Finance director | 5.2493 ms |

### Local Model Generation Benchmark

Both models were explicitly executed on the
project ownership question.

| Metric | Qwen 1.5B | Qwen 3B |
|---|---:|---:|
| Previous latency | 14801.63 ms | 37157.52 ms |
| Current latency | 11528.1409 ms | 23414.6096 ms |
| Previous total tokens | 655 | 723 |
| Current total tokens | 415 | 429 |
| Generative calls | 1 | 1 |
| Final answer | Mira Rao | Mira Rao |
| Final answer correct | Yes | Yes |
| Deterministic fallback | Yes | Yes |

Neither model's generated answer was directly
accepted in the final benchmark.

Both final answers were produced through
validated deterministic fallback.

The raw generated answers and exact rejection
reasons were not recorded in the benchmark
output.

### Observed Optimization

| Metric | Qwen 1.5B | Qwen 3B |
|---|---:|---:|
| Latency reduction | 22.11% | 36.99% |
| Total token reduction | 36.64% | 40.66% |

Combined token consumption decreased from
1378 to 844 tokens, a reduction of 38.75%.

These observations compare separate experiments
and are not controlled model performance tests.

### Deterministic Execution Comparison

For the same project ownership question:

| Execution Path | Latency | Final Answer |
|---|---:|---|
| Auto deterministic | 8.8535 ms | Mira Rao |
| Forced Qwen 1.5B | 11528.1409 ms | Mira Rao |
| Forced Qwen 3B | 23414.6096 ms | Mira Rao |

Observed latency ratios:

- Approximately 1302x versus forced 1.5B execution.
- Approximately 2645x versus forced 3B execution.

The deterministic path consumes zero
generative LLM calls and generation tokens.

### Resource Measurements

- Python process RSS: 433.38 MiB
- Available system RAM: 7.06 GiB
- System RAM usage: 55.5%
- Remaining loaded Ollama models: 0

These are final resource snapshots and do not
represent peak inference memory usage.

### Verified Engineering Capabilities

- Multi-document PDF retrieval.
- Persistent corpus-aware indexing.
- Tiered exact retrieval caching.
- Hybrid evidence reranking.
- Precise source passage selection.
- Deterministic fact extraction.
- Trusted subject scope handling.
- Retrieved candidate conflict detection.
- Citation provenance validation.
- Strict explicit answer-support validation.
- Rejected generation fallback.
- Resource admission control.
- Model-independent BYOM execution.
- Automated quality evaluation.

### Outstanding Limitations

- Graph ownership question remains unresolved.
- Pronoun resolution remains unsupported.
- General factual entailment is unsupported.
- Both forced model outputs required fallback.
- Complex generated answers may be unverified.
- Conflict detection is limited to retrieved candidates.
- Embedding initialization is not fully lazy.
- Generated answers are not cached.
- Evaluation corpus is small and synthetic.
- MiniLM position_ids loading warning remains
  to be investigated.
- Peak memory usage has not been measured.

### Milestone Conclusion

Milestone 7 - Multi-Document Intelligent RAG
is completed within its documented scope.

All 381 automated tests passed.

The intelligent execution policy achieved
87.50% expected outcome agreement with zero
generative inference during automatic execution.

The original RAG engine remains available.

The model-independent BYOM architecture is
preserved.

No additional model downloads are required.

The next milestone introduces persistent
knowledge graphs and hybrid GraphRAG retrieval.
