# LeanGraphAI Deterministic Fact Extraction

## Objective

Answer explicitly supported factual questions without
invoking a generative language model.

## Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Parse Requested Attribute]
    B --> C[Retrieve Candidate Evidence]
    C --> D[Explicit Relationship Extraction]
    D --> E[Subject Scope Validation]
    E --> F[Conflict Detection]
    F -->|Consistent| G[Supported Fact]
    F -->|Conflicting| H[Reject Ambiguous Answer]
    F -->|Missing| I[Insufficient Evidence]
    G --> J[Original Source Citation]
```

## Supported Patterns

- Who is the attribute?
- Who is the attribute of a subject?
- What is the attribute?
- What is the attribute of a subject?

The extractor supports simple declarative statements,
explicit ownership relationships, numerical attributes
and copular definitions.

## Result Statuses

| Status | Meaning |
|---|---|
| supported | Consistent matching explicit fact |
| conflicting | Multiple different matching values |
| insufficient | No matching supported fact found |
| unsupported | Question pattern is not supported |

## Subject Scope

Explicit subject binding is preferred.

Implicit relationships may be accepted when the
caller supplies an appropriate trusted corpus scope.

A trusted scope must not be inferred merely from
the user's question.

## Provenance

Extracted facts preserve:

- Document ID
- Document version
- Content fingerprint
- Filename
- Page number
- Parent chunk ID
- Exact character offsets

## Inference Requirements

The extraction layer requires:

- Zero additional embedding calls
- Zero additional vector queries
- Zero generative LLM calls
- Zero additional model downloads
- Zero additional dependencies

Normal uncached retrieval can still require an
embedding call and vector search.

## Limitations

- English-oriented extraction patterns.
- Limited grammatical coverage.
- No general natural-language understanding.
- No automatic entity resolution.
- No temporal reasoning.
- No cross-document relationship traversal.
- No comprehensive numerical or decimal parser.
- Person-name recognition is heuristic.
- Conflict detection covers retrieved candidates only.
- Negation and uncertainty handling is heuristic.
- Trusted scope must be configured correctly.
- Source statements may themselves be incorrect.
- Supported means matching textual evidence exists,
  not that the statement is independently verified.
- Core RAG integration remains pending.

## Model Independence

The extractor requires no generative language model.

The existing provider-independent BYOM architecture
remains unchanged.

Local model development remains limited to the
Qwen 2.5 Coder 1.5B and 3B models.

## Testing

```bash
uv run --offline pytest tests/test_facts.py -v
```

## Demonstration

```bash
uv run --offline python examples/12_fact_extraction.py --scope "Project Cedar"
```



## Verified Deterministic Fact Extraction Benchmark

Benchmark date: December 6, 2026

### Automated Tests

| Metric | Result |
|---|---:|
| Fact extraction tests | 23 passed |
| Test duration | 2.38 seconds |
| Complete regression suite | 321 passed |
| Regression duration | 20.72 seconds |
| Failed tests | 0 |

### Evaluation With Trusted Corpus Scope

| Question | Expected | Actual | Result |
|---|---|---|---|
| Project owner | Mira Rao | Mira Rao | Pass |
| Runtime owner | Neha Iyer | Neha Iyer | Pass |
| Storage owner | Lina Bose | Lina Bose | Pass |
| RAG pipeline owner | Arjun Mehta | Arjun Mehta | Pass |
| Graph owner | Arjun Mehta | Insufficient | Fail |
| Annual revenue | Insufficient | Insufficient | Pass |
| Finance director | Insufficient | Insufficient | Pass |

### Quality Metrics

- Overall evaluation accuracy: 85.71%
- Answerable question coverage: 80%
- Correct factual answers: 4
- Correct abstentions: 2
- False abstentions: 1
- Incorrect factual answers returned: 0
- Correctness among returned factual answers: 4/4

These results apply only to the seven-question
synthetic evaluation dataset.

### Scope Verification

Without trusted corpus scope, all seven questions
returned insufficient evidence.

With explicitly configured trusted corpus scope,
four ownership relationships were extracted.

Scope is not automatically inferred from the
user's question.

### Performance

| Question | Total Latency | Extraction Latency |
|---|---:|---:|
| Project owner | 44.8439 ms | 5.8112 ms |
| Runtime owner | 42.2633 ms | 5.9736 ms |
| Storage owner | 18.9699 ms | 6.0880 ms |
| RAG pipeline owner | 20.7127 ms | 3.3433 ms |
| Graph owner | 21.3267 ms | 7.7696 ms |
| Annual revenue | 28.3211 ms | 7.0893 ms |
| Finance director | 18.4878 ms | 3.3804 ms |

All seven scoped requests reused the exact
retrieval cache.

### Inference Consumption

Across the seven scoped requests:

- Embedding calls: 0
- Vector queries: 0
- Generative LLM calls: 0
- Generation tokens: 0

Across both experiments:

- Total requests: 14
- Embedding calls: 3
- Vector queries: 3
- Generative LLM calls: 0

### Ownership Question Comparison

| Execution Path | Latency | Answer |
|---|---:|---|
| Qwen 1.5B | 14801.63 ms | Incorrect abstention |
| Qwen 3B | 37157.52 ms | Incorrect owner |
| Deterministic extraction | 44.8439 ms | Mira Rao |

These are observations from separate experiments,
not a controlled general-purpose benchmark.

### Remaining Limitations

- Pronoun resolution is unsupported.
- Additional relationship qualifiers can prevent matches.
- Graph ownership produced a false abstention.
- Trusted corpus scope must be explicitly configured.
- Contradiction detection covers retrieved candidates only.
- General factual entailment remains unsupported.
- Numerical and grammatical parsing require further work.
- Integration with the central RAG engine is pending.

### Conclusion

Deterministic extraction can answer supported
explicit factual questions without generative
model inference.

All 321 regression tests passed.

The next checkpoint introduces answer-support
validation before integrating the quality layers
into the central RAG engine.
