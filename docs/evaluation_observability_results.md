# Project 11 - Evaluation and Observability Results

Verification date: December 7, 2026.

## Automated Testing

| Metric | Result |
|---|---:|
| New evaluation tests | 83/83 |
| Targeted test duration | 4.15 seconds |
| Complete regression suite | 1220/1220 |
| Regression duration | 23.86 seconds |
| Failed tests | 0 |

## Evaluation Benchmark

- Verified benchmark requests: 2000
- Verified tool calls: 3000
- Evaluator wall time: 563.188 ms
- Generative LLM calls: 0
- Generation tokens: 0

## Production Evaluation

- Deterministic datasets: 4
- Unique evaluation cases: 62
- Requests per experiment: 618
- Total requests across both experiments: 1236
- Execution errors: 0
- Wrong or unsupported answers detected: 0
- Dropped trace events: 0
- Regression comparisons: 4
- Detected regressions: 0

## Factual Answer Accuracy

| Dataset | Vector | Graph | Hybrid | Auto |
|---|---:|---:|---:|---:|
| Original Cedar | 3/17 | 11/17 | 17/17 | 17/17 |
| New Cedar | 0/8 | 1/8 | 1/8 | 1/8 |
| Iris transfer | 4/9 | 0/9 | 5/9 | 5/9 |
| Combined | 7/34 | 12/34 | 23/34 | 23/34 |
| Accuracy | 20.59% | 35.29% | 67.65% | 67.65% |

Auto accuracy on new Cedar and Iris questions:
6/17 (35.29%).

Original development accuracy does not establish
general-purpose accuracy.

## Retrieval Performance

| Dataset | Vector Recall@K | Graph Recall@K | Hybrid Recall@K | Auto Recall@K |
|---|---:|---:|---:|---:|
| Original Cedar | 80.70% | 55.26% | 94.74% | 94.74% |
| New Cedar | 80.00% | 10.00% | 80.00% | 60.00% |
| Iris transfer | 90.91% | 0.00% | 100.00% | 63.64% |

These are reference-page retrieval metrics.
Retrieving a relevant source does not guarantee
a correct factual answer.

## Execution Performance

First production evaluation:

| Dataset | Vector Median ms | Graph Median ms | Hybrid Median ms | Auto Median ms |
|---|---:|---:|---:|---:|
| Original Cedar | 33.6261 | 9.4221 | 35.9622 | 10.4935 |
| New Cedar | 32.2804 | 8.3681 | 32.4696 | 29.5475 |
| Iris transfer | 28.9058 | 7.9063 | 28.9023 | 8.3124 |

## Embedding Optimization

| Dataset | Hybrid Calls | Auto Calls | Reduction |
|---|---:|---:|---:|
| Original Cedar | 69 | 12 | 82.61% |
| New Cedar | 36 | 21 | 41.67% |
| Iris transfer | 39 | 12 | 69.23% |
| Total | 144 | 45 | 68.75% |

## Tools and Agents

- Tool evaluation: 8/8 cases passed.
- Agent evaluation: 6/6 cases passed.
- All eight unanswerable document questions
  were correctly abstained from in every mode.
- No generative model inference required.

## Observability

- Structured execution tracing: PASS
- Persistent SQLite history: PASS
- JSON reports: PASS
- Markdown reports: PASS
- Regression comparison: PASS
- Citation provenance checks: PASS
- Temporary resource cleanup: PASS
- Existing project stores preserved: PASS

Maximum boundary-sampled process RSS:
approximately 571.14 MiB.

This is a sampled process measurement,
not guaranteed maximum system memory usage.

## Remaining Engineering Work

- General-purpose factual extraction.
- Numerical fact extraction.
- Entity and relationship generalization.
- Natural-language query interpretation.
- Graph and vector corpus synchronization.
- Optional evidence-validated LLM fallback.
- Real Qwen 1.5B and 3B evaluation.
- Real model function calling and agent planning.
- Independent held-out real-world evaluation.
- Large document stress testing.
- MiniLM embeddings.position_ids warning.

The Iris corpus is synthetic transfer data,
not an independent real-world benchmark.

Exact-reference evaluation does not establish
general semantic correctness or absence of
hallucinations outside the evaluated cases.

## Conclusion

The deterministic evaluation and observability
framework passed its software verification.

All 1220 regression tests passed.

Both production evaluation experiments completed
without detected execution errors or regressions.

The framework successfully exposed limitations
in the existing AI engine.

Project 11 establishes the evaluation baseline
for subsequent quality improvements.

Proceed to Project 12: Full-stack Intelligent
Document AI.

Production readiness has not yet been established.
