# Tools and Function Calling — Verified Results

## Project

Project 9 — Tools and Function Calling

Verification date: December 7, 2026.

## Environment

- Windows
- Python 3.12.16
- pytest 9.2.0
- CPU-only execution
- Existing MiniLM embedding model
- ChromaDB and SQLite
- No additional dependencies

## Implementation Coverage

- 9.1: Tool schemas and definitions
- 9.2: Tool registry and discovery
- 9.3: Argument validation and execution
- 9.4: Calculator and Document AI tools
- 9.5: Model-independent function proposals
- 9.6: Tests, benchmarks and documentation

## Automated Tests

| Metric | Result |
|---|---:|
| Previous regression tests | 1018 |
| New tests | 55 |
| New tests passed | 55 |
| Complete regression suite | 1073 |
| Failed tests | 0 |
| New test duration | 3.33 seconds |
| Full regression duration | 31.83 seconds |
| Exit code | 0 |

## Tool Execution Benchmark

| Metric | Direct arithmetic | Validated dispatch |
|---|---:|---:|
| Requests | 1000 | 1000 |
| Median latency (ms) | 0.000700 | 0.041100 |
| P95 latency (ms) | 0.000900 | 0.051200 |

All 1000 benchmark outputs were verified.

All four invalid benchmark calls were rejected.

Validated dispatch includes session construction,
argument validation and function execution.

Document retrieval and model initialization are
excluded from this microbenchmark.

## Document AI Integration

| Metric | Result |
|---|---:|
| Indexed documents | 6 |
| Document chunks | 29 |
| Graph nodes | 19 |
| Graph edges | 13 |
| Graph evidence records | 122 |
| Tool calls | 6 |

## Verified Tool Outputs

| Request | Result | Status |
|---|---|---|
| List indexed documents | 6 documents | PASS |
| Embedding model maintainer for Cedar Search | Dev Sen | PASS |
| Machine learning lead | Dev Sen | PASS |
| Fictional graph owner | Arjun Mehta | PASS |
| Finance director | Insufficient evidence | PASS |
| Multiply 6 by 7 | 42 | PASS |

## Query Execution Counters

| Question | Embeddings | Vector queries | Graph searches | Literal chunks |
|---|---:|---:|---:|---:|
| Embedding model maintainer | 0 | 0 | 4 | 0 |
| Machine learning lead | 0 | 0 | 0 | 29 |
| Fictional graph owner | 0 | 0 | 0 | 29 |
| Finance director | 1 | 1 | 0 | 29 |

The multi-hop maintainer query returned two
supporting graph paths and five citations.

Both literal role questions returned one citation.

The unsupported finance director question
correctly abstained.

## Document Processing Performance

| Stage | Duration (ms) |
|---|---:|
| Document processing | 359.6866 |
| Vector indexing | 2039.8720 |
| Graph ingestion | 364.9624 |

Index embedding batches: 6.

## Validation and Safety

- Tool registration: PASS
- Duplicate registration rejection: PASS
- JSON argument validation: PASS
- Unknown tool rejection: PASS
- Duplicate JSON key rejection: PASS
- Non-finite number rejection: PASS
- Argument type enforcement: PASS
- Input and output limits: PASS
- Execution budgets: PASS
- Error redaction: PASS
- Model proposal validation tests: PASS
- Model generation permission gate: PASS
- Resource guard tests: PASS
- GraphRAG tool integration: PASS
- Indexed corpus preservation: PASS
- Temporary directory cleanup: PASS

## Model Resource Usage

- Generative LLM calls: 0
- Generation tokens: 0
- New model downloads: 0
- New dependencies: 0

## Remaining Limitations

- Real Qwen function proposals remain untested.
- Model proposals use provider-independent JSON,
  not native provider-specific tool calling.
- Autonomous multi-step planning is not implemented.
- Tool execution is bounded but does not provide
  hard process-level isolation for arbitrary handlers.
- MiniLM embeddings.position_ids warning remains.
- Held-out Document AI evaluation remains pending.

## Conclusion

All 1073 regression tests passed on the actual
Windows environment.

All 1000 benchmark outputs were correct.

Document AI tools successfully integrated with
the existing GraphRAG engine.

No generative LLM inference was required.

Temporary database cleanup completed successfully.

Proceed to Project 10: AI Agents and Adaptive
Orchestration.
