# Hybrid GraphRAG — Final Verified Results

## Project

Project 8 — Knowledge Graphs and GraphRAG

Verification date: December 7, 2026.

## Environment

- Windows
- Python 3.12.16
- CPU-only execution
- Production MiniLM embeddings
- Persistent ChromaDB
- SQLite knowledge graph
- No additional dependencies

## Knowledge Graph

| Metric | Result |
|---|---:|
| Documents | 6 |
| Chunks | 29 |
| Graph nodes | 19 |
| Unique edges | 13 |
| Evidence records | 122 |
| Relationship target recall | 15/18 |
| Structured traversal cases | 15/15 |

## Targeted Tests

| Metric | Result |
|---|---:|
| Hybrid and corrective tests | 44 |
| Passed | 44 |
| Failed | 0 |
| Duration | 4.71 seconds |

## Comparative Evaluation

Evaluation inventory:

- 17 factual questions
- 4 unanswerable questions
- 2 semantic source retrieval questions
- 23 total questions
- 3 benchmark rounds
- 69 requests per retrieval mode
- 276 total requests

| Metric | Vector | Graph | Hybrid | Auto |
|---|---:|---:|---:|---:|
| Correct factual answers | 3 | 11 | 17 | 17 |
| Missed factual answers | 14 | 6 | 0 | 0 |
| Correct abstentions | 4 | 4 | 4 | 4 |
| Wrong answers | 0 | 0 | 0 | 0 |
| Semantic source hits | 2 | 0 | 2 | 2 |
| Embedding calls | 69 | 0 | 69 | 12 |
| Vector queries | 69 | 0 | 69 | 12 |
| Graph searches | 0 | 57 | 57 | 57 |
| LLM calls | 0 | 0 | 0 | 0 |
| Generation tokens | 0 | 0 | 0 | 0 |

Case outcomes represent the first round.
Execution counters include all three rounds.

## Factual Answer Coverage

| Mode | Coverage |
|---|---:|
| Vector | 17.65% |
| Graph | 64.71% |
| Hybrid | 100% |
| Auto | 100% |

These results apply to the development fixture,
not unrestricted or held-out questions.

Semantic source hits are not factual answers.

## Performance

| Mode | Median (ms) | P95 (ms) |
|---|---:|---:|
| Graph | 6.2437 | 11.4423 |
| Hybrid | 32.4523 | 39.9820 |
| Auto | 7.4425 | 32.9498 |

The final vector median was not fully visible
in the supplied terminal output.

Auto routing achieved approximately 4.36 times
lower median latency than forced hybrid.

Auto routing reduced query embedding calls
from 69 to 12 compared with forced hybrid.

Embedding call reduction: 82.61%.

## Corrective Patch Improvements

| Metric | Before | After |
|---|---:|---:|
| Auto factual answers | 14/17 | 17/17 |
| Auto factual coverage | 82.35% | 100% |
| Auto median latency (ms) | 12.044 | 7.4425 |
| Auto embedding calls | 30 | 12 |
| Wrong answers | 0 | 0 |

Auto median latency improved by approximately
38.21% in these benchmark runs.

Auto embedding calls decreased by 60% compared
with the previous auto implementation.

## Recovered Factual Questions

- Project owner: Mira Rao
- Machine learning lead: Dev Sen
- Fictional graph owner: Arjun Mehta

Answers are obtained through source-backed
literal role extraction, not hardcoded values.

## Resource Usage

Query process sampled peak RSS: 542.21 MiB.

RSS sampling interval: 10 milliseconds.

This does not guarantee the actual peak memory
and excludes other processes.

## Build Performance

| Stage | Duration (ms) |
|---|---:|
| Document processing | 338.2386 |
| Vector indexing | 2115.6662 |
| Graph ingestion | 329.5769 |

Index embedding batches: 6.

Build costs are excluded from warm query
latency measurements.

## Cleanup Verification

- Integrated example exit code: 0
- Comparative benchmark exit code: 0
- Worker-process isolation: PASS
- Parent-process temporary directory cleanup: PASS
- Existing project stores untouched: PASS

Windows releases database handles after the
worker process exits.

The parent removes its temporary directory.

## Remaining Limitations

- Evaluation uses a small development corpus.
- General natural-language reasoning is unsupported.
- Three original graph extraction targets remain
  unresolved.
- Source retrieval does not establish answer quality.
- Atomic graph-vector corpus synchronization
  remains pending.
- Real optional LLM generation is not evaluated
  in this benchmark.
- MiniLM embeddings.position_ids warning remains.
- Memory measurements are sampled, not absolute.
- Held-out evaluation remains pending.

## Conclusion

The integrated GraphRAG implementation achieved
17/17 factual answers and 4/4 correct abstentions
on the development fixture.

Both hybrid and auto modes produced zero wrong
answers on this fixture.

Auto routing preserves the measured factual
coverage while reducing unnecessary embedding
calls.

All benchmark requests required zero generative
LLM calls and zero generation tokens.

The Windows temporary database cleanup issue
is resolved.

Proceed to Project 9: Tools and Function Calling
after final regression verification and commit.
