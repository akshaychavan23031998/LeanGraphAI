# Entity resolution — verification and evaluation

## Baseline

Committed source: `f6e8c84` (Phase 8.5.1).
User's Windows baseline: 840 passing tests.
The six-PDF development corpus previously produced 13/18 target matches
(72.22%) with the pinned tokenizer and explicit extraction.

## Local implementation checks

The implementation adds 57 tests across exact matching, lexical suggestions,
contextual reference recovery, graph integration and evaluation validation.
Expected Windows regression count: 897 (840 + 57).

In the authoring sandbox, 57 new tests passed. The combined affected graph,
extraction, resolution and evaluation suite passed 516 tests. These are limited
checks using Python 3.13.5, pytest 9.0.2, NetworkX 3.6.1 and pypdf 5.9.0 rather
than the project's locked Windows/Python 3.12 dependencies. ChromaDB is absent;
an import-only shim was used outside the repository to allow these unrelated
modules to import. Its constructors raise if used, and no vector backend was
exercised. The shim is not delivered and must not be installed in the project.
The complete locked regression suite is unverified until run on Windows.

The synthetic exact/alias, ambiguity, lexical-ranking and contextual graph
examples passed. The 1,000-request exact, mixed and 64-candidate ranking
benchmarks passed decision and resource-metric assertions. These benchmark
latencies exclude candidate lookup and request construction.

## Six-PDF diagnostic (not the pinned-tokenizer benchmark)

The actual six uploaded PDFs were processed with the repository's existing
`FakeTokenizer` (whitespace test tokenizer) injected in an isolated temporary
registry. The two paired SQLite snapshots used the same 18 test chunks rather
than the 29 production token chunks from the Windows baseline.

| Metric | Explicit | Contextual |
| --- | ---: | ---: |
| Target matches | 13/18 | 15/18 |
| Target recall | 72.22% | 83.33% |
| Unique nodes | 19 | 19 |
| Unique edges | 11 | 13 |
| Evidence records | 101 | 103 |
| Reviewed additional page-triples | 1 | 1 |
| Lost explicit predictions | — | 0 |
| Generative calls and tokens | 0 | 0 |

Recovered targets:

- `knowledge_graphs.pdf`, page 2: cedar_manuals uses Cedar-Mini.
- `rag_architecture.pdf`, page 1: RAG pipeline uses Cedar-Mini.

The additional explicit Project Cedar uses cedar_manuals prediction remains
outside the original target checklist and was previously reviewed as supported.
Repeated ingestion, SQLite integrity, reopening, exact node/edge chunk evidence
validation and temporary database cleanup passed in the diagnostic run.

## Remaining target limitations

- AI Fundamentals page 1: project ownership does not by itself establish that
  Project Cedar and Cedar Search have identical ownership semantics.
- Vector Databases page 1: the storage owner may not be the collection owner.
- Vector Databases page 1: the pronoun `It` requires stronger contextual evidence.

These are intentionally unresolved rather than guessed. The checklist is not
exhaustive and the corpus informed development. No general PDF precision/F1 or
held-out accuracy claim follows from these results. Contextual relationships
use a narrow heuristic and are not guaranteed to be correct in arbitrary prose.

## Required final verification on Windows

Run all 897 tests, both examples and both benchmarks using the locked environment.
The production paired PDF benchmark uses the real pinned local tokenizer and
identical chunks for both snapshots. The expected development target is 15/18
(83.33%), not a previously measured production result. Report actual chunk,
edge, evidence, timing and recall counts, and manually review all extra triples.
Do not assume these diagnostic performance numbers generalize to the laptop.

Remaining engineering limitations include graph corpus synchronization, atomic
whole-document replacement, multi-writer coordination, general coreference and
homonym disambiguation, held-out evaluation and measured peak RAM. No additional
models or dependencies are needed for this phase.
