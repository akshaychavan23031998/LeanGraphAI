# Phase 8.4.6 — PDF relationship coverage and evaluation

## Baseline

Commit ec1cafc: 738 passing tests. Single-PDF ingestion produced 18 mentions,
6 nodes and no relationships in 50,929.6280 ms. Stage timing was not available.
The prior relationship synthetic benchmark had 5 TP, 0 FP, 2 FN.

## Changes

- Explicit noun ownership: `A owner is B`.
- Type-aware subject and object modifiers.
- `relies on` normalized to `depends_on`.
- Semicolon-separated explicit clauses; whole-sentence uncertainty checks.
- Limited explicit project scope prefix and exact maintenance qualifier.
- No pronoun or implicit-owner resolution; no fabricated endpoint spans.
- Existing source identity and graph storage contracts unchanged.

## Evaluation protocol

Use all six original PDFs with local token-aware chunking and an isolated temporary
SQLite graph and document registry. Supply domain vocabulary explicitly; disable
unconfigured entity rules for this evaluation. Verify persisted edge citations
against the exact processed chunks and check SQLite integrity/reopen. The optional
repeat run checks idempotence. Report processing time, extraction time and inclusive
ingestion time separately. Other ingestion overhead is a residual, not pure disk time.
No embedding or generation inference is required. The local tokenizer is still used.

The page-specific gold set is a targeted development checklist, including difficult
implicit references. It is not an exhaustive annotation; additional predictions must
be reviewed before computing precision and F1. Recall is target coverage only.
The fixtures were inspected during development, so this is not held-out evaluation.
Do not change source PDFs to improve scores. Evidence checks establish source slice
consistency, not independent semantic entailment. Chunk boundary truncation,
coreference, coordinated clauses and semantic ambiguity remain limitations.

## Commands

```powershell
uv run --offline pytest tests/test_pdf_relationship_patterns.py -v
uv run --offline pytest tests/ -q
uv run --offline python examples/20_relationship_extraction.py
uv run --offline python benchmarks/benchmark_relationship_extraction.py
uv run --offline python benchmarks/benchmark_pdf_graph.py
```

The final command evaluates all six PDFs and repeats ingestion using already processed
chunks. Use `examples/22_pdf_graph_evaluation.py` for a single-pass run instead.
Actual results are pending local verification.
