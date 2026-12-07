# Deterministic Relationship Extraction

## Phase 8.4.4

Extract explicit directed relationship candidates
from source-validated entity mentions without
requiring generative model inference.

## Architecture

```mermaid
flowchart TD
    A[Document Chunk] --> B[Entity Extractor]
    B --> C[Sentence Segmentation]
    C --> D[Statement Safety Checks]
    D --> E[Relationship Pattern Matching]
    E --> F[Direction Normalization]
    F --> G[Source Evidence Validation]
    G --> H[Extraction Result]
```

## Supported Predicates

- owned_by
- uses
- depends_on
- contains
- maintained_by
- supports
- requires

Active and passive ownership expressions are
normalized to a consistent direction.

## Evidence

Every relationship candidate preserves:

- Original evidence text.
- Document identifier.
- Document version.
- Filename and content hash.
- Page number.
- Chunk identifier.
- Exact character offsets.

## Conservative Extraction

The initial grammar accepts explicit binary
sentences with two recognized entity mentions.

Common negation, uncertainty and conditional
expressions are rejected.

Unsupported statements produce no relationship.

## Resource Requirements

- No additional dependencies.
- No embedding inference.
- No vector queries.
- No generative LLM inference.

## Testing

```powershell
uv run --offline pytest tests/test_relationship_extractor.py -v
uv run --offline pytest tests/ -q
```

## Experiments

```powershell
uv run --offline python examples/20_relationship_extraction.py
uv run --offline python benchmarks/benchmark_relationship_extraction.py
```

## Evaluation

The synthetic benchmark measures exact directed
triple precision, recall and F1 score.

It also reports median and P95 latency over
1000 extraction requests.

Measured results will be recorded after local
verification.

## Limitations

- Limited English-language grammar.
- Requires recognized entity mentions.
- No general semantic entailment verification.
- No cross-sentence coreference resolution.
- No coordinated relationship extraction.
- Some valid subject and object modifiers are
  not supported.
- Negation and uncertainty checks are heuristic.
- Confidence scores are not calibrated.
- No graph insertion or PDF corpus synchronization.

Entity resolution and graph ingestion are
subsequent development phases.
