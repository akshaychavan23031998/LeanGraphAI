
# LeanGraphAI Semantic Search

## Overview

Semantic search retrieves relevant documents based
on their numerical embedding representations.

The retrieval service adds relevance filtering,
candidate selection and measurable execution metrics
on top of the persistent vector database.

## Architecture

```mermaid
flowchart TD
    A[User Query] --> B[SemanticSearch]
    B --> C[Validate Request]
    C --> D[EmbeddingEngine]
    D --> E[Query Vector]
    E --> F[ChromaDB Search]
    F --> G[Candidate Documents]
    G --> H[Minimum Similarity Filter]
    H --> I[Sort and Apply Top-K]
    I --> J[SearchResponse]
```

## Configuration

| Property | Default |
|---|---:|
| Top-K | 5 |
| Minimum similarity | 0.25 |
| Candidate multiplier | 3 |
| Maximum candidates | 100 |

## Usage

```python
from leangraph_ai.retrieval import (
    SemanticSearch,
    SearchRequest,
)

search = SemanticSearch(vector_engine)

response = search.search(
    SearchRequest(
        query="What is artificial intelligence?",
        top_k=5,
        min_similarity=0.25,
    )
)

for result in response.results:
    print(result.text)
    print(result.similarity)
```

## Metadata Filtering

Search requests can include metadata filters.

```python
request = SearchRequest(
    query="How is data stored?",
    where={
        "category": "database"
    },
)
```

## Execution Metrics

- Execution latency
- Embedding calls
- Vector database queries
- Candidates retrieved
- Final results returned
- Cache hit status
- Generative LLM calls

## Relevance Filtering

Documents below the configured similarity threshold
are excluded from the final response.

The service may return fewer documents than Top-K
or return an empty result list.

Similarity values are not factual confidence scores.

## Known Limitations

- HNSW retrieval is approximate.
- Similarity thresholds require evaluation.
- Embeddings may not capture negation or exact intent.
- Long documents require token-aware chunking.
- Metadata filters are not authorization controls.
- No keyword-based retrieval or reranking model yet.

## Testing

```bash
uv run --offline pytest tests/test_semantic_search.py -v
```

## Experiment

```bash
uv run --offline python examples/04_semantic_search.py
```

## Future Improvements

- Hybrid keyword and vector retrieval
- Document chunking
- Citation tracking
- Retrieval quality evaluation
- Cross-document reasoning
- GraphRAG integration
