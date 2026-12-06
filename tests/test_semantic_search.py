"""Unit tests for semantic search."""

from types import SimpleNamespace

import numpy as np
import pytest

from leangraph_ai.config import SearchConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
    RetrievalError,
)

from leangraph_ai.retrieval import (
    SemanticSearch,
    SearchRequest,
)

from leangraph_ai.vector_store import SearchResult


class FakeVectorEngine:

    def __init__(self):

        self.embedding_calls = 0

        self.search_calls = 0

        self.document_count = 3

        self.store = self

        self.embedding_engine = self

        self.last_where = None

        self.last_top_k = None

    def count(self):

        return self.document_count

    def embed(self, query):

        self.embedding_calls += 1

        return SimpleNamespace(
            vector=np.array(
                [1, 0, 0],
                dtype=np.float32,
            )
        )

    def search(
        self,
        query_embedding,
        top_k,
        where=None,
    ):

        self.search_calls += 1

        self.last_where = where

        self.last_top_k = top_k

        results = [

            SearchResult(
                id="ai-001",
                text="Artificial intelligence",
                distance=0.1,
                similarity=0.9,
                metadata={
                    "category": "technology"
                },
            ),

            SearchResult(
                id="ai-002",
                text="Machine learning",
                distance=0.4,
                similarity=0.6,
                metadata={
                    "category": "technology"
                },
            ),

            SearchResult(
                id="sport-001",
                text="Cricket",
                distance=0.95,
                similarity=0.05,
                metadata={
                    "category": "sports"
                },
            ),

        ]

        if where:

            results = [
                result

                for result in results

                if all(
                    result.metadata.get(key) == value

                    for key, value in where.items()
                )
            ]

        return results[:top_k]


@pytest.fixture
def vector_engine():

    return FakeVectorEngine()


@pytest.fixture
def service(vector_engine):

    return SemanticSearch(
        vector_engine=vector_engine
    )


def test_search_returns_relevant_results(service):

    response = service.search(
        SearchRequest(
            query="Artificial intelligence",

            min_similarity=0.25,
        )
    )

    assert len(response.results) == 2

    assert response.results[0].id == "ai-001"


def test_low_relevance_is_removed(service):

    response = service.search(
        SearchRequest(
            query="AI",

            min_similarity=0.5,
        )
    )

    assert all(
        result.similarity >= 0.5

        for result in response.results
    )


def test_top_k_limit(service):

    response = service.search(
        SearchRequest(
            query="AI",

            top_k=1,
        )
    )

    assert len(response.results) == 1


def test_no_relevant_results(service):

    response = service.search(
        SearchRequest(
            query="AI",

            min_similarity=0.99,
        )
    )

    assert response.results == []


def test_metadata_filter(
    service,
    vector_engine,
):

    response = service.search(
        SearchRequest(
            query="AI",

            where={
                "category": "technology"
            },
        )
    )

    assert len(response.results) == 2

    assert vector_engine.last_where == {
        "category": "technology"
    }


def test_candidate_multiplier(
    service,
    vector_engine,
):

    service.search(
        SearchRequest(
            query="AI",

            top_k=3,
        )
    )

    assert vector_engine.last_top_k == 9


def test_execution_metrics(service):

    response = service.search(
        SearchRequest(query="AI")
    )

    assert response.metrics.embedding_calls == 1

    assert response.metrics.vector_store_queries == 1

    assert response.metrics.generative_llm_calls == 0

    assert response.metrics.execution_time_ms >= 0


def test_empty_collection(
    service,
    vector_engine,
):

    vector_engine.document_count = 0

    response = service.search(
        SearchRequest(query="AI")
    )

    assert response.results == []

    assert vector_engine.embedding_calls == 0

    assert vector_engine.search_calls == 0


@pytest.mark.parametrize(
    "query",
    ["", "   ", None, 123],
)
def test_invalid_query(service, query):

    with pytest.raises(RetrievalError):

        service.search(
            SearchRequest(query=query)
        )


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, 101],
)
def test_invalid_top_k(service, top_k):

    with pytest.raises(RetrievalError):

        service.search(
            SearchRequest(
                query="AI",

                top_k=top_k,
            )
        )


@pytest.mark.parametrize(
    "threshold",
    [-1.1, 1.1, float("nan")],
)
def test_invalid_threshold(service, threshold):

    with pytest.raises(RetrievalError):

        service.search(
            SearchRequest(
                query="AI",

                min_similarity=threshold,
            )
        )


def test_invalid_configuration(vector_engine):

    with pytest.raises(ConfigurationError):

        SemanticSearch(
            vector_engine=vector_engine,

            config=SearchConfig(
                candidate_multiplier=0
            ),
        )