"""Semantic retrieval with configurable relevance filtering."""

import math
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from leangraph_ai.config import SearchConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
    RetrievalError,
)

from leangraph_ai.vector_store import (
    SearchResult,
    VectorStoreEngine,
)

from .schemas import (
    SearchMetrics,
    SearchRequest,
    SearchResponse,
)


class SemanticSearch:
    """High-level semantic search service."""

    def __init__(
        self,
        vector_engine: VectorStoreEngine,
        config: SearchConfig | None = None,
    ) -> None:

        self.vector_engine = vector_engine

        self.config = config or SearchConfig()

        if (
            self.config.top_k < 1
            or self.config.candidate_multiplier < 1
            or self.config.max_candidates < self.config.top_k
        ):
            raise ConfigurationError(
                "Invalid search configuration."
            )

        if (
            not math.isfinite(self.config.min_similarity)
            or not -1 <= self.config.min_similarity <= 1
        ):
            raise ConfigurationError(
                "Similarity threshold must be between -1 and 1."
            )

    def create_request(
        self,
        query: str,
    ) -> SearchRequest:

        return SearchRequest(
            query=query,
            top_k=self.config.top_k,
            min_similarity=self.config.min_similarity,
        )

    def validate_request(
        self,
        request: SearchRequest,
    ) -> None:

        if (
            not isinstance(request.query, str)
            or not request.query.strip()
        ):
            raise RetrievalError(
                "Search query cannot be empty."
            )

        if (
            not isinstance(request.top_k, int)
            or isinstance(request.top_k, bool)
            or request.top_k < 1
        ):
            raise RetrievalError(
                "top_k must be a positive integer."
            )

        if request.top_k > self.config.max_candidates:
            raise RetrievalError(
                "top_k exceeds the maximum candidate limit."
            )

        if (
            not isinstance(request.min_similarity, (int, float))
            or not math.isfinite(request.min_similarity)
            or not -1 <= request.min_similarity <= 1
        ):
            raise RetrievalError(
                "Similarity threshold must be between -1 and 1."
            )

        if (
            request.where is not None
            and not isinstance(request.where, dict)
        ):
            raise RetrievalError(
                "Metadata filter must be a dictionary."
            )

    def embed_query(
        self,
        query: str,
    ) -> NDArray[np.float32]:

        result = (
            self.vector_engine
            .embedding_engine
            .embed(query)
        )

        return result.vector

    def candidate_count(
        self,
        request: SearchRequest,
    ) -> int:

        return min(
            request.top_k
            * self.config.candidate_multiplier,

            self.config.max_candidates,
        )

    @staticmethod
    def filter_results(
        results: list[SearchResult],
        request: SearchRequest,
    ) -> list[SearchResult]:

        filtered = [
            result
            for result in results

            if (
                math.isfinite(result.similarity)
                and result.similarity
                >= request.min_similarity
            )
        ]

        filtered.sort(
            key=lambda result: (
                -result.similarity,
                result.id,
            )
        )

        selected = filtered[:request.top_k]
        from .diagnostics import active, record
        if active():
            selected_ids = {r.id for r in selected}
            record('candidate_filter', top_k=request.top_k,
                   min_similarity=request.min_similarity,
                   candidate_count=len(results), returned_count=len(selected),
                   candidates=[{'record_id':r.id,
                       'similarity':float(r.similarity) if math.isfinite(r.similarity) else None,
                       'disposition':('nonfinite_score' if not math.isfinite(r.similarity)
                           else 'below_similarity_threshold' if r.similarity < request.min_similarity
                           else 'returned' if r.id in selected_ids else 'outside_top_k')}
                       for r in results[:100]],
                   truncated=len(results)>100)
        return selected

    def retrieve_candidates(
        self,
        request: SearchRequest,
        query_embedding: NDArray[np.float32],
    ) -> list[SearchResult]:

        self.validate_request(request)

        return self.vector_engine.store.search(
            query_embedding=query_embedding,

            top_k=self.candidate_count(request),

            where=request.where,
        )

    def search(
        self,
        request: SearchRequest,
    ) -> SearchResponse:

        self.validate_request(request)

        start = perf_counter()

        if self.vector_engine.count() == 0:

            return SearchResponse(
                query=request.query,
                results=[],
                metrics=SearchMetrics(
                    execution_time_ms=(
                        perf_counter() - start
                    ) * 1000,
                ),
            )

        query_embedding = self.embed_query(
            request.query
        )

        candidates = self.retrieve_candidates(
            request,
            query_embedding,
        )

        results = self.filter_results(
            candidates,
            request,
        )

        return SearchResponse(
            query=request.query,

            results=results,

            source="vector_store",

            metrics=SearchMetrics(
                execution_time_ms=(
                    perf_counter() - start
                ) * 1000,

                embedding_calls=1,

                vector_store_queries=1,

                candidates_retrieved=len(candidates),

                results_returned=len(results),
            ),
        )