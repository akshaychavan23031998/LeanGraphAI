"""Conservative semantic retrieval cache."""

import math

import numpy as np
from numpy.typing import NDArray

from leangraph_ai.config import CacheConfig

from leangraph_ai.embeddings import cosine_similarity

from leangraph_ai.exceptions import ConfigurationError

from leangraph_ai.vector_store import SearchResult

from .base import BaseCache
from .schemas import SemanticCacheMatch


class SemanticCache:
    """Approximate reuse of cached retrieval candidates."""

    def __init__(
        self,
        backend: BaseCache,
        config: CacheConfig | None = None,
    ) -> None:

        self.backend = backend

        self.config = config or CacheConfig()

        threshold = (
            self.config.semantic_similarity_threshold
        )

        if (
            not math.isfinite(threshold)
            or not 0 < threshold <= 1
        ):
            raise ConfigurationError(
                "Invalid semantic cache threshold."
            )

        if self.config.semantic_scan_limit < 1:
            raise ConfigurationError(
                "Semantic scan limit must be positive."
            )

    def find(
        self,
        context_key: str,
        query_embedding: NDArray[np.float32],
    ) -> SemanticCacheMatch | None:

        entries = self.backend.candidates(
            context_key=context_key,

            limit=self.config.semantic_scan_limit,
        )

        best_match = None

        for entry in entries:

            if entry.query_embedding is None:
                continue

            if entry.candidate_embeddings is None:
                continue

            if not entry.candidates:
                continue

            try:

                score = cosine_similarity(
                    query_embedding,

                    entry.query_embedding,
                )

            except ValueError:

                continue

            if (
                score
                < self.config.semantic_similarity_threshold
            ):
                continue

            if (
                best_match is None

                or score > best_match.similarity
            ):

                best_match = SemanticCacheMatch(
                    entry=entry,

                    similarity=score,
                )

        return best_match

    @staticmethod
    def rerank(
        match: SemanticCacheMatch,
        query_embedding: NDArray[np.float32],
    ) -> list[SearchResult]:

        vectors = (
            match.entry.candidate_embeddings
        )

        if vectors is None:
            return []

        results = []

        for candidate, embedding in zip(
            match.entry.candidates,

            vectors,

            strict=True,
        ):

            try:

                similarity = cosine_similarity(
                    query_embedding,
                    embedding,
                )

            except ValueError:

                continue

            results.append(
                SearchResult(
                    id=candidate.id,

                    text=candidate.text,

                    metadata=candidate.metadata.copy(),

                    similarity=similarity,

                    distance=1.0 - similarity,
                )
            )

        results.sort(
            key=lambda result: (
                -result.similarity,
                result.id,
            )
        )

        return results