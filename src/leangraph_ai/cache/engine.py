"""Adaptive retrieval caching orchestration."""

import logging

from dataclasses import asdict
from time import perf_counter, time

from leangraph_ai.config import CacheConfig

from leangraph_ai.exceptions import (
    CacheError,
    CacheCompatibilityError,
)

from leangraph_ai.retrieval import (
    SemanticSearch,
    SearchMetrics,
    SearchRequest,
    SearchResponse,
)

from .base import BaseCache

from .exact_cache import SQLiteExactCache

from .tiered_cache import TieredCache

from .schemas import (
    CacheEntry,
    CacheScope,
    build_context_key,
    build_exact_key,
    build_scope_key,
)

from .semantic_cache import SemanticCache


logger = logging.getLogger(__name__)


class CacheEngine:
    """Cache-aware semantic retrieval service."""

    def __init__(
        self,
        search_service: SemanticSearch,
        scope: CacheScope,
        config: CacheConfig | None = None,
        backend: BaseCache | None = None,
    ) -> None:

        self.search_service = search_service

        self.scope = scope

        self.config = config or CacheConfig()

        self._validate_scope()

        # Backend selection:
        #
        # 1. Use a caller-provided backend when available.
        # 2. Otherwise use tiered memory + SQLite caching.
        # 3. Fall back to SQLite-only caching when
        #    memory caching is disabled.

        self.backend = (
            backend
            if backend is not None
            else (
                TieredCache(self.config)
                if self.config.memory_cache_enabled
                else SQLiteExactCache(self.config)
            )
        )

        self.semantic_cache = SemanticCache(
            backend=self.backend,

            config=self.config,
        )

        self._scope_key = build_scope_key(
            self.scope
        )

        self._search_settings = asdict(
            self.search_service.config
        )

    def _validate_scope(self):
        """Validate cache scope against vector storage."""

        info = (
            self.search_service
            .vector_engine
            .info()
        )

        if info.name != self.scope.collection_name:

            raise CacheCompatibilityError(
                "Cache scope collection does not match."
            )

        if (
            info.embedding_model
            != self.scope.embedding_model
        ):

            raise CacheCompatibilityError(
                "Cache scope embedding model does not match."
            )

        if (
            info.embedding_dimensions
            != self.scope.embedding_dimensions
        ):

            raise CacheCompatibilityError(
                "Cache scope embedding dimensions do not match."
            )

        store = (
            self.search_service
            .vector_engine
            .store
        )

        revision = getattr(
            store,
            "embedding_revision",
            None,
        )

        if (
            revision is not None
            and revision != self.scope.embedding_revision
        ):

            raise CacheCompatibilityError(
                "Cache scope embedding revision does not match."
            )

    @staticmethod
    def _response(
        request,
        results,
        source,
        start,
        embedding_calls,
        vector_queries,
        candidate_count,
        cache_similarity=None,
        approximate=False,
    ) -> SearchResponse:
        """Construct a retrieval response with metrics."""

        return SearchResponse(
            query=request.query,

            results=results,

            source=source,

            approximate=approximate,

            metrics=SearchMetrics(
                execution_time_ms=(
                    perf_counter() - start
                ) * 1000,

                embedding_calls=embedding_calls,

                vector_store_queries=vector_queries,

                cache_hit=(
                    source != "vector_store"
                ),

                cache_similarity=cache_similarity,

                candidates_retrieved=candidate_count,

                results_returned=len(results),

                generative_llm_calls=0,
            ),
        )

    def search(
        self,
        request: SearchRequest,
    ) -> SearchResponse:
        """Execute cache-aware semantic retrieval."""

        self.search_service.validate_request(
            request
        )

        # Bypass caching when explicitly disabled.

        if not self.config.enabled:

            return self.search_service.search(
                request
            )

        start = perf_counter()

        context_key = build_context_key(
            self.scope,

            request,

            self._search_settings,
        )

        exact_key = build_exact_key(
            context_key,

            request.query,
        )

        semantic_enabled = (
            self.config.semantic_cache_enabled

            and request.allow_semantic_cache
        )

        # ==================================================
        # STEP 1: Exact cache lookup
        # ==================================================
        #
        # TieredCache automatically performs:
        #
        # L1 memory lookup
        #     -> L2 SQLite lookup on miss
        #     -> Promote L2 hit into L1
        #
        # A successful exact hit skips query embedding
        # generation and vector similarity search.

        if self.config.exact_cache_enabled:

            try:

                entry = self.backend.get(
                    exact_key
                )

                if entry is not None:

                    return self._response(
                        request=request,

                        results=entry.results,

                        source="exact_cache",

                        start=start,

                        embedding_calls=0,

                        vector_queries=0,

                        candidate_count=0,
                    )

            except CacheError:

                logger.warning(
                    "Exact cache lookup failed; "
                    "continuing with retrieval."
                )

        # ==================================================
        # STEP 2: Empty collection handling
        # ==================================================

        if (
            self.search_service
            .vector_engine
            .count() == 0
        ):

            return self._response(
                request=request,

                results=[],

                source="vector_store",

                start=start,

                embedding_calls=0,

                vector_queries=0,

                candidate_count=0,
            )

        # ==================================================
        # STEP 3: Generate query embedding once
        # ==================================================

        query_embedding = (
            self.search_service.embed_query(
                request.query
            )
        )

        embedding_calls = 1

        # ==================================================
        # STEP 4: Optional semantic cache lookup
        # ==================================================
        #
        # Semantic cache reuse requires both:
        #
        # - Global semantic caching enabled.
        # - Explicit request-level permission.

        if semantic_enabled:

            try:

                match = self.semantic_cache.find(
                    context_key=context_key,

                    query_embedding=query_embedding,
                )

                if match is not None:

                    ranked = self.semantic_cache.rerank(
                        match,

                        query_embedding,
                    )

                    results = (
                        self.search_service.filter_results(
                            ranked,

                            request,
                        )
                    )

                    # Reuse candidates only if they
                    # satisfy the requested result count.

                    if len(results) >= request.top_k:

                        return self._response(
                            request=request,

                            results=results,

                            source="semantic_cache",

                            start=start,

                            embedding_calls=1,

                            vector_queries=0,

                            candidate_count=len(ranked),

                            cache_similarity=match.similarity,

                            approximate=True,
                        )

            except CacheError:

                logger.warning(
                    "Semantic cache lookup failed; "
                    "continuing with retrieval."
                )

        # ==================================================
        # STEP 5: Retrieve fresh candidates from ChromaDB
        # ==================================================

        candidates = (
            self.search_service.retrieve_candidates(
                request,

                query_embedding,
            )
        )

        results = (
            self.search_service.filter_results(
                candidates,

                request,
            )
        )

        # ==================================================
        # STEP 6: Prepare cache entry
        # ==================================================

        cache_candidates = []

        candidate_embeddings = None

        cached_query_embedding = None

        if semantic_enabled and candidates:

            try:

                # Prepare candidate vectors so that
                # future queries can rerank them.
                #
                # This adds one embedding batch call.

                embedding_calls += 1

                batch_result = (
                    self.search_service
                    .vector_engine
                    .embedding_engine
                    .embed_batch(
                        [
                            candidate.text

                            for candidate in candidates
                        ]
                    )
                )

                candidate_embeddings = (
                    batch_result.vectors
                )

                cache_candidates = candidates

                cached_query_embedding = (
                    query_embedding
                )

            except Exception:

                # If semantic preparation fails,
                # retain the exact retrieval payload.

                cache_candidates = []

                candidate_embeddings = None

                cached_query_embedding = None

                logger.warning(
                    "Semantic cache preparation failed; "
                    "retaining exact retrieval results only."
                )

        # ==================================================
        # STEP 7: Persist reusable results
        # ==================================================
        #
        # TieredCache writes to persistent SQLite first.
        #
        # Once persistence succeeds, exact result
        # payloads are also populated into L1 memory.
        #
        # Semantic embedding matrices remain in L2.

        if (
            self.config.exact_cache_enabled
            or candidate_embeddings is not None
        ):

            now = time()

            entry = CacheEntry(
                key=exact_key,

                scope_key=self._scope_key,

                context_key=context_key,

                query=request.query,

                results=results,

                candidates=cache_candidates,

                query_embedding=cached_query_embedding,

                candidate_embeddings=candidate_embeddings,

                created_at=now,

                expires_at=(
                    now + self.config.ttl_seconds
                ),
            )

            try:

                self.backend.put(entry)

            except CacheError:

                logger.warning(
                    "Cache write failed; "
                    "returning retrieval results."
                )

        # ==================================================
        # STEP 8: Return response and execution metrics
        # ==================================================

        return self._response(
            request=request,

            results=results,

            source="vector_store",

            start=start,

            embedding_calls=embedding_calls,

            vector_queries=1,

            candidate_count=len(candidates),
        )

    def invalidate(self) -> int:
        """Invalidate entries belonging to the current scope."""

        return self.backend.invalidate_scope(
            self._scope_key
        )

    def purge_expired(self) -> int:
        """Remove expired cache entries."""

        return self.backend.purge_expired()

    def count(self) -> int:
        """Return the active persistent cache entry count."""

        return self.backend.count()

    def cache_stats(self) -> dict:
        """Return available backend cache statistics."""

        if isinstance(
            self.backend,
            TieredCache,
        ):

            return self.backend.stats()

        return {
            "backend": type(self.backend).__name__,

            "persistent_entries": (
                self.backend.count()
            ),
        }