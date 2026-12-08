"""Cache-aware multi-document evidence retrieval."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter

from leangraph_ai.cache import (
    CacheEngine,
    CacheScope,
    TieredCache,
)

from leangraph_ai.config import (
    CacheConfig,
    SearchConfig,
)

from leangraph_ai.exceptions import RetrievalError

from leangraph_ai.indexing import IndexEngine

from .citations import Evidence, build_evidence

from .schemas import (
    SearchMetrics,
    SearchRequest,
)

from .semantic_search import SemanticSearch


@dataclass(slots=True)
class DocumentSearchResponse:

    query: str
    evidence: list[Evidence]
    source: str
    corpus_version: int
    metrics: SearchMetrics
    approximate: bool = False

    @property
    def document_count(self) -> int:

        return len({
            item.citation.document_id
            for item in self.evidence
        })


class DocumentSearch:
    """Search only published document index batches."""

    def __init__(
        self,
        index_engine: IndexEngine,
        cache_config: CacheConfig | None = None,
        principal_id: str = "local-user",
    ) -> None:

        self.index_engine = index_engine

        self.cache_config = cache_config or CacheConfig()

        self.principal_id = principal_id

        config = self.index_engine.config

        self.search_service = SemanticSearch(
            self.index_engine.vector_engine,
            SearchConfig(
                top_k=config.default_top_k,
                min_similarity=config.min_similarity,
            ),
        )

        self.backend = TieredCache(
            self.cache_config
        )

        self._cache = None

        self._generation = None
        self._inspection = ContextVar("document_search_inspection", default=None)

    def _get_cache(self, snapshot) -> CacheEngine:

        generation = (
            snapshot.registry_id,
            snapshot.corpus_version,
        )

        if self._generation == generation:
            return self._cache

        # Old cache keys cannot be reused because the
        # new generation becomes part of every key.

        if self._cache is not None:
            self.backend.clear_memory()

        vector_engine = (
            self.index_engine.vector_engine
        )

        info = vector_engine.info()

        scope = CacheScope(
            collection_name=info.name,

            corpus_version=(
                f"{snapshot.registry_id}:"
                f"{snapshot.corpus_version}"
            ),

            embedding_model=info.embedding_model,

            embedding_revision=getattr(
                vector_engine.store,
                "embedding_revision",
                "unspecified",
            ),

            embedding_dimensions=(
                info.embedding_dimensions
            ),

            namespace=self.index_engine.identity,

            principal_id=self.principal_id,
        )

        self._cache = CacheEngine(
            search_service=self.search_service,
            scope=scope,
            config=self.cache_config,
            backend=self.backend,
        )

        self._generation = generation

        return self._cache

    @contextmanager
    def capture_retrieval(self):
        """Ephemeral capture for a single local inspector request."""
        if self._inspection.get() is not None:
            raise RetrievalError("Nested retrieval inspection is not supported.")
        responses = []
        token = self._inspection.set(responses)
        try:
            yield responses
        finally:
            self._inspection.reset(token)

    def _capture(self, response):
        responses = self._inspection.get()
        if responses is not None:
            if len(responses) >= 4:
                raise RetrievalError("Inspection retrieval budget exceeded.")
            responses.append(response)
        return response

    def search(
        self,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        document_ids: list[str] | None = None,
        allow_semantic_cache: bool = False,
    ) -> DocumentSearchResponse:

        start = perf_counter()

        with self.index_engine.lock:

            snapshot = self.index_engine.snapshot()

            config = self.index_engine.config

            request = SearchRequest(
                query=query,
                top_k=(
                    config.default_top_k
                    if top_k is None
                    else top_k
                ),
                min_similarity=(
                    config.min_similarity
                    if min_similarity is None
                    else min_similarity
                ),
                allow_semantic_cache=allow_semantic_cache,
            )

            self.search_service.validate_request(
                request
            )

            documents = snapshot.documents

            if document_ids is not None:

                if (
                    not isinstance(document_ids, list)
                    or any(
                        not isinstance(value, str)
                        or not value.strip()
                        for value in document_ids
                    )
                ):
                    raise RetrievalError(
                        "document_ids must be a list of IDs."
                    )

                allowed = set(document_ids)

                documents = [
                    document for document in documents
                    if document.document_id in allowed
                ]

            active_batches = sorted(
                document.index_batch_id
                for document in documents
            )

            if not active_batches:

                return self._capture(DocumentSearchResponse(
                    query=query,
                    evidence=[],
                    source="vector_store",
                    corpus_version=snapshot.corpus_version,
                    metrics=SearchMetrics(
                        execution_time_ms=(
                            perf_counter() - start
                        ) * 1000,
                    ),
                ))

            # Prevent staged or retired chunks
            # from appearing in search results.

            request.where = {
                "index_batch_id": {
                    "$in": active_batches
                }
            }

            cache = self._get_cache(snapshot)

            response = cache.search(request)

            evidence = build_evidence(
                response.results
            )

            published = {
                document.document_id: document
                for document in documents
            }

            for item in evidence:

                citation = item.citation

                record = published.get(
                    citation.document_id
                )

                if (
                    record is None
                    or citation.document_version
                    != record.document_version
                    or citation.content_hash
                    != record.content_hash
                    or f"{record.index_batch_id}:{citation.chunk_id}"
                    not in record.chunk_ids
                ):
                    raise RetrievalError(
                        "Retrieved evidence is not part "
                        "of the published document index."
                    )

            response.metrics.execution_time_ms = (
                perf_counter() - start
            ) * 1000

            return self._capture(DocumentSearchResponse(
                query=query,
                evidence=evidence,
                source=response.source,
                corpus_version=snapshot.corpus_version,
                metrics=response.metrics,
                approximate=response.approximate,
            ))
