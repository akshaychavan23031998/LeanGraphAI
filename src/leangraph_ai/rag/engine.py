"""Evidence-aware local retrieval-augmented generation."""

import re

from threading import RLock
from time import perf_counter

from leangraph_ai.config import RAGConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
    ModelNotFoundError,
    ModelProviderError,
    ResourceLimitError,
)

from leangraph_ai.models import (
    GenerationRequest,
    ModelRegistry,
)

from leangraph_ai.models.resources import ResourceGuard

from leangraph_ai.retrieval.document_search import (
    DocumentSearch,
)

from .context_builder import (
    ABSTENTION_TEXT,
    ContextBuilder,
)

from .router import ExecutionRouter

from .schemas import (
    RAGMetrics,
    RAGRequest,
    RAGResponse,
)


class RAGEngine:
    """Coordinate retrieval and optional generation."""

    def __init__(
        self,
        document_search: DocumentSearch,
        model_registry: ModelRegistry | None = None,
        config: RAGConfig | None = None,
        resource_guard: ResourceGuard | None = None,
    ) -> None:

        self.config = config or RAGConfig()

        self.document_search = document_search

        self.model_registry = (
            model_registry
            if model_registry is not None
            else ModelRegistry()
        )

        self.router = ExecutionRouter(
            self.config
        )

        self.context_builder = ContextBuilder(
            self.config
        )

        self.resource_guard = (
            resource_guard
            if resource_guard is not None
            else ResourceGuard(
                min_available_ram_gb=(
                    self.config.min_available_ram_gb
                ),

                max_ram_usage_percent=(
                    self.config.max_ram_usage_percent
                ),
            )
        )

        self._lock = RLock()

    @staticmethod
    def validate_citations(
        answer: str,
        evidence: list,
    ) -> tuple[bool, list]:

        available = {
            item.citation.citation_id: item.citation

            for item in evidence
        }

        identifiers = re.findall(
            r"\[(S[0-9]+)\]",
            answer,
        )

        if not identifiers:

            return False, []

        if any(
            identifier not in available

            for identifier in identifiers
        ):
            return False, []

        unique = list(
            dict.fromkeys(identifiers)
        )

        return True, [
            available[identifier]

            for identifier in unique
        ]

    @staticmethod
    def _finish(
        response: RAGResponse,
        start: float,
    ) -> RAGResponse:

        response.metrics.execution_time_ms = (
            perf_counter() - start
        ) * 1000

        return response

    def _metadata(
        self,
        request: RAGRequest,
        action: str,
        reason: str,
    ) -> RAGResponse:

        snapshot = (
            self.document_search
            .index_engine
            .snapshot()
        )

        documents = snapshot.documents

        if request.document_ids is not None:

            allowed = set(
                request.document_ids
            )

            documents = [
                item

                for item in documents

                if item.document_id in allowed
            ]

        if action == "document_count":

            answer = (
                f"There are {len(documents)} "
                "indexed documents."
            )

        elif action == "chunk_count":

            total = sum(
                item.chunk_count

                for item in documents
            )

            answer = (
                f"There are {total} "
                "indexed chunks."
            )

        elif action == "list_documents":

            if documents:

                answer = "\n".join(
                    f"- {item.filename} "
                    f"({item.chunk_count} chunks)"

                    for item in documents
                )

            else:

                answer = "No indexed documents found."

        elif action == "corpus_version":

            answer = (
                "The indexed corpus version is "
                f"{snapshot.corpus_version}."
            )

        else:

            raise ConfigurationError(
                "Unknown metadata operation."
            )

        return RAGResponse(
            query=request.query,

            answer=answer,

            route="metadata",

            reason=reason,

            corpus_version=snapshot.corpus_version,
        )

    @staticmethod
    def _extractive(
        request: RAGRequest,
        retrieval,
        evidence: list,
        metrics: RAGMetrics,
        reason: str,
    ) -> RAGResponse:

        if not evidence:

            return RAGResponse(
                query=request.query,

                answer=ABSTENTION_TEXT,

                route="abstain",

                reason=reason,

                corpus_version=retrieval.corpus_version,

                retrieval_source=retrieval.source,

                metrics=metrics,
            )

        answer = (
            "Retrieved source passages "
            "(not a synthesized answer):\n\n"

            + "\n\n".join(
                f"[{item.citation.citation_id}] "
                f"{item.text}"

                for item in evidence
            )
        )

        return RAGResponse(
            query=request.query,

            answer=answer,

            route="extractive",

            reason=reason,

            corpus_version=retrieval.corpus_version,

            citations=[
                item.citation
                for item in evidence
            ],

            evidence=evidence,

            retrieval_source=retrieval.source,

            citation_status="direct_evidence",

            metrics=metrics,
        )

    def _fallback(
        self,
        request,
        retrieval,
        evidence,
        metrics,
        reason,
    ) -> RAGResponse:

        if self.config.fallback_to_evidence:

            return self._extractive(
                request,
                retrieval,
                evidence,
                metrics,
                reason,
            )

        return RAGResponse(
            query=request.query,

            answer=(
                "Unable to generate a reliable "
                "cited answer."
            ),

            route="abstain",

            reason=reason,

            corpus_version=retrieval.corpus_version,

            retrieval_source=retrieval.source,

            metrics=metrics,
        )

    def ask(
        self,
        request: RAGRequest | str,
    ) -> RAGResponse:

        if isinstance(request, str):

            request = RAGRequest(
                query=request,

                mode=self.config.default_mode,
            )

        self.router.validate(request)

        if request.document_ids is not None:

            if (
                not isinstance(
                    request.document_ids, list
                )

                or any(
                    not isinstance(value, str)
                    or not value.strip()

                    for value in request.document_ids
                )
            ):
                raise ConfigurationError(
                    "document_ids must contain valid IDs."
                )

        with self._lock:

            start = perf_counter()

            response = self._execute(request)

            return self._finish(
                response,
                start,
            )

    def _execute(
        self,
        request: RAGRequest,
    ) -> RAGResponse:

        decision = self.router.route(
            request
        )

        if decision.route == "metadata":

            return self._metadata(
                request,
                decision.metadata_action,
                decision.reason,
            )

        threshold = (
            self.config.min_similarity

            if request.min_similarity is None

            else request.min_similarity
        )

        top_k = (
            self.config.retrieval_top_k

            if request.top_k is None

            else request.top_k
        )

        retrieval = self.document_search.search(
            query=request.query,

            top_k=top_k,

            min_similarity=threshold,

            document_ids=request.document_ids,

            allow_semantic_cache=False,
        )

        metrics = RAGMetrics(
            retrieval_time_ms=(
                retrieval.metrics.execution_time_ms
            ),

            embedding_calls=(
                retrieval.metrics.embedding_calls
            ),

            vector_store_queries=(
                retrieval.metrics.vector_store_queries
            ),

            evidence_chunks=len(
                retrieval.evidence
            ),
        )

        if not retrieval.evidence:

            return RAGResponse(
                query=request.query,

                answer=ABSTENTION_TEXT,

                route="abstain",

                reason="No relevant evidence retrieved.",

                corpus_version=retrieval.corpus_version,

                retrieval_source=retrieval.source,

                metrics=metrics,
            )

        if decision.route == "extractive":

            return self._extractive(
                request,
                retrieval,
                retrieval.evidence,
                metrics,
                decision.reason,
            )

        context_start = perf_counter()

        context = self.context_builder.build(
            request.query,
            retrieval.evidence,
            min_similarity=threshold,
        )

        metrics.context_build_time_ms = (
            perf_counter() - context_start
        ) * 1000

        metrics.prompt_bytes = (
            context.prompt_bytes
        )

        metrics.context_chunks = len(
            context.evidence
        )

        if not context.evidence:

            return self._fallback(
                request,

                retrieval,

                retrieval.evidence,

                metrics,

                "No evidence fits the generation budget.",
            )

        role = (
            request.model_role

            or self.config.default_model_role
        )

        try:

            registration = (
                self.model_registry.select(role)
            )

            provider = (
                self.model_registry.get_provider(
                    registration.provider
                )
            )

            resources = self.resource_guard.check()

            metrics.available_ram_gb = (
                resources.available_ram_gb
            )

            generation_request = GenerationRequest(
                model=registration.name,

                messages=context.messages,

                context_length=(
                    self.config.context_length
                ),

                max_output_tokens=(
                    self.config.max_output_tokens
                ),

                temperature=0.0,
            )

            # Count actual generation attempts,
            # including provider failures.

            metrics.generative_llm_calls += 1

            generated = provider.generate(
                generation_request
            )

        except (
            ModelNotFoundError,
            ModelProviderError,
            ResourceLimitError,
        ) as exc:

            return self._fallback(
                request,

                retrieval,

                retrieval.evidence,

                metrics,

                f"Generation unavailable: {exc}",
            )

        metrics.generation = generated.metrics

        answer = generated.text.strip()

        if (
            answer.rstrip(".").casefold()

            == ABSTENTION_TEXT.rstrip(".").casefold()
        ):

            return RAGResponse(
                query=request.query,

                answer=ABSTENTION_TEXT,

                route="abstain",

                reason="Model reported insufficient evidence.",

                corpus_version=retrieval.corpus_version,

                model=generated.model,

                provider=generated.provider,

                retrieval_source=retrieval.source,

                metrics=metrics,
            )

        if generated.finish_reason == "length":

            response = self._fallback(
                request,

                retrieval,

                context.evidence,

                metrics,

                "Generation reached the output token limit.",
            )

            response.model = generated.model

            response.provider = generated.provider

            return response

        valid, citations = self.validate_citations(
            answer,
            context.evidence,
        )

        if not valid:

            response = self._fallback(
                request,

                retrieval,

                context.evidence,

                metrics,

                "Generated citation identifiers were invalid "
                "or missing.",
            )

            response.model = generated.model

            response.provider = generated.provider

            response.citation_status = (
                "generated_citations_rejected"
            )

            return response

        return RAGResponse(
            query=request.query,

            answer=answer,

            route="generate",

            reason=decision.reason,

            corpus_version=retrieval.corpus_version,

            citations=citations,

            evidence=context.evidence,

            model=generated.model,

            provider=generated.provider,

            retrieval_source=retrieval.source,

            citation_status="identifiers_validated",

            metrics=metrics,
        )