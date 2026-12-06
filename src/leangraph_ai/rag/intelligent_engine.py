"""Strict, resource-aware intelligent RAG orchestration."""

from dataclasses import replace
from time import perf_counter

from leangraph_ai.config import IntelligentRAGConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
    ModelNotFoundError,
    ModelProviderError,
    ResourceLimitError,
)

from leangraph_ai.models import GenerationRequest

from leangraph_ai.retrieval.facts import (
    DeterministicFactExtractor,
)
from leangraph_ai.retrieval.passages import PassageSelector
from leangraph_ai.retrieval.reranker import HybridReranker
from leangraph_ai.retrieval.validation import (
    AnswerSupportValidator,
)

from .context_builder import ABSTENTION_TEXT
from .engine import RAGEngine
from .schemas import ContextPackage, RAGMetrics, RAGResponse


class IntelligentRAGEngine(RAGEngine):
    """Combine retrieval quality and strict fact validation."""

    def __init__(
        self,
        document_search,
        model_registry=None,
        config=None,
        resource_guard=None,
    ):

        config = config or IntelligentRAGConfig()

        super().__init__(
            document_search=document_search,
            model_registry=model_registry,
            config=config,
            resource_guard=resource_guard,
        )

        self.reranker = HybridReranker()

        self.selector = PassageSelector(
            reranker=self.reranker,
            max_passages=config.max_context_chunks,
        )

        self.extractor = DeterministicFactExtractor()

        self.validator = AnswerSupportValidator(
            extractor=self.extractor
        )

    def _abstain(
        self,
        request,
        retrieval,
        metrics,
        reason,
        status="insufficient",
    ):

        return RAGResponse(
            query=request.query,
            answer=ABSTENTION_TEXT,
            route="abstain",
            reason=reason,
            corpus_version=retrieval.corpus_version,
            retrieval_source=retrieval.source,
            validation_status=status,
            metrics=metrics,
        )

    def _validated_answer(
        self,
        request,
        retrieval,
        fact,
        metrics,
    ):

        # Use one explicit supporting fact for the answer.
        # The validator still checks all retrieved
        # candidates for conflicting values.

        source = fact.facts[0].evidence

        source = replace(
            source,
            citation=replace(
                source.citation,
                citation_id="S1",
            ),
        )

        answer = f"{fact.value} [S1]"

        result = self.validator.validate(
            request.query,
            answer,
            [source],
            retrieved_evidence=retrieval.evidence,
            trusted_scope=self.config.trusted_scope,
        )

        metrics.validation_time_ms += (
            result.execution_time_ms
        )

        if not result.accepted:

            return self._abstain(
                request,
                retrieval,
                metrics,
                result.reason,
                result.status,
            )

        return RAGResponse(
            query=request.query,
            answer=answer,
            route="deterministic",
            reason=result.reason,
            corpus_version=retrieval.corpus_version,
            citations=result.citations,
            evidence=[source],
            retrieval_source=retrieval.source,
            citation_status="identifiers_validated",
            validation_status=result.status,
            metrics=metrics,
        )

    def _build_quality_context(
        self,
        query,
        evidence,
    ):

        # Preserve hybrid ordering instead of sorting
        # the selected passages by semantic score again.

        builder = self.context_builder

        selected = []

        messages = builder._messages(
            query,
            selected,
        )

        if (
            builder._measure(messages)
            > self.config.max_prompt_bytes
        ):
            raise ConfigurationError(
                "Question exceeds the prompt budget."
            )

        for item in evidence:

            if (
                len(selected)
                >= self.config.max_context_chunks
            ):
                break

            if builder._is_redundant(
                item,
                selected,
            ):
                continue

            candidate = replace(
                item,
                citation=replace(
                    item.citation,
                    citation_id=f"S{len(selected) + 1}",
                ),
            )

            proposed = [*selected, candidate]

            proposed_messages = builder._messages(
                query,
                proposed,
            )

            if (
                builder._measure(proposed_messages)
                > self.config.max_prompt_bytes
            ):
                continue

            selected = proposed
            messages = proposed_messages

        return ContextPackage(
            messages=messages,
            evidence=selected,
            prompt_bytes=builder._measure(messages),
            omitted_chunks=len(evidence) - len(selected),
        )

    def _execute(self, request):

        decision = self.router.route(request)

        if decision.route == "metadata":

            return self._metadata(
                request,
                decision.metadata_action,
                decision.reason,
            )

        top_k = (
            self.config.retrieval_top_k
            if request.top_k is None
            else request.top_k
        )

        threshold = (
            self.config.min_similarity
            if request.min_similarity is None
            else request.min_similarity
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
            evidence_chunks=len(retrieval.evidence),
        )

        original = retrieval.evidence

        if not original:

            return self._abstain(
                request,
                retrieval,
                metrics,
                "No relevant evidence retrieved.",
            )

        ranked = list(original)

        if self.config.hybrid_reranking_enabled:

            start = perf_counter()

            ranked = [
                item.evidence
                for item in self.reranker.rerank(
                    request.query,
                    original,
                )
            ]

            metrics.reranking_time_ms = (
                perf_counter() - start
            ) * 1000

        # Explicit extractive requests remain evidence-only.

        if (
            request.mode == "extractive"
            or self.router.normalize(
                request.query
            ).startswith(self.router.EVIDENCE_PREFIXES)
        ):

            return self._extractive(
                request,
                retrieval,
                ranked,
                metrics,
                "Evidence-only execution requested.",
            )

        start = perf_counter()

        fact = self.extractor.extract(
            request.query,
            original,
            trusted_scope=self.config.trusted_scope,
        )

        metrics.fact_extraction_time_ms = (
            perf_counter() - start
        ) * 1000

        if fact.status == "conflicting":

            return self._abstain(
                request,
                retrieval,
                metrics,
                fact.reason,
                "conflicting",
            )

        # Auto mode prefers a deterministic answer.
        # Generate mode explicitly requests model testing.

        if (
            self.config.deterministic_enabled
            and request.mode == "auto"
            and fact.status == "supported"
        ):

            return self._validated_answer(
                request,
                retrieval,
                fact,
                metrics,
            )

        parsed = self.extractor.parse(request.query)

        if (
            self.config.abstain_on_unresolved_scoped_fact
            and parsed is not None
            and parsed.subject is not None
            and fact.status == "insufficient"
        ):

            return self._abstain(
                request,
                retrieval,
                metrics,
                fact.reason,
            )

        if not self.config.generation_enabled:

            return self._extractive(
                request,
                retrieval,
                ranked,
                metrics,
                "Generative inference is disabled.",
            )

        candidates = ranked

        if self.config.precise_passages_enabled:

            start = perf_counter()

            passages = self.selector.select(
                request.query,
                ranked,
            )

            metrics.passage_selection_time_ms = (
                perf_counter() - start
            ) * 1000

            if passages:

                candidates = [
                    item.evidence
                    for item in passages
                ]

        # For recognized facts, prioritize the exact
        # supporting span over unrelated passages.

        if fact.status == "supported":

            candidates = [
                item.evidence
                for item in fact.facts
            ] + candidates

        start = perf_counter()

        context = self._build_quality_context(
            request.query,
            candidates,
        )

        metrics.context_build_time_ms = (
            perf_counter() - start
        ) * 1000

        metrics.prompt_bytes = context.prompt_bytes

        metrics.context_chunks = len(context.evidence)

        if not context.evidence:

            return self._fallback(
                request,
                retrieval,
                ranked,
                metrics,
                "No evidence fits the context budget.",
            )

        role = (
            request.model_role
            or self.config.default_model_role
        )

        try:

            registration = self.model_registry.select(
                role
            )

            provider = self.model_registry.get_provider(
                registration.provider
            )

            resources = self.resource_guard.check()

            metrics.available_ram_gb = (
                resources.available_ram_gb
            )

            generation_request = GenerationRequest(
                model=registration.name,
                messages=context.messages,
                context_length=self.config.context_length,
                max_output_tokens=self.config.max_output_tokens,
                temperature=0.0,
            )

            metrics.generative_llm_calls += 1

            generated = provider.generate(
                generation_request
            )

        except (
            ModelNotFoundError,
            ModelProviderError,
            ResourceLimitError,
            ConfigurationError,
        ) as exc:

            return self._fallback(
                request,
                retrieval,
                ranked,
                metrics,
                f"Generation unavailable: {exc}",
            )

        metrics.generation = generated.metrics

        answer = generated.text.strip()

        if generated.finish_reason == "length":

            response = self._fallback(
                request,
                retrieval,
                ranked,
                metrics,
                "Generation reached its output limit.",
            )

            response.model = generated.model
            response.provider = generated.provider

            return response

        if (
            answer.rstrip(".").casefold()
            == ABSTENTION_TEXT.rstrip(".").casefold()
        ):

            # If a deterministic fact exists, the model's
            # abstention can be replaced by that fact.

            if fact.status == "supported":

                response = self._validated_answer(
                    request,
                    retrieval,
                    fact,
                    metrics,
                )

            else:

                response = self._abstain(
                    request,
                    retrieval,
                    metrics,
                    "Model reported insufficient evidence.",
                )

            response.model = generated.model
            response.provider = generated.provider

            return response

        validation = self.validator.validate(
            request.query,
            answer,
            context.evidence,
            retrieved_evidence=original,
            trusted_scope=self.config.trusted_scope,
        )

        metrics.validation_time_ms += (
            validation.execution_time_ms
        )

        if not validation.accepted:

            if fact.status == "supported":

                response = self._validated_answer(
                    request,
                    retrieval,
                    fact,
                    metrics,
                )

                if response.route == "deterministic":

                    response.reason = (
                        "Generated answer rejected: "
                        f"{validation.status}. "
                        "Returned validated explicit fact."
                    )

            else:

                response = self._fallback(
                    request,
                    retrieval,
                    ranked,
                    metrics,
                    validation.reason,
                )

                response.validation_status = (
                    validation.status
                )

            response.model = generated.model
            response.provider = generated.provider

            return response

        return RAGResponse(
            query=request.query,
            answer=answer,
            route="generate",
            reason=validation.reason,
            corpus_version=retrieval.corpus_version,
            citations=validation.citations,
            evidence=context.evidence,
            model=generated.model,
            provider=generated.provider,
            retrieval_source=retrieval.source,
            citation_status="identifiers_validated",
            validation_status=validation.status,
            metrics=metrics,
        )