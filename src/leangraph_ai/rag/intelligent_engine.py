"""Strict, resource-aware intelligent RAG orchestration."""

from dataclasses import asdict, replace
from time import perf_counter

from leangraph_ai.config import IntelligentRAGConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
    ModelNotFoundError,
    ModelProviderError,
    ResourceLimitError,
    RetrievalError,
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

from leangraph_ai.retrieval.diagnostics import active, record

from .claim_support import (claim_intent, prepare_claim_proof,
                            proof_context_complete, validate_generated_claim,
                            collection_recovery_target, merge_recovery_evidence,
                            review_active_claim)
from .context_builder import ABSTENTION_TEXT
from .engine import RAGEngine
from .inference_policy import InferenceCode, record_inference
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
        if type(getattr(config, "verified_claim_recovery", False)) is not bool:
            raise ConfigurationError("verified_claim_recovery must be boolean.")

        if type(getattr(config, "proof_first_enabled", False)) is not bool:
            raise ConfigurationError("proof_first_enabled must be boolean.")

        for flag in ("context_windows_enabled", "detailed_inference_enabled",
                     "generalized_proofs_enabled", "generated_equivalence_enabled"):
            if type(getattr(config, flag, False)) is not bool:
                raise ConfigurationError(f"{flag} must be boolean.")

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
            context_windows_enabled=getattr(config, "context_windows_enabled", False),
        )

        self.extractor = DeterministicFactExtractor()

        self.validator = AnswerSupportValidator(
            extractor=self.extractor
        )

    def _detail(self, code):
        if getattr(self.config, "detailed_inference_enabled", False):
            record_inference(code)

    def _validation_detail(self, status):
        code = {
            "invalid_citations": InferenceCode.VALIDATION_INVALID_CITATIONS,
            "contradicted": InferenceCode.VALIDATION_CONTRADICTED,
            "insufficient": InferenceCode.VALIDATION_INSUFFICIENT,
            "conflicting": InferenceCode.VALIDATION_CONFLICTING,
            "unverified": InferenceCode.VALIDATION_UNVERIFIED,
        }.get(status)
        if code is not None:
            self._detail(code)

    def _abstain(
        self,
        request,
        retrieval,
        metrics,
        reason,
        status="insufficient",
    ):

        record('abstention', status=status, reason=reason)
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

        record('answer_validation', status=result.status, reason=result.reason,
               expected_value=result.expected_value, accepted=result.accepted)

        if not result.accepted:

            self._validation_detail(result.status)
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
        *,
        proof_mode=False,
    ):

        # Preserve hybrid ordering instead of sorting
        # the selected passages by semantic score again.

        builder = self.context_builder

        selected = []
        allow_distinct_spans = (not proof_mode and getattr(self.config, "context_windows_enabled", False))
        omitted_redundant = False
        omitted_budget = False
        count_limit = False

        def messages_for(items):
            messages = builder._messages(query, items)
            if proof_mode:
                messages[0] = replace(messages[0], content=(messages[0].content
                    + " For this request output only the requested value followed by "
                    "every necessary supplied source identifier, each once. "
                    "Do not add explanations or other claims."))
            return messages

        messages = messages_for(selected)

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
                count_limit = True
                break

            if builder._is_redundant(
                item,
                selected,
                allow_distinct_spans=allow_distinct_spans,
            ):
                omitted_redundant = True
                continue

            candidate = replace(
                item,
                citation=replace(
                    item.citation,
                    citation_id=f"S{len(selected) + 1}",
                ),
            )

            proposed = [*selected, candidate]

            proposed_messages = messages_for(proposed)

            if (
                builder._measure(proposed_messages)
                > self.config.max_prompt_bytes
            ):
                omitted_budget = True
                continue

            selected = proposed
            messages = proposed_messages

        if omitted_redundant:
            self._detail(InferenceCode.CONTEXT_REDUNDANCY_OMISSION)
        if omitted_budget:
            self._detail(InferenceCode.CONTEXT_BYTE_BUDGET_OMISSION)
        if count_limit:
            self._detail(InferenceCode.CONTEXT_COUNT_LIMIT)

        return ContextPackage(
            messages=messages,
            evidence=selected,
            prompt_bytes=builder._measure(messages),
            omitted_chunks=len(evidence) - len(selected),
        )

    def _execute(self, request):

        decision = self.router.route(request)
        record('rag_route', route=decision.route, reason=decision.reason)

        if decision.route == "metadata":

            record_inference(InferenceCode.METADATA_ONLY)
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
        if active():
            record('retrieval', source=retrieval.source, top_k=top_k,
                   min_similarity=threshold, metrics=asdict(retrieval.metrics))

        if not original:

            record_inference(InferenceCode.NO_EVIDENCE)
            return self._abstain(
                request,
                retrieval,
                metrics,
                "No relevant evidence retrieved.",
            )

        ranked = list(original)

        if self.config.hybrid_reranking_enabled:

            start = perf_counter()

            ranked_items = self.reranker.rerank(request.query, original)
            ranked = [item.evidence for item in ranked_items]
            if active():
                record('reranking', items=[{'citation':asdict(item.evidence.citation),
                       'semantic_score':item.semantic_score, 'lexical_score':item.lexical_score,
                       'phrase_score':item.phrase_score, 'combined_score':item.combined_score}
                       for item in ranked_items[:100]])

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

            record_inference(InferenceCode.EVIDENCE_ONLY)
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

        if active():
            record('fact_extraction', status=fact.status, reason=fact.reason,
                   value=fact.value, fact_count=len(fact.facts or []),
                   facts=[{'value':item.value, 'citation':asdict(item.evidence.citation)}
                          for item in (fact.facts or [])[:100]])

        if fact.status == "unsupported":
            self._detail(InferenceCode.FACT_EXTRACTION_UNSUPPORTED)
        elif fact.status == "insufficient":
            self._detail(InferenceCode.FACT_EXTRACTION_INSUFFICIENT)

        if fact.status == "conflicting":

            record_inference(InferenceCode.CONFLICTING_FACTS)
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

            record_inference(InferenceCode.DETERMINISTIC_FAST_PATH)
            return self._validated_answer(
                request,
                retrieval,
                fact,
                metrics,
            )

        parsed = self.extractor.parse(request.query)

        # Preserve legacy conflict/uncertainty decisions. Only the new,
        # explicitly enabled recovery path can supersede an ordinary
        # deterministic miss. The original extractor has no typed
        # uncertainty flag for an insufficient result; unknown reasons fail
        # closed rather than being interpreted as permission to generate.
        proof = None
        if (getattr(self.config, "verified_claim_recovery", False)
                and self.config.generation_enabled
                and (fact.status == "unsupported" or (
                    fact.status == "insufficient" and fact.reason ==
                    "No explicit matching fact was found in supplied evidence."))
                and claim_intent(request.query) is not None):
            started = perf_counter()
            candidate_proof = prepare_claim_proof(request.query, original)
            target = (collection_recovery_target(request.query, original)
                      if candidate_proof.status == "insufficient" else None)
            metrics.validation_time_ms += (perf_counter() - started) * 1000
            if target is not None:
                # One follow-up on a proven collection identifier. Preserve
                # the original candidates, scope, threshold and corpus version.
                # Never use an LLM-generated retrieval query or semantic cache.
                expansion_query = f"Who owns {target}?"
                record_inference(InferenceCode.CLAIM_EXPANSION_ATTEMPTED)
                try:
                    expanded = self.document_search.search(
                        query=expansion_query, top_k=min(top_k, 8),
                        min_similarity=threshold, document_ids=request.document_ids,
                        allow_semantic_cache=False,
                    )
                except (RetrievalError, ResourceLimitError):
                    record_inference(InferenceCode.CLAIM_EXPANSION_REJECTED)
                    return self._abstain(request, retrieval, metrics,
                                         "Bounded evidence expansion failed.")
                metrics.retrieval_time_ms += expanded.metrics.execution_time_ms
                metrics.embedding_calls += expanded.metrics.embedding_calls
                metrics.vector_store_queries += expanded.metrics.vector_store_queries
                if (expanded.query != expansion_query
                        or expanded.corpus_version != retrieval.corpus_version
                        or expanded.approximate
                        or (request.document_ids is not None and any(
                            item.citation.document_id not in request.document_ids
                            for item in expanded.evidence))):
                    record_inference(InferenceCode.CLAIM_EXPANSION_REJECTED)
                    return self._abstain(request, retrieval, metrics,
                                         "Expanded evidence does not match the active query scope.")
                started = perf_counter()
                merged = merge_recovery_evidence(original, expanded.evidence)
                if merged is None:
                    record_inference(InferenceCode.CLAIM_EXPANSION_REJECTED)
                    return self._abstain(request, retrieval, metrics,
                                         "Expanded evidence failed provenance or budget checks.",
                                         "invalid_citations")
                original = merged
                metrics.evidence_chunks = len(original)
                candidate_proof = prepare_claim_proof(request.query, original)
                metrics.validation_time_ms += (perf_counter() - started) * 1000
                record_inference(InferenceCode.CLAIM_EXPANSION_COMPLETED)
                record('claim_expansion', source=expanded.source,
                       returned_count=len(expanded.evidence),
                       merged_count=len(original), metrics=asdict(expanded.metrics))
            record('claim_proof', status=candidate_proof.status,
                   reason=candidate_proof.reason,
                   source_count=len(candidate_proof.sources))
            if candidate_proof.status != "supported":
                record_inference(InferenceCode.CLAIM_PROOF_CONFLICT if candidate_proof.status == "conflicting"
                                 else InferenceCode.CLAIM_PROOF_UNAVAILABLE)
                return self._abstain(request, retrieval, metrics,
                                     candidate_proof.reason,
                                     candidate_proof.status if candidate_proof.status != "unsupported" else "unverified")
            proof = candidate_proof
            record_inference(InferenceCode.CLAIM_PROOF_READY)
            if (getattr(self.config, "proof_first_enabled", False)
                    and self.config.deterministic_enabled and request.mode == "auto"):
                record_inference(InferenceCode.PROOF_FIRST_REVIEW)
                started = perf_counter()
                reviewed = review_active_claim(self, request, retrieval, original, proof)
                metrics.validation_time_ms += (perf_counter() - started) * 1000
                if reviewed.status != "supported":
                    record_inference(InferenceCode.PROOF_FIRST_REJECTED)
                    return self._abstain(request, retrieval, metrics,
                                         reviewed.reason, reviewed.status)
                selected = [replace(item, citation=replace(item.citation, citation_id=f"S{i}"))
                            for i, item in enumerate(reviewed.sources, 1)]
                if (len(selected) > self.config.max_context_chunks
                        or not proof_context_complete(reviewed, selected, original)):
                    record_inference(InferenceCode.PROOF_FIRST_REJECTED)
                    return self._abstain(request, retrieval, metrics,
                                         "Complete reviewed proof cannot be published.", "invalid_citations")
                record_inference(InferenceCode.PROOF_FIRST_ANSWER)
                return RAGResponse(query=request.query,
                    answer=reviewed.value + " " + " ".join(f"[{item.citation.citation_id}]" for item in selected),
                    route="deterministic", reason=reviewed.reason,
                    corpus_version=retrieval.corpus_version,
                    citations=[item.citation for item in selected], evidence=selected,
                    retrieval_source=retrieval.source, citation_status="identifiers_validated",
                    validation_status="supported", metrics=metrics)

        if (
            self.config.abstain_on_unresolved_scoped_fact
            and parsed is not None
            and parsed.subject is not None
            and fact.status == "insufficient"
            and proof is None
        ):

            # Default strict gate: no independent complete proof, no recovery.
            record_inference(InferenceCode.SCOPED_FACT_UNRESOLVED)
            return self._abstain(
                request,
                retrieval,
                metrics,
                fact.reason,
            )

        if not self.config.generation_enabled:
            record_inference(InferenceCode.GENERATION_DISABLED)
            record('extractive_fallback', reason='Generative inference is disabled.')
            return self._extractive(
                request,
                retrieval,
                ranked,
                metrics,
                "Generative inference is disabled.",
            )

        candidates = list(proof.sources) if proof is not None else ranked

        if proof is None and self.config.precise_passages_enabled:

            start = perf_counter()

            passages = self.selector.select(
                request.query,
                ranked,
            )

            metrics.passage_selection_time_ms = (
                perf_counter() - start
            ) * 1000

            if passages:
                if getattr(self.selector, "context_windows_enabled", False):
                    self._detail(InferenceCode.CONTEXT_WINDOWS_SELECTED)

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
            proof_mode=proof is not None,
        )

        metrics.context_build_time_ms = (
            perf_counter() - start
        ) * 1000

        metrics.prompt_bytes = context.prompt_bytes

        metrics.context_chunks = len(context.evidence)

        if not context.evidence:

            record_inference(InferenceCode.CONTEXT_EMPTY)
            if proof is not None:
                return self._abstain(request, retrieval, metrics,
                                     "Complete claim proof does not fit the context budget.")
            return self._fallback(
                request,
                retrieval,
                ranked,
                metrics,
                "No evidence fits the context budget.",
            )

        if proof is not None and not proof_context_complete(proof, context.evidence, original):
            record_inference(InferenceCode.CLAIM_PROOF_CONTEXT_INCOMPLETE)
            return self._abstain(request, retrieval, metrics,
                                 "Complete claim proof does not fit the context budget.")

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
            record_inference(InferenceCode.GENERATION_ATTEMPTED)

            generated = provider.generate(
                generation_request
            )

        except (
            ModelNotFoundError,
            ModelProviderError,
            ResourceLimitError,
            ConfigurationError,
        ) as exc:

            record_inference(InferenceCode.GENERATION_UNAVAILABLE)
            if isinstance(exc, ModelNotFoundError):
                self._detail(InferenceCode.GENERATION_MODEL_NOT_FOUND)
            elif isinstance(exc, ResourceLimitError):
                self._detail(InferenceCode.GENERATION_RESOURCE_LIMIT)
            elif isinstance(exc, ModelProviderError):
                self._detail(InferenceCode.GENERATION_PROVIDER_ERROR)
            elif isinstance(exc, ConfigurationError):
                self._detail(InferenceCode.GENERATION_CONFIGURATION_ERROR)
            if proof is not None:
                return self._abstain(request, retrieval, metrics,
                                     "Verified claim generation is unavailable.")
            return self._fallback(
                request,
                retrieval,
                ranked,
                metrics,
                f"Generation unavailable: {exc}",
            )

        metrics.generation = generated.metrics
        record_inference(InferenceCode.GENERATION_RETURNED)

        answer = generated.text.strip()

        if generated.finish_reason == "length":

            record_inference(InferenceCode.OUTPUT_LIMIT)
            if proof is not None:
                response = self._abstain(request, retrieval, metrics,
                                         "Generation reached its output limit.")
            else:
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

            record_inference(InferenceCode.MODEL_ABSTAINED)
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

        if proof is not None:
            validation = validate_generated_claim(request.query, answer, context.evidence, original,
                allow_equivalent_statement=getattr(self.config, "generated_equivalence_enabled", False))
            record_inference(InferenceCode.CLAIM_PROOF_ACCEPTED if validation.accepted
                             else InferenceCode.CLAIM_PROOF_REJECTED)
        else:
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

            record_inference(InferenceCode.GENERATED_VALIDATION_REJECTED)
            self._validation_detail(validation.status)
            if proof is not None:
                response = self._abstain(request, retrieval, metrics,
                                         validation.reason, validation.status)
                response.model = generated.model
                response.provider = generated.provider
                return response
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

        if proof is not None and getattr(self.config, "generated_equivalence_enabled", False):
            # Publish the canonical value only after the actual generated
            # proposition and its complete citations have been verified.
            answer = proof.value + " " + " ".join(f"[{c.citation_id}]" for c in validation.citations)
        record_inference(InferenceCode.GENERATED_VALIDATION_ACCEPTED)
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