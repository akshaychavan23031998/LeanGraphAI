"""Tests for resource-aware, evidence-grounded RAG."""

from dataclasses import replace

from types import SimpleNamespace

import pytest

from leangraph_ai.config import RAGConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
    ModelProviderError,
    ResourceLimitError,
)

from leangraph_ai.models import (
    BaseModelProvider,
    GenerationMetrics,
    GenerationResponse,
    ModelInfo,
    ModelRegistration,
    ModelRegistry,
)

from leangraph_ai.models.resources import (
    ResourceGuard,
    ResourceSnapshot,
)

from leangraph_ai.rag import (
    ContextBuilder,
    ExecutionRouter,
    RAGEngine,
    RAGRequest,
)

from leangraph_ai.rag.context_builder import (
    ABSTENTION_TEXT,
)

from leangraph_ai.retrieval.citations import (
    Citation,
    Evidence,
)

from leangraph_ai.retrieval.document_search import (
    DocumentSearchResponse,
)

from leangraph_ai.retrieval.schemas import (
    SearchMetrics,
)


def make_evidence(
    citation_id="S1",
    text="The project owner is Mira Rao.",
    similarity=0.90,
    start_char=0,
    document_id="doc-1",
    chunk_id="chunk-1",
):

    return Evidence(
        text=text,

        similarity=similarity,

        citation=Citation(
            citation_id=citation_id,

            document_id=document_id,

            filename=f"{document_id}.pdf",

            page_number=1,

            document_version=1,

            content_hash="test-hash",

            chunk_id=chunk_id,

            start_char=start_char,

            end_char=start_char + len(text),
        ),
    )


class FakeProvider(BaseModelProvider):

    def __init__(self):

        self.calls = 0

        self.answer = "The owner is Mira Rao. [S1]"

        self.finish_reason = "stop"

        self.fail = False

        self.last_request = None

    @property
    def name(self):

        return "fake"

    def is_available(self):

        return True

    def list_models(self):

        return [
            ModelInfo(
                name="test-model",

                provider=self.name,
            )
        ]

    def generate(self, request):

        self.calls += 1

        self.last_request = request

        if self.fail:

            raise ModelProviderError(
                "Simulated provider failure."
            )

        return GenerationResponse(
            text=self.answer,

            model=request.model,

            provider=self.name,

            finish_reason=self.finish_reason,

            metrics=GenerationMetrics(
                prompt_tokens=100,

                output_tokens=15,
            ),
        )


class FakeSearch:

    def __init__(self):

        self.calls = 0

        self.evidence = [
            make_evidence()
        ]

        self.source = "vector_store"

        self.last_kwargs = None

        self.index_engine = SimpleNamespace(
            snapshot=lambda: SimpleNamespace(
                corpus_version=6,

                documents=[
                    SimpleNamespace(
                        document_id="doc-1",

                        filename="ai.pdf",

                        chunk_count=5,
                    ),

                    SimpleNamespace(
                        document_id="doc-2",

                        filename="rag.pdf",

                        chunk_count=4,
                    ),
                ],
            )
        )

    def search(self, **kwargs):

        self.calls += 1

        self.last_kwargs = kwargs

        cached = (
            self.source == "exact_cache"
        )

        return DocumentSearchResponse(
            query=kwargs["query"],

            evidence=self.evidence,

            source=self.source,

            corpus_version=6,

            metrics=SearchMetrics(
                embedding_calls=0 if cached else 1,

                vector_store_queries=0 if cached else 1,

                cache_hit=cached,

                execution_time_ms=2.0,
            ),
        )


@pytest.fixture
def system():

    search = FakeSearch()

    provider = FakeProvider()

    registry = ModelRegistry()

    registry.add_provider(provider)

    registry.register(
        ModelRegistration(
            name="test-model",

            provider="fake",

            role="fast",
        )
    )

    guard = ResourceGuard()

    guard.snapshot = lambda: ResourceSnapshot(
        total_ram_gb=16,

        available_ram_gb=8,

        used_ram_gb=8,

        ram_usage_percent=50,

        process_rss_mib=400,
    )

    engine = RAGEngine(
        document_search=search,

        model_registry=registry,

        resource_guard=guard,
    )

    return engine, search, provider, guard


def test_metadata_route():

    decision = ExecutionRouter().route(
        RAGRequest(
            "How many documents are indexed?"
        )
    )

    assert decision.route == "metadata"


def test_metadata_count_no_inference(system):

    engine, search, provider, _ = system

    result = engine.ask(
        "How many documents are indexed?"
    )

    assert result.route == "metadata"

    assert result.answer == (
        "There are 2 indexed documents."
    )

    assert search.calls == 0

    assert provider.calls == 0


def test_metadata_chunk_count(system):

    engine, _, _, _ = system

    result = engine.ask(
        "How many chunks are indexed?"
    )

    assert "9 indexed chunks" in result.answer


def test_metadata_document_list(system):

    engine, _, _, _ = system

    result = engine.ask(
        "List indexed documents"
    )

    assert "ai.pdf" in result.answer

    assert "rag.pdf" in result.answer


def test_metadata_corpus_version(system):

    engine, _, _, _ = system

    result = engine.ask(
        "What is the indexed corpus version?"
    )

    assert result.corpus_version == 6

    assert "version is 6" in result.answer


def test_metadata_document_filter(system):

    engine, _, _, _ = system

    result = engine.ask(
        RAGRequest(
            query="How many documents are indexed?",

            document_ids=["doc-1"],
        )
    )

    assert result.answer == (
        "There are 1 indexed documents."
    )


def test_extractive_mode(system):

    engine, _, provider, _ = system

    result = engine.ask(
        RAGRequest(
            query="Who is the project owner?",

            mode="extractive",
        )
    )

    assert result.route == "extractive"

    assert "Mira Rao" in result.answer

    assert len(result.citations) == 1

    assert provider.calls == 0


def test_evidence_request_route(system):

    engine, _, provider, _ = system

    result = engine.ask(
        "Show evidence for project ownership"
    )

    assert result.route == "extractive"

    assert provider.calls == 0


def test_generation_disabled(system):

    engine, search, provider, guard = system

    disabled = RAGEngine(
        document_search=search,

        model_registry=engine.model_registry,

        config=RAGConfig(
            generation_enabled=False
        ),

        resource_guard=guard,
    )

    result = disabled.ask(
        "Who is the owner?"
    )

    assert result.route == "extractive"

    assert provider.calls == 0


def test_empty_evidence_abstains(system):

    engine, search, provider, _ = system

    search.evidence = []

    result = engine.ask(
        "Who is the owner?"
    )

    assert result.route == "abstain"

    assert provider.calls == 0


def test_valid_generation(system):

    engine, _, provider, _ = system

    result = engine.ask(
        "Who is the owner?"
    )

    assert result.route == "generate"

    assert result.model == "test-model"

    assert result.answer == provider.answer

    assert result.citation_status == (
        "identifiers_validated"
    )

    assert len(result.citations) == 1

    assert result.metrics.generative_llm_calls == 1

    assert result.metrics.total_tokens == 115


def test_unknown_citation_rejected(system):

    engine, _, provider, _ = system

    provider.answer = (
        "The owner is someone else. [S99]"
    )

    result = engine.ask(
        "Who is the owner?"
    )

    assert result.route == "extractive"

    assert result.citation_status == (
        "generated_citations_rejected"
    )

    assert "someone else" not in result.answer


def test_missing_citation_rejected(system):

    engine, _, provider, _ = system

    provider.answer = (
        "An answer without any citations."
    )

    result = engine.ask(
        "Who is the owner?"
    )

    assert result.route == "extractive"


def test_model_abstention(system):

    engine, _, provider, _ = system

    provider.answer = ABSTENTION_TEXT

    result = engine.ask(
        "Who is the owner?"
    )

    assert result.route == "abstain"

    assert result.metrics.generative_llm_calls == 1


def test_no_registered_models(system):

    engine, search, provider, guard = system

    empty = RAGEngine(
        document_search=search,

        resource_guard=guard,
    )

    result = empty.ask(
        "Who is the owner?"
    )

    assert result.route == "extractive"

    assert provider.calls == 0

    assert result.metrics.generative_llm_calls == 0


def test_provider_failure_fallback(system):

    engine, _, provider, _ = system

    provider.fail = True

    result = engine.ask(
        "Who is the owner?"
    )

    assert result.route == "extractive"

    assert provider.calls == 1

    assert result.metrics.generative_llm_calls == 1


def test_truncated_generation_fallback(system):

    engine, _, provider, _ = system

    provider.finish_reason = "length"

    result = engine.ask(
        "Who is the owner?"
    )

    assert result.route == "extractive"


def test_resource_rejection(system):

    engine, _, provider, guard = system

    guard.snapshot = lambda: ResourceSnapshot(
        total_ram_gb=16,

        available_ram_gb=1,

        used_ram_gb=15,

        ram_usage_percent=93,

        process_rss_mib=400,
    )

    result = engine.ask(
        "Who is the owner?"
    )

    assert result.route == "extractive"

    assert provider.calls == 0

    assert result.metrics.generative_llm_calls == 0


def test_resource_guard_high_usage():

    guard = ResourceGuard()

    guard.snapshot = lambda: ResourceSnapshot(
        total_ram_gb=32,

        available_ram_gb=5,

        used_ram_gb=27,

        ram_usage_percent=84,

        process_rss_mib=400,
    )

    with pytest.raises(ResourceLimitError):

        guard.check()


def test_context_budget():

    builder = ContextBuilder(
        RAGConfig(
            max_prompt_bytes=1200,
        )
    )

    context = builder.build(
        "Who is the project owner?",

        [
            make_evidence(),

            make_evidence(
                citation_id="S2",

                text="x" * 3000,

                chunk_id="chunk-2",
            ),
        ],
    )

    assert context.prompt_bytes <= 1200

    assert len(context.evidence) == 1


def test_context_removes_duplicate_chunks():

    evidence = make_evidence()

    context = ContextBuilder().build(
        "Who is the owner?",

        [evidence, evidence],
    )

    assert len(context.evidence) == 1


def test_context_removes_redundant_overlap():

    first = make_evidence(
        text="a" * 100,

        start_char=0,

        chunk_id="chunk-1",
    )

    second = make_evidence(
        citation_id="S2",

        text="a" * 100,

        start_char=40,

        chunk_id="chunk-2",

        similarity=0.8,
    )

    context = ContextBuilder().build(
        "Find evidence",

        [first, second],
    )

    assert len(context.evidence) == 1


def test_context_preserves_provenance():

    evidence = make_evidence()

    context = ContextBuilder().build(
        "Who is the owner?",

        [evidence],
    )

    assert context.evidence[0].text == evidence.text

    assert (
        context.evidence[0].citation
        == evidence.citation
    )


def test_context_relevance_threshold():

    context = ContextBuilder().build(
        "Who is the owner?",

        [
            make_evidence(
                similarity=0.1
            )
        ],
    )

    assert context.evidence == []


def test_exact_cache_metrics(system):

    engine, search, _, _ = system

    search.source = "exact_cache"

    result = engine.ask(
        RAGRequest(
            query="Who is the owner?",

            mode="extractive",
        )
    )

    assert result.retrieval_source == "exact_cache"

    assert result.metrics.embedding_calls == 0

    assert result.metrics.vector_store_queries == 0

    assert result.metrics.generative_llm_calls == 0


def test_document_filter_forwarding(system):

    engine, search, _, _ = system

    engine.ask(
        RAGRequest(
            query="Who is the owner?",

            mode="extractive",

            document_ids=["doc-1"],
        )
    )

    assert search.last_kwargs["document_ids"] == [
        "doc-1"
    ]


def test_semantic_cache_disabled_for_rag(system):

    engine, search, _, _ = system

    engine.ask(
        "Who is the owner?"
    )

    assert (
        search.last_kwargs["allow_semantic_cache"]
        is False
    )


def test_empty_question(system):

    engine, _, _, _ = system

    with pytest.raises(ConfigurationError):

        engine.ask("   ")


def test_invalid_mode():

    with pytest.raises(ConfigurationError):

        ExecutionRouter().route(
            RAGRequest(
                query="Hello",

                mode="invalid",
            )
        )


def test_invalid_context_configuration():

    with pytest.raises(ConfigurationError):

        ContextBuilder(
            RAGConfig(
                max_prompt_bytes=10000
            )
        )