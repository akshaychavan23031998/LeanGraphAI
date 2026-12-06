"""Integration tests for intelligent RAG execution."""

from leangraph_ai.config import IntelligentRAGConfig

from leangraph_ai.rag import (
    IntelligentRAGEngine,
    RAGRequest,
)

from test_rag import (
    system,
    make_evidence,
)


def build(system, **settings):

    base, search, provider, guard = system

    engine = IntelligentRAGEngine(
        document_search=search,
        model_registry=base.model_registry,
        resource_guard=guard,
        config=IntelligentRAGConfig(**settings),
    )

    return engine, search, provider


def test_direct_answer_skips_model(system):

    engine, _, provider = build(system)

    result = engine.ask(
        "Who is the project owner?"
    )

    assert result.route == "deterministic"
    assert result.answer == "Mira Rao [S1]"
    assert result.validation_status == "supported"
    assert result.metrics.generative_llm_calls == 0
    assert provider.calls == 0


def test_direct_answer_without_generation(system):

    engine, _, provider = build(
        system,
        generation_enabled=False,
    )

    result = engine.ask(
        "Who is the project owner?"
    )

    assert result.route == "deterministic"
    assert provider.calls == 0


def test_metadata_unchanged(system):

    engine, search, provider = build(system)

    result = engine.ask(
        "How many documents are indexed?"
    )

    assert result.route == "metadata"
    assert search.calls == 0
    assert provider.calls == 0


def test_explicit_extractive_mode(system):

    engine, _, provider = build(system)

    result = engine.ask(
        RAGRequest(
            query="Who is the project owner?",
            mode="extractive",
        )
    )

    assert result.route == "extractive"
    assert provider.calls == 0


def test_trusted_scope_enables_fact(system):

    engine, _, provider = build(
        system,
        trusted_scope="Project Atlas",
    )

    result = engine.ask(
        "Who is the project owner of Project Atlas?"
    )

    assert result.route == "deterministic"
    assert "Mira Rao" in result.answer
    assert provider.calls == 0


def test_missing_scope_abstains(system):

    engine, _, provider = build(system)

    result = engine.ask(
        "Who is the project owner of Project Atlas?"
    )

    assert result.route == "abstain"
    assert provider.calls == 0


def test_conflicting_facts_abstain(system):

    engine, search, provider = build(system)

    search.evidence.append(
        make_evidence(
            citation_id="S2",
            text="The project owner is Alice Smith.",
            document_id="doc-2",
            chunk_id="chunk-2",
        )
    )

    result = engine.ask(
        "Who is the project owner?"
    )

    assert result.route == "abstain"
    assert result.validation_status == "conflicting"
    assert provider.calls == 0


def test_missing_revenue_abstains(system):

    engine, _, provider = build(
        system,
        trusted_scope="Project Atlas",
    )

    result = engine.ask(
        "What is the annual revenue of Project Atlas?"
    )

    assert result.route == "abstain"
    assert provider.calls == 0


def test_forced_generation_supported(system):

    engine, _, provider = build(system)

    provider.answer = "Mira Rao [S1]"

    result = engine.ask(
        RAGRequest(
            query="Who is the project owner?",
            mode="generate",
        )
    )

    assert result.route == "generate"
    assert result.validation_status == "supported"
    assert result.metrics.generative_llm_calls == 1
    assert provider.calls == 1


def test_wrong_model_answer_corrected(system):

    engine, _, provider = build(system)

    provider.answer = "Neha Iyer [S1]"

    result = engine.ask(
        RAGRequest(
            query="Who is the project owner?",
            mode="generate",
        )
    )

    assert result.route == "deterministic"
    assert result.answer == "Mira Rao [S1]"
    assert result.metrics.generative_llm_calls == 1
    assert result.metrics.total_tokens == 115
    assert provider.calls == 1


def test_model_false_abstention_corrected(system):

    engine, _, provider = build(system)

    provider.answer = (
        "Insufficient evidence in the indexed documents."
    )

    result = engine.ask(
        RAGRequest(
            query="Who is the project owner?",
            mode="generate",
        )
    )

    assert result.route == "deterministic"
    assert result.metrics.generative_llm_calls == 1
    assert "Mira Rao" in result.answer


def test_complex_unverified_answer_fallback(system):

    engine, _, provider = build(system)

    provider.answer = (
        "An invented explanation. [S1]"
    )

    result = engine.ask(
        "Explain the project architecture."
    )

    assert result.route == "extractive"
    assert result.validation_status == "unverified"
    assert "invented explanation" not in result.answer


def test_exact_cache_direct_answer(system):

    engine, search, provider = build(system)

    search.source = "exact_cache"

    result = engine.ask(
        "Who is the project owner?"
    )

    assert result.route == "deterministic"
    assert result.metrics.embedding_calls == 0
    assert result.metrics.vector_store_queries == 0
    assert result.metrics.generative_llm_calls == 0
    assert provider.calls == 0


def test_empty_evidence_abstains(system):

    engine, search, provider = build(system)

    search.evidence = []

    result = engine.ask(
        "Who is the project owner?"
    )

    assert result.route == "abstain"
    assert provider.calls == 0


def test_wrong_model_citation_corrected(system):

    engine, _, provider = build(system)

    provider.answer = "Mira Rao [S999]"

    result = engine.ask(
        RAGRequest(
            query="Who is the project owner?",
            mode="generate",
        )
    )

    assert result.route == "deterministic"
    assert result.answer == "Mira Rao [S1]"
    assert result.metrics.generative_llm_calls == 1


def test_realistic_pdf_fact_validation(system):

    engine, search, provider = build(
        system,
        trusted_scope="Project Atlas",
    )

    search.evidence = [
        make_evidence(
            text=(
                "This project uses local retrieval.\n"
                "The project owner is Mira Rao. "
                "The system supports multiple documents."
            )
        )
    ]

    result = engine.ask(
        "Who is the project owner of Project Atlas?"
    )

    assert result.route == "deterministic"
    assert result.answer == "Mira Rao [S1]"
    assert result.validation_status == "supported"
    assert result.metrics.generative_llm_calls == 0
    assert provider.calls == 0


def test_multiline_pdf_fact_validation(system):

    engine, search, provider = build(
        system,
        trusted_scope="Project Atlas",
    )

    search.evidence = [
        make_evidence(
            text=(
                "The system uses a vector database.\n\n"
                "The\nstorage owner is Alice Smith."
            )
        )
    ]

    result = engine.ask(
        "Who is the storage owner of Project Atlas?"
    )

    assert result.route == "deterministic"
    assert result.answer == "Alice Smith [S1]"
    assert result.validation_status == "supported"
    assert result.metrics.generative_llm_calls == 0
    assert provider.calls == 0
