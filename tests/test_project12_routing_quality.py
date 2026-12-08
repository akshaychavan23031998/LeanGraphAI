
"""Regression tests for bounded automatic retrieval fallback."""

from dataclasses import replace

import pytest

from leangraph_ai.exceptions import RetrievalError

from leangraph_ai.extraction import SourceSpan

from leangraph_ai.graph import (
    GraphNode,
    GraphEdge,
    GraphTriple,
)

from leangraph_ai.hybrid import HybridEngine

from leangraph_ai.rag.schemas import RAGResponse

from leangraph_ai.retrieval.citations import Evidence

from leangraph_ai.traversal import TraversalConfig

from test_hybrid_engine import system


def create_engine(
    system,
    *,
    fallback=True,
    config=None,
):

    graph, source, vector, _ = system

    return HybridEngine(
        graph,
        vector,
        {
            source.chunk.id: source.chunk,
        },
        namespace='demo',
        config=config,
        auto_vector_fallback=fallback,
    )


def create_supported_vector_response(
    system,
    answer,
):

    _, source, vector, _ = system

    proof = source.build_evidence(
        SourceSpan(
            0,
            len(source.chunk.text),
        )
    )

    citation = replace(
        proof.citation,
        citation_id='S1',
    )

    vector.response = RAGResponse(
        'q',
        answer + ' [S1]',
        'deterministic',
        'supported',
        1,
        citations=[citation],
        evidence=[
            Evidence(
                proof.text,
                0.90,
                citation,
            )
        ],
        validation_status='supported',
    )


def test_backward_compatible_default(system):

    _, _, vector, engine = system

    result = engine.ask(
        'Who owns Atlas Search?'
    )

    assert result.status == 'unresolved'

    assert vector.calls == 0

    assert result.selected_route == 'graph'

    assert not result.fallback_attempted


def test_auto_attempts_vector_on_graph_miss(system):

    _, _, vector, _ = system

    engine = create_engine(system)

    result = engine.ask(
        'Who owns Atlas Search?'
    )

    assert result.fallback_attempted

    assert result.selected_route == (
        'graph_to_vector'
    )

    assert result.fallback_reason

    assert vector.calls == 1

    assert result.status == 'unresolved'


def test_fallback_returns_validated_vector_answer(system):

    _, _, vector, _ = system

    # This test exercises routing using the existing
    # mock vector response contract.
    # Semantic entailment is tested separately by
    # the real fact and answer validation suites.

    create_supported_vector_response(
        system,
        'Alice Brown',
    )

    engine = create_engine(system)

    result = engine.ask(
        'Who owns Atlas Search?'
    )

    assert result.status == 'answered'

    assert result.answer == 'Alice Brown'

    assert result.selected_route == (
        'graph_to_vector'
    )

    assert result.fallback_attempted

    assert result.citations

    assert vector.calls == 1

    assert result.llm_calls == 0


def test_successful_graph_answer_avoids_fallback(system):

    _, _, vector, _ = system

    engine = create_engine(system)

    result = engine.ask(
        'Who maintains Atlas-Mini?'
    )

    assert result.status == 'answered'

    assert result.answer == 'Alice Brown'

    assert result.selected_route == 'graph'

    assert not result.fallback_attempted

    assert vector.calls == 0


def test_graph_only_never_falls_back(system):

    _, _, vector, _ = system

    engine = create_engine(system)

    result = engine.ask(
        'Who owns Atlas Search?',
        mode='graph',
    )

    assert result.status == 'unresolved'

    assert result.selected_route == 'graph'

    assert not result.fallback_attempted

    assert vector.calls == 0


def test_vector_only_keeps_existing_behavior(system):

    _, _, vector, _ = system

    engine = create_engine(system)

    result = engine.ask(
        'Who owns Atlas Search?',
        mode='vector',
    )

    assert result.selected_route == 'vector'

    assert result.graph_searches == 0

    assert not result.fallback_attempted

    assert vector.calls == 1


def test_hybrid_keeps_existing_graph_vector_execution(system):

    _, _, vector, _ = system

    engine = create_engine(system)

    result = engine.ask(
        'Who maintains Atlas-Mini?',
        mode='hybrid',
    )

    assert result.status == 'answered'

    assert result.selected_route == (
        'graph_vector'
    )

    assert not result.fallback_attempted

    assert vector.calls == 1


def test_graph_conflict_does_not_fallback(system):

    graph, _, vector, _ = system

    model = graph.find_nodes(
        'Atlas-Mini',
        namespace='demo',
    )[0]

    person = GraphNode.create(
        'Bob Smith',
        'person',
        namespace='demo',
    )

    proof = graph.outgoing_edges(
        model.entity_id,
        'maintained_by',
    )[0].evidence

    graph.add_triple(
        GraphTriple(
            model,
            GraphEdge.create(
                model,
                'maintained_by',
                person,
                proof,
            ),
            person,
        )
    )

    engine = create_engine(system)

    result = engine.ask(
        'Who maintains Atlas-Mini?'
    )

    assert result.status == 'conflict'

    assert not result.citations

    assert not result.fallback_attempted

    assert vector.calls == 0


def test_ambiguous_identity_does_not_fallback(system):

    graph, _, vector, _ = system

    graph.add_node(
        GraphNode.create(
            'Atlas-Mini',
            'model',
            namespace='demo',
            identity_key='another-model',
        )
    )

    engine = create_engine(system)

    result = engine.ask(
        'Who maintains Atlas-Mini?'
    )

    assert result.status == 'ambiguous'

    assert not result.fallback_attempted

    assert vector.calls == 0


def test_incomplete_traversal_does_not_fallback(system):

    _, _, vector, _ = system

    engine = create_engine(
        system,
        config=TraversalConfig(
            max_hops=0,
        ),
    )

    result = engine.ask(
        'Who maintains Atlas-Mini?'
    )

    assert result.status == 'incomplete'

    assert not result.fallback_attempted

    assert vector.calls == 0


def test_unresolved_multi_hop_does_not_fallback(system):

    _, _, vector, _ = system

    engine = create_engine(system)

    result = engine.ask(
        'Who maintains the embedding model '
        'used by Unknown System?'
    )

    assert result.status == 'unresolved'

    assert not result.fallback_attempted

    assert vector.calls == 0


def test_generation_enabled_engine_does_not_silently_fallback(
    system,
):

    _, _, vector, _ = system

    vector.config.generation_enabled = True

    engine = create_engine(system)

    result = engine.ask(
        'Who owns Atlas Search?'
    )

    assert result.status == 'unresolved'

    assert vector.calls == 0

    assert result.llm_calls == 0

    assert not result.fallback_attempted


def test_vector_conflict_is_preserved(system):

    _, _, vector, _ = system

    vector.response.validation_status = (
        'conflicting'
    )

    engine = create_engine(system)

    result = engine.ask(
        'Who owns Atlas Search?'
    )

    assert result.status == 'conflict'

    assert result.fallback_attempted

    assert not result.citations

    assert vector.calls == 1


def test_invalid_fallback_citation_is_rejected(system):

    _, _, vector, _ = system

    create_supported_vector_response(
        system,
        'Alice Brown',
    )

    vector.response.answer = (
        'Alice Brown [S99]'
    )

    engine = create_engine(system)

    with pytest.raises(
        RetrievalError,
        match='citations',
    ):

        engine.ask(
            'Who owns Atlas Search?'
        )


def test_graph_metrics_preserved_after_fallback(system):

    _, _, vector, _ = system

    engine = create_engine(system)

    question = 'Who owns Atlas Search?'

    graph_result = engine.ask(
        question,
        mode='graph',
    )

    auto_result = engine.ask(
        question,
        mode='auto',
    )

    assert (
        auto_result.graph_searches
        == graph_result.graph_searches
    )

    assert (
        auto_result.graph_expansions
        == graph_result.graph_expansions
    )

    assert (
        auto_result.graph_edges_examined
        == graph_result.graph_edges_examined
    )

    assert auto_result.fallback_attempted

    assert vector.calls == 1


def test_unsupported_graph_grammar_uses_vector(system):

    _, _, vector, _ = system

    engine = create_engine(system)

    result = engine.ask(
        'Explain caching'
    )

    assert result.selected_route == 'vector'

    assert not result.fallback_attempted

    assert vector.calls == 1


@pytest.mark.parametrize(
    'invalid',
    [
        1,
        0,
        'true',
        None,
        [],
    ],
)
def test_invalid_fallback_configuration(
    system,
    invalid,
):

    with pytest.raises(
        RetrievalError,
        match='auto_vector_fallback',
    ):

        create_engine(
            system,
            fallback=invalid,
        )
