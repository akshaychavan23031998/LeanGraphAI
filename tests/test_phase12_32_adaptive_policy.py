"""Phase 12.32 batch 1: opt-in fallback and content-free diagnostics.

Use existing mock providers and graph fixtures; no Ollama or network calls.
"""
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import pytest

from leangraph_ai.rag.inference_policy import (
    InferenceCode, capture_inference, decide_graph_fallback, record_inference,
)
from leangraph_ai.rag import RAGRequest
from leangraph_ai.hybrid import HybridEngine
from leangraph_ai.exceptions import RetrievalError
from test_hybrid_engine import system as graph_system
from test_rag import system as rag_system
from test_rag_integration import build


@pytest.mark.parametrize("eligible,enabled,requested,adaptive", list(product((False, True), repeat=4)))
def test_policy_truth_table(eligible, enabled, requested, adaptive):
    result = decide_graph_fallback(
        eligible=eligible, generation_enabled=enabled,
        generation_requested=requested, adaptive_generation_fallback=adaptive,
    )
    assert result.permitted == (eligible and (not enabled or (requested and adaptive)))
    assert result.allow_generation == (eligible and enabled and requested and adaptive)


def test_policy_rejects_non_boolean():
    with pytest.raises(TypeError):
        decide_graph_fallback(eligible=True, generation_enabled=True,
                              generation_requested=1, adaptive_generation_fallback=True)


def test_capture_is_bounded_and_context_local():
    with capture_inference() as capture:
        with pytest.raises(RuntimeError):
            with capture_inference():
                pass
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(record_inference, InferenceCode.GENERATION_ATTEMPTED).result()
        assert capture.events == []
        for _ in range(40):
            record_inference(InferenceCode.NO_EVIDENCE)
        assert capture.events == ["no_evidence"] * 32
        assert capture.dropped == 8
        with pytest.raises(TypeError):
            record_inference("private text")
    record_inference(InferenceCode.MODEL_ABSTAINED)
    assert len(capture.events) == 32


def graph_engine(graph_system, *, adaptive=True):
    graph, source, vector, _ = graph_system
    vector.config.generation_enabled = True
    engine = HybridEngine(graph, vector, {source.chunk.id: source.chunk},
                          namespace="demo", auto_vector_fallback=True,
                          adaptive_generation_fallback=adaptive)
    return engine, vector


def test_opted_in_direct_auto_miss_recovers(graph_system):
    engine, vector = graph_engine(graph_system)
    with capture_inference() as capture:
        result = engine.ask("Who owns Atlas Search?", allow_generation=True)
    assert result.selected_route == "graph_to_vector"
    assert result.fallback_attempted
    assert result.status == "unresolved"  # mock vector has no supported answer
    assert vector.calls == 1
    assert "graph_fallback_generation_opt_in" in capture.events


@pytest.mark.parametrize("adaptive,requested", [(False, True), (True, False), (False, False)])
def test_graph_miss_requires_both_permissions(graph_system, adaptive, requested):
    engine, vector = graph_engine(graph_system, adaptive=adaptive)
    result = engine.ask("Who owns Atlas Search?", allow_generation=requested)
    assert result.selected_route == "graph"
    assert not result.fallback_attempted
    assert vector.calls == 0


def test_explicit_graph_never_recovers_even_if_opted_in(graph_system):
    engine, vector = graph_engine(graph_system)
    result = engine.ask("Who owns Atlas Search?", mode="graph", allow_generation=True)
    assert result.selected_route == "graph"
    assert not result.fallback_attempted
    assert vector.calls == 0


def test_successful_graph_path_still_skips_vector(graph_system):
    engine, vector = graph_engine(graph_system)
    result = engine.ask("Who maintains Atlas-Mini?", allow_generation=True)
    assert result.status == "answered"
    assert result.selected_route == "graph"
    assert vector.calls == 0


def test_missing_multihop_remains_terminal(graph_system):
    engine, vector = graph_engine(graph_system)
    result = engine.ask("Who maintains the embedding model used by Unknown System?", allow_generation=True)
    assert result.status == "unresolved"
    assert not result.fallback_attempted
    assert vector.calls == 0


def test_invalid_policy_flag_rejected(graph_system):
    graph, source, vector, _ = graph_system
    with pytest.raises(RetrievalError):
        HybridEngine(graph, vector, {source.chunk.id: source.chunk}, adaptive_generation_fallback=1)


def test_strict_scope_gate_is_visible_and_preserved(rag_system):
    engine, search, provider = build(rag_system)
    search.source = "exact_cache"
    with capture_inference() as capture:
        result = engine.ask("Who is the project owner of Project Atlas?")
    assert result.route == "abstain"
    assert result.retrieval_source == "exact_cache"
    assert provider.calls == 0
    assert "scoped_fact_unresolved" in capture.events
    assert "generation_attempted" not in capture.events


def test_deterministic_fast_path_visible(rag_system):
    engine, _, provider = build(rag_system)
    with capture_inference() as capture:
        result = engine.ask("Who is the project owner?")
    assert result.route == "deterministic"
    assert provider.calls == 0
    assert "deterministic_fast_path" in capture.events


def test_cache_reuse_allows_authorized_generation(rag_system):
    engine, search, provider = build(rag_system)
    search.source = "exact_cache"
    provider.answer = "Mira Rao [S1]"
    with capture_inference() as capture:
        result = engine.ask(RAGRequest("Who is the project owner?", mode="generate"))
    assert result.route == "generate"
    assert result.validation_status == "supported"
    assert result.metrics.embedding_calls == 0
    assert provider.calls == 1
    assert capture.events == ["generation_attempted", "generation_returned", "generated_validation_accepted"]


def test_wrong_generated_answer_is_not_accepted(rag_system):
    engine, _, provider = build(rag_system)
    provider.answer = "Invented answer [S1]"
    with capture_inference() as capture:
        result = engine.ask("Explain the project architecture.")
    assert result.route != "generate"
    assert provider.calls == 1
    assert "generated_validation_rejected" in capture.events
    assert "generated_validation_accepted" not in capture.events


def test_ambiguous_graph_remains_terminal(graph_system):
    from leangraph_ai.graph import GraphNode

    graph, source, vector, _ = graph_system
    graph.add_node(GraphNode.create('Atlas-Mini', 'model', namespace='demo',
                                    identity_key='another-model'))
    engine, _ = graph_engine(graph_system)
    result = engine.ask('Who maintains Atlas-Mini?', allow_generation=True)
    assert result.status == 'ambiguous'
    assert not result.fallback_attempted
    assert vector.calls == 0


def test_conflicting_graph_remains_terminal(graph_system):
    from leangraph_ai.graph import GraphNode, GraphEdge, GraphTriple

    graph, _, vector, _ = graph_system
    model = graph.find_nodes('Atlas-Mini', namespace='demo')[0]
    person = GraphNode.create('Bob Smith', 'person', namespace='demo')
    proof = graph.outgoing_edges(model.entity_id, 'maintained_by')[0].evidence
    graph.add_triple(GraphTriple(model, GraphEdge.create(model, 'maintained_by', person, proof), person))
    engine, _ = graph_engine(graph_system)
    result = engine.ask('Who maintains Atlas-Mini?', allow_generation=True)
    assert result.status == 'conflict'
    assert not result.citations
    assert not result.fallback_attempted
    assert vector.calls == 0


def test_generation_disabled_does_not_call_provider(rag_system):
    engine, _, provider = build(rag_system, generation_enabled=False)
    with capture_inference() as capture:
        result = engine.ask('Explain the project architecture.')
    assert result.route != 'generate'
    assert provider.calls == 0
    assert 'generation_disabled' in capture.events


def test_inference_decisions_not_saved_in_history(tmp_path):
    from apps.backend.workspace import Workspace

    workspace = Workspace(tmp_path / 'workspace')
    try:
        assert workspace.save_chat({'question': 'synthetic question',
                                    'inference_events': ['no_evidence'],
                                    'inference_events_dropped': 0,
                                    'trace': {'events': []}})
        assert workspace.chat_history() == [{'question': 'synthetic question'}]
    finally:
        workspace.lock.close()


def test_worker_generation_runtime_preserves_deterministic_features(monkeypatch):
    from types import SimpleNamespace
    from apps.backend import worker
    from leangraph_ai import hybrid, rag, tools
    from leangraph_ai.hybrid.engine import HybridResult

    built = {}
    selected = []
    registry = SimpleNamespace(select=lambda role: selected.append(role))
    monkeypatch.setattr(worker, '_models', lambda registrations: registry)
    monkeypatch.setattr(tools, 'create_registry', lambda engine: object())

    def build_rag(**kwargs):
        built['rag'] = kwargs
        return object()

    class FakeHybrid:
        def __init__(self, *args, **kwargs):
            built['hybrid'] = kwargs

        def ask(self, question, *, mode, allow_generation):
            built['request'] = (question, mode, allow_generation)
            record_inference(InferenceCode.GRAPH_FALLBACK_GENERATION_OPT_IN)
            return HybridResult(question, mode, 'unresolved', 'No answer')

    monkeypatch.setattr(rag, 'IntelligentRAGEngine', build_rag)
    monkeypatch.setattr(hybrid, 'HybridEngine', FakeHybrid)
    runtime = worker.Runtime.__new__(worker.Runtime)
    runtime.engine = object()
    runtime.graph = object()
    runtime.search = object()
    runtime.chunks = {}
    response = runtime.dispatch('ask', {'question': 'Synthetic question', 'mode': 'auto',
                                         'allow_generation': True, 'models': []})
    assert selected == ['fast']
    assert built['rag']['config'].generation_enabled is True
    assert built['rag']['config'].abstain_on_unresolved_scoped_fact is True
    assert built['hybrid']['auto_vector_fallback'] is True
    assert built['hybrid']['extended_facts'] is True
    assert built['hybrid']['adaptive_generation_fallback'] is True
    assert built['request'] == ('Synthetic question', 'auto', True)
    assert response['inference_events'] == ['graph_fallback_generation_opt_in']
    assert response['inference_events_dropped'] == 0
