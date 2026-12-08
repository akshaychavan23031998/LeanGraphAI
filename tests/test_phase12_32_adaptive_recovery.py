"""Opt-in recovery integration using existing mock runtime fixtures."""
from dataclasses import replace

import pytest

from leangraph_ai.hybrid import HybridEngine
from leangraph_ai.rag.inference_policy import capture_inference
from leangraph_ai.rag import RAGRequest
from test_rag import system, make_evidence
from test_rag_integration import build
from test_hybrid_engine import system as graph_system

QUESTION = 'What is the nominal capacity of the installed cell?'
TEXT = 'The installed cell has a nominal capacity of 31.5 kWh.'


def setup(system, **options):
    engine, search, provider = build(system, **({'verified_claim_recovery': True} | options))
    search.evidence = [make_evidence(text=TEXT)]
    provider.answer = '31.5 kWh [S1]'
    return engine, search, provider


def test_opt_in_recovery(system):
    engine, search, provider = setup(system)
    with capture_inference() as trace:
        result = engine.ask(QUESTION)
    assert result.route == 'generate', (result.route, result.reason, trace.events)
    assert result.validation_status == 'supported'
    assert result.answer == '31.5 kWh [S1]'
    assert provider.calls == 1
    assert 'claim_proof_ready' in trace.events
    assert 'claim_proof_accepted' in trace.events


@pytest.mark.parametrize('options', [{'verified_claim_recovery': False}, {'generation_enabled': False}])
def test_no_recovery_without_feature_and_generation(system, options):
    engine, _, provider = setup(system, **options)
    result = engine.ask(QUESTION)
    assert result.route != 'generate'
    assert provider.calls == 0


def test_existing_deterministic_fast_path(system):
    engine, _, provider = build(system, verified_claim_recovery=True)
    assert engine.ask('Who is the project owner?').route == 'deterministic'
    assert provider.calls == 0


def test_extractive_mode_stays_extractive(system):
    engine, _, provider = setup(system)
    assert engine.ask(RAGRequest(QUESTION, mode='extractive')).route == 'extractive'
    assert provider.calls == 0


def test_cache_reuse(system):
    engine, search, provider = setup(system)
    search.source = 'exact_cache'
    result = engine.ask(QUESTION)
    assert result.route == 'generate', result.reason
    assert result.metrics.embedding_calls == 0
    assert provider.calls == 1


@pytest.mark.parametrize('answer', ['31.5 Wh [S1]', '12 kWh [S1]', '31.5 kWh [S99]', '31.5 kWh [S1] is safe'])
def test_recovery_rejects_invalid_model_output(system, answer):
    engine, _, provider = setup(system)
    provider.answer = answer
    result = engine.ask(QUESTION)
    assert result.route == 'abstain'
    assert provider.calls == 1
    assert not result.citations


def test_recovery_conflict_skips_model(system):
    engine, search, provider = setup(system)
    search.evidence.append(make_evidence(citation_id='S2', document_id='doc-2', chunk_id='chunk-2',
                                         text='The installed cell has a nominal capacity of 12 kWh.'))
    result = engine.ask(QUESTION)
    assert result.route == 'abstain'
    assert result.validation_status == 'conflicting'
    assert provider.calls == 0


def test_missing_proof_skips_model(system):
    engine, search, provider = setup(system)
    search.evidence = [make_evidence(text='The separate device has a nominal capacity of 31.5 kWh.')]
    result = engine.ask(QUESTION)
    assert result.route == 'abstain'
    assert provider.calls == 0


def test_provider_failure_and_length_abstain(system):
    engine, _, provider = setup(system)
    provider.fail = True
    assert engine.ask(QUESTION).route == 'abstain'
    provider.fail = False
    provider.finish_reason = 'length'
    assert engine.ask(QUESTION).route == 'abstain'


def test_two_edge_context_required(system):
    question = 'Who owns the collection used by Orchard Engine?'
    engine, search, provider = setup(system, max_context_chunks=1)
    search.evidence = [make_evidence(text='Orchard Engine uses the orchard_log collection.'),
                       make_evidence(citation_id='S2', document_id='doc-2', chunk_id='chunk-2',
                                     text='Mina Patel owns orchard_log.')]
    provider.answer = 'Mina Patel [S1] [S2]'
    assert engine.ask(question).route == 'abstain'
    assert provider.calls == 0


@pytest.mark.parametrize('mode,permission,feature,expected', [('auto',True,True,True), ('auto',False,True,False), ('auto',True,False,False), ('graph',True,True,False)])
def test_bounded_graph_chain_route(graph_system, mode, permission, feature, expected):
    graph, source, vector, _ = graph_system
    vector.config.generation_enabled = True
    vector.config.verified_claim_recovery = feature
    engine = HybridEngine(graph, vector, {source.chunk.id: source.chunk}, namespace='demo',
                          auto_vector_fallback=True, adaptive_generation_fallback=True)
    result = engine.ask('Who owns the collection used by Orchard Engine?', mode=mode, allow_generation=permission)
    assert result.fallback_attempted is expected
    assert vector.calls == int(expected)
    assert result.status == 'unresolved'


def test_unsupported_multihop_stays_terminal(graph_system):
    graph, source, vector, _ = graph_system
    vector.config.generation_enabled = True
    vector.config.verified_claim_recovery = True
    engine = HybridEngine(graph, vector, {source.chunk.id: source.chunk}, namespace='demo',
                          auto_vector_fallback=True, adaptive_generation_fallback=True)
    result = engine.ask('Who maintains the embedding model used by Orchard Engine?', allow_generation=True)
    assert not result.fallback_attempted
    assert vector.calls == 0


@pytest.mark.parametrize('second_version,conflict,expected', [(6,False,'generate'), (7,False,'abstain'), (6,True,'abstain')])
def test_one_bounded_collection_expansion(system, second_version, conflict, expected):
    question = 'Who owns the collection used by Orchard Engine?'
    engine, search, provider = setup(system)
    search.evidence = [make_evidence(text='Orchard Engine uses the orchard_log collection. Iris Lane owns Orchard Engine.')]
    provider.answer = 'Mina Patel [S1] [S2]'
    original_search = search.search
    calls = []

    def follow_up(**kwargs):
        calls.append(kwargs)
        response = original_search(**kwargs)
        if len(calls) == 2:
            response = replace(response, corpus_version=second_version, evidence=[
                make_evidence(text='Mina Patel owns orchard_log.', document_id='doc-2', chunk_id='chunk-2'),
            ])
            if conflict:
                response.evidence.append(make_evidence(text='Iris Lane owns orchard_log.', citation_id='S2', document_id='doc-3', chunk_id='chunk-3'))
        return response

    search.search = follow_up
    with capture_inference() as trace:
        result = engine.ask(RAGRequest(question, document_ids=['doc-1', 'doc-2', 'doc-3']))
    assert result.route == expected, (result.reason, trace.events)
    assert len(calls) == 2
    assert calls[1]['query'] == 'Who owns orchard_log?'
    assert calls[1]['document_ids'] == calls[0]['document_ids']
    assert calls[1]['top_k'] <= 8
    assert calls[1]['allow_semantic_cache'] is False
    assert result.metrics.vector_store_queries == 2
    assert result.metrics.embedding_calls == 2
    assert provider.calls == int(expected == 'generate')
    assert 'claim_expansion_attempted' in trace.events
    if expected == 'generate':
        assert len(result.citations) == 2


def test_no_expansion_for_competing_collection_identity(system):
    engine, search, provider = setup(system)
    search.evidence = [make_evidence(text='Orchard Engine uses the orchard_log collection. Orchard Engine uses the other_log collection.')]
    result = engine.ask('Who owns the collection used by Orchard Engine?')
    assert result.route == 'abstain'
    assert result.validation_status == 'conflicting'
    assert search.calls == 1
    assert provider.calls == 0


@pytest.mark.parametrize('tampered', [False, True])
def test_hybrid_to_rag_chain_with_active_source_catalog(system, tampered):
    """Exercise the actual hybrid/RAG boundary, including source integrity."""
    from leangraph_ai.documents.schemas import DocumentChunk
    from leangraph_ai.graph import NetworkXGraphStore
    from leangraph_ai.indexing.schemas import IndexSnapshot, IndexedDocument
    from leangraph_ai.exceptions import RetrievalError

    question = 'Who owns the collection used by Orchard Engine?'
    engine, search, provider = setup(system)
    evidence = [make_evidence(text='Orchard Engine uses the orchard_log collection.'),
                make_evidence(text='Mina Patel owns orchard_log.', document_id='doc-2', chunk_id='chunk-2')]
    chunks = {}
    docs = []
    for item in evidence:
        c = item.citation
        chunks[c.chunk_id] = DocumentChunk(c.chunk_id, c.document_id, c.document_version,
                                          c.content_hash, c.filename, c.page_number,
                                          0, c.start_char, c.end_char, 0, item.text)
        docs.append(IndexedDocument(c.document_id, c.filename, c.content_hash, c.document_version,
                                    'signature', c.document_id, [c.document_id + ':' + c.chunk_id], 0))
    snapshot = IndexSnapshot('test-registry', 6, docs)
    search.index_engine.snapshot = lambda: snapshot
    search.evidence = [evidence[0]]
    initial_search = search.search

    def follow_up(**kwargs):
        result = initial_search(**kwargs)
        if kwargs['query'] == 'Who owns orchard_log?':
            second = evidence[1]
            if tampered:
                second = replace(second, text='Iris Lane owns orchard_log.')
                second = replace(second, citation=replace(second.citation, end_char=len(second.text)))
            return replace(result, evidence=[second])
        return result

    search.search = follow_up
    provider.answer = ('Iris Lane' if tampered else 'Mina Patel') + ' [S1] [S2]'
    with NetworkXGraphStore() as graph:
        hybrid = HybridEngine(graph, engine, chunks, namespace='demo',
                              auto_vector_fallback=True, extended_facts=True,
                              adaptive_generation_fallback=True)
        if tampered:
            with pytest.raises(RetrievalError):
                hybrid.ask(question, allow_generation=True)
        else:
            result = hybrid.ask(question, allow_generation=True)
            assert result.status == 'answered', result.reason
            assert result.answer == 'Mina Patel'
            assert result.selected_route == 'graph_to_vector'
            assert result.fallback_attempted
            assert result.vector_queries == 2
            assert result.llm_calls == 1
            assert len(result.citations) == 2
            assert all(item.supports_answer for item in result.evidence)
