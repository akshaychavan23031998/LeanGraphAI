"""Proof-first publication: bounded active-catalog checks and integration.

Synthetic fixtures deliberately exercise real HybridEngine provenance guards,
without requiring Ollama, Chroma storage or network access.
"""
from dataclasses import replace
from contextlib import contextmanager

import pytest

from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.exceptions import ConfigurationError, RetrievalError
from leangraph_ai.graph import NetworkXGraphStore
from leangraph_ai.hybrid import HybridEngine
from leangraph_ai.indexing.schemas import IndexedDocument, IndexSnapshot
from leangraph_ai.rag import RAGRequest
from leangraph_ai.rag.claim_support import (
    MAX_CATALOG_CHUNKS, bind_active_claim_review, prepare_claim_proof,
    verify_catalog_claim,
)
from leangraph_ai.rag.inference_policy import capture_inference
from test_rag import system, make_evidence
from test_phase12_32_adaptive_recovery import setup, QUESTION, TEXT

OWNER = 'Who owns Orchard Engine?'
CHAIN = 'Who owns the collection used by Orchard Engine?'


def source(text, i=1, *, start=0, doc=None, page=1):
    item = make_evidence(text=text, citation_id=f'S{i}', document_id=doc or f'doc-{i}',
                         chunk_id=f'chunk-{i}', start_char=start)
    return replace(item, citation=replace(item.citation, page_number=page))


def catalog(items):
    return {c.chunk_id: DocumentChunk(c.chunk_id, c.document_id, c.document_version,
                c.content_hash, c.filename, c.page_number, index, c.start_char,
                c.end_char, 0, item.text)
            for index, item in enumerate(items) for c in [item.citation]}


def snapshot_for(chunks):
    groups = {}
    for chunk in chunks.values():
        groups.setdefault(chunk.document_id, []).append(chunk)
    docs = []
    for doc_id, group in groups.items():
        c = group[0]
        docs.append(IndexedDocument(doc_id, c.filename, c.content_hash, c.document_version,
                    'signature', doc_id, [doc_id + ':' + item.id for item in group], 0))
    return IndexSnapshot('test-registry', 6, docs)


@contextmanager
def runtime(system, retrieved, active=None, **options):
    rag, search, provider = setup(system, **({'proof_first_enabled': True} | options))
    search.evidence = retrieved
    chunks = catalog(active if active is not None else retrieved)
    snapshot = snapshot_for(chunks)
    search.index_engine.snapshot = lambda: snapshot
    with NetworkXGraphStore() as graph:
        hybrid = HybridEngine(graph, rag, chunks, namespace='demo',
                              auto_vector_fallback=True, extended_facts=True,
                              adaptive_generation_fallback=True)
        yield hybrid, rag, search, provider


def check(question, retrieved, active):
    return verify_catalog_claim(question, retrieved, prepare_claim_proof(question, retrieved), catalog(active))


@pytest.mark.parametrize('question,text,value', [
    (QUESTION, TEXT, '31.5 kWh'),
    (OWNER, 'ORCHARD / TEST CORPUS\nEquipment policy\nThe Orchard Engine is owned by Mina Patel.\nsource.pdf\n1 / 2', 'Mina Patel'),
    ('Who maintains Beacon Service?', 'ORCHARD / TEST CORPUS\nService policy\nThe Beacon Service is maintained by Iris Lane.\nsource.pdf\n1 / 2', 'Iris Lane'),
    ('Who is the reporting lead of Project Orchard?', 'In Project Orchard, the reporting team prepares local summaries. Its reporting lead is Iris Lane.', 'Iris Lane'),
])
def test_complete_proof_skips_provider(system, question, text, value):
    with runtime(system, [source(text)]) as (hybrid, _, search, provider):
        provider.fail = True  # The provider must not be consulted.
        with capture_inference() as trace:
            result = hybrid.ask(question, mode='vector', allow_generation=True)
        assert result.status == 'answered', (result.reason, trace.events)
        assert result.answer == value
        assert result.llm_calls == result.tokens == provider.calls == 0
        assert result.vector_queries == search.calls == 1
        assert len(result.citations) == 1
        assert result.evidence[0].supports_answer
        assert 'proof_first_answer' in trace.events
        assert 'generation_attempted' not in trace.events


@pytest.mark.parametrize('other,status', [
    ('The installed cell has a nominal capacity of 12 kWh.', 'conflict'),
    ('The installed cell has a nominal capacity of 31.5 Wh.', 'conflict'),
    ('The installed cell may have a nominal capacity of 31.5 kWh.', 'unresolved'),
    ('The installed cell has a nominal capacity of 31.5 kWh. It has a nominal capacity of 12 kWh.', 'unresolved'),
])
def test_conflict_outside_top_k_is_terminal(system, other, status):
    first = source(TEXT)
    with runtime(system, [first], [first, source(other, 2)]) as (hybrid, _, search, provider):
        with capture_inference() as trace:
            result = hybrid.ask(QUESTION, mode='vector', allow_generation=True)
        assert result.status == status, result.reason
        assert not result.citations
        assert provider.calls == result.llm_calls == 0
        assert search.calls == 1
        assert 'proof_first_rejected' in trace.events


def test_unrelated_numeric_scope_and_duplicate_facts(system):
    first = source(TEXT)
    active = [first, source(TEXT, 2), source('The test cell has a nominal capacity of 12 kWh.', 3)]
    with runtime(system, [first], active) as (hybrid, _, _, provider):
        result = hybrid.ask(QUESTION, mode='vector', allow_generation=True)
        assert result.answer == '31.5 kWh', result.reason
        assert result.llm_calls == provider.calls == 0
        assert len(result.citations) == 1


@pytest.mark.parametrize('additional,status', [
    (None, 'answered'),
    ('Iris Lane owns orchard_log.', 'conflict'),
    ('Orchard Engine uses the alternative_log collection. Mina Patel owns alternative_log.', 'conflict'),
])
def test_bounded_expansion_and_every_chain_edge(system, additional, status):
    first = source('Orchard Engine uses the orchard_log collection.')
    second = source('Beacon Gateway uses the orchard_log collection. The collection is owned by Mina Patel.', 2)
    active = [first, second] + ([source(additional, 3)] if additional else [])
    with runtime(system, [first], active) as (hybrid, _, search, provider):
        original = search.search
        def follow_up(**kwargs):
            result = original(**kwargs)
            if kwargs['query'] == 'Who owns orchard_log?':
                return replace(result, evidence=[second])
            return result
        search.search = follow_up
        provider.answer = 'Wrong output [S999]'
        with capture_inference() as trace:
            result = hybrid.ask(CHAIN, allow_generation=True)
        assert result.status == status, (result.reason, trace.events)
        assert result.selected_route == 'graph_to_vector'
        assert result.vector_queries == search.calls == 2
        assert result.llm_calls == provider.calls == 0
        assert 'claim_expansion_completed' in trace.events
        if status == 'answered':
            assert result.answer == 'Mina Patel'
            assert len(result.citations) == 2
            assert all(x.supports_answer for x in result.evidence)
            assert {x.chunk_id for x in result.citations} == {'chunk-1', 'chunk-2'}
        else:
            assert not result.citations
            assert 'proof_first_rejected' in trace.events


def test_standalone_missing_catalog_fails_closed(system):
    engine, _, provider = setup(system, proof_first_enabled=True)
    result = engine.ask(QUESTION)
    assert result.route == 'abstain'
    assert 'catalog is unavailable' in result.reason
    assert provider.calls == 0


def test_explicit_generate_mode_remains_available(system):
    engine, _, provider = setup(system, proof_first_enabled=True)
    result = engine.ask(RAGRequest(QUESTION, mode='generate'))
    assert result.route == 'generate', result.reason
    assert provider.calls == 1


@pytest.mark.parametrize('option', [{'proof_first_enabled': False}, {'deterministic_enabled': False}])
def test_opt_out_preserves_model_validation(system, option):
    engine, _, provider = setup(system, **({'proof_first_enabled': True} | option))
    provider.answer = '12 kWh [S1]'
    result = engine.ask(QUESTION)
    assert result.route == 'abstain'
    assert provider.calls == 1


def test_generation_disabled_preserves_previous_behavior(system):
    engine, _, provider = setup(system, proof_first_enabled=True, generation_enabled=False)
    result = engine.ask(QUESTION)
    assert result.route != 'generate'
    assert provider.calls == 0


def test_extract_only_unchanged(system):
    engine, _, provider = setup(system, proof_first_enabled=True)
    assert engine.ask(RAGRequest(QUESTION, mode='extractive')).route == 'extractive'
    assert provider.calls == 0


def test_invalid_config_flag(system):
    with pytest.raises(ConfigurationError, match='proof_first_enabled'):
        setup(system, proof_first_enabled='true')


def test_explicit_graph_stays_graph_only(system):
    first = source('Orchard Engine uses the orchard_log collection.')
    second = source('Mina Patel owns orchard_log.', 2)
    with runtime(system, [first], [first, second]) as (hybrid, _, search, provider):
        result = hybrid.ask(CHAIN, mode='graph', allow_generation=True)
        assert result.selected_route == 'graph'
        assert result.status != 'answered'
        assert search.calls == provider.calls == 0


def test_exact_cache_proof_still_checks_catalog(system):
    first = source(TEXT)
    with runtime(system, [first]) as (hybrid, _, search, provider):
        search.source = 'exact_cache'
        result = hybrid.ask(QUESTION, mode='vector', allow_generation=True)
        assert result.status == 'answered'
        assert result.vector_queries == result.embedding_calls == provider.calls == 0


def test_approximate_initial_retrieval_rejected(system):
    with runtime(system, [source(TEXT)]) as (hybrid, _, search, provider):
        original = search.search
        search.search = lambda **kwargs: replace(original(**kwargs), approximate=True)
        result = hybrid.ask(QUESTION, mode='vector', allow_generation=True)
        assert result.status == 'unresolved'
        assert 'publication scope' in result.reason
        assert provider.calls == 0


def test_changed_snapshot_rejected(system):
    with runtime(system, [source(TEXT)]) as (hybrid, _, search, provider):
        original = search.search
        def change_snapshot(**kwargs):
            result = original(**kwargs)
            snapshot = search.index_engine.snapshot()
            search.index_engine.snapshot = lambda: replace(snapshot, corpus_version=7)
            return result
        search.search = change_snapshot
        with pytest.raises(RetrievalError, match='Corpus changed'):
            hybrid.ask(QUESTION, mode='vector', allow_generation=True)
        assert provider.calls == 0


@pytest.mark.parametrize('tamper', ['text', 'filename', 'chunk_id', 'version', 'hash', 'start'])
def test_tampered_retrieved_provenance(tamper):
    real = source(TEXT)
    forged = real
    if tamper == 'text':
        forged = replace(real, text=TEXT.replace('31.5', '12.5'))
    else:
        field, value = {'filename': ('filename', 'wrong.pdf'), 'chunk_id': ('chunk_id', 'wrong'),
                        'version': ('document_version', 2), 'hash': ('content_hash', 'wrong'),
                        'start': ('start_char', -1)}[tamper]
        forged = replace(real, citation=replace(real.citation, **{field: value}))
    assert check(QUESTION, [forged], [real]).status != 'supported'


def test_catalog_budget_above_retrieval_limit():
    first = source(TEXT)
    active = [first] + [source('Unrelated reference.', i) for i in range(2, 42)]
    assert check(QUESTION, [first], active).status == 'supported'
    too_many = [first] + [source('Unrelated reference.', i) for i in range(2, MAX_CATALOG_CHUNKS + 2)]
    assert check(QUESTION, [first], too_many).status != 'supported'


def test_catalog_character_budgets():
    first = source(TEXT)
    assert check(QUESTION, [first], [first, source('x' * 20001, 2)]).status != 'supported'
    oversized = [first] + [source('x' * 20000, i) for i in range(2, 52)]
    assert check(QUESTION, [first], oversized).status != 'supported'


def test_overlap_reconstruction_preserves_proof_and_detects_corruption():
    full = TEXT + ' Unrelated reference.'
    first = source(TEXT)
    second = source(full[30:], 2, start=30, doc='doc-1')
    assert check(QUESTION, [first], [first, second]).status == 'supported'
    corrupted = replace(second, text='x' + second.text[1:])
    assert check(QUESTION, [first], [first, corrupted]).status != 'supported'
    gap = source('Unrelated reference.', 2, start=len(TEXT) + 2, doc='doc-1')
    assert check(QUESTION, [first], [first, gap]).status != 'supported'


def test_cross_chunk_conflict_cannot_hide_in_fragments():
    first = source(TEXT + ' The installed cell has a nominal')
    full = first.text + ' capacity of 12 kWh.'
    second = source(full[len(first.text)-8:], 2, start=len(first.text)-8, doc='doc-1')
    # Retrieve a separate clean statement, but scan the entire overlapping page.
    retrieved = source(TEXT, 3)
    result = check(QUESTION, [retrieved], [first, second, retrieved])
    assert result.status == 'conflicting'


def test_truncated_period_does_not_publish_with_other_matching_source():
    partial = source('Mina Patel owns Orchard Engine.')
    whole = source('Mina Patel owns Orchard Engine.com.')
    valid_elsewhere = source(partial.text, 2)
    # Exact retrieved bytes, but the apparent sentence terminator is inside
    # a different entity name in the full active page.
    assert check(OWNER, [partial], [whole, valid_elsewhere]).status != 'supported'


def test_correction_on_other_page_is_not_ignored():
    first = source('Mina Patel owns Orchard Engine.')
    correction = source('Correction: the ownership statement is false.', 2, doc='doc-1', page=2)
    assert check(OWNER, [first], [first, correction]).status != 'supported'


def test_binding_cannot_leak_to_another_engine_or_later_request(system):
    engine, _, provider = setup(system, proof_first_enabled=True)
    with bind_active_claim_review(object(), lambda *args: pytest.fail('wrong engine callback')):
        assert engine.ask(QUESTION).route == 'abstain'
    assert engine.ask(QUESTION).route == 'abstain'
    assert provider.calls == 0
