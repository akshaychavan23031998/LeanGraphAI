"""Batch 4A: bounded source windows and observation-only inference diagnostics.

No network, real embeddings, model downloads, or benchmark answer dependencies.
"""
import json
from dataclasses import replace

import pytest

from leangraph_ai.config import IntelligentRAGConfig
from leangraph_ai.exceptions import ConfigurationError, ResourceLimitError, ModelNotFoundError
from leangraph_ai.graph import GraphNode, GraphEdge, GraphTriple
from leangraph_ai.hybrid import HybridEngine
from leangraph_ai.rag import IntelligentRAGEngine, RAGRequest
from leangraph_ai.rag.context_builder import ABSTENTION_TEXT
from leangraph_ai.rag.inference_policy import capture_inference, InferenceCode
from leangraph_ai.retrieval.passages import PassageSelector
from leangraph_ai.retrieval.validation import AnswerSupportValidator
from leangraph_ai.traversal import TraversalConfig
from test_rag import system, make_evidence
from test_rag_integration import build
from test_hybrid_engine import system as graph_system
from test_phase12_32_proof_first import runtime, source, QUESTION, TEXT


def slice_of(parent, start, end, identifier='P1'):
    return replace(parent, text=parent.text[start:end], citation=replace(
        parent.citation, citation_id=identifier,
        start_char=parent.citation.start_char+start, end_char=parent.citation.start_char+end))


def selector(**kwargs):
    return PassageSelector(context_windows_enabled=True, **kwargs)


def engine(system, **kwargs):
    return build(system, **({'context_windows_enabled': True,
                            'detailed_inference_enabled': True} | kwargs))


def test_opt_in_defaults_unchanged():
    config = IntelligentRAGConfig()
    assert not config.context_windows_enabled and not config.detailed_inference_enabled
    assert not PassageSelector().context_windows_enabled


@pytest.mark.parametrize('flag', ['context_windows_enabled','detailed_inference_enabled'])
def test_flags_are_boolean(system, flag):
    with pytest.raises(ConfigurationError):
        engine(system, **{flag: 1})


def test_selector_flag_is_boolean():
    with pytest.raises(TypeError):
        PassageSelector(context_windows_enabled='yes')


def test_preserve_adjacent_fact_without_rewriting_source():
    text = 'The Maritime Ledger records shipment arrivals. Its owner is Léa Morin.'
    parent = make_evidence(text=text, start_char=123)
    q = 'Who owns the Maritime Ledger?'
    old = PassageSelector(max_passages=1).select(q, [parent])[0].evidence
    new = selector(max_passages=1).select(q, [parent])[0].evidence
    assert 'Léa Morin' not in old.text
    assert new.text == text
    assert new.citation == replace(parent.citation, citation_id='P1')
    assert AnswerSupportValidator()._validate_evidence([new], [parent])


def test_preserve_preceding_subject():
    text = 'An archive documents ship departures. Its publication manager is Jo Kim.'
    parent = make_evidence(text=text)
    picked = selector(max_passages=1).select('Who is the publication manager?', [parent])
    assert picked[0].evidence.text == text


def test_short_neighbor_is_not_discarded():
    text = 'The maritime registry tracks all permits. It holds 8.'
    parent = make_evidence(text=text)
    assert selector(max_passages=1).select('What does the maritime registry hold?', [parent])[0].evidence.text == text


@pytest.mark.parametrize('gap', ['\n\n','\r\n  \r\n'])
def test_no_window_across_blank_paragraph(gap):
    first = 'The maritime registry tracks all permits.'
    second = 'A separate archive is maintained by Jo Kim.'
    parent = make_evidence(text=first+gap+second)
    picked = selector(max_passages=1).select('What does the maritime registry track?', [parent])
    assert picked[0].evidence.text == first


def test_no_window_across_recognized_heading():
    first = 'The maritime registry tracks all permits.'
    parent = make_evidence(text=first+'\nPROJECT OTHER | FICTIONAL TEST FIXTURE\nAnother registry has a different owner.')
    picked = selector(max_passages=1).select('What does the maritime registry track?', [parent])
    assert picked[0].evidence.text == first


def test_soft_wraps_and_abbreviations_are_preserved():
    text = 'The archive is maintained by Dr. Léa\nMorin. Its location is Bay Street.'
    parent = make_evidence(text=text, start_char=23)
    picked = selector(max_passages=1).select('Who maintains the archive?', [parent])
    assert picked[0].evidence.text == text
    assert AnswerSupportValidator()._validate_evidence([picked[0].evidence], [parent])


def test_window_bound_and_no_arbitrary_truncation():
    first = 'The maritime registry tracks all permits.'
    long = 'The additional note contains '+('x'*150)+'.'
    picked = selector(max_passages=1, max_characters=60).select('What does the maritime registry track?', [make_evidence(text=first+' '+long)])
    assert picked[0].evidence.text == first
    assert len(picked[0].evidence.text) <= 60


def test_window_never_joins_distinct_chunks():
    a = make_evidence(text='The maritime registry tracks all permits.')
    b = make_evidence(text='Its owner is Léa Morin.', citation_id='S2', chunk_id='other', start_char=a.citation.end_char+1)
    picked = selector().select('Who owns the maritime registry?', [a,b])
    assert {item.evidence.text for item in picked} == {a.text,b.text}


def test_window_ids_and_deduplication():
    a = make_evidence(text='The maritime registry tracks all permits. Its owner is Léa Morin.')
    picked = selector().select('Who owns the maritime registry?', [a,a])
    assert len(picked)==1 and picked[0].evidence.citation.citation_id=='P1'


def test_window_passage_count_limit():
    raw = [make_evidence(text=f'The maritime ledger {i} stores permits.', chunk_id=f'c-{i}', citation_id=f'S{i+1}') for i in range(10)]
    picked = selector(max_passages=3).select('Which maritime ledger stores permits?',raw)
    assert len(picked)==3
    assert [p.evidence.citation.citation_id for p in picked]==['P1','P2','P3']


def test_empty_and_oversize_windows():
    assert selector().select('Question',[])==[]
    assert selector(max_characters=60).select('Question',[make_evidence(text='x'*120)])==[]


@pytest.mark.parametrize('negative', [False,True])
def test_invalid_parent_boundaries_rejected(negative):
    a = make_evidence(text='The maritime registry tracks all permits.')
    c = replace(a.citation, start_char=-1,end_char=len(a.text)-1) if negative else replace(a.citation,end_char=a.citation.end_char+1)
    with pytest.raises(ValueError):
        selector().select('Who owns the registry?',[replace(a,citation=c)])


def two_spans():
    first = 'A system uses the accession collection.'
    second = 'The accession collection is owned by Jo Kim.'
    parent = make_evidence(text=first+' '+second, start_char=29)
    return parent,slice_of(parent,0,len(first)),slice_of(parent,len(first)+1,len(parent.text),'P2')


def test_distinct_spans_from_one_chunk_survive(system):
    parent,a,b = two_spans()
    old,_,_ = build(system)
    new,_,_ = engine(system)
    assert len(old._build_quality_context('Who owns the collection?', [a,b]).evidence)==1
    result=new._build_quality_context('Who owns the collection?', [a,b])
    assert [e.text for e in result.evidence]==[a.text,b.text]
    assert [e.citation.citation_id for e in result.evidence]==['S1','S2']
    assert new.validator._validate_evidence(result.evidence,[parent])


def test_contained_span_still_redundant(system):
    parent,a,b=two_spans(); new,_,_=engine(system)
    with capture_inference() as cap:
        result=new._build_quality_context('Who owns the collection?',[parent,a,b])
    assert len(result.evidence)==1
    assert cap.events.count('context_redundancy_omission')==1


def test_partial_overlap_not_equivalent(system):
    parent,a,b=two_spans(); new,_,_=engine(system)
    middle=slice_of(parent,15,len(parent.text),'P3')
    result=new._build_quality_context('Who owns the collection?',[a,middle])
    assert len(result.evidence)==2
    assert new.validator._validate_evidence(result.evidence,[parent])


def test_different_provenance_is_not_deduplicated(system):
    parent,a,b=two_spans(); new,_,_=engine(system)
    other=replace(a,citation=replace(a.citation,document_id='other',chunk_id='other',document_version=2,content_hash='new'))
    result=new._build_quality_context('Who owns the collection?',[a,other])
    assert len(result.evidence)==2


def test_proof_mode_keeps_existing_dedup_and_instruction(system):
    parent,a,b=two_spans(); old,_,_=build(system); new,_,_=engine(system)
    old_ctx=old._build_quality_context('Who owns the collection?',[a,b],proof_mode=True)
    new_ctx=new._build_quality_context('Who owns the collection?',[a,b],proof_mode=True)
    assert old_ctx==new_ctx
    assert len(new_ctx.evidence)==1
    assert 'only the requested value' in new_ctx.messages[0].content


def test_prompt_budget_and_count_limit_observed(system):
    parent,a,b=two_spans(); full,_,_=engine(system)
    budget=full._build_quality_context('Who owns the collection?',[a]).prompt_bytes
    limited,_,_=engine(system,max_prompt_bytes=budget)
    with capture_inference() as cap:
        result=limited._build_quality_context('Who owns the collection?',[a,b])
    assert len(result.evidence)==1 and result.prompt_bytes<=budget
    assert 'context_byte_budget_omission' in cap.events
    count,_,_=engine(system,max_context_chunks=1)
    with capture_inference() as cap:
        result=count._build_quality_context('Who owns the collection?',[a,b])
    assert len(result.evidence)==1 and 'context_count_limit' in cap.events


def test_actual_generation_context_keeps_adjacent_source_and_rejects_invented_claim(system):
    new,search,provider=engine(system)
    search.evidence=[make_evidence(text='The maritime registry tracks all permits. Its owner is Léa Morin.')]
    provider.answer='Invented name [S1]'
    with capture_inference() as cap:
        result=new.ask('Explain the maritime registry.')
    assert provider.calls==1 and result.route!='generate'
    payload=json.loads(provider.last_request.messages[1].content)
    assert any('Its owner is Léa Morin.' in e['text'] for e in payload['evidence'])
    assert 'context_windows_selected' in cap.events
    assert 'fact_extraction_unsupported' in cap.events
    assert 'validation_unverified' in cap.events
    assert not any('Léa' in x or 'Invented' in x for x in cap.events)


def test_missing_citations_rejected_with_typed_reason(system):
    new,_,provider=engine(system)
    provider.answer='Mira Rao'
    with capture_inference() as cap:
        result=new.ask('Explain the project architecture.')
    assert result.route!='generate' and provider.calls==1
    assert 'validation_invalid_citations' in cap.events


def test_provider_error_and_resource_error_distinguished(system):
    new,_,provider=engine(system)
    provider.fail=True
    with capture_inference() as cap:
        new.ask('Explain the project architecture.')
    assert 'generation_provider_error' in cap.events and 'generation_attempted' in cap.events
    def blocked():
        raise ResourceLimitError('private resource detail')
    new.resource_guard.check=blocked
    with capture_inference() as cap:
        new.ask('Explain the project architecture.')
    assert 'generation_resource_limit' in cap.events and 'generation_attempted' not in cap.events
    assert 'private resource detail' not in cap.events
    assert provider.calls==1


def test_missing_model_diagnostic(system):
    new,_,provider=engine(system)
    def missing(role):
        raise ModelNotFoundError('private model detail')
    new.model_registry.select=missing
    with capture_inference() as cap:
        new.ask('Explain the project architecture.')
    assert 'generation_model_not_found' in cap.events
    assert provider.calls==0


def test_scoped_fact_still_blocks_generation(system):
    new,_,provider=engine(system)
    with capture_inference() as cap:
        result=new.ask('Who is the project owner of Project Atlas?')
    assert result.route=='abstain' and provider.calls==0
    assert 'fact_extraction_insufficient' in cap.events
    assert 'scoped_fact_unresolved' in cap.events
    assert 'context_windows_selected' not in cap.events


def test_generation_opt_out_unchanged(system):
    new,_,provider=engine(system,generation_enabled=False)
    with capture_inference() as cap:
        result=new.ask('Explain the project architecture.')
    assert result.route=='extractive' and provider.calls==0
    assert 'generation_disabled' in cap.events
    assert 'context_windows_selected' not in cap.events


def test_explicit_extract_unchanged(system):
    new,_,provider=engine(system)
    with capture_inference() as cap:
        result=new.ask(RAGRequest('Explain the project architecture.',mode='extractive'))
    assert result.route=='extractive' and provider.calls==0
    assert 'evidence_only' in cap.events and 'context_windows_selected' not in cap.events


def test_direct_answer_unchanged(system):
    new,_,provider=engine(system)
    with capture_inference() as cap:
        result=new.ask('Who is the project owner?')
    assert result.route=='deterministic' and result.answer=='Mira Rao [S1]' and provider.calls==0
    assert 'deterministic_fast_path' in cap.events
    assert 'context_windows_selected' not in cap.events


def test_conflict_unchanged(system):
    new,search,provider=engine(system)
    search.evidence.append(make_evidence(text='The project owner is Alice Smith.', citation_id='S2', document_id='doc-2', chunk_id='c-2'))
    with capture_inference() as cap:
        result=new.ask('Who is the project owner?')
    assert result.route=='abstain' and result.validation_status=='conflicting' and provider.calls==0
    assert 'conflicting_facts' in cap.events


def test_proof_first_unchanged(system):
    with runtime(system,[source(TEXT)],context_windows_enabled=True,detailed_inference_enabled=True) as (hybrid,rag,search,provider):
        with capture_inference() as cap:
            result=hybrid.ask(QUESTION,mode='vector',allow_generation=True)
        assert result.status=='answered' and result.answer=='31.5 kWh' and provider.calls==0
        assert 'proof_first_answer' in cap.events and 'context_windows_selected' not in cap.events


def test_graph_unknown_distinct_from_no_path(graph_system):
    graph,src,vec,eng=graph_system
    vec.config.detailed_inference_enabled=True
    with capture_inference() as cap:
        unknown=eng.ask('Who owns Unknown System?',mode='graph')
    assert unknown.status=='unresolved' and 'graph_entity_not_found' in cap.events
    with capture_inference() as cap:
        no_path=eng.ask('Who owns Atlas Search?',mode='graph')
    assert no_path.status=='unresolved' and 'graph_no_qualifying_path' in cap.events
    assert vec.calls==0


def test_graph_ambiguity_and_conflict_observed(graph_system):
    graph,src,vec,eng=graph_system
    vec.config.detailed_inference_enabled=True
    graph.add_node(GraphNode.create('Atlas-Mini','model',namespace='demo',identity_key='other-model'))
    eng=HybridEngine(graph,vec,{src.chunk.id:src.chunk},namespace='demo')
    with capture_inference() as cap:
        result=eng.ask('Who maintains Atlas-Mini?',mode='graph')
    assert result.status=='ambiguous' and 'graph_entity_ambiguous' in cap.events and vec.calls==0


def test_graph_multiple_endpoints_observed(graph_system):
    graph,src,vec,eng=graph_system
    vec.config.detailed_inference_enabled=True
    model=graph.find_nodes('Atlas-Mini',namespace='demo')[0]
    person=GraphNode.create('Bob Smith','person',namespace='demo')
    evidence=graph.outgoing_edges(model.entity_id,'maintained_by')[0].evidence
    graph.add_triple(GraphTriple(model,GraphEdge.create(model,'maintained_by',person,evidence),person))
    eng=HybridEngine(graph,vec,{src.chunk.id:src.chunk},namespace='demo')
    with capture_inference() as cap:
        result=eng.ask('Who maintains Atlas-Mini?',mode='graph')
    assert result.status=='conflict' and 'graph_multiple_endpoints' in cap.events and vec.calls==0


def test_incomplete_graph_observed(graph_system):
    graph,src,vec,eng=graph_system
    vec.config.detailed_inference_enabled=True
    eng=HybridEngine(graph,vec,{src.chunk.id:src.chunk},namespace='demo',config=TraversalConfig(max_hops=0))
    with capture_inference() as cap:
        result=eng.ask('Who maintains Atlas-Mini?',mode='graph')
    assert result.status=='incomplete' and 'graph_traversal_incomplete' in cap.events and vec.calls==0
