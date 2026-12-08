"""Integrated bounded source proof and strict generated-equivalence regression.

Fixtures are synthetic, independent of the development benchmark answers.
"""
from dataclasses import replace
import pytest

from leangraph_ai.config import IntelligentRAGConfig
from leangraph_ai.exceptions import ConfigurationError, RetrievalError
from leangraph_ai.rag import RAGRequest
from leangraph_ai.rag.bounded_claims import parse_plan, prove_active_catalog
from leangraph_ai.rag.claim_support import prepare_claim_proof, validate_generated_claim
from leangraph_ai.rag.inference_policy import capture_inference
from test_rag import system
from test_phase12_32_proof_first import source, catalog, runtime
from test_phase12_32_adaptive_recovery import setup


def proof(question, *texts):
    items = [source(t, i+1) for i,t in enumerate(texts)]
    result, scanned = prove_active_catalog(question, catalog(items))
    assert scanned in (0, len(items))
    for s in result.sources:
        parent = next(p for p in items if p.citation.chunk_id == s.citation.chunk_id)
        assert parent.text[s.citation.start_char:s.citation.end_char] == s.text
        assert s.citation.document_id == parent.citation.document_id
    return result


@pytest.mark.parametrize('q,text,expected', [
    ('Who owns Harbor Desk?', 'The Harbor Desk is owned by Anya Reed.', 'Anya Reed'),
    ('Who is the owner of Harbor Desk?', 'Anya Reed owns the Harbor Desk.', 'Anya Reed'),
    ('Who owns Harbor Desk?', 'Anya Reed is the owner of Harbor Desk.', 'Anya Reed'),
    ('Who maintains Harbor Desk?', 'Anya Reed maintains Harbor Desk.', 'Anya Reed'),
    ('Who maintains Harbor Desk?', 'The Harbor Desk is maintained by Anya Reed.', 'Anya Reed'),
    ('Who owns Harbor Desk?', "Harbor Desk's owner is Anya Reed.", 'Anya Reed'),
    ('Who owns Harbor Desk?', 'The Harbor Desk is a central record system. Its owner is Anya Reed.', 'Anya Reed'),
    ('Who is the regional director?', 'Overall accountability rests with Anya Reed, the regional director.', 'Anya Reed'),
    ('Who is the shipping lead of Maritime Office?', 'In the Maritime Office, the shipping group reviews schedules. Its shipping lead is Anya Reed.', 'Anya Reed'),
    ('Who is the shipping lead for Maritime Office?', 'The shipping team reviews schedules; its shipping lead for the Maritime Office is Anya Reed.', 'Anya Reed'),
    ('Who is the shipping lead of Maritime Office?', "The Maritime Office's shipping group reviews schedules. Its shipping lead is Anya Reed.", 'Anya Reed'),
    ('What is the polling interval of Harbor Desk?', 'The Harbor Desk is maintained by Anya Reed. Its polling interval is 23 seconds.', '23 seconds'),
    ('What is the nominal capacity of the training tank?', 'A training tank has a nominal capacity of 17 litres.', '17 litres'),
    ('How many parcels per minute does the scanner produce?', 'The scanner produces 12 parcels per minute.', '12 parcels per minute'),
    ('How many slots does the primary cabinet hold?', 'The primary cabinet holds 35 slots; a separate demonstration cabinet holds 4 slots.', '35 slots'),
    ('How many slots does the demonstration cabinet hold?', 'The primary cabinet holds 35 slots; a separate demonstration cabinet holds 4 slots.', '4 slots'),
    ('How many dimensions does each archived vector contain?', 'Each archived vector contains 96 dimensions.', '96 dimensions'),
    ('Who owns Harbor Desk?', 'MARITIME | Operations document\n1 / 1\nOPERATIONS RECORD 07\nShipping office\nThe Harbor Desk is owned by Anya Reed.', 'Anya Reed'),
    ('Who owns Harbor Desk?', 'MARITIME / OPERATIONS MANUAL\nShipping office\nThe Harbor Desk is owned by Anya Reed.', 'Anya Reed'),
])
def test_supported_single_claims(q,text,expected):
    r = proof(q,text)
    assert r.status == 'supported', r
    assert r.value == expected


@pytest.mark.parametrize('q,texts,expected', [
    ('Who owns the collection used by Harbor Desk?', ['The Harbor Desk uses the port_records collection.', 'Anya Reed is the owner of port_records.'], 'Anya Reed'),
    ('Who owns the collection used by Harbor Desk?', ['The Harbor Desk uses the port_records collection. The collection is owned by Anya Reed.'], 'Anya Reed'),
    ('Who maintains the component that Harbor Desk depends on?', ['The Harbor Desk depends on the Route Monitor.', 'The Route Monitor is maintained by Anya Reed.'], 'Anya Reed'),
    ('Who owns the controller that Harbor Desk depends on?', ['The Harbor Desk depends on the Route Controller.', 'Anya Reed owns Route Controller.'], 'Anya Reed'),
    ('Who maintains the encoder used by Harbor Desk?', ['The Harbor Desk uses the NovaKey encoder to search records.', 'The NovaKey encoder is maintained by Anya Reed.'], 'Anya Reed'),
    ('Who maintains the encoder used by port_records?', ['The port_records collection uses the NovaKey encoder.', 'NovaKey is maintained by Anya Reed.'], 'Anya Reed'),
    ('Who maintains the encoder used by port_records?', ['The Harbor Desk uses the port_records collection. Anya Reed is the owner of port_records. The collection uses the NovaKey encoder.', 'NovaKey is maintained by Jo Park.'], 'Jo Park'),
    ('Who owns the collection used by Harbor Desk inside Port Registry?', ['The Port Registry contains the Harbor Desk.', 'The Harbor Desk uses the port_records collection.', 'Anya Reed owns port_records.'], 'Anya Reed'),
])
def test_complete_chains(q,texts,expected):
    r=proof(q,*texts)
    assert r.status=='supported',r
    assert r.value==expected and len(r.sources)>=2


@pytest.mark.parametrize('q,texts', [
    ('Who owns Harbor Desk?', ['The Harbor Desk may be owned by Anya Reed.']),
    ('Who owns Harbor Desk?', ['The Harbor Desk is not owned by Anya Reed.']),
    ('Who owns Harbor Desk?', ['The Harbor Desk is owned by Anya Reed.', 'The Harbor Desk is owned by Jo Park.']),
    ('Who owns Harbor Desk?', ['The Harbor Desk is owned by Anya Reed.', 'The Harbor Desk might be owned by Jo Park.']),
    ('Who owns Harbor Desk?', ['The Harbor Desk works with Route Monitor. Its owner is Anya Reed.']),
    ('Who owns Harbor Desk?', ['The Harbor Desk is a central record system.\n\nIts owner is Anya Reed.']),
    ('Who owns Harbor Desk?', ['The Harbor Desk is a central record system. Its owner might be Anya Reed.']),
    ('Who owns Harbor Desk?', ['The Route Monitor is owned by Anya Reed.']),
    ('Who is the shipping lead of Maritime Office?', ['In the Maritime Office, the accounts group reviews schedules. Its shipping lead is Anya Reed.']),
    ('Who is the shipping lead of Maritime Office?', ['In the Maritime Office, the shipping group reviews schedules. Its shipping lead is not Anya Reed.']),
    ('What is the nominal capacity of training tank?', ['A training tank has a nominal capacity of 17 litres.', 'The training tank has a nominal capacity of 17 mL.']),
    ('How many slots does the cabinet hold?', ['The cabinet holds 35 slots; the cabinet holds 4 slots.']),
    ('How many slots does the cabinet hold?', ['The cabinet holds 35 slots; no separate cabinet holds 4 slots.']),
    ('Who owns the collection used by Harbor Desk?', ['The Harbor Desk uses the port_records collection.']),
    ('Who owns the collection used by Harbor Desk?', ['The Harbor Desk uses the port_records collection.', 'The Harbor Desk uses the other_records collection.', 'Anya Reed owns port_records.']),
    ('Who owns the collection used by Harbor Desk?', ['The Harbor Desk uses the port_records collection.', 'Anya Reed owns Port_records.']),
    ('Who maintains the component that Harbor Desk depends on?', ['The Harbor Desk depends on the Harbor Desk. Anya Reed maintains Harbor Desk.']),
    ('Who owns the controller that Harbor Desk depends on?', ['The Harbor Desk depends on the Route Monitor. Anya Reed owns Route Monitor.']),
    ('Who maintains the encoder used by Harbor Desk?', ['The Harbor Desk uses the NovaKey collection. NovaKey is maintained by Anya Reed.']),
    ('Who maintains the encoder used by port_records?', ['Anya Reed owns port_records. The collection uses the NovaKey encoder. NovaKey is maintained by Anya Reed.']),
    ('Who owns the collection used by Harbor Desk inside Port Registry?', ['The Harbor Desk uses the port_records collection. Anya Reed owns port_records.']),
    ('Who owns Harbor Desk?', ['The Harbor Desk is owned by Anya Reed. The ownership statement is false.']),
])
def test_unsafe_or_incomplete_claims_are_not_published(q,texts):
    r=proof(q,*texts)
    assert r.status!='supported',r
    assert not r.sources


def test_reject_inconsistent_active_overlap():
    a=source('The Harbor Desk is owned by Anya Reed.',1)
    b=source('Jo Park.',2,start=15,doc=a.citation.document_id)
    r,_=prove_active_catalog('Who owns Harbor Desk?',catalog([a,b]))
    assert r.status!='supported'


def test_reject_incomplete_page_start():
    r,_=prove_active_catalog('Who owns Harbor Desk?',catalog([source('The Harbor Desk is owned by Anya Reed.',start=4)]))
    assert r.status!='supported'


def test_correction_on_other_page_blocks_claim():
    a=source('The Harbor Desk is owned by Anya Reed.',1)
    b=source('The ownership statement above is false.',2,doc=a.citation.document_id,page=2)
    # Same active document identity is required by the catalog.
    b=replace(b,citation=replace(b.citation,content_hash=a.citation.content_hash,filename=a.citation.filename))
    r,_=prove_active_catalog('Who owns Harbor Desk?',catalog([a,b]))
    assert r.status!='supported'


def test_default_opt_in_disabled():
    c=IntelligentRAGConfig()
    assert not c.generalized_proofs_enabled and not c.generated_equivalence_enabled


@pytest.mark.parametrize('flag',['generalized_proofs_enabled','generated_equivalence_enabled'])
def test_strict_flags(system,flag):
    with pytest.raises(ConfigurationError):
        setup(system,**{flag:1})


def test_integrated_auto_recovers_without_model_or_vector(system):
    q='Who owns Harbor Desk?'
    e=[source('The Harbor Desk is a central record system. Its owner is Anya Reed.')]
    with runtime(system,e,generalized_proofs_enabled=True) as (hybrid,_,search,provider):
        with capture_inference() as trace:
            r=hybrid.ask(q,mode='auto',allow_generation=True)
        assert r.status=='answered', (r.reason,trace.events)
        assert r.answer=='Anya Reed' and r.llm_calls==r.tokens==provider.calls==search.calls==0
        assert 'bounded_proof_answer' in trace.events
        assert len(r.citations)==1 and r.evidence[0].supports_answer


def test_explicit_graph_still_does_not_use_proof(system):
    e=[source('The Harbor Desk is a central record system. Its owner is Anya Reed.')]
    with runtime(system,e,generalized_proofs_enabled=True) as (hybrid,_,search,provider):
        with capture_inference() as trace:
            r=hybrid.ask('Who owns Harbor Desk?',mode='graph',allow_generation=True)
        assert r.status!='answered' and 'bounded_proof_attempted' not in trace.events
        assert search.calls==provider.calls==0


def test_legacy_opt_out_never_attempts_new_proof(system):
    e=[source('The Harbor Desk is a central record system. Its owner is Anya Reed.')]
    with runtime(system,e,generalized_proofs_enabled=False) as (hybrid,_,_,_):
        with capture_inference() as trace:
            hybrid.ask('Who owns Harbor Desk?',mode='auto',allow_generation=True)
        assert 'bounded_proof_attempted' not in trace.events


@pytest.mark.parametrize('candidate', ['Anya Reed [S1]', 'Anya Reed owns Harbor Desk. [S1]', 'The Harbor Desk is owned by Anya Reed. [S1]'])
def test_equivalent_model_statement(candidate):
    q='Who owns Harbor Desk?'; originals=[source('The Harbor Desk is owned by Anya Reed.')]
    p=prepare_claim_proof(q,originals); assert p.status=='supported'
    r=validate_generated_claim(q,candidate,p.sources,originals,allow_equivalent_statement=True)
    assert r.accepted and r.expected_value=='Anya Reed'


@pytest.mark.parametrize('candidate', ['Anya Reed owns Other Desk. [S1]','Anya Reed maintains Harbor Desk. [S1]', 'Jo Park owns Harbor Desk. [S1]', 'Anya Reed might own Harbor Desk. [S1]', 'Anya Reed does not own Harbor Desk. [S1]', 'Anya Reed owns Harbor Desk.', 'Anya Reed owns Harbor Desk. [S99]', 'Anya Reed owns Harbor Desk. [S1] [S1]', 'Anya Reed owns Harbor Desk and approves budgets. [S1]'])
def test_equivalent_model_rejects_wrong_or_uncited_claims(candidate):
    q='Who owns Harbor Desk?'; originals=[source('The Harbor Desk is owned by Anya Reed.')]
    p=prepare_claim_proof(q,originals)
    assert not validate_generated_claim(q,candidate,p.sources,originals,allow_equivalent_statement=True).accepted


def test_old_validator_stays_strict_by_default():
    q='Who owns Harbor Desk?'; originals=[source('The Harbor Desk is owned by Anya Reed.')]
    p=prepare_claim_proof(q,originals)
    assert not validate_generated_claim(q,'Anya Reed owns Harbor Desk. [S1]',p.sources,originals).accepted


def test_model_equivalence_uses_complete_chain_citations():
    q='Who owns the collection used by Harbor Desk?'
    originals=[source('The Harbor Desk uses the port_records collection.',1),source('Anya Reed owns port_records.',2)]
    p=prepare_claim_proof(q,originals); assert p.status=='supported'
    assert validate_generated_claim(q,'Anya Reed owns the collection used by Harbor Desk. [S1], [S2]',p.sources,originals,allow_equivalent_statement=True).accepted
    assert not validate_generated_claim(q,'Anya Reed owns the collection used by Harbor Desk. [S1]',p.sources,originals,allow_equivalent_statement=True).accepted


@pytest.mark.parametrize('text', [
    'The Harbor Desk is owned by Anya Reed. Additional notes follow. It is owned by Jo Park.',
    'The Harbor Desk is a record system for Route Monitor. Its owner is Anya Reed.',
    'The Harbor Desk is a record system for the local council. Its owner is Anya Reed.',
    'The Harbor Desk is a record system and an archive. Its owner is Anya Reed.',
])
def test_unbound_or_ambiguous_reference_blocks_claim(text):
    assert proof('Who owns Harbor Desk?',text).status!='supported'
