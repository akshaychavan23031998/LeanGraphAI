"""Bounded claim proofs; no models, network or real vector storage required."""
from dataclasses import replace

import pytest

from leangraph_ai.rag.claim_support import (
    claim_intent, prepare_claim_proof, proof_context_complete, validate_generated_claim,
)
from leangraph_ai.retrieval.citations import Citation, Evidence


def source(text, index=1, start=0):
    return Evidence(text, .9, Citation(f'S{index}', f'doc-{index}', f'source-{index}.pdf',
                                       1, 1, f'hash-{index}', f'chunk-{index}',
                                       start, start + len(text)))


def context(proof):
    return [replace(item, citation=replace(item.citation, citation_id=f'S{i}'))
            for i, item in enumerate(proof.sources, 1)]


@pytest.mark.parametrize('question,text,value', [
    ('Who maintains the Beacon Service?', 'The Beacon Service is maintained by Iris Lane.', 'Iris Lane'),
    ('Who owns Orchard Engine?', 'Mina Patel owns Orchard Engine.', 'Mina Patel'),
    ('What is the nominal capacity of the installed cell?', 'The installed cell has a nominal capacity of 31.5 kWh.', '31.5 kWh'),
    ('What is the reserve threshold of the test controller?', 'The reserve threshold of the test controller is 18.5%.', '18.5%'),
    ('Who is the project coordinator of Project Orchard?', 'Project Orchard coordinates local storage. Its project coordinator is Mina Patel.', 'Mina Patel'),
    ('Who is the reporting lead of Project Orchard?', 'In Project Orchard, the reporting team prepares local summaries. Its reporting lead is Iris Lane.', 'Iris Lane'),
    ('Who maintains the Beacon Service?', 'ORCHARD / TEST CORPUS\nService policy\nThe Beacon Service is maintained by Iris Lane.\nsource.pdf\n1 / 2', 'Iris Lane'),
])
def test_exact_supported_proof(question, text, value):
    original = [source(text)]
    proof = prepare_claim_proof(question, original)
    assert proof.status == 'supported', proof.reason
    assert proof.value == value
    selected = context(proof)
    assert proof_context_complete(proof, selected, original)
    for span in selected:
        c = span.citation
        assert original[0].text[c.start_char:c.end_char] == span.text
    assert validate_generated_claim(question, value + ' [S1]', selected, original).accepted


@pytest.mark.parametrize('text', [
    'The Beacon Service may be maintained by Iris Lane.',
    'The Beacon Service is not maintained by Iris Lane.',
    'If approved, the Beacon Service is maintained by Iris Lane.',
    'The Beacon Service is maintained by Iris Lane?',
    'The Beacon Service is maintained by Iris Lane',
    'Another Service is maintained by Iris Lane.',
    'The Beacon Service is maintained by Iris Lane and Mina Patel.',
    'Hypothetical example. The Beacon Service is maintained by Iris Lane.',
    'The Beacon Service is maintained by Iris Lane. This statement is false.',
])
def test_uncertain_or_unrelated_claim_rejected(text):
    assert prepare_claim_proof('Who maintains Beacon Service?', [source(text)]).status != 'supported'


def test_ambiguous_team_pronoun_not_project_proof():
    original = [source('In Project Orchard, the engineering team coordinates local storage. Its project coordinator is Mina Patel.')]
    assert prepare_claim_proof('Who is the project coordinator of Project Orchard?', original).status != 'supported'


def test_competing_values_and_negated_values():
    question = 'Who owns Orchard Engine?'
    first = source('Mina Patel owns Orchard Engine.')
    second = source('Orchard Engine is owned by Iris Lane.', 2)
    assert prepare_claim_proof(question, [first, second]).status == 'conflicting'
    second = source('Orchard Engine is not owned by Mina Patel.', 2)
    assert prepare_claim_proof(question, [first, second]).status != 'supported'


def test_numeric_scope_and_unit():
    question = 'What is the nominal capacity of the installed cell?'
    original = [source('The installed cell has a nominal capacity of 31.5 kWh. The separate device has a nominal capacity of 12 kWh.')]
    proof = prepare_claim_proof(question, original)
    assert proof.value == '31.5 kWh'
    selected = context(proof)
    for answer in ('12 kWh [S1]', '31.5 Wh [S1]', '31.5 KWH [S1]', '31.5 [S1]', '31.5 kWh and safe to use [S1]'):
        assert not validate_generated_claim(question, answer, selected, original).accepted


@pytest.mark.parametrize('answer', ['Iris Lane [S2]', 'Iris Lane [S1] [S1]', 'Mina Patel [S1]', 'Iris Lane', 'Iris Lane [S1] owns everything', 'Iris Lane [S1]\nMore claims', 'Iris Lane [S999]'])
def test_invalid_model_value_or_citations(answer):
    question = 'Who maintains Beacon Service?'
    original = [source('The Beacon Service is maintained by Iris Lane.')]
    assert not validate_generated_claim(question, answer, context(prepare_claim_proof(question, original)), original).accepted


def test_forged_context_rejected():
    question = 'Who maintains Beacon Service?'
    original = [source('The Beacon Service is maintained by Iris Lane.')]
    selected = context(prepare_claim_proof(question, original))
    selected[0] = replace(selected[0], citation=replace(selected[0].citation, filename='fake.pdf'))
    assert not validate_generated_claim(question, 'Iris Lane [S1]', selected, original).accepted


def test_chain_requires_both_edges_and_exact_identifier():
    question = 'Who owns the collection used by Orchard Engine?'
    first = source('Orchard Engine uses the orchard_log collection.')
    second = source('Beacon Gateway uses the orchard_log collection. The collection is owned by Mina Patel.', 2)
    original = [first, second]
    proof = prepare_claim_proof(question, original)
    assert proof.value == 'Mina Patel', proof.reason
    selected = context(proof)
    assert len(selected) == 2
    assert validate_generated_claim(question, 'Mina Patel [S1] [S2]', selected, original).accepted
    assert not validate_generated_claim(question, 'Mina Patel [S1]', selected, original).accepted
    assert not validate_generated_claim(question, 'Mina Patel [S1]', selected[:1], original).accepted
    assert prepare_claim_proof(question, [first]).status != 'supported'
    assert prepare_claim_proof(question, [second]).status != 'supported'
    wrong = source('Orchard_Log is owned by Mina Patel.', 2)
    assert prepare_claim_proof(question, [first, wrong]).status != 'supported'
    competing = source('Orchard Engine uses the other_log collection.', 3)
    assert prepare_claim_proof(question, original + [competing]).status == 'conflicting'


def test_partial_chunk_and_budgets():
    question = 'Who maintains Beacon Service?'
    assert prepare_claim_proof(question, [source('The Beacon Service is maintained by Iris Lane.', start=99)]).status != 'supported'
    assert prepare_claim_proof(question, [source('x' * 20001)]).status != 'supported'
    assert prepare_claim_proof(question, []).status != 'supported'
    invalid = source('The Beacon Service is maintained by Iris Lane.', start=-1)
    assert prepare_claim_proof(question, [invalid]).status == 'invalid_citations'
    assert claim_intent('Explain the system in detail.') is None


def test_unrelated_owner_statement_does_not_invalidate_missing_collection_edge():
    from leangraph_ai.rag.claim_support import collection_recovery_target
    question = 'Who owns the collection used by Orchard Engine?'
    original = [source('Orchard Engine uses the orchard_log collection. Iris Lane owns Orchard Engine.')]
    assert collection_recovery_target(question, original) == 'orchard_log'
    original.append(source('The orchard_log is not owned by Mina Patel.', 2))
    assert collection_recovery_target(question, original) is None


def test_merge_evidence_deduplicates_and_relabels_without_changing_sources():
    from leangraph_ai.rag.claim_support import merge_recovery_evidence
    first = source('Orchard Engine uses the orchard_log collection.')
    second = source('Mina Patel owns orchard_log.', 2)
    second = replace(second, citation=replace(second.citation, citation_id='S1'))
    merged = merge_recovery_evidence([first], [second])
    assert [e.citation.citation_id for e in merged] == ['S1','S2']
    assert second.citation.citation_id == 'S1'
    assert len(merge_recovery_evidence([first], [first])) == 1
    changed = replace(first, text='x' * len(first.text))
    assert merge_recovery_evidence([first], [changed]) is None
