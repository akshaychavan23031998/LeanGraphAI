"""Regression tests for bounded literal scan with exact provenance."""
from dataclasses import replace
import pytest
from leangraph_ai.hybrid import HybridEngine
from test_hybrid_engine import system  # existing graph fixture


def with_text(system, text, *, start=0, enabled=True):
    graph, source, vector, _ = system
    chunk = replace(source.chunk, text=text, start_char=start, end_char=start+len(text))
    return HybridEngine(graph, vector, {chunk.id: chunk}, namespace='demo', literal_lookup_enabled=enabled)


@pytest.mark.parametrize('text,question,expected', [
    ('Atlas is a project. The project owner is Jane Smith.', 'Who is the project owner?', 'Jane Smith'),
    ('Atlas is a project. Its machine\nlearning lead is Jane Smith.', 'Who is the machine learning lead?', 'Jane Smith'),
    ('The fictional graph owner is Alex Chen.', 'Who is the fictional graph owner?', 'Alex Chen'),
])
def test_literal_answer(system, text, question, expected):
    engine = with_text(system, text)
    result = engine.ask(question)
    assert result.answer == expected and result.status == 'answered'
    assert result.literal_scan_chunks == 1 and result.embedding_calls == result.llm_calls == 0
    assert result.citations and result.evidence[0].channels == ('literal',)
    engine._validate(result.evidence[0])
    assert system[2].calls == 0


@pytest.mark.parametrize('text', [
    'The project owner is Jane Smith. The project owner is Alex Chen.',
    'The project owner is Jane Smith. The project owner is unknown.',
    'The project owner is Jane Smith. The project owner is not Jane Smith.',
])
def test_conflict(system, text):
    r = with_text(system,text).ask('Who is the project owner?')
    assert r.status == 'conflict' and not r.citations and not system[2].calls


@pytest.mark.parametrize('text,start', [
    ('The project owner is Jane Smith',0),
    ('A report says the project owner is Jane Smith.',0),
    ('The project owner is Jane Smith.',20),
    ('The project owner is Dr. Jane Smith.',0),
])
def test_abstain(system,text,start):
    r=with_text(system,text,start=start).ask('Who is the project owner?')
    assert r.status!='answered'


def test_baselines_unchanged(system):
    e=with_text(system,'The project owner is Jane Smith.')
    assert e.ask('Who is the project owner?',mode='graph').status=='unsupported'
    assert e.ask('Who is the project owner?',mode='vector').status=='unresolved'
    assert e.ask('Who is the project owner?',mode='hybrid').status=='answered'
    assert system[2].calls==2


def test_disabled(system):
    e=with_text(system,'The project owner is Jane Smith.',enabled=False)
    assert e.ask('Who is the project owner?').status=='unresolved'
    assert system[2].calls==1
