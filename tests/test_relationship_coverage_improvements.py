"""Regression tests for explicit source-backed coverage improvements."""
import pytest
from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.extraction import (
    DeterministicRelationshipExtractor, ExtractionRequest, ExtractionConfig,
    SentenceSplitter, VocabularyEntry,
)

VOCAB = tuple(VocabularyEntry(n,t) for n,t in (
    ('Project Atlas','project'), ('Atlas Search','project'), ('Alice Brown','person'),
    ('Search Pipeline','component'), ('atlas_docs','collection'),
    ('Bob Jones','person'), ('acceptance criteria','concept'), ('Atlas-Mini','model'),
))
HEADER = 'PROJECT ATLAS | FICTIONAL TEST FIXTURE\n'
OWN = ('atlas search','owned_by','alice brown')
NESTED = {('project atlas','uses','atlas_docs'), ('atlas_docs','owned_by','bob jones')}


def extract(text, **kwargs):
    chunk = DocumentChunk(id='coverage-chunk', document_id='coverage-doc', document_version=1,
        content_hash='test-hash', filename='atlas.pdf', page_number=2, chunk_index=0,
        start_char=100, end_char=100+len(text), token_count=0, text=text)
    result = DeterministicRelationshipExtractor(VOCAB, use_default_rules=False).extract(
        ExtractionRequest(chunk, config=ExtractionConfig(**kwargs)))
    names = {e.mention_id:' '.join(e.text.casefold().split()) for e in result.entities}
    for r in result.relationships:
        c = r.evidence.citation
        assert c.chunk_id == chunk.id and c.page_number == 2
        assert r.evidence.text == text[c.start_char-100:c.end_char-100]
    assert result.metrics.total_tokens == result.metrics.generative_llm_calls == 0
    return result, {(names[r.subject_mention_id],r.predicate,names[r.object_mention_id]) for r in result.relationships}


@pytest.mark.parametrize('text, expected', [
    (HEADER+'In Project Atlas, Alice Brown owns Atlas Search;', set()),
    (HEADER+'In Project Atlas, Alice Brown owns Atlas Search.', {OWN}),
    (HEADER+'Atlas Search contains the Search Pipeline.', {('atlas search','contains','search pipeline')}),
    (HEADER+'In Project Atlas, Alice Brown owns Atlas Search; Bob Jones owns atlas_docs.', {OWN,('atlas_docs','owned_by','bob jones')}),
    ('Alice Brown owns the acceptance criteria described in\nAI Fundamentals.', {('acceptance criteria','owned_by','alice brown')}),
    ('Project Atlas uses the atlas_docs collection owned by Bob Jones.', NESTED),
    (HEADER+'Project Atlas uses the atlas_docs collection owned by Bob Jones.', NESTED),
    ('Project Atlas uses the atlas_docs collection owned by\nBob Jones.', NESTED),
    ('Alice Brown owns Atlas Search described in Engineering Manual.', {OWN}),
    ('Alice Brown owns Atlas Search described in an example.', set()),
    ('Alice Brown owns Atlas Search described in engineering manual.', set()),
    ('Alice Brown owns Atlas Search described in Engineering Manual and Bob Jones.', set()),
    ('Project Atlas may use the atlas_docs collection owned by Bob Jones.', set()),
    ('Project Atlas does not use the atlas_docs collection owned by Bob Jones.', set()),
    ('Project Atlas uses the atlas_docs collection owned by Bob Jones?', set()),
    ('Project Atlas uses the atlas_docs model owned by Bob Jones.', set()),
    ('Project Atlas uses the atlas_docs collection reportedly owned by Bob Jones.', set()),
    ('Project Atlas uses the atlas_docs collection owned by Atlas-Mini.', set()),
    ('Project Atlas uses the atlas_docs collection owned by Bob Jones', set()),
    ('Hypothetical scenario\nAlice Brown owns Atlas Search.', set()),
    ('The project owner is Alice Brown.', set()),
    ('The collection uses Atlas-Mini embeddings.', set()),
])
def test_patterns(text, expected):
    assert extract(text)[1] == expected


def test_heading_spans():
    text = 'Previous sentence.\n'+HEADER+'Atlas Search contains the\nSearch Pipeline.'
    spans = SentenceSplitter().split(text)
    assert [s.extract(text) for s in spans] == ['Previous sentence.', HEADER.strip(), 'Atlas Search contains the\nSearch Pipeline.']
    assert all(a.end <= b.start for a,b in zip(spans,spans[1:]))


def test_nested_evidence_complete():
    text = 'Project Atlas uses the atlas_docs collection owned by Bob Jones.'
    result, triples = extract(text)
    assert triples == NESTED
    assert all(r.evidence.text == text for r in result.relationships)


def test_nested_limit():
    result, triples = extract('Project Atlas uses the atlas_docs collection owned by Bob Jones.', max_relationships_per_chunk=1)
    assert len(triples) == 1 and result.warnings


def test_heading_crlf():
    assert extract(HEADER.replace('\n','\r\n')+'Alice Brown owns Atlas Search.')[1] == {OWN}
