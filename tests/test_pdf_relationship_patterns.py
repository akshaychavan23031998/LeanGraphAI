"""Development cases derived from the fixture PDF text and negative controls."""
import pytest
from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.extraction import DeterministicRelationshipExtractor, ExtractionRequest, VocabularyEntry

VOCAB = tuple(VocabularyEntry(n,t) for n,t in (
    ('Mira Rao','person'), ('Dev Sen','person'), ('Lina Bose','person'),
    ('Arjun Mehta','person'), ('Cedar Search','project'), ('RAG pipeline','component'),
    ('cedar_manuals','collection'), ('Cedar-Mini','model'), ('evaluation','concept'),
    ('evaluation set','concept'), ('model runtime','component'), ('Neha Iyer','person')))


def extract(text):
    chunk = DocumentChunk(id='c', document_id='d', document_version=1, content_hash='hash',
        filename='fixture.pdf', page_number=1, chunk_index=0, start_char=100,
        end_char=100+len(text), token_count=0, text=text)
    result = DeterministicRelationshipExtractor(VOCAB, use_default_rules=False).extract(ExtractionRequest(chunk))
    names = {e.mention_id: ' '.join(e.text.casefold().split()) for e in result.entities}
    for r in result.relationships:
        c = r.evidence.citation
        assert r.evidence.text == text[c.start_char-100:c.end_char-100]
    assert result.metrics.total_tokens == result.metrics.generative_llm_calls == 0
    return {(names[r.subject_mention_id],r.predicate,names[r.object_mention_id]) for r in result.relationships}


@pytest.mark.parametrize('text, expected', [
    ('The RAG pipeline\nowner is Arjun Mehta.', {('rag pipeline','owned_by','arjun mehta')}),
    ('The model runtime owner is Neha Iyer.', {('model runtime','owned_by','neha iyer')}),
    ('Dev Sen owns the evaluation set.', {('evaluation set','owned_by','dev sen')}),
    ('Cedar-Mini is maintained by Dev Sen for this fictional\nproject.', {('cedar-mini','maintained_by','dev sen')}),
    ('Cedar Search contains the RAG pipeline.', {('cedar search','contains','rag pipeline')}),
    ('The RAG pipeline uses cedar_manuals.', {('rag pipeline','uses','cedar_manuals')}),
    ('The cedar_manuals collection uses Cedar-Mini.', {('cedar_manuals','uses','cedar-mini')}),
    ('The RAG pipeline relies on Cedar-Mini.', {('rag pipeline','depends_on','cedar-mini')}),
    ('In Project Cedar, Mira Rao owns Cedar Search; Dev Sen owns evaluation; Lina Bose owns\ncedar_manuals; Arjun Mehta owns the RAG pipeline; Neha Iyer owns model runtime.', {
        ('cedar search','owned_by','mira rao'), ('evaluation','owned_by','dev sen'),
        ('cedar_manuals','owned_by','lina bose'), ('rag pipeline','owned_by','arjun mehta'),
        ('model runtime','owned_by','neha iyer')}),
])
def test_supported_pdf_patterns(text, expected):
    assert extract(text) == expected


@pytest.mark.parametrize('text', [
    'The project owner is Mira Rao.', 'The storage owner is Lina Bose.',
    'The collection uses Cedar-Mini embeddings.', 'Mira Rao does not own Cedar Search.',
    'The RAG pipeline owner might be Arjun Mehta.', 'Cedar-Mini is maintained by Dev Sen?',
    'If Mira Rao owns Cedar Search; Dev Sen owns evaluation.',
    'Mira Rao owns Cedar Search; Dev Sen may own evaluation.',
    'Mira Rao owns Cedar Search; Dev Sen owns evaluation',
    'The RAG pipeline uses Cedar-Mini in a fictional example.',
    'The cedar_manuals model uses Cedar-Mini.', 'Cedar Search owned by Mira Rao.',
])
def test_abstention(text):
    assert not extract(text)
