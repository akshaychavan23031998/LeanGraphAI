from dataclasses import replace
import pytest
from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.extraction import DeterministicEntityExtractor, ExtractionRequest, ExtractionConfig, VocabularyEntry


def request(text, **settings):
    return ExtractionRequest(DocumentChunk(id='chunk',document_id='doc',document_version=1,content_hash='fixture',filename='sample.pdf',page_number=2,chunk_index=0,start_char=100,end_char=100+len(text),token_count=0,text=text), config=ExtractionConfig(**settings))


def extract(text, vocabulary=(), **settings):
    return DeterministicEntityExtractor(vocabulary).extract(request(text, **settings))


@pytest.mark.parametrize('text, expected', [
    ('Mira Rao owns a service.', [('Mira Rao','person')]),
    ('The RAG Pipeline uses the Vector Database.', [('RAG Pipeline','component'),('Vector Database','database')]),
    ('The service is maintained by Dev Sen.', [('Dev Sen','person')]),
    ('The cedar_manuals collection exists.', [('cedar_manuals','collection')]),
    ('The Cedar-Mini embedding model works.', [('Cedar-Mini','model')]),
    ('Project Atlas Search is active.', [('Atlas Search','project')]),
    ('Atlas Search project is active.', [('Atlas Search','project')]),
    ('This is ordinary text.', []),
    ('Unknown Capitalized Words appear.', []),
])
def test_context_rules(text,expected):
    result=extract(text)
    assert [(e.text,e.entity_type) for e in result.entities] == expected
    assert not result.relationships


def test_generic_grammar_is_not_promoted_to_named_entities():
    result = extract('The changing model uses the fictional service. The embedding model is Nova-7.')
    assert [(e.text, e.entity_type) for e in result.entities] == [('Nova-7', 'model')]


def test_unfamiliar_pipeline_and_model_names_are_retained():
    result = extract('The Orion Pipeline uses the Atlas-Embed embedding model.')
    assert [(e.text, e.entity_type) for e in result.entities] == [
        ('Orion Pipeline', 'component'), ('Atlas-Embed', 'model')]


def test_vocabulary_case_and_wrap():
    result=extract('CEDAR\nSEARCH works.', (VocabularyEntry('Cedar Search','project'),))
    assert result.entities[0].text == 'CEDAR\nSEARCH'
    assert result.entities[0].entity_type == 'project'


def test_literal_metacharacters():
    result=extract('C++ is useful.', (VocabularyEntry('C++','technology'),))
    assert result.entities[0].text == 'C++'


def test_vocabulary_boundaries():
    result=extract('NotAtlas Atlas Atlas-X', (VocabularyEntry('Atlas','project'),))
    assert [e.text for e in result.entities] == ['Atlas']


def test_overlap_priority():
    result=extract('RAG Pipeline works.', (VocabularyEntry('RAG','technology'),))
    assert [(e.text,e.entity_type) for e in result.entities] == [('RAG','technology')]


def test_longer_vocabulary_wins():
    result=extract('Atlas Search works.', (VocabularyEntry('Atlas','project'),VocabularyEntry('Atlas Search','project')))
    assert [e.text for e in result.entities] == ['Atlas Search']


def test_repeated_mentions_and_offsets():
    result=extract('Atlas works. Atlas works.', (VocabularyEntry('Atlas','project'),))
    assert len(result.entities)==2
    assert result.entities[0].mention_id != result.entities[1].mention_id
    for entity in result.entities:
        evidence=result.request.build_evidence(entity.span)
        assert evidence.text == entity.text
        assert evidence.citation.start_char == 100+entity.span.start


def test_idempotent():
    assert extract('Mira Rao owns it.').entities == extract('Mira Rao owns it.').entities


def test_limit():
    result=extract('Atlas Atlas', (VocabularyEntry('Atlas','project'),), max_entities_per_chunk=1)
    assert result.entity_count == 1 and result.warnings


def test_mention_limit():
    assert not extract('Atlas', (VocabularyEntry('Atlas','project'),), max_mention_characters=2).entities


def test_evidence_limit():
    assert not extract('Atlas', (VocabularyEntry('Atlas','project'),), max_evidence_characters=2).entities


def test_zero_model_calls():
    result=extract('Mira Rao owns it.')
    assert result.metrics.total_tokens == result.metrics.generative_llm_calls == result.metrics.embedding_calls == result.metrics.vector_store_queries == 0


def test_disable_rules():
    result=DeterministicEntityExtractor(use_default_rules=False).extract(request('Mira Rao owns it.'))
    assert not result.entities


def test_conflicting_vocabulary():
    with pytest.raises(GraphStoreError):
        DeterministicEntityExtractor((VocabularyEntry('Atlas','project'),VocabularyEntry('ATLAS','person')))


@pytest.mark.parametrize('text,kind',[('', 'person'),(' Atlas','project'),('Atlas','wrong')])
def test_invalid_vocabulary(text,kind):
    with pytest.raises(GraphStoreError):
        VocabularyEntry(text,kind)
