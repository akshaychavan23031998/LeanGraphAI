from dataclasses import replace
import pytest
from leangraph_ai.extraction import ExtractionRequest, VocabularyEntry, ExtractionConfig
from leangraph_ai.resolution import ContextualRelationshipExtractor
from test_graph_ingestion import processed

VOCAB = tuple(VocabularyEntry(n,t) for n,t in (
    ('Atlas Pipeline','component'), ('Other Pipeline','component'), ('atlas_docs','collection'),
    ('other_docs','collection'), ('Atlas-Mini','model'), ('Alice Brown','person'),
))


def extract(text, config=None):
    chunk = replace(processed(text).chunks[0], start_char=0, end_char=len(text))
    source = ExtractionRequest(chunk, config=config or ExtractionConfig())
    return ContextualRelationshipExtractor(VOCAB,use_default_rules=False).extract(source)


def contextual(result):
    return [r for r in result.relationships if r.confidence <= .8]


@pytest.mark.parametrize('text,subject', [
    ('Atlas Pipeline uses atlas_docs. The collection uses Atlas-Mini embeddings.', 'atlas_docs'),
    ('Atlas Pipeline owner is Alice Brown. The pipeline uses Atlas-Mini embeddings.', 'Atlas Pipeline'),
    ('Atlas Pipeline uses atlas_docs. The\ncollection uses Atlas-Mini encoder.', 'atlas_docs'),
    ('Atlas Pipeline owner is Alice Brown. The pipeline uses Atlas-Mini embeddings, retrieves up to five passages by default and attaches document and page citations.', 'Atlas Pipeline'),
])
def test_context(text,subject):
    out = extract(text)
    r, = contextual(out)
    mentions = {m.mention_id:m for m in out.entities}
    assert mentions[r.subject_mention_id].text == subject
    assert mentions[r.object_mention_id].text == 'Atlas-Mini'
    assert r.evidence.text == text and r.evidence.citation.start_char == 0
    assert r.evidence_span.contains(mentions[r.subject_mention_id].span)
    assert out.metrics.total_tokens == 0


@pytest.mark.parametrize('text', [
    'Atlas Pipeline uses atlas_docs. It uses Atlas-Mini embeddings.',
    'Atlas Pipeline uses atlas_docs. The collection may use Atlas-Mini embeddings.',
    'Atlas Pipeline uses atlas_docs. The collection uses Atlas-Mini embeddings?',
    'Atlas Pipeline does not use atlas_docs. The collection uses Atlas-Mini embeddings.',
    'Atlas Pipeline uses atlas_docs.\n\nThe collection uses Atlas-Mini embeddings.',
    'Atlas Pipeline uses atlas_docs. Other text. The collection uses Atlas-Mini embeddings.',
    'Atlas Pipeline uses atlas_docs and other_docs. The collection uses Atlas-Mini embeddings.',
    'Atlas Pipeline mentions atlas_docs. The collection uses Atlas-Mini embeddings.',
    'Atlas Pipeline uses atlas_docs. The pipeline uses Atlas-Mini embeddings.',
    'Atlas Pipeline uses atlas_docs. The collection uses Atlas-Mini embeddings, but not in production.',
    'Atlas Pipeline uses atlas_docs; Other Pipeline uses other_docs. The collection uses Atlas-Mini embeddings.',
    'The collection uses Atlas-Mini embeddings.',
])
def test_abstain(text):
    assert not contextual(extract(text))


def test_relationship_limit():
    out = extract('Atlas Pipeline uses atlas_docs. The collection uses Atlas-Mini embeddings.', ExtractionConfig(max_relationships_per_chunk=1))
    assert len(out.relationships)==1 and out.warnings


def test_evidence_limit():
    out = extract('Atlas Pipeline uses atlas_docs. The collection uses Atlas-Mini embeddings.', ExtractionConfig(max_evidence_characters=40))
    assert not contextual(out)


def test_chunk_start_fragment_abstains():
    text = 'Atlas Pipeline uses atlas_docs. The collection uses Atlas-Mini embeddings.'
    request = ExtractionRequest(processed(text).chunks[0])
    out = ContextualRelationshipExtractor(VOCAB,use_default_rules=False).extract(request)
    assert not contextual(out)


def test_truncated_inventory_abstains():
    text = 'Atlas Pipeline uses atlas_docs. The collection uses Atlas-Mini embeddings. Alice Brown.'
    out = extract(text, ExtractionConfig(max_entities_per_chunk=3))
    assert any('Entity limit' in w for w in out.warnings)
    assert not contextual(out)


def test_context_disabled():
    from leangraph_ai.resolution import ResolutionConfig
    text = 'Atlas Pipeline uses atlas_docs. The collection uses Atlas-Mini embeddings.'
    chunk = replace(processed(text).chunks[0], start_char=0, end_char=len(text))
    out = ContextualRelationshipExtractor(VOCAB,use_default_rules=False,
        resolution_config=ResolutionConfig()).extract(ExtractionRequest(chunk))
    assert len(out.relationships) == 1 and not contextual(out)
