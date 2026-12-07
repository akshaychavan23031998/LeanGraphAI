"""Regression tests for the read-only diagnostic classification."""
from pathlib import Path
import runpy

import pytest
from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.extraction import (
    DeterministicRelationshipExtractor, ExtractionRequest, SentenceSplitter, VocabularyEntry,
)

D = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'examples' / '23_extraction_diagnostics.py'))
VOCAB = (VocabularyEntry('Atlas Search','project'), VocabularyEntry('Alice Brown','person'))
TARGET = ('atlas search','owned_by','alice brown')


def extract(text):
    chunk = DocumentChunk(id='c', document_id='d', document_version=1, content_hash='hash',
        filename='fixture.pdf', page_number=1, chunk_index=0, start_char=0,
        end_char=len(text), token_count=0, text=text)
    return DeterministicRelationshipExtractor(VOCAB, use_default_rules=False).extract(ExtractionRequest(chunk))


@pytest.mark.parametrize('text, expected', [
    ('Atlas Search', True), ('ATLAS\nSearch', True), ('Atlas Searcher', False),
    ('pre-Atlas Search', False), ('Other Search', False),
])
def test_name_boundaries(text, expected):
    assert D['contains_name'](text, 'atlas search') == expected


def test_chunk_match():
    result = extract('Alice Brown owns Atlas Search.')
    assert D['classify'](TARGET, [result], result) == 'CHUNK_MATCH'


def test_page_only_match():
    page = extract('Alice Brown owns Atlas Search.')
    pieces = [extract('Alice Brown owns'), extract('Atlas Search.')]
    assert D['classify'](TARGET, pieces, page) == 'PAGE_ONLY_MATCH'


def test_missing_endpoint():
    result = extract('The owner is Alice Brown.')
    assert D['classify'](TARGET, [result], result) == 'PAGE_ENDPOINT_MISSING'


def test_missing_relationship():
    result = extract('Alice Brown and Atlas Search are mentioned.')
    assert D['classify'](TARGET, [result], result) == 'PAGE_RELATIONSHIP_MISSING'


@pytest.mark.parametrize('text, expected', [
    ('Alice Brown owns Atlas Search.', 'emitted'),
    ('The owner is Alice Brown.', 'endpoint_count=1'),
    ('Alice Brown owns Atlas Search in the city.', 'unsupported_suffix'),
    ('Alice Brown and Atlas Search are mentioned.', 'unsupported_suffix'),
    ('Alice Brown mentions Atlas Search.', 'unsupported_bridge_or_endpoint_type'),
    ('Heading\nAlice Brown owns Atlas Search.', 'unsupported_prefix'),
])
def test_clause_reason(text, expected):
    result = extract(text)
    clause = SentenceSplitter().split(text)[0]
    assert D['clause_reason'](clause,text,result) == expected


def test_page_probe_preserves_source_identity():
    chunk = extract('Atlas Search.').request.chunk
    page = 'Alice Brown owns Atlas Search.'
    probe = D['page_probe'](chunk, page)
    assert probe.id != chunk.id
    assert probe.text == page and probe.start_char == 0 and probe.end_char == len(page)
    assert probe.document_id == chunk.document_id and probe.content_hash == chunk.content_hash
    assert probe.page_number == chunk.page_number
