from dataclasses import replace
import pytest
from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.extraction import DeterministicRelationshipExtractor, VocabularyEntry
from leangraph_ai.graph import GraphNode, NetworkXGraphStore, SQLiteGraphStore
from leangraph_ai.resolution import ResolvingGraphIngestionEngine, ResolutionConfig, ContextualRelationshipExtractor
from test_graph_ingestion import processed
from test_context_resolver import VOCAB


@pytest.fixture(params=['networkx','sqlite'])
def store(request,tmp_path):
    with (NetworkXGraphStore() if request.param=='networkx' else SQLiteGraphStore(tmp_path/'graph.sqlite3')) as graph:
        yield graph


def engine(store,**kwargs):
    return ResolvingGraphIngestionEngine(None,store,DeterministicRelationshipExtractor(VOCAB,use_default_rules=False),**kwargs)


def test_registered_alias(store):
    canonical = store.add_node(GraphNode.create('Canonical Pipeline','component',aliases=('Atlas Pipeline',)))
    e = engine(store)
    text = 'Atlas Pipeline uses atlas_docs.'
    result = e.ingest_processed(processed(text))
    assert result.after.node_count == 2
    assert store.get_node(canonical.entity_id).evidence[0].text == 'Atlas Pipeline'
    assert store.outgoing_edges(canonical.entity_id)[0].evidence[0].text == text
    revision = store.revision
    assert e.ingest_processed(processed(text,status='reprocessed')).after == result.after
    assert store.revision == revision


def test_collision_before_write(store):
    for key in ('one','two'):
        store.add_node(GraphNode.create('Atlas Pipeline','component',identity_key=key))
    before = store.stats()
    with pytest.raises(GraphStoreError,match='Ambiguous'):
        engine(store).ingest_processed(processed('Alice Brown owns Atlas Pipeline.'))
    assert store.stats() == before


def test_disabled_alias_no_duplicate(store):
    store.add_node(GraphNode.create('Canonical Pipeline','component',aliases=('Atlas Pipeline',)))
    before = store.stats()
    with pytest.raises(GraphStoreError):
        engine(store,resolution_config=ResolutionConfig(allow_aliases=False)).ingest_processed(processed('Atlas Pipeline uses atlas_docs.'))
    assert store.stats() == before


def test_competing_claims_preserved(store):
    vocab = (*VOCAB,VocabularyEntry('Bob Jones','person'))
    e = ResolvingGraphIngestionEngine(None,store,DeterministicRelationshipExtractor(vocab,use_default_rules=False))
    out = e.ingest_processed(processed('Alice Brown owns Atlas Pipeline. Bob Jones owns Atlas Pipeline.'))
    assert out.after.edge_count == 2 and any('Competing owned_by' in w for w in out.warnings)


def test_context_graph(store):
    e = ResolvingGraphIngestionEngine(None,store,ContextualRelationshipExtractor(VOCAB,use_default_rules=False))
    text = 'Atlas Pipeline uses atlas_docs. The collection uses Atlas-Mini embeddings.'
    source = processed(text)
    source.chunks = [replace(source.chunks[0], start_char=0, end_char=len(text))]
    out = e.ingest_processed(source)
    assert out.after.node_count == 3 and out.after.edge_count == 2
    collection, = store.find_nodes('atlas_docs')
    edge, = store.outgoing_edges(collection.entity_id)
    assert edge.evidence[0].text == text
    assert not store.find_nodes('The collection')
    revision = store.revision
    assert e.ingest_processed(replace(source,status='reprocessed')).after == out.after
    assert store.revision == revision


def test_disabled_alias_collision(store):
    store.add_node(GraphNode.create('Atlas Pipeline','component'))
    store.add_node(GraphNode.create('Other Pipeline','component',aliases=('Atlas Pipeline',)))
    before = store.stats()
    with pytest.raises(GraphStoreError,match='Ambiguous'):
        engine(store,resolution_config=ResolutionConfig(allow_aliases=False)).ingest_processed(processed('Atlas Pipeline uses atlas_docs.'))
    assert store.stats() == before
