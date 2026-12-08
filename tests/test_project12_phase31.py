"""Phase 12.31: generalized facts, corpus discovery, exact proof and Auto routing.

New names and values are deliberately different from Cedar and Iris. Tests
use actual deterministic extraction and graph stores, with a vector double
that must not be used for successful graph/literal-only cases.
"""
from dataclasses import replace
from types import SimpleNamespace
import pytest

from leangraph_ai.documents.schemas import DocumentChunk, DocumentRecord, ProcessingResult
from leangraph_ai.extraction import IngestionConfig, ExtractionRequest, DeterministicEntityExtractor
from leangraph_ai.extraction.corpus_profile import CorpusGraphIngestionEngine, discover_vocabulary
from leangraph_ai.graph import SQLiteGraphStore
from leangraph_ai.hybrid import HybridEngine, interpret
from leangraph_ai.indexing.schemas import IndexSnapshot, IndexedDocument
from leangraph_ai.rag.schemas import RAGResponse
from leangraph_ai.resolution import ContextualRelationshipExtractor
from leangraph_ai.retrieval.citations import Citation, Evidence
from leangraph_ai.retrieval.facts import DeterministicFactExtractor
from leangraph_ai.retrieval.validation import AnswerSupportValidator
from leangraph_ai.retrieval.question_intent import direct_intent, graph_intent


def evidence(text, index=1):
    return Evidence(text, 0.9, Citation(f'S{index}', f'doc-{index}', f'doc-{index}.pdf',
        1, 1, f'hash-{index}', f'chunk-{index}', 0, len(text)))


@pytest.mark.parametrize('question,source,value', [
    ('What is the embedding dimension?', 'The encoder produces 768-dimensional embeddings.', '768'),
    ('What is the embedding dimensions?', 'The system uses an encoder called Quartz-8, with 512 dimensions and a maximum sequence budget of 320 tokens.', '512'),
    ('What is the chunk size?', 'Its chunking policy uses 180 content tokens and an overlap of 36 tokens.', '180 tokens'),
    ('What is the chunk overlap?', 'Its chunking policy uses 180 content tokens and an overlap of 36 tokens.', '36 tokens'),
    ('What is the chunk overlap in tokens?', 'Chunks overlap by 28 tokens.', '28'),
    ('What is the maximum sequence budget of Quartz-8?', 'The system uses an encoder called Quartz-8, with 512 dimensions and a maximum sequence budget of 320 tokens.', '320'),
    ('What is the maximum sequence budget of Quartz-8 in tokens?', 'The system uses an encoder called Quartz-8, with 512 dimensions and a maximum sequence budget of 320 tokens.', '320'),
    ('What is the cache TTL in seconds?', 'The system uses a cache TTL of 720 seconds.', '720'),
    ('What is the fictional context window in tokens?', 'The system uses a fictional context window of 3072 tokens and an output budget of 160 tokens.', '3072'),
    ('Who maintains Quartz-8?', 'Quartz-8 is maintained by Anika Wells for this fictional project.', 'Anika Wells'),
    ('Who owns evaluation set?', 'Anika Wells owns the evaluation set.', 'Anika Wells'),
    ('Who owns context assembly?', 'Anika Wells maintains Quartz-8, while Roman Pike owns context assembly and Dana Cho owns the abstention policy.', 'Roman Pike'),
    ('Who owns abstention policy?', 'Anika Wells maintains Quartz-8, while Roman Pike owns context assembly and Dana Cho owns the abstention policy.', 'Dana Cho'),
    ('Who owns Quartz Console?', 'In Project Quartz, Dana Cho owns Quartz Console; Roman Pike owns the Quartz pipeline.', 'Dana Cho'),
])
def test_new_facts_and_validation(question, source, value):
    item = evidence(source)
    fact = DeterministicFactExtractor().extract(question, [item])
    assert fact.status == 'supported', fact.reason
    assert fact.value == value
    proof = fact.facts[0].evidence
    assert item.text[proof.citation.start_char:proof.citation.end_char] == proof.text
    checked = AnswerSupportValidator().validate(question, f'{value} [S1]', [proof], retrieved_evidence=[item])
    assert checked.accepted, checked.reason


@pytest.mark.parametrize('question,source', [
    ('Who maintains Quartz-8?', 'Quartz-8 is not maintained by Anika Wells.'),
    ('Who maintains Quartz-8?', 'Anika Wells may maintain Quartz-8.'),
    ('Who owns Quartz Console?', 'If Dana Cho owns Quartz Console, it is eligible.'),
    ('Who owns Quartz Console?', 'Dana Cho owns Quartz Console and Quartz Studio.'),
    ('What is the cache TTL in seconds?', 'The cache TTL is 5 minutes.'),
    ('What is the cache TTL in seconds?', 'The cache TTL is 720.'),
    ('What is the cache TTL in seconds?', 'The system might use a cache TTL of 720 seconds.'),
    ('What is the cache TTL in seconds?', 'The guide discusses a cache TTL of 720 seconds.'),
    ('What is the maximum sequence budget of Quartz-8?', 'The system uses an encoder called Flint-2, with 512 dimensions and a maximum sequence budget of 320 tokens.'),
    ('What is the chunk overlap?', 'The system uses a chunk size of 180 tokens.'),
])
def test_reject_uncertain_wrong_scope_and_wrong_unit(question, source):
    assert DeterministicFactExtractor().extract(question, [evidence(source)]).status != 'supported'


def test_numeric_conflict_and_direct_uncertainty():
    extractor = DeterministicFactExtractor()
    assert extractor.extract('What is the cache TTL in seconds?', [evidence('The system uses a cache TTL of 720 seconds.'), evidence('The system uses a cache TTL of 900 seconds.', 2)]).status == 'conflicting'
    assert extractor.extract('Who maintains Quartz-8?', [evidence('Quartz-8 is maintained by Anika Wells.'), evidence('Quartz-8 is not maintained by Anika Wells.', 2)]).status == 'conflicting'


def test_validation_rejects_wrong_filename_and_answer():
    item = evidence('Quartz-8 is maintained by Anika Wells.')
    validator = AnswerSupportValidator()
    forged = replace(item, citation=replace(item.citation, filename='wrong.pdf'))
    assert validator.validate('Who maintains Quartz-8?', 'Anika Wells [S1]', [forged], retrieved_evidence=[item]).status == 'invalid_citations'
    assert not validator.validate('Who maintains Quartz-8?', 'Dana Cho [S1]', [item]).accepted


def test_shared_intent():
    q = 'Who maintains Quartz-8?'
    assert direct_intent(q).predicate == graph_intent(q).steps[0].split(':')[0]
    assert interpret(q).subject == 'quartz-8'
    assert direct_intent('Who maintains the embedding model used by Quartz Console?') is None
    assert graph_intent('Who maintains the embedding model used by Quartz Console?').chain_kind == 'embedding_maintainer'


class NoVector:
    """Only an immutable vector snapshot contract; no search/embedding/model."""
    config = SimpleNamespace(generation_enabled=False)
    def __init__(self, chunks):
        documents = [IndexedDocument(c.document_id, c.filename, c.content_hash, 1,
                      'sig', c.document_id, [c.document_id+':'+c.id], 0) for c in chunks]
        self.snapshot = IndexSnapshot('fixture', 1, documents)
        self.document_search = SimpleNamespace(index_engine=SimpleNamespace(snapshot=lambda: self.snapshot))
        self.calls = 0
    def ask(self, request):
        self.calls += 1
        return RAGResponse(request.query, 'Insufficient evidence.', 'abstain', 'No vector in this test.', 1)


def chunks_for(texts):
    return [DocumentChunk(f'chunk-{i}', f'doc-{i}', 1, f'hash-{i}', f'doc-{i}.pdf', 1, 0, 0, len(text), 0, text)
            for i, text in enumerate(texts)]


@pytest.fixture
def app_graph(tmp_path):
    texts = [
        'In Project Quartz, the team builds a local assistant called Quartz Console. Dana Cho owns Quartz Console.',
        'Quartz Console contains the Quartz pipeline. Roman Pike owns the Quartz pipeline. The Quartz pipeline uses quartz_records. The collection uses Quartz-8 embeddings.',
        'The system uses a collection named quartz_records. Anika Wells owns quartz_records. Quartz-8 is maintained by Anika Wells.',
        'Project Quartz uses the quartz_records collection owned by Anika Wells.',
        'Anika Wells maintains Quartz model roles, while Roman Pike owns context assembly and Dana Cho owns the abstention policy.',
        'The system uses an encoder called Quartz-8, with 512 dimensions and a maximum sequence budget of 320 tokens. Its chunking policy uses 180 content tokens and an overlap of 36 tokens.',
    ]
    chunks = chunks_for(texts)
    with SQLiteGraphStore(tmp_path/'graph.sqlite3') as graph, ContextualRelationshipExtractor(discover_vocabulary(chunks, namespace='app')) as provider:
        ingest = CorpusGraphIngestionEngine(None, graph, provider, IngestionConfig(namespace='app'))
        for c in chunks:
            record = DocumentRecord(c.document_id, c.filename, c.filename, c.content_hash, 'sig', 1, 1, 1, 0, 0, 0)
            ingest.ingest_processed(ProcessingResult(record, [c], 'created', 1, 0))
        assert graph.verify_integrity()
        vector = NoVector(chunks)
        engine = HybridEngine(graph, vector, {c.id:c for c in chunks}, namespace='app', extended_facts=True, auto_vector_fallback=True)
        yield graph, engine, vector


@pytest.mark.parametrize('question,value,route', [
    ('Who owns Quartz Console?', 'Dana Cho', 'graph'),
    ('Who owns the pipeline in Quartz Console?', 'Roman Pike', 'graph'),
    ('Who owns the collection used by Quartz Console?', 'Anika Wells', 'graph'),
    ('Who owns the collection used by Project Quartz?', 'Anika Wells', 'graph'),
    ('Who maintains the embedding model used by Quartz Console?', 'Anika Wells', 'graph'),
    ('What embedding model does quartz_records use?', 'Quartz-8', 'graph'),
    ('Who maintains Quartz-8?', 'Anika Wells', 'graph'),
    ('Who owns context assembly?', 'Roman Pike', 'graph'),
    ('Who maintains Quartz model roles?', 'Anika Wells', 'graph'),
    ('What is the chunk overlap?', '36 tokens', 'literal'),
    ('What is the maximum sequence budget of Quartz-8?', '320', 'literal'),
])
def test_corpus_graph_and_literal_routing(app_graph, question, value, route):
    _, engine, vector = app_graph
    result = engine.ask(question)
    assert result.status == 'answered', result.reason
    assert result.answer == value
    assert result.selected_route == route
    assert result.citations
    assert result.llm_calls == result.tokens == result.embedding_calls == vector.calls == 0
    for proof in result.evidence:
        engine._validate(proof)


def test_display_names_aliases_and_abstention(app_graph):
    graph, engine, _ = app_graph
    nodes = graph.find_nodes('Project Quartz', namespace='app')
    assert len(nodes) == 1 and nodes[0].name == 'Quartz'
    assert graph.find_nodes('Anika Wells', namespace='app')[0].name == 'Anika Wells'
    assert engine.ask('Who is the finance director?').status == 'unresolved'
    assert engine.ask('Who owns Quartz Console?', mode='graph').answer == 'Dana Cho'


def test_literal_recovery_on_graph_miss(tmp_path):
    chunks = chunks_for(['Quartz-8 is maintained by Anika Wells.'])
    with SQLiteGraphStore(tmp_path/'graph.sqlite3') as graph:
        vector = NoVector(chunks)
        engine = HybridEngine(graph, vector, {c.id:c for c in chunks}, extended_facts=True, auto_vector_fallback=True)
        result = engine.ask('Who maintains Quartz-8?')
        assert result.status == 'answered' and result.answer == 'Anika Wells'
        assert result.selected_route == 'graph_to_literal' and result.fallback_attempted
        assert vector.calls == 0
        assert engine.ask('Who maintains Quartz-8?', mode='graph').status == 'unresolved'


def test_ambiguous_graph_not_overridden(tmp_path):
    from leangraph_ai.graph import GraphNode
    chunks = chunks_for(['Quartz-8 is maintained by Anika Wells.'])
    with SQLiteGraphStore(tmp_path/'graph.sqlite3') as graph:
        for key in ('a','b'):
            graph.add_node(GraphNode.create('Quartz-8','model',identity_key=key))
        vector = NoVector(chunks)
        engine = HybridEngine(graph, vector, {c.id:c for c in chunks}, extended_facts=True, auto_vector_fallback=True)
        assert engine.ask('Who maintains Quartz-8?').status == 'ambiguous'
        assert vector.calls == 0


def test_conflicting_direct_statement_does_not_override_graph(tmp_path):
    chunks = chunks_for(['Quartz-8 is maintained by Anika Wells.', 'Quartz-8 is not maintained by Anika Wells.'])
    with SQLiteGraphStore(tmp_path/'graph.sqlite3') as graph, ContextualRelationshipExtractor(discover_vocabulary(chunks)) as provider:
        ingest = CorpusGraphIngestionEngine(None, graph, provider)
        for c in chunks:
            ingest.ingest_processed(ProcessingResult(DocumentRecord(c.document_id,c.filename,c.filename,c.content_hash,'sig',1,1,1,0,0,0),[c],'created',1,0))
        vector = NoVector(chunks)
        engine = HybridEngine(graph, vector, {c.id:c for c in chunks}, extended_facts=True, auto_vector_fallback=True)
        result = engine.ask('Who maintains Quartz-8?')
        assert result.status == 'conflict' and not result.citations and vector.calls == 0
