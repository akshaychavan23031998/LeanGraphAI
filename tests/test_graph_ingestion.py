"""Regression tests for bounded graph ingestion and provenance."""
from dataclasses import replace
from pathlib import Path

import pytest

from leangraph_ai.documents.schemas import DocumentChunk, DocumentRecord, ProcessingResult
from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.extraction import (
    BaseExtractionProvider, DeterministicRelationshipExtractor, ExtractionConfig,
    ExtractionMetrics, ExtractionResult, GraphIngestionEngine, IngestionConfig,
    VocabularyEntry,
)
from leangraph_ai.graph import NetworkXGraphStore, SQLiteGraphStore

TEXT = "Mira Rao owns Cedar Search. Cedar Search contains the RAG Pipeline."
VOCAB = (VocabularyEntry("Mira Rao", "person"), VocabularyEntry("Cedar Search", "project"),
         VocabularyEntry("RAG Pipeline", "component"))


def processed(text=TEXT, status="created"):
    chunk = DocumentChunk(id="chunk-1", document_id="doc-1", document_version=1,
                          content_hash="synthetic-hash", filename="sample.pdf", page_number=1,
                          chunk_index=0, start_char=10, end_char=10+len(text), token_count=0, text=text)
    record = DocumentRecord(document_id="doc-1", source_path="sample.pdf", filename="sample.pdf",
                            content_hash="synthetic-hash", processing_signature="test", version=1,
                            page_count=1, chunk_count=1, file_size_bytes=100, created_at=0, updated_at=0)
    return ProcessingResult(record=record, chunks=[chunk], status=status, corpus_version=1,
                            execution_time_ms=0)


@pytest.fixture(params=["networkx", "sqlite"])
def graph(request, tmp_path):
    store = NetworkXGraphStore() if request.param == "networkx" else SQLiteGraphStore(tmp_path / "graph.sqlite3")
    with store:
        yield store


@pytest.fixture
def engine(graph):
    return GraphIngestionEngine(None, graph, DeterministicRelationshipExtractor(VOCAB))


def test_ingestion(engine, graph):
    result = engine.ingest_processed(processed())
    assert result.chunks_processed == 1
    assert result.entity_mentions == 4
    assert result.relationship_candidates == 2
    assert result.distinct_nodes == 3
    assert result.distinct_edges == 2
    assert result.after.node_count == 3
    assert result.after.edge_count == 2
    node = graph.find_nodes("Cedar Search")[0]
    edge = graph.outgoing_edges(node.entity_id, "owned_by")[0]
    assert graph.get_node(edge.target_id).normalized_name == "mira rao"
    evidence = edge.evidence[0]
    assert evidence.text == "Mira Rao owns Cedar Search."
    assert evidence.citation.start_char == 10
    assert evidence.citation.end_char == 37
    assert evidence.citation.chunk_id == "chunk-1"
    assert evidence.citation.filename == "sample.pdf"


def test_idempotent(engine, graph):
    first = engine.ingest_processed(processed())
    revision = graph.revision
    second = engine.ingest_processed(processed(status="reprocessed"))
    assert second.after == first.after
    assert graph.revision == revision


def test_no_relationships(engine, graph):
    result = engine.ingest_processed(processed("Mira Rao and Cedar Search are mentioned."))
    assert result.after.node_count == 2
    assert result.after.edge_count == 0


def test_empty_extraction(engine):
    result = engine.ingest_processed(processed("ordinary text."))
    assert result.distinct_nodes == result.distinct_edges == 0


@pytest.mark.parametrize("changes", [{"document_id": "other"}, {"document_version": 2},
                                    {"content_hash": "wrong"}, {"filename": "wrong.pdf"},
                                    {"page_number": 2}])
def test_invalid_provenance(engine, graph, changes):
    source = processed()
    source.chunks = [replace(source.chunks[0], **changes)]
    with pytest.raises(GraphStoreError):
        engine.ingest_processed(source)
    assert graph.stats().node_count == 0


@pytest.mark.parametrize("status", ["unchanged", "duplicate", "updated"])
def test_incomplete_status(engine, graph, status):
    with pytest.raises(GraphStoreError):
        engine.ingest_processed(processed(status=status))
    assert graph.stats().node_count == 0


def test_duplicate_chunk(engine, graph):
    source = processed()
    source.chunks *= 2
    source.record = replace(source.record, chunk_count=2)
    with pytest.raises(GraphStoreError):
        engine.ingest_processed(source)
    assert graph.stats().node_count == 0


def test_preflight_later_chunk(engine, graph):
    source = processed()
    source.chunks.append(replace(source.chunks[0], id="chunk-2", filename="wrong.pdf"))
    source.record = replace(source.record, chunk_count=2)
    with pytest.raises(GraphStoreError):
        engine.ingest_processed(source)
    assert graph.stats().node_count == 0


@pytest.mark.parametrize("settings", [{"max_total_characters": 5}, {"max_mentions": 1},
                                     {"max_relationships": 1}])
def test_limits(graph, settings):
    engine = GraphIngestionEngine(None, graph, DeterministicRelationshipExtractor(VOCAB),
                                  IngestionConfig(**settings))
    with pytest.raises(GraphStoreError):
        engine.ingest_processed(processed())
    assert graph.stats().node_count == 0


def test_namespace(graph):
    provider = DeterministicRelationshipExtractor(VOCAB)
    for namespace in ("one", "two"):
        engine = GraphIngestionEngine(None, graph, provider, IngestionConfig(namespace=namespace))
        engine.ingest_processed(processed())
    assert graph.stats().node_count == 6
    assert len(graph.find_nodes("Cedar Search", namespace="one")) == 1


class StubDocumentEngine:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def process(self, path, force_reprocess=False):
        self.calls.append((path, force_reprocess))
        return next(self.responses)


def test_pdf_wrapper(graph):
    doc = StubDocumentEngine([processed(status="reprocessed")])
    engine = GraphIngestionEngine(doc, graph, DeterministicRelationshipExtractor(VOCAB))
    assert engine.ingest("sample.pdf").distinct_edges == 2
    assert doc.calls == [(Path("sample.pdf"), True)]


def test_duplicate_canonical_source(graph):
    source = processed(status="duplicate")
    source.chunks = []
    doc = StubDocumentEngine([source, processed(status="reprocessed")])
    engine = GraphIngestionEngine(doc, graph, DeterministicRelationshipExtractor(VOCAB))
    assert engine.ingest("copy.pdf").distinct_edges == 2
    assert doc.calls == [(Path("copy.pdf"), True), (Path("sample.pdf"), True)]


def test_duplicate_changed_source(graph):
    source = processed(status="duplicate")
    source.chunks = []
    changed = processed(status="reprocessed")
    changed.record = replace(changed.record, content_hash="different")
    doc = StubDocumentEngine([source, changed])
    engine = GraphIngestionEngine(doc, graph, DeterministicRelationshipExtractor(VOCAB))
    with pytest.raises(GraphStoreError):
        engine.ingest("copy.pdf")
    assert graph.stats().node_count == 0


class MetricProvider(BaseExtractionProvider):
    name = "metric-test"
    requires_llm = False

    def _extract(self, request):
        return ExtractionResult(request, self.name, metrics=ExtractionMetrics(embedding_calls=1))


def test_model_metrics_rejected(graph):
    engine = GraphIngestionEngine(None, graph, MetricProvider())
    with pytest.raises(GraphStoreError):
        engine.ingest_processed(processed())
    assert graph.stats().node_count == 0


@pytest.mark.parametrize("settings", [{"max_chunks": 0}, {"max_mentions": True},
                                     {"namespace": " "}, {"extraction": ExtractionConfig(allow_llm=True)}])
def test_invalid_config(settings):
    with pytest.raises(GraphStoreError):
        IngestionConfig(**settings)
