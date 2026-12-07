"""Regression tests for exact graph evidence provenance."""

import sqlite3
from dataclasses import replace

import pytest

from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.graph import (
    GraphEdge,
    GraphEvidence,
    GraphNode,
    GraphPath,
    GraphTriple,
    NetworkXGraphStore,
    SQLiteGraphStore,
)
from leangraph_ai.retrieval.citations import Citation


@pytest.fixture
def evidence():
    text = "Pipeline uses Database."
    return GraphEvidence(
        citation=Citation(
            citation_id="S1",
            document_id="doc-1",
            filename="architecture.pdf",
            page_number=1,
            document_version=1,
            content_hash="synthetic-content-hash",
            chunk_id="chunk-a",
            start_char=100,
            end_char=100 + len(text),
        ),
        text=text,
    )


@pytest.fixture
def nodes():
    return (
        GraphNode.create("Pipeline", "component"),
        GraphNode.create("Database", "database"),
    )


@pytest.fixture(params=["networkx", "sqlite"])
def store(request, tmp_path):
    backend = (
        NetworkXGraphStore()
        if request.param == "networkx"
        else SQLiteGraphStore(tmp_path / "graph.sqlite3")
    )
    with backend:
        yield backend


def change_citation(evidence, **changes):
    return replace(evidence, citation=replace(evidence.citation, **changes))


def triple(nodes, predicate, evidence):
    subject, target = nodes
    return GraphTriple(
        subject=subject,
        relationship=GraphEdge.create(subject, predicate, target, evidence),
        object=target,
    )


@pytest.mark.parametrize("changes", [
    {"chunk_id": "chunk-b"},
    {"filename": "renamed.pdf"},
    {"document_id": "doc-2"},
    {"document_version": 2},
    {"content_hash": "another-hash"},
    {"page_number": 2},
    {"start_char": 101, "end_char": 124},
])
def test_source_identity_changes(evidence, changes):
    # The statement has 23 characters; both offset pairs are valid.
    other = change_citation(evidence, **changes)
    assert other.evidence_id != evidence.evidence_id


def test_display_label_is_not_identity(evidence):
    assert change_citation(evidence, citation_id="P9").evidence_id == evidence.evidence_id


@pytest.mark.parametrize("changes", [
    {"chunk_id": "chunk-b"},
    {"filename": "renamed.pdf"},
])
def test_same_edge_preserves_distinct_occurrences(store, nodes, evidence, changes):
    other = change_citation(evidence, **changes)
    first = triple(nodes, "uses", (evidence,))
    store.add_triple(first)
    result = store.add_edge(replace(first.relationship, evidence=(other,)))
    assert result.evidence == (evidence, other)
    assert store.get_edge(result.edge_id).evidence == (evidence, other)
    assert store.stats().edge_count == 1
    assert store.stats().evidence_count == 2
    assert store.evidence_bytes == 2 * len(evidence.text.encode("utf-8"))


def test_separate_edges_keep_original_provenance(store, nodes, evidence):
    other = change_citation(evidence, chunk_id="chunk-b", filename="other.pdf", citation_id="P2")
    first = triple(nodes, "uses", (evidence,))
    second = triple(nodes, "depends_on", (other,))
    store.add_triple(first)
    store.add_triple(second)
    assert store.get_edge(first.relationship.edge_id) == first.relationship
    assert store.get_edge(second.relationship.edge_id) == second.relationship
    assert store.stats().evidence_count == 2
    assert store.remove_edge(first.relationship.edge_id)
    assert store.get_edge(second.relationship.edge_id) == second.relationship
    assert store.stats().evidence_count == 1


def test_node_evidence_merge(store, nodes, evidence):
    other = change_citation(evidence, chunk_id="chunk-b")
    node = replace(nodes[0], evidence=(evidence,))
    store.add_node(node)
    result = store.add_node(replace(node, evidence=(other,)))
    assert result.evidence == (evidence, other)
    assert store.get_node(node.entity_id) == result
    assert store.stats().evidence_count == 2


def test_exact_occurrence_relabel_is_idempotent(store, nodes, evidence):
    first = triple(nodes, "uses", (evidence,))
    store.add_triple(first)
    revision = store.revision
    other = change_citation(evidence, citation_id="P9")
    result = store.add_edge(replace(first.relationship, evidence=(other,)))
    assert result.evidence == (evidence,)
    assert store.revision == revision
    assert store.stats().evidence_count == 1


def test_shared_occurrence_keeps_association_labels(store, nodes, evidence):
    other = change_citation(evidence, citation_id="P9")
    first = triple(nodes, "uses", (evidence,))
    second = triple(nodes, "depends_on", (other,))
    store.add_triple(first)
    store.add_triple(second)
    assert store.stats().evidence_count == 1
    assert store.get_edge(first.relationship.edge_id) == first.relationship
    assert store.get_edge(second.relationship.edge_id) == second.relationship


def test_path_preserves_distinct_chunk_provenance(nodes, evidence):
    other = change_citation(evidence, chunk_id="chunk-b")
    a, b = nodes
    c = GraphNode.create("Model", "model")
    first = GraphEdge.create(a, "uses", b, (evidence,))
    second = GraphEdge.create(b, "uses", c, (other,))
    path = GraphPath(nodes=(a, b, c), edges=(first, second))
    assert path.evidence == (evidence, other)


def test_sqlite_reopen_preserves_all_provenance(tmp_path, nodes, evidence):
    path = tmp_path / "graph.sqlite3"
    other = change_citation(evidence, chunk_id="chunk-b", filename="other.pdf")
    first = triple(nodes, "uses", (evidence, other))
    with SQLiteGraphStore(path) as graph:
        graph.add_triple(first)
        assert graph.verify_integrity()
    with SQLiteGraphStore(path) as graph:
        assert graph.get_edge(first.relationship.edge_id) == first.relationship
        assert graph.stats().evidence_count == 2
        assert graph.verify_integrity()


def test_legacy_database_rejected_without_data_removal(tmp_path, nodes, evidence):
    path = tmp_path / "legacy.sqlite3"
    with SQLiteGraphStore(path) as graph:
        graph.add_triple(triple(nodes, "uses", (evidence,)))
    # Simulate a legacy version marker without altering graph records.
    with sqlite3.connect(path) as db:
        db.execute("UPDATE graph_state SET schema_version = 1 WHERE id = 1")
        before = db.execute("SELECT * FROM graph_evidence").fetchall()
    with pytest.raises(GraphStoreError, match="Unsupported graph database schema version"):
        SQLiteGraphStore(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT schema_version FROM graph_state").fetchone() == (1,)
        assert db.execute("SELECT * FROM graph_evidence").fetchall() == before
        assert db.execute("SELECT COUNT(*) FROM graph_edges").fetchone() == (1,)
