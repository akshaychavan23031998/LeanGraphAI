"""Tests for persistent SQLite knowledge graph storage."""

import sqlite3

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from leangraph_ai.config import GraphConfig
from leangraph_ai.exceptions import GraphStoreError

from leangraph_ai.graph import (
    BaseGraphStore,
    GraphEdge,
    GraphEvidence,
    GraphNode,
    GraphTriple,
    NetworkXGraphStore,
    SQLiteGraphStore,
)

from leangraph_ai.graph.serialization import (
    deserialize_edge,
    deserialize_evidence,
    deserialize_node,
    serialize_edge,
    serialize_evidence,
    serialize_node,
)

from leangraph_ai.retrieval.citations import Citation


def make_evidence(
    text="Pipeline uses Database.",
    document_id="doc-1",
    start=0,
    version=1,
):

    return GraphEvidence(
        citation=Citation(
            citation_id="S1",
            document_id=document_id,
            filename=f"{document_id}.pdf",
            page_number=1,
            document_version=version,
            content_hash=f"{document_id}-hash-{version}",
            chunk_id=f"chunk-{start}",
            start_char=start,
            end_char=start + len(text),
        ),
        text=text,
    )


def make_triple(
    source,
    target,
    predicate="uses",
    evidence=None,
):

    return GraphTriple(
        subject=source,
        relationship=GraphEdge.create(
            source,
            predicate,
            target,
            evidence=(
                (make_evidence(),)
                if evidence is None
                else evidence
            ),
        ),
        object=target,
    )


@pytest.fixture
def database_path(tmp_path):

    return tmp_path / "graph.sqlite3"


@pytest.fixture
def store(database_path):

    with SQLiteGraphStore(database_path) as graph:

        yield graph


@pytest.fixture
def nodes():

    return (
        GraphNode.create(
            "Pipeline",
            "component",
            aliases=("RAG",),
        ),
        GraphNode.create(
            "Database",
            "database",
        ),
    )


@pytest.fixture
def triple(nodes):

    return make_triple(*nodes)


def test_backend_interface(store):

    assert isinstance(store, BaseGraphStore)


def test_empty_graph(store):

    stats = store.stats()

    assert stats.node_count == 0
    assert stats.edge_count == 0
    assert stats.evidence_count == 0
    assert stats.corpus_version == 0
    assert store.revision == 0
    assert store.evidence_bytes == 0


def test_database_created(database_path):

    with SQLiteGraphStore(database_path):

        assert database_path.is_file()


def test_wal_mode(database_path, store):

    with sqlite3.connect(database_path) as db:

        mode = db.execute(
            "PRAGMA journal_mode"
        ).fetchone()[0]

        assert mode.lower() == "wal"


def test_node_serialization(nodes):

    node = replace(
        nodes[0],
        evidence=(make_evidence(),),
    )

    restored = deserialize_node(
        serialize_node(node),
        node.evidence,
    )

    assert restored == node


def test_edge_serialization(triple):

    edge = triple.relationship

    restored = deserialize_edge(
        serialize_edge(edge),
        edge.evidence,
    )

    assert restored == edge


def test_evidence_serialization():

    evidence = make_evidence(
        "Original source text."
    )

    assert deserialize_evidence(
        serialize_evidence(evidence)
    ) == evidence


def test_unicode_evidence_serialization():

    evidence = make_evidence(
        "डेटाबेस — 数据库 — café"
    )

    assert deserialize_evidence(
        serialize_evidence(evidence)
    ) == evidence


def test_invalid_serialization():

    with pytest.raises(GraphStoreError):

        deserialize_node("not JSON")


def test_add_node(store, nodes):

    node = nodes[0]

    assert store.add_node(node) == node

    assert store.get_node(
        node.entity_id
    ) == node

    assert store.stats().node_count == 1

    assert store.revision == 1


def test_add_triple(store, triple):

    assert store.add_triple(triple) == triple

    assert store.stats().node_count == 2
    assert store.stats().edge_count == 1
    assert store.stats().evidence_count == 1

    assert store.revision == 1


def test_get_missing_records(store):

    assert store.get_node("missing") is None

    assert store.get_edge("missing") is None


def test_add_standalone_edge(store, nodes, triple):

    store.add_node(nodes[0])
    store.add_node(nodes[1])

    edge = store.add_edge(
        triple.relationship
    )

    assert store.get_edge(edge.edge_id) == edge

    assert store.stats().edge_count == 1


def test_missing_endpoints(store, triple):

    with pytest.raises(GraphStoreError):

        store.add_edge(
            triple.relationship
        )

    assert store.stats().node_count == 0
    assert store.stats().edge_count == 0


def test_duplicate_triple(store, triple):

    store.add_triple(triple)

    previous_revision = store.revision

    previous_bytes = store.evidence_bytes

    store.add_triple(triple)

    assert store.revision == previous_revision

    assert store.evidence_bytes == previous_bytes

    assert store.stats().edge_count == 1


def test_alias_merge(store, nodes):

    node = nodes[0]

    store.add_node(node)

    merged = store.add_node(
        replace(
            node,
            aliases=("rag", "Retrieval Pipeline"),
        )
    )

    assert merged.aliases == (
        "RAG",
        "Retrieval Pipeline",
    )

    assert store.find_nodes(
        "retrieval pipeline"
    ) == [merged]


def test_node_evidence_merge(store, nodes):

    first = make_evidence(
        "First source.",
        document_id="doc-1",
    )

    second = make_evidence(
        "Second source.",
        document_id="doc-2",
    )

    node = nodes[0]

    store.add_node(
        replace(node, evidence=(first,))
    )

    merged = store.add_node(
        replace(node, evidence=(second,))
    )

    assert merged.evidence == (first, second)

    assert store.stats().evidence_count == 2


def test_edge_evidence_merge(store, triple):

    store.add_triple(triple)

    second = make_evidence(
        "Second supporting statement.",
        document_id="doc-2",
    )

    merged = store.add_edge(
        replace(
            triple.relationship,
            evidence=(second,),
        )
    )

    assert len(merged.evidence) == 2

    assert store.stats().edge_count == 1

    assert store.stats().evidence_count == 2


def test_confidence_merge(store, triple):

    original = replace(
        triple.relationship,
        confidence=0.4,
    )

    store.add_triple(
        replace(
            triple,
            relationship=original,
        )
    )

    merged = store.add_edge(
        replace(original, confidence=0.9)
    )

    assert merged.confidence == 0.9


def test_conflicting_identity(store, nodes):

    node = nodes[0]

    store.add_node(node)

    with pytest.raises(GraphStoreError):

        store.add_node(
            replace(
                node,
                name="Different Entity",
            )
        )

    assert store.get_node(node.entity_id) == node


def test_normalized_lookup(store, nodes):

    store.add_node(nodes[0])

    assert store.find_nodes(
        "  PIPELINE "
    ) == [nodes[0]]


def test_alias_lookup(store, nodes):

    store.add_node(nodes[0])

    assert store.find_nodes("rag") == [nodes[0]]


def test_namespace_isolation(store):

    first = GraphNode.create(
        "Alice Smith",
        "person",
        namespace="project-a",
    )

    second = GraphNode.create(
        "Alice Smith",
        "person",
        namespace="project-b",
    )

    store.add_node(first)
    store.add_node(second)

    assert store.find_nodes(
        "Alice Smith",
        namespace="project-a",
    ) == [first]

    assert store.find_nodes(
        "Alice Smith",
        namespace="project-b",
    ) == [second]


def test_entity_type_filter(store):

    first = GraphNode.create(
        "Atlas",
        "project",
    )

    second = GraphNode.create(
        "Atlas",
        "organization",
    )

    store.add_node(first)
    store.add_node(second)

    assert store.find_nodes(
        "Atlas",
        entity_type="project",
    ) == [first]


def test_ambiguous_alias(store):

    first = GraphNode.create(
        "Retrieval Pipeline",
        "component",
        aliases=("RP",),
    )

    second = GraphNode.create(
        "Reporting Platform",
        "component",
        aliases=("RP",),
    )

    store.add_node(first)
    store.add_node(second)

    assert len(store.find_nodes("RP")) == 2


def test_edge_direction(store, nodes, triple):

    source, target = nodes

    store.add_triple(triple)

    assert store.outgoing_edges(
        source.entity_id
    ) == [triple.relationship]

    assert store.incoming_edges(
        target.entity_id
    ) == [triple.relationship]

    assert store.outgoing_edges(
        target.entity_id
    ) == []


def test_multiple_predicates(store, nodes):

    store.add_triple(
        make_triple(*nodes, predicate="uses")
    )

    store.add_triple(
        make_triple(*nodes, predicate="depends on")
    )

    assert store.stats().edge_count == 2


def test_predicate_filter(store, nodes, triple):

    store.add_triple(triple)

    store.add_triple(
        make_triple(
            *nodes,
            predicate="depends on",
        )
    )

    assert store.outgoing_edges(
        nodes[0].entity_id,
        "USES",
    ) == [triple.relationship]


def test_evidence_deduplication(
    store,
    nodes,
    triple,
):

    store.add_triple(triple)

    store.add_triple(
        make_triple(
            *nodes,
            predicate="depends on",
            evidence=triple.relationship.evidence,
        )
    )

    assert store.stats().edge_count == 2

    assert store.stats().evidence_count == 1

    assert store.evidence_bytes == (
        2 * len(
            triple.relationship.evidence[0]
            .text.encode("utf-8")
        )
    )


def test_citation_labels_preserved(store, nodes):

    original = make_evidence()

    relabeled = replace(
        original,
        citation=replace(
            original.citation,
            citation_id="P7",
        ),
    )

    first = make_triple(
        *nodes,
        predicate="uses",
        evidence=(original,),
    )

    second = make_triple(
        *nodes,
        predicate="depends on",
        evidence=(relabeled,),
    )

    store.add_triple(first)
    store.add_triple(second)

    assert store.stats().evidence_count == 1

    assert store.get_edge(
        first.relationship.edge_id
    ) == first.relationship

    assert store.get_edge(
        second.relationship.edge_id
    ) == second.relationship


def test_remove_edge(store, triple):

    store.add_triple(triple)

    assert store.remove_edge(
        triple.relationship.edge_id
    )

    assert store.stats().node_count == 2

    assert store.stats().edge_count == 0

    assert store.stats().evidence_count == 0

    assert store.evidence_bytes == 0


def test_remove_node_cascades(store, nodes, triple):

    store.add_triple(triple)

    assert store.remove_node(
        nodes[0].entity_id
    )

    assert store.stats().node_count == 1

    assert store.stats().edge_count == 0

    assert store.stats().evidence_count == 0

    assert store.find_nodes("RAG") == []

    assert store.verify_integrity()


def test_shared_evidence_survives_deletion(
    store,
    nodes,
    triple,
):

    store.add_triple(triple)

    second = make_triple(
        *nodes,
        predicate="depends_on",
        evidence=triple.relationship.evidence,
    )

    store.add_triple(second)

    store.remove_edge(
        triple.relationship.edge_id
    )

    assert store.stats().evidence_count == 1

    assert store.get_edge(
        second.relationship.edge_id
    ) == second.relationship


def test_remove_missing_records(store):

    assert not store.remove_node("missing")

    assert not store.remove_edge("missing")

    assert store.revision == 0


def test_self_loop_deletion(store, nodes):

    node = nodes[0]

    triple = make_triple(
        node,
        node,
        predicate="references",
    )

    store.add_triple(triple)

    store.remove_node(node.entity_id)

    assert store.stats().node_count == 0

    assert store.stats().edge_count == 0

    assert store.evidence_bytes == 0


def test_node_capacity_atomic(database_path, triple):

    with SQLiteGraphStore(
        database_path,
        GraphConfig(max_nodes=1),
    ) as store:

        with pytest.raises(GraphStoreError):

            store.add_triple(triple)

        assert store.stats().node_count == 0

        assert store.stats().edge_count == 0

        assert store.revision == 0


def test_edge_capacity_atomic(
    database_path,
    triple,
    nodes,
):

    with SQLiteGraphStore(
        database_path,
        GraphConfig(max_edges=1),
    ) as store:

        store.add_triple(triple)

        third = GraphNode.create(
            "Model",
            "model",
        )

        with pytest.raises(GraphStoreError):

            store.add_triple(
                make_triple(nodes[0], third)
            )

        assert store.get_node(
            third.entity_id
        ) is None

        assert store.stats().edge_count == 1


def test_evidence_byte_capacity(
    database_path,
    triple,
):

    with SQLiteGraphStore(
        database_path,
        GraphConfig(max_total_evidence_bytes=1),
    ) as store:

        with pytest.raises(GraphStoreError):

            store.add_triple(triple)

        assert store.stats().node_count == 0

        assert store.evidence_bytes == 0


def test_evidence_record_capacity(
    database_path,
    triple,
):

    with SQLiteGraphStore(
        database_path,
        GraphConfig(max_evidence_per_record=1),
    ) as store:

        store.add_triple(triple)

        second = make_evidence(
            document_id="doc-2"
        )

        with pytest.raises(GraphStoreError):

            store.add_edge(
                replace(
                    triple.relationship,
                    evidence=(second,),
                )
            )

        assert store.stats().evidence_count == 1


def test_transaction_rollback(
    store,
    triple,
    monkeypatch,
):

    original = store._put_edge

    def failing_put(db, edge):

        original(db, edge)

        raise RuntimeError(
            "Simulated database failure"
        )

    monkeypatch.setattr(
        store,
        "_put_edge",
        failing_put,
    )

    with pytest.raises(RuntimeError):

        store.add_triple(triple)

    assert store.stats().node_count == 0

    assert store.stats().edge_count == 0

    assert store.stats().evidence_count == 0

    assert store.revision == 0

    assert store.verify_integrity()


def test_persistence_after_reopen(
    database_path,
    triple,
):

    with SQLiteGraphStore(database_path) as first:

        first.add_triple(triple)

        revision = first.revision

        byte_count = first.evidence_bytes

    with SQLiteGraphStore(database_path) as second:

        assert second.get_node(
            triple.subject.entity_id
        ) == triple.subject

        assert second.get_edge(
            triple.relationship.edge_id
        ) == triple.relationship

        assert second.find_nodes(
            "RAG"
        ) == [triple.subject]

        assert second.revision == revision

        assert second.evidence_bytes == byte_count

        assert second.verify_integrity()


def test_delete_persists(
    database_path,
    triple,
):

    with SQLiteGraphStore(database_path) as first:

        first.add_triple(triple)

        first.remove_node(
            triple.subject.entity_id
        )

    with SQLiteGraphStore(database_path) as second:

        assert second.stats().node_count == 1

        assert second.stats().edge_count == 0

        assert second.stats().evidence_count == 0


def test_persisted_capacity(
    database_path,
    triple,
):

    config = GraphConfig(max_nodes=2)

    with SQLiteGraphStore(
        database_path,
        config,
    ) as first:

        first.add_triple(triple)

    with SQLiteGraphStore(
        database_path,
        config,
    ) as second:

        with pytest.raises(GraphStoreError):

            second.add_node(
                GraphNode.create("Model", "model")
            )


def test_multiple_connections(
    database_path,
    triple,
):

    with SQLiteGraphStore(database_path) as first:

        with SQLiteGraphStore(database_path) as second:

            first.add_triple(triple)

            assert second.stats().edge_count == 1

            second.remove_edge(
                triple.relationship.edge_id
            )

            assert first.stats().edge_count == 0


def test_concurrent_duplicate_insertion(
    store,
    triple,
):

    with ThreadPoolExecutor(max_workers=4) as pool:

        list(
            pool.map(
                store.add_triple,
                [triple] * 20,
            )
        )

    assert store.stats().node_count == 2

    assert store.stats().edge_count == 1

    assert store.revision == 1

    assert store.verify_integrity()


def test_concurrent_separate_connections(
    database_path,
    nodes,
):

    def insert(index):

        with SQLiteGraphStore(database_path) as graph:

            graph.add_triple(
                make_triple(
                    *nodes,
                    evidence=(
                        make_evidence(
                            document_id=f"doc-{index}",
                        ),
                    ),
                )
            )

    with ThreadPoolExecutor(max_workers=4) as pool:

        list(pool.map(insert, range(12)))

    with SQLiteGraphStore(database_path) as graph:

        assert graph.stats().node_count == 2

        assert graph.stats().edge_count == 1

        assert graph.stats().evidence_count == 12

        assert graph.verify_integrity()


def test_unknown_schema_version(database_path):

    with SQLiteGraphStore(database_path):
        pass

    with sqlite3.connect(database_path) as db:

        db.execute(
            """
            UPDATE graph_state
            SET schema_version = 999
            WHERE id = 1
            """
        )

    with pytest.raises(GraphStoreError):

        SQLiteGraphStore(database_path)


def test_backend_parity(
    database_path,
    nodes,
    triple,
):

    with NetworkXGraphStore() as memory:

        with SQLiteGraphStore(database_path) as disk:

            for graph in (memory, disk):

                graph.add_triple(triple)

                graph.add_triple(
                    make_triple(
                        *nodes,
                        predicate="depends on",
                    )
                )

            assert memory.stats() == disk.stats()

            assert memory.revision == disk.revision

            assert (
                memory.evidence_bytes
                == disk.evidence_bytes
            )

            assert memory.find_nodes(
                "RAG"
            ) == disk.find_nodes("RAG")

            assert memory.outgoing_edges(
                nodes[0].entity_id
            ) == disk.outgoing_edges(
                nodes[0].entity_id
            )

            for graph in (memory, disk):

                graph.remove_node(
                    nodes[0].entity_id
                )

            assert memory.stats() == disk.stats()

            assert disk.verify_integrity()


def test_integrity_check(store, triple):

    store.add_triple(triple)

    assert store.verify_integrity()


def test_integrity_detects_invalid_accounting(
    database_path,
    triple,
):

    with SQLiteGraphStore(database_path) as store:

        store.add_triple(triple)

        with sqlite3.connect(database_path) as db:

            db.execute(
                """
                UPDATE graph_state
                SET node_count = 999
                WHERE id = 1
                """
            )

        assert not store.verify_integrity()


def test_close_idempotent(database_path):

    store = SQLiteGraphStore(database_path)

    store.close()
    store.close()

    with pytest.raises(GraphStoreError):

        store.stats()


def test_context_manager(database_path):

    with SQLiteGraphStore(database_path) as store:

        assert store.stats().node_count == 0

    with pytest.raises(GraphStoreError):

        store.stats()