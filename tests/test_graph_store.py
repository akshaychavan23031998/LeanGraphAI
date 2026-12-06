"""Tests for NetworkX knowledge graph storage."""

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
)

from leangraph_ai.retrieval.citations import Citation


def make_evidence(
    text="Pipeline uses Database.",
    start=0,
    document_id="doc-1",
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

    if evidence is None:

        evidence = (make_evidence(),)

    return GraphTriple(
        subject=source,
        relationship=GraphEdge.create(
            source,
            predicate,
            target,
            evidence,
        ),
        object=target,
    )


@pytest.fixture
def store():

    with NetworkXGraphStore() as graph:

        yield graph


@pytest.fixture
def nodes():

    source = GraphNode.create(
        "Pipeline",
        "component",
        aliases=("RAG",),
    )

    target = GraphNode.create(
        "Database",
        "database",
    )

    return source, target


@pytest.fixture
def triple(nodes):

    return make_triple(*nodes)


def test_backend_interface(store):

    assert isinstance(
        store,
        BaseGraphStore,
    )


def test_empty_graph(store):

    stats = store.stats()

    assert stats.node_count == 0
    assert stats.edge_count == 0
    assert stats.evidence_count == 0
    assert stats.corpus_version == 0

    assert store.revision == 0
    assert store.evidence_bytes == 0


def test_add_node(store, nodes):

    source, _ = nodes

    stored = store.add_node(source)

    assert stored == source

    assert store.get_node(
        source.entity_id
    ) == source

    assert store.stats().node_count == 1

    assert store.revision == 1


def test_missing_node(store):

    assert store.get_node(
        "missing"
    ) is None


def test_missing_edge(store):

    assert store.get_edge(
        "missing"
    ) is None


def test_duplicate_node_is_idempotent(store, nodes):

    source, _ = nodes

    store.add_node(source)

    revision = store.revision

    store.add_node(source)

    assert store.stats().node_count == 1

    assert store.revision == revision


def test_merge_node_aliases(store, nodes):

    source, _ = nodes

    store.add_node(source)

    updated = replace(
        source,
        aliases=("rag", "Retrieval Pipeline"),
    )

    result = store.add_node(updated)

    assert result.aliases == (
        "RAG",
        "Retrieval Pipeline",
    )

    assert store.find_nodes(
        "retrieval pipeline"
    ) == [result]


def test_merge_node_evidence(store, nodes):

    source, _ = nodes

    first = make_evidence(
        "Pipeline is a component.",
        start=10,
    )

    second = make_evidence(
        "Pipeline is used for retrieval.",
        start=100,
    )

    store.add_node(
        replace(
            source,
            evidence=(first,),
        )
    )

    result = store.add_node(
        replace(
            source,
            evidence=(first, second),
        )
    )

    assert result.evidence == (
        first,
        second,
    )

    assert store.stats().evidence_count == 2


def test_conflicting_node_identity(store, nodes):

    source, _ = nodes

    store.add_node(source)

    conflict = replace(
        source,
        name="Different Entity",
    )

    with pytest.raises(GraphStoreError):

        store.add_node(conflict)

    assert store.get_node(
        source.entity_id
    ) == source


def test_conflicting_description(store, nodes):

    source, _ = nodes

    first = replace(
        source,
        description="First description",
    )

    store.add_node(first)

    with pytest.raises(GraphStoreError):

        store.add_node(
            replace(
                source,
                description="Second description",
            )
        )

    assert store.get_node(
        source.entity_id
    ) == first


def test_find_normalized_name(store, nodes):

    source, _ = nodes

    store.add_node(source)

    assert store.find_nodes(
        "  PIPELINE  "
    ) == [source]


def test_find_alias(store, nodes):

    source, _ = nodes

    store.add_node(source)

    assert store.find_nodes(
        "rag"
    ) == [source]


def test_find_missing_name(store):

    assert store.find_nodes(
        "Missing entity"
    ) == []


def test_find_entity_type(store):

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

    assert len(
        store.find_nodes("Atlas")
    ) == 2

    assert store.find_nodes(
        "Atlas",
        entity_type="project",
    ) == [first]


def test_find_namespace_isolation(store):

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


def test_ambiguous_alias_returns_all_matches(store):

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

    assert {
        node.entity_id
        for node in store.find_nodes("RP")
    } == {
        first.entity_id,
        second.entity_id,
    }


def test_add_edge(store, nodes, triple):

    source, target = nodes

    store.add_node(source)

    store.add_node(target)

    edge = store.add_edge(
        triple.relationship
    )

    assert store.get_edge(
        edge.edge_id
    ) == edge

    assert store.stats().edge_count == 1


def test_missing_edge_endpoints(store, triple):

    with pytest.raises(GraphStoreError):

        store.add_edge(
            triple.relationship
        )

    assert store.stats().node_count == 0

    assert store.stats().edge_count == 0


def test_add_triple(store, triple):

    result = store.add_triple(triple)

    assert result == triple

    stats = store.stats()

    assert stats.node_count == 2

    assert stats.edge_count == 1

    assert stats.evidence_count == 1

    assert store.revision == 1


def test_duplicate_triple_is_idempotent(store, triple):

    store.add_triple(triple)

    revision = store.revision

    byte_count = store.evidence_bytes

    store.add_triple(triple)

    assert store.stats().node_count == 2

    assert store.stats().edge_count == 1

    assert store.revision == revision

    assert store.evidence_bytes == byte_count


def test_edge_evidence_merge(store, nodes, triple):

    store.add_triple(triple)

    source, target = nodes

    second = make_evidence(
        "Pipeline also uses Database.",
        start=100,
        document_id="doc-2",
    )

    merged = store.add_edge(
        GraphEdge.create(
            source,
            "uses",
            target,
            (second,),
        )
    )

    assert len(merged.evidence) == 2

    assert store.stats().edge_count == 1

    assert store.stats().evidence_count == 2


def test_evidence_label_does_not_duplicate(
    store,
    triple,
):

    store.add_triple(triple)

    original = triple.relationship.evidence[0]

    relabeled = replace(
        original,
        citation=replace(
            original.citation,
            citation_id="P7",
        ),
    )

    revision = store.revision

    store.add_edge(
        replace(
            triple.relationship,
            evidence=(relabeled,),
        )
    )

    assert store.stats().evidence_count == 1

    assert store.revision == revision


def test_confidence_merge(store, triple):

    store.add_triple(
        replace(
            triple,
            relationship=replace(
                triple.relationship,
                confidence=0.5,
            ),
        )
    )

    result = store.add_edge(
        replace(
            triple.relationship,
            confidence=0.8,
        )
    )

    assert result.confidence == 0.8


def test_multiple_predicates(store, nodes):

    source, target = nodes

    store.add_triple(
        make_triple(
            source,
            target,
            "uses",
        )
    )

    store.add_triple(
        make_triple(
            source,
            target,
            "depends on",
        )
    )

    assert store.stats().edge_count == 2

    assert len(
        store.outgoing_edges(
            source.entity_id
        )
    ) == 2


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

    assert store.incoming_edges(
        source.entity_id
    ) == []


def test_predicate_filter(store, nodes, triple):

    source, target = nodes

    store.add_triple(triple)

    store.add_triple(
        make_triple(
            source,
            target,
            "depends on",
        )
    )

    assert store.outgoing_edges(
        source.entity_id,
        "USES",
    ) == [triple.relationship]

    result = store.incoming_edges(
        target.entity_id,
        "Depends On",
    )

    assert len(result) == 1

    assert result[0].predicate == "depends_on"


def test_missing_entity_relationships(store):

    assert store.incoming_edges(
        "missing"
    ) == []

    assert store.outgoing_edges(
        "missing"
    ) == []


def test_invalid_edge_identity(store, triple):

    store.add_triple(triple)

    with pytest.raises(GraphStoreError):

        store.add_edge(
            replace(
                triple.relationship,
                edge_id="fake-edge-id",
            )
        )

    assert store.stats().edge_count == 1


def test_cross_namespace_edge_rejected(store, nodes):

    source, _ = nodes

    target = GraphNode.create(
        "Other Database",
        "database",
        namespace="another-project",
    )

    store.add_node(source)

    store.add_node(target)

    edge = GraphEdge(
        edge_id="invalid-edge",
        source_id=source.entity_id,
        target_id=target.entity_id,
        predicate="uses",
        namespace=source.namespace,
        evidence=(make_evidence(),),
    )

    with pytest.raises(GraphStoreError):

        store.add_edge(edge)

    assert store.stats().edge_count == 0


def test_remove_edge(store, triple):

    store.add_triple(triple)

    edge_id = triple.relationship.edge_id

    assert store.remove_edge(edge_id)

    assert store.get_edge(edge_id) is None

    assert store.stats().edge_count == 0

    assert store.stats().node_count == 2

    assert store.evidence_bytes == 0


def test_remove_missing_edge(store):

    assert not store.remove_edge(
        "missing"
    )

    assert store.revision == 0


def test_remove_node_cascades_edges(
    store,
    nodes,
    triple,
):

    source, target = nodes

    store.add_triple(triple)

    assert store.remove_node(
        source.entity_id
    )

    assert store.get_node(
        source.entity_id
    ) is None

    assert store.get_edge(
        triple.relationship.edge_id
    ) is None

    assert store.find_nodes("RAG") == []

    assert store.incoming_edges(
        target.entity_id
    ) == []

    assert store.stats().node_count == 1

    assert store.stats().edge_count == 0

    assert store.evidence_bytes == 0


def test_remove_missing_node(store):

    assert not store.remove_node(
        "missing"
    )

    assert store.revision == 0


def test_self_loop(store, nodes):

    source, _ = nodes

    triple = make_triple(
        source,
        source,
        "references",
    )

    store.add_triple(triple)

    assert store.stats().node_count == 1

    assert store.stats().edge_count == 1

    assert store.remove_node(
        source.entity_id
    )

    assert store.stats().edge_count == 0

    assert store.evidence_bytes == 0


@pytest.mark.parametrize(
    "settings",
    [
        {"max_nodes": 0},
        {"max_edges": -1},
        {"max_aliases_per_node": True},
        {"max_evidence_per_record": 0},
        {"max_total_evidence_bytes": 0},
        {"max_description_characters": 0},
    ],
)
def test_invalid_configuration(settings):

    with pytest.raises(GraphStoreError):

        NetworkXGraphStore(
            GraphConfig(**settings)
        )


def test_node_capacity_atomic(triple):

    with NetworkXGraphStore(
        GraphConfig(max_nodes=1)
    ) as store:

        with pytest.raises(GraphStoreError):

            store.add_triple(triple)

        assert store.stats().node_count == 0

        assert store.stats().edge_count == 0

        assert store.revision == 0


def test_edge_capacity_atomic(nodes, triple):

    with NetworkXGraphStore(
        GraphConfig(max_edges=1)
    ) as store:

        store.add_triple(triple)

        source, _ = nodes

        new_target = GraphNode.create(
            "Embedding Model",
            "model",
        )

        second = make_triple(
            source,
            new_target,
        )

        revision = store.revision

        with pytest.raises(GraphStoreError):

            store.add_triple(second)

        assert store.get_node(
            new_target.entity_id
        ) is None

        assert store.stats().node_count == 2

        assert store.stats().edge_count == 1

        assert store.revision == revision


def test_alias_capacity(nodes):

    source, _ = nodes

    with NetworkXGraphStore(
        GraphConfig(
            max_aliases_per_node=1
        )
    ) as store:

        store.add_node(source)

        with pytest.raises(GraphStoreError):

            store.add_node(
                replace(
                    source,
                    aliases=("Another alias",),
                )
            )

        assert store.get_node(
            source.entity_id
        ) == source


def test_description_capacity(nodes):

    source, _ = nodes

    with NetworkXGraphStore(
        GraphConfig(
            max_description_characters=5
        )
    ) as store:

        with pytest.raises(GraphStoreError):

            store.add_node(
                replace(
                    source,
                    description="Too long",
                )
            )

        assert store.stats().node_count == 0


def test_evidence_record_capacity(triple):

    with NetworkXGraphStore(
        GraphConfig(
            max_evidence_per_record=1
        )
    ) as store:

        store.add_triple(triple)

        second = replace(
            triple.relationship,
            evidence=(
                make_evidence(
                    "Another source.",
                    document_id="doc-2",
                ),
            ),
        )

        with pytest.raises(GraphStoreError):

            store.add_edge(second)

        assert store.stats().evidence_count == 1

        assert store.get_edge(
            triple.relationship.edge_id
        ) == triple.relationship


def test_total_evidence_bytes(triple):

    with NetworkXGraphStore(
        GraphConfig(
            max_total_evidence_bytes=1
        )
    ) as store:

        with pytest.raises(GraphStoreError):

            store.add_triple(triple)

        assert store.stats().node_count == 0

        assert store.stats().edge_count == 0

        assert store.evidence_bytes == 0


def test_evidence_capacity_released(triple):

    byte_count = len(
        triple.relationship.evidence[0]
        .text.encode("utf-8")
    )

    with NetworkXGraphStore(
        GraphConfig(
            max_total_evidence_bytes=byte_count
        )
    ) as store:

        store.add_triple(triple)

        assert store.evidence_bytes == byte_count

        store.remove_edge(
            triple.relationship.edge_id
        )

        assert store.evidence_bytes == 0

        store.add_edge(
            triple.relationship
        )

        assert store.evidence_bytes == byte_count


def test_atomic_rollback_on_backend_error(
    store,
    triple,
    monkeypatch,
):

    original_put = store._put_edge

    def failing_put(edge):

        original_put(edge)

        raise RuntimeError(
            "Simulated backend failure"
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

    assert store.find_nodes(
        "Pipeline"
    ) == []

    assert store.get_edge(
        triple.relationship.edge_id
    ) is None

    assert store.revision == 0

    assert store.evidence_bytes == 0


def test_rollback_restores_existing_node(
    store,
    nodes,
    triple,
    monkeypatch,
):

    source, target = nodes

    store.add_node(source)

    updated = replace(
        source,
        aliases=("New alias",),
    )

    changed_triple = make_triple(
        updated,
        target,
    )

    original_put = store._put_edge

    def failing_put(edge):

        original_put(edge)

        raise RuntimeError(
            "Simulated backend failure"
        )

    monkeypatch.setattr(
        store,
        "_put_edge",
        failing_put,
    )

    revision = store.revision

    with pytest.raises(RuntimeError):

        store.add_triple(
            changed_triple
        )

    assert store.get_node(
        source.entity_id
    ) == source

    assert store.get_node(
        target.entity_id
    ) is None

    assert store.find_nodes(
        "New alias"
    ) == []

    assert store.find_nodes(
        "RAG"
    ) == [source]

    assert store.revision == revision


def test_unique_evidence_statistics(
    store,
    nodes,
    triple,
):

    source, target = nodes

    store.add_triple(triple)

    store.add_triple(
        make_triple(
            source,
            target,
            "depends on",
            triple.relationship.evidence,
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


def test_concurrent_duplicate_insertion(
    store,
    triple,
):

    with ThreadPoolExecutor(
        max_workers=4
    ) as executor:

        list(
            executor.map(
                store.add_triple,
                [triple] * 20,
            )
        )

    assert store.stats().node_count == 2

    assert store.stats().edge_count == 1

    assert store.revision == 1


def test_concurrent_evidence_merge(
    store,
    nodes,
):

    source, target = nodes

    triples = [
        make_triple(
            source,
            target,
            evidence=(
                make_evidence(
                    document_id=f"doc-{index}",
                ),
            ),
        )
        for index in range(20)
    ]

    with ThreadPoolExecutor(
        max_workers=4
    ) as executor:

        list(
            executor.map(
                store.add_triple,
                triples,
            )
        )

    assert store.stats().node_count == 2

    assert store.stats().edge_count == 1

    assert store.stats().evidence_count == 20


def test_close_is_idempotent():

    store = NetworkXGraphStore()

    store.close()

    store.close()

    with pytest.raises(GraphStoreError):

        store.stats()


def test_context_manager_closes_store():

    with NetworkXGraphStore() as store:

        assert store.stats().node_count == 0

    with pytest.raises(GraphStoreError):

        store.stats()


def test_closed_store_rejects_mutation(nodes):

    store = NetworkXGraphStore()

    store.close()

    with pytest.raises(GraphStoreError):

        store.add_node(nodes[0])