"""Tests for knowledge graph foundation schemas."""

from dataclasses import replace

import pytest

from leangraph_ai.exceptions import GraphStoreError

from leangraph_ai.graph import (
    BaseGraphStore,
    GraphEdge,
    GraphEvidence,
    GraphNode,
    GraphPath,
    GraphStats,
    GraphTriple,
    normalize_name,
    stable_id,
)

from leangraph_ai.retrieval.citations import Citation


def make_evidence(
    text="The pipeline uses the vector database.",
    start_char=100,
    version=1,
):

    return GraphEvidence(
        citation=Citation(
            citation_id="S1",
            document_id="doc-1",
            filename="architecture.pdf",
            page_number=1,
            document_version=version,
            content_hash="test-content-hash",
            chunk_id="chunk-1",
            start_char=start_char,
            end_char=start_char + len(text),
        ),
        text=text,
    )


@pytest.fixture
def nodes():

    source = GraphNode.create(
        name="RAG Pipeline",
        entity_type="component",
        namespace="project-atlas",
    )

    target = GraphNode.create(
        name="Vector Database",
        entity_type="database",
        namespace="project-atlas",
    )

    return source, target


@pytest.fixture
def edge(nodes):

    source, target = nodes

    return GraphEdge.create(
        source=source,
        predicate="uses",
        target=target,
        evidence=(make_evidence(),),
    )


def test_normalize_name():

    assert normalize_name(
        "  Vector   Database "
    ) == "vector database"


def test_stable_identifier():

    assert stable_id(
        "node", "alpha", "beta"
    ) == stable_id(
        "node", "alpha", "beta"
    )


def test_identifier_boundaries():

    assert stable_id(
        "node", "ab", "c"
    ) != stable_id(
        "node", "a", "bc"
    )


def test_node_creation(nodes):

    source, target = nodes

    assert source.name == "RAG Pipeline"

    assert source.entity_type == "component"

    assert target.entity_type == "database"

    assert source.entity_id != target.entity_id


def test_node_identifier_is_deterministic():

    first = GraphNode.create(
        "Alice Smith",
        "person",
    )

    second = GraphNode.create(
        "ALICE  SMITH",
        "person",
    )

    assert first.entity_id == second.entity_id


def test_namespace_isolation():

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

    assert first.entity_id != second.entity_id


def test_entity_type_isolation():

    first = GraphNode.create(
        "Atlas",
        "project",
    )

    second = GraphNode.create(
        "Atlas",
        "organization",
    )

    assert first.entity_id != second.entity_id


def test_explicit_identity_disambiguation():

    first = GraphNode.create(
        "Alice Smith",
        "person",
        identity_key="person-1",
    )

    second = GraphNode.create(
        "Alice Smith",
        "person",
        identity_key="person-2",
    )

    assert first.entity_id != second.entity_id


def test_node_aliases():

    node = GraphNode.create(
        "Retrieval Augmented Generation",
        "concept",
        aliases=("RAG",),
    )

    assert node.aliases == ("RAG",)


def test_empty_entity_name():

    with pytest.raises(GraphStoreError):

        GraphNode.create(
            " ",
            "person",
        )


def test_invalid_entity_type():

    with pytest.raises(GraphStoreError):

        GraphNode.create(
            "Alice Smith",
            "invalid-type",
        )


def test_evidence_creation():

    evidence = make_evidence()

    assert evidence.citation.page_number == 1

    assert evidence.citation.document_version == 1

    assert evidence.evidence_id.startswith(
        "evidence_"
    )


def test_evidence_identifier_ignores_display_label():

    first = make_evidence()

    second = replace(
        first,
        citation=replace(
            first.citation,
            citation_id="P5",
        ),
    )

    assert first.evidence_id == second.evidence_id


def test_evidence_version_changes_identity():

    first = make_evidence(version=1)

    second = make_evidence(version=2)

    assert first.evidence_id != second.evidence_id


def test_invalid_evidence_offsets():

    evidence = make_evidence()

    with pytest.raises(GraphStoreError):

        replace(
            evidence,
            citation=replace(
                evidence.citation,
                end_char=9999,
            ),
        )


def test_invalid_evidence_page():

    evidence = make_evidence()

    with pytest.raises(GraphStoreError):

        replace(
            evidence,
            citation=replace(
                evidence.citation,
                page_number=0,
            ),
        )


def test_invalid_evidence_version():

    evidence = make_evidence()

    with pytest.raises(GraphStoreError):

        replace(
            evidence,
            citation=replace(
                evidence.citation,
                document_version=0,
            ),
        )


def test_edge_creation(nodes, edge):

    source, target = nodes

    assert edge.source_id == source.entity_id

    assert edge.target_id == target.entity_id

    assert edge.predicate == "uses"

    assert len(edge.evidence) == 1


def test_edge_identifier_is_deterministic(nodes):

    source, target = nodes

    first = GraphEdge.create(
        source,
        "USES",
        target,
        (make_evidence(),),
    )

    second = GraphEdge.create(
        source,
        "uses",
        target,
        (make_evidence(),),
    )

    assert first.edge_id == second.edge_id


def test_edge_direction_matters(nodes):

    source, target = nodes

    first = GraphEdge.create(
        source,
        "uses",
        target,
        (make_evidence(),),
    )

    second = GraphEdge.create(
        target,
        "uses",
        source,
        (make_evidence(),),
    )

    assert first.edge_id != second.edge_id


def test_multiple_relationship_types(nodes):

    source, target = nodes

    first = GraphEdge.create(
        source,
        "uses",
        target,
        (make_evidence(),),
    )

    second = GraphEdge.create(
        source,
        "depends on",
        target,
        (make_evidence(),),
    )

    assert first.edge_id != second.edge_id

    assert second.predicate == "depends_on"


def test_missing_edge_evidence(nodes):

    source, target = nodes

    with pytest.raises(GraphStoreError):

        GraphEdge.create(
            source,
            "uses",
            target,
            (),
        )


@pytest.mark.parametrize(
    "confidence",
    [-0.1, 1.1, float("nan"), float("inf"), True],
)
def test_invalid_confidence(nodes, confidence):

    source, target = nodes

    with pytest.raises(GraphStoreError):

        GraphEdge.create(
            source,
            "uses",
            target,
            (make_evidence(),),
            confidence=confidence,
        )


def test_cross_namespace_edge_rejected(nodes):

    source, target = nodes

    target = replace(
        target,
        namespace="another-project",
    )

    with pytest.raises(GraphStoreError):

        GraphEdge.create(
            source,
            "uses",
            target,
            (make_evidence(),),
        )


def test_triple_creation(nodes, edge):

    source, target = nodes

    triple = GraphTriple(
        subject=source,
        relationship=edge,
        object=target,
    )

    assert triple.as_tuple() == (
        "RAG Pipeline",
        "uses",
        "Vector Database",
    )


def test_invalid_triple_direction(nodes, edge):

    source, target = nodes

    with pytest.raises(GraphStoreError):

        GraphTriple(
            subject=target,
            relationship=edge,
            object=source,
        )


def test_single_hop_path(nodes, edge):

    path = GraphPath(
        nodes=nodes,
        edges=(edge,),
    )

    assert path.hop_count == 1

    assert len(path.evidence) == 1


def test_multi_hop_path(nodes, edge):

    source, target = nodes

    model = GraphNode.create(
        "Embedding Model",
        "model",
        namespace=target.namespace,
    )

    second_edge = GraphEdge.create(
        target,
        "uses",
        model,
        (
            make_evidence(
                "The database uses the embedding model."
            ),
        ),
    )

    path = GraphPath(
        nodes=(source, target, model),
        edges=(edge, second_edge),
    )

    assert path.hop_count == 2

    assert len(path.nodes) == 3

    assert len(path.evidence) == 2


def test_path_deduplicates_evidence(nodes, edge):

    source, target = nodes

    third = GraphNode.create(
        "Model",
        "model",
        namespace=target.namespace,
    )

    second_edge = GraphEdge.create(
        target,
        "uses",
        third,
        edge.evidence,
    )

    path = GraphPath(
        nodes=(source, target, third),
        edges=(edge, second_edge),
    )

    assert len(path.evidence) == 1


def test_disconnected_path(nodes, edge):

    source, target = nodes

    with pytest.raises(GraphStoreError):

        GraphPath(
            nodes=(target, source),
            edges=(edge,),
        )


def test_invalid_path_length(nodes, edge):

    with pytest.raises(GraphStoreError):

        GraphPath(
            nodes=nodes,
            edges=(edge, edge),
        )


def test_empty_path():

    with pytest.raises(GraphStoreError):

        GraphPath(
            nodes=(),
            edges=(),
        )


def test_zero_hop_path(nodes):

    path = GraphPath(
        nodes=(nodes[0],),
        edges=(),
    )

    assert path.hop_count == 0


def test_graph_stats():

    stats = GraphStats(
        node_count=3,
        edge_count=2,
        evidence_count=2,
        corpus_version=1,
    )

    assert stats.node_count == 3

    assert stats.edge_count == 2


def test_invalid_graph_stats():

    with pytest.raises(GraphStoreError):

        GraphStats(node_count=-1)


def test_base_store_is_abstract():

    with pytest.raises(TypeError):

        BaseGraphStore()