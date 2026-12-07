"""Backend-independent knowledge graph schemas."""

import hashlib
import json
import math

from dataclasses import dataclass
from typing import Literal

from leangraph_ai.exceptions import GraphStoreError

from leangraph_ai.retrieval.citations import Citation


EntityType = Literal[
    "person",
    "organization",
    "project",
    "component",
    "technology",
    "model",
    "database",
    "collection",
    "document",
    "concept",
    "location",
    "metric",
    "other",
]


ENTITY_TYPES = frozenset({
    "person",
    "organization",
    "project",
    "component",
    "technology",
    "model",
    "database",
    "collection",
    "document",
    "concept",
    "location",
    "metric",
    "other",
})


def validate_text(
    value: str,
    field_name: str,
    max_length: int = 1024,
) -> str:

    if not isinstance(value, str):
        raise GraphStoreError(
            f"{field_name} must be a string."
        )

    value = value.strip()

    if not value:
        raise GraphStoreError(
            f"{field_name} cannot be empty."
        )

    if len(value) > max_length:
        raise GraphStoreError(
            f"{field_name} exceeds maximum length."
        )

    return value


def normalize_name(value: str) -> str:

    value = validate_text(value, "name")

    return " ".join(
        value.casefold().split()
    )


def stable_id(
    prefix: str,
    *values: str,
) -> str:

    payload = json.dumps(
        [prefix, *values],
        ensure_ascii=False,
        separators=(",", ":"),
    )

    digest = hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

    return f"{prefix}_{digest}"


@dataclass(frozen=True, slots=True)
class GraphEvidence:
    """Original textual evidence supporting a graph fact."""

    citation: Citation

    text: str

    def __post_init__(self):

        validate_text(
            self.text,
            "evidence text",
            max_length=100_000,
        )

        citation = self.citation

        validate_text(
            citation.document_id,
            "document_id",
        )

        validate_text(
            citation.filename,
            "filename",
        )

        validate_text(
            citation.content_hash,
            "content_hash",
        )

        validate_text(
            citation.chunk_id,
            "chunk_id",
        )

        if citation.page_number < 1:

            raise GraphStoreError(
                "Page number must be positive."
            )

        if citation.document_version < 1:

            raise GraphStoreError(
                "Document version must be positive."
            )

        if (
            citation.start_char < 0
            or citation.end_char <= citation.start_char
        ):

            raise GraphStoreError(
                "Invalid evidence offsets."
            )

        if (
            citation.end_char - citation.start_char
            != len(self.text)
        ):

            raise GraphStoreError(
                "Evidence length does not match offsets."
            )

    @property
    def evidence_id(self) -> str:
        """Identify an exact source occurrence, ignoring display labels."""

        citation = self.citation

        return stable_id(
            "evidence",
            "provenance-v2",
            citation.document_id,
            citation.filename,
            citation.chunk_id,
            str(citation.document_version),
            citation.content_hash,
            str(citation.page_number),
            str(citation.start_char),
            str(citation.end_char),
            self.text,
        )


@dataclass(frozen=True, slots=True)
class GraphNode:
    """An explicitly identified graph entity."""

    entity_id: str

    name: str

    entity_type: EntityType

    namespace: str = "default"

    aliases: tuple[str, ...] = ()

    description: str = ""

    evidence: tuple[GraphEvidence, ...] = ()

    def __post_init__(self):

        validate_text(
            self.entity_id,
            "entity_id",
        )

        validate_text(
            self.name,
            "entity name",
        )

        validate_text(
            self.namespace,
            "namespace",
        )

        if self.entity_type not in ENTITY_TYPES:

            raise GraphStoreError(
                f"Unsupported entity type: "
                f"{self.entity_type}"
            )

        if not isinstance(self.aliases, tuple):

            raise GraphStoreError(
                "Aliases must be a tuple."
            )

        for alias in self.aliases:

            validate_text(
                alias,
                "alias",
            )

        if not isinstance(self.description, str):

            raise GraphStoreError(
                "Description must be a string."
            )

        if (
            not isinstance(self.evidence, tuple)
            or not all(
                isinstance(item, GraphEvidence)
                for item in self.evidence
            )
        ):

            raise GraphStoreError(
                "Node evidence must contain GraphEvidence."
            )

    @property
    def normalized_name(self) -> str:

        return normalize_name(self.name)

    @classmethod
    def create(
        cls,
        name: str,
        entity_type: EntityType,
        namespace: str = "default",
        identity_key: str | None = None,
        aliases: tuple[str, ...] = (),
        description: str = "",
        evidence: tuple[GraphEvidence, ...] = (),
    ) -> "GraphNode":

        name = validate_text(
            name,
            "entity name",
        )

        namespace = validate_text(
            namespace,
            "namespace",
        )

        if identity_key is None:

            identity_key = normalize_name(name)

        else:

            identity_key = validate_text(
                identity_key,
                "identity_key",
            )

        entity_id = stable_id(
            "node",
            namespace,
            entity_type,
            identity_key,
        )

        return cls(
            entity_id=entity_id,
            name=name,
            entity_type=entity_type,
            namespace=namespace,
            aliases=aliases,
            description=description,
            evidence=evidence,
        )


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """A directed relationship backed by source evidence."""

    edge_id: str

    source_id: str

    target_id: str

    predicate: str

    namespace: str

    evidence: tuple[GraphEvidence, ...]

    confidence: float = 1.0

    def __post_init__(self):

        validate_text(
            self.edge_id,
            "edge_id",
        )

        validate_text(
            self.source_id,
            "source_id",
        )

        validate_text(
            self.target_id,
            "target_id",
        )

        validate_text(
            self.predicate,
            "predicate",
        )

        validate_text(
            self.namespace,
            "namespace",
        )

        if (
            isinstance(self.confidence, bool)
            or not isinstance(
                self.confidence,
                (int, float),
            )
            or not math.isfinite(self.confidence)
            or not 0 <= self.confidence <= 1
        ):

            raise GraphStoreError(
                "Confidence must be between 0 and 1."
            )

        if (
            not isinstance(self.evidence, tuple)
            or not self.evidence
            or not all(
                isinstance(item, GraphEvidence)
                for item in self.evidence
            )
        ):

            raise GraphStoreError(
                "Graph edges require source evidence."
            )

    @classmethod
    def create(
        cls,
        source: GraphNode,
        predicate: str,
        target: GraphNode,
        evidence: tuple[GraphEvidence, ...],
        confidence: float = 1.0,
    ) -> "GraphEdge":

        if source.namespace != target.namespace:

            raise GraphStoreError(
                "Cross-namespace edges are not allowed."
            )

        predicate = normalize_name(predicate)

        predicate = "_".join(
            predicate.split()
        )

        edge_id = stable_id(
            "edge",
            source.namespace,
            source.entity_id,
            predicate,
            target.entity_id,
        )

        return cls(
            edge_id=edge_id,
            source_id=source.entity_id,
            target_id=target.entity_id,
            predicate=predicate,
            namespace=source.namespace,
            evidence=evidence,
            confidence=confidence,
        )


@dataclass(frozen=True, slots=True)
class GraphTriple:
    """Subject, predicate and object representation."""

    subject: GraphNode

    relationship: GraphEdge

    object: GraphNode

    def __post_init__(self):

        if (
            self.relationship.source_id
            != self.subject.entity_id
        ):

            raise GraphStoreError(
                "Triple subject does not match edge source."
            )

        if (
            self.relationship.target_id
            != self.object.entity_id
        ):

            raise GraphStoreError(
                "Triple object does not match edge target."
            )

        if not (
            self.subject.namespace
            == self.relationship.namespace
            == self.object.namespace
        ):

            raise GraphStoreError(
                "Triple namespaces do not match."
            )

    @property
    def predicate(self) -> str:

        return self.relationship.predicate

    def as_tuple(self) -> tuple[str, str, str]:

        return (
            self.subject.name,
            self.predicate,
            self.object.name,
        )


@dataclass(frozen=True, slots=True)
class GraphPath:
    """An ordered directed path through graph entities."""

    nodes: tuple[GraphNode, ...]

    edges: tuple[GraphEdge, ...]

    def __post_init__(self):

        if not self.nodes:

            raise GraphStoreError(
                "A graph path requires at least one node."
            )

        if len(self.nodes) != len(self.edges) + 1:

            raise GraphStoreError(
                "Path node and edge counts do not match."
            )

        namespace = self.nodes[0].namespace

        for node in self.nodes:

            if node.namespace != namespace:

                raise GraphStoreError(
                    "Path contains mixed namespaces."
                )

        for index, edge in enumerate(self.edges):

            if (
                edge.source_id
                != self.nodes[index].entity_id

                or edge.target_id
                != self.nodes[index + 1].entity_id

                or edge.namespace != namespace
            ):

                raise GraphStoreError(
                    "Path contains disconnected edges."
                )

    @property
    def hop_count(self) -> int:

        return len(self.edges)

    @property
    def evidence(self) -> tuple[GraphEvidence, ...]:

        unique = {}

        for edge in self.edges:
            for item in edge.evidence:
                unique[item.evidence_id] = item

        return tuple(unique.values())


@dataclass(frozen=True, slots=True)
class GraphStats:
    """Basic graph storage statistics."""

    node_count: int = 0

    edge_count: int = 0

    evidence_count: int = 0

    corpus_version: int = 0

    def __post_init__(self):

        for value in (
            self.node_count,
            self.edge_count,
            self.evidence_count,
            self.corpus_version,
        ):

            if type(value) is not int or value < 0:

                raise GraphStoreError(
                    "Graph statistics must be "
                    "non-negative integers."
                )
