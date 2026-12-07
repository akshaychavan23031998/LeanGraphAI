"""Thread-safe in-memory knowledge graph storage."""

from dataclasses import replace
from heapq import nsmallest
from threading import RLock

import networkx as nx

from leangraph_ai.config import GraphConfig
from leangraph_ai.exceptions import GraphStoreError

from .base import BaseGraphStore

from .schemas import (
    ENTITY_TYPES,
    GraphEdge,
    GraphEvidence,
    GraphNode,
    GraphStats,
    GraphTriple,
    normalize_name,
    stable_id,
    validate_text,
)


class NetworkXGraphStore(BaseGraphStore):
    """Evidence-aware directed multigraph storage."""

    def __init__(
        self,
        config: GraphConfig | None = None,
    ):

        self.config = config or GraphConfig()

        self._validate_config()

        self._graph = nx.MultiDiGraph()

        self._lock = RLock()

        self._closed = False

        self._revision = 0

        self._evidence_bytes = 0

        self._name_index: dict[
            tuple[str, str],
            set[str],
        ] = {}

        self._edge_index: dict[
            str,
            tuple[str, str],
        ] = {}

    def _validate_config(self) -> None:

        for name in (
            "max_nodes",
            "max_edges",
            "max_aliases_per_node",
            "max_evidence_per_record",
            "max_total_evidence_bytes",
            "max_description_characters",
        ):

            value = getattr(self.config, name)

            if type(value) is not int or value < 1:

                raise GraphStoreError(
                    f"{name} must be a positive integer."
                )

    def _ensure_open(self) -> None:

        if self._closed:

            raise GraphStoreError(
                "Graph store is closed."
            )

    @staticmethod
    def _canonical_predicate(
        predicate: str,
    ) -> str:

        return "_".join(
            normalize_name(predicate).split()
        )

    @staticmethod
    def _merge_evidence(
        *groups: tuple[GraphEvidence, ...],
    ) -> tuple[GraphEvidence, ...]:

        unique = {}

        for group in groups:

            for item in group:

                unique.setdefault(
                    item.evidence_id,
                    item,
                )

        return tuple(unique.values())

    @staticmethod
    def _merge_aliases(
        *groups: tuple[str, ...],
    ) -> tuple[str, ...]:

        unique = {}

        for group in groups:

            for alias in group:

                normalized = normalize_name(alias)

                unique.setdefault(
                    normalized,
                    alias.strip(),
                )

        return tuple(unique.values())

    @staticmethod
    def _record_bytes(
        record: GraphNode | GraphEdge | None,
    ) -> int:

        if record is None:

            return 0

        return sum(
            len(item.text.encode("utf-8"))
            for item in record.evidence
        )

    def _validate_record_evidence(
        self,
        record: GraphNode | GraphEdge,
    ) -> None:

        if (
            len(record.evidence)
            > self.config.max_evidence_per_record
        ):

            raise GraphStoreError(
                "Evidence per record limit exceeded."
            )

    def _prepare_node(
        self,
        node: GraphNode,
        existing: GraphNode | None,
    ) -> GraphNode:

        if not isinstance(node, GraphNode):

            raise GraphStoreError(
                "Expected a GraphNode instance."
            )

        if (
            node.entity_id != node.entity_id.strip()
            or node.namespace != node.namespace.strip()
        ):

            raise GraphStoreError(
                "Identifiers and namespaces cannot "
                "contain surrounding whitespace."
            )

        if existing is not None:

            if (
                existing.entity_id != node.entity_id
                or existing.namespace != node.namespace
                or existing.entity_type != node.entity_type
                or existing.normalized_name
                != node.normalized_name
            ):

                raise GraphStoreError(
                    "Conflicting entity identity."
                )

            if (
                existing.description
                and node.description
                and existing.description != node.description
            ):

                raise GraphStoreError(
                    "Conflicting entity descriptions."
                )

            node = replace(
                existing,
                aliases=self._merge_aliases(
                    existing.aliases,
                    node.aliases,
                ),
                description=(
                    existing.description
                    or node.description
                ),
                evidence=self._merge_evidence(
                    existing.evidence,
                    node.evidence,
                ),
            )

        else:

            node = replace(
                node,
                aliases=self._merge_aliases(
                    node.aliases,
                ),
                evidence=self._merge_evidence(
                    node.evidence,
                ),
            )

        if (
            len(node.aliases)
            > self.config.max_aliases_per_node
        ):

            raise GraphStoreError(
                "Node alias limit exceeded."
            )

        if (
            len(node.description)
            > self.config.max_description_characters
        ):

            raise GraphStoreError(
                "Node description limit exceeded."
            )

        self._validate_record_evidence(node)

        return node

    def _prepare_edge(
        self,
        edge: GraphEdge,
        existing: GraphEdge | None,
        source: GraphNode | None,
        target: GraphNode | None,
    ) -> GraphEdge:

        if not isinstance(edge, GraphEdge):

            raise GraphStoreError(
                "Expected a GraphEdge instance."
            )

        if source is None or target is None:

            raise GraphStoreError(
                "Both edge endpoints must exist."
            )

        if (
            source.entity_id != edge.source_id
            or target.entity_id != edge.target_id
        ):

            raise GraphStoreError(
                "Edge endpoints do not match."
            )

        if not (
            source.namespace
            == target.namespace
            == edge.namespace
        ):

            raise GraphStoreError(
                "Cross-namespace edges are not allowed."
            )

        predicate = self._canonical_predicate(
            edge.predicate
        )

        expected_id = stable_id(
            "edge",
            edge.namespace,
            edge.source_id,
            predicate,
            edge.target_id,
        )

        if (
            edge.edge_id != expected_id
            or edge.predicate != predicate
        ):

            raise GraphStoreError(
                "Non-canonical relationship identity."
            )

        if existing is not None:

            if (
                existing.source_id != edge.source_id
                or existing.target_id != edge.target_id
                or existing.predicate != edge.predicate
                or existing.namespace != edge.namespace
            ):

                raise GraphStoreError(
                    "Conflicting relationship identity."
                )

            edge = replace(
                existing,
                evidence=self._merge_evidence(
                    existing.evidence,
                    edge.evidence,
                ),
                confidence=max(
                    existing.confidence,
                    edge.confidence,
                ),
            )

        else:

            edge = replace(
                edge,
                evidence=self._merge_evidence(
                    edge.evidence,
                ),
            )

        self._validate_record_evidence(edge)

        return edge

    def _get_node(
        self,
        entity_id: str,
    ) -> GraphNode | None:

        if entity_id not in self._graph:

            return None

        return self._graph.nodes[
            entity_id
        ]["record"]

    def _get_edge(
        self,
        edge_id: str,
    ) -> GraphEdge | None:

        endpoints = self._edge_index.get(edge_id)

        if endpoints is None:

            return None

        source_id, target_id = endpoints

        return self._graph.edges[
            source_id,
            target_id,
            edge_id,
        ]["record"]

    def _index_node(
        self,
        node: GraphNode,
    ) -> None:

        names = {
            normalize_name(node.name),
            *(
                normalize_name(alias)
                for alias in node.aliases
            ),
        }

        for name in names:

            key = (node.namespace, name)

            self._name_index.setdefault(
                key,
                set(),
            ).add(node.entity_id)

    def _unindex_node(
        self,
        node: GraphNode,
    ) -> None:

        names = {
            normalize_name(node.name),
            *(
                normalize_name(alias)
                for alias in node.aliases
            ),
        }

        for name in names:

            key = (node.namespace, name)

            identifiers = self._name_index.get(key)

            if identifiers is None:

                continue

            identifiers.discard(node.entity_id)

            if not identifiers:

                self._name_index.pop(key, None)

    def _put_node(
        self,
        node: GraphNode,
    ) -> None:

        old = self._get_node(node.entity_id)

        if old is not None:

            self._unindex_node(old)

        self._graph.add_node(
            node.entity_id,
            record=node,
        )

        self._index_node(node)

    def _put_edge(
        self,
        edge: GraphEdge,
    ) -> None:

        self._graph.add_edge(
            edge.source_id,
            edge.target_id,
            key=edge.edge_id,
            record=edge,
        )

        self._edge_index[edge.edge_id] = (
            edge.source_id,
            edge.target_id,
        )

    def _rebuild_indexes(self) -> None:

        self._name_index.clear()

        self._edge_index.clear()

        self._evidence_bytes = 0

        for _, data in self._graph.nodes(data=True):

            node = data["record"]

            self._index_node(node)

            self._evidence_bytes += (
                self._record_bytes(node)
            )

        for source, target, key, data in (
            self._graph.edges(
                keys=True,
                data=True,
            )
        ):

            self._edge_index[key] = (
                source,
                target,
            )

            self._evidence_bytes += (
                self._record_bytes(data["record"])
            )

    def _apply(
        self,
        nodes: dict[str, GraphNode],
        edge: GraphEdge | None = None,
    ) -> None:
        """Validate capacity and commit prepared changes."""

        old_nodes = {
            identifier: self._get_node(identifier)
            for identifier in nodes
        }

        old_edge = (
            self._get_edge(edge.edge_id)
            if edge is not None
            else None
        )

        changed_nodes = {
            identifier: node
            for identifier, node in nodes.items()
            if node != old_nodes[identifier]
        }

        edge_changed = (
            edge is not None
            and edge != old_edge
        )

        if not changed_nodes and not edge_changed:

            return

        new_node_count = (
            self._graph.number_of_nodes()
            + sum(
                old_nodes[identifier] is None
                for identifier in changed_nodes
            )
        )

        new_edge_count = (
            self._graph.number_of_edges()
            + int(
                edge_changed
                and old_edge is None
            )
        )

        if new_node_count > self.config.max_nodes:

            raise GraphStoreError(
                "Graph node limit exceeded."
            )

        if new_edge_count > self.config.max_edges:

            raise GraphStoreError(
                "Graph edge limit exceeded."
            )

        byte_delta = sum(
            self._record_bytes(node)
            - self._record_bytes(
                old_nodes[identifier]
            )
            for identifier, node
            in changed_nodes.items()
        )

        if edge_changed:

            byte_delta += (
                self._record_bytes(edge)
                - self._record_bytes(old_edge)
            )

        new_byte_count = (
            self._evidence_bytes + byte_delta
        )

        if (
            new_byte_count
            > self.config.max_total_evidence_bytes
        ):

            raise GraphStoreError(
                "Graph evidence byte limit exceeded."
            )

        try:

            for node in changed_nodes.values():

                self._put_node(node)

            if edge_changed:

                self._put_edge(edge)

        except Exception:

            # Restore only the records involved in the
            # failed mutation, not the entire graph.

            if edge_changed:

                if self._graph.has_edge(
                    edge.source_id,
                    edge.target_id,
                    edge.edge_id,
                ):

                    self._graph.remove_edge(
                        edge.source_id,
                        edge.target_id,
                        edge.edge_id,
                    )

                if old_edge is not None:

                    self._graph.add_edge(
                        old_edge.source_id,
                        old_edge.target_id,
                        key=old_edge.edge_id,
                        record=old_edge,
                    )

            for identifier in changed_nodes:

                old_node = old_nodes[identifier]

                if old_node is None:

                    if identifier in self._graph:

                        self._graph.remove_node(
                            identifier
                        )

                else:

                    self._graph.add_node(
                        identifier,
                        record=old_node,
                    )

            self._rebuild_indexes()

            raise

        self._evidence_bytes = new_byte_count

        self._revision += 1

    def add_node(
        self,
        node: GraphNode,
    ) -> GraphNode:

        with self._lock:

            self._ensure_open()

            if not isinstance(node, GraphNode):

                raise GraphStoreError(
                    "Expected a GraphNode instance."
                )

            prepared = self._prepare_node(
                node,
                self._get_node(node.entity_id),
            )

            self._apply({
                prepared.entity_id: prepared,
            })

            return prepared

    def add_edge(
        self,
        edge: GraphEdge,
    ) -> GraphEdge:

        with self._lock:

            self._ensure_open()

            if not isinstance(edge, GraphEdge):

                raise GraphStoreError(
                    "Expected a GraphEdge instance."
                )

            prepared = self._prepare_edge(
                edge,
                self._get_edge(edge.edge_id),
                self._get_node(edge.source_id),
                self._get_node(edge.target_id),
            )

            self._apply({}, prepared)

            return prepared

    def add_triple(
        self,
        triple: GraphTriple,
    ) -> GraphTriple:

        with self._lock:

            self._ensure_open()

            if not isinstance(triple, GraphTriple):

                raise GraphStoreError(
                    "Expected a GraphTriple instance."
                )

            prepared_nodes = {}

            for node in (
                triple.subject,
                triple.object,
            ):

                existing = prepared_nodes.get(
                    node.entity_id
                )

                if existing is None:

                    existing = self._get_node(
                        node.entity_id
                    )

                prepared_nodes[node.entity_id] = (
                    self._prepare_node(
                        node,
                        existing,
                    )
                )

            source = prepared_nodes[
                triple.subject.entity_id
            ]

            target = prepared_nodes[
                triple.object.entity_id
            ]

            edge = self._prepare_edge(
                triple.relationship,
                self._get_edge(
                    triple.relationship.edge_id
                ),
                source,
                target,
            )

            result = GraphTriple(
                subject=source,
                relationship=edge,
                object=target,
            )

            self._apply(
                prepared_nodes,
                edge,
            )

            return result

    def get_node(
        self,
        entity_id: str,
    ) -> GraphNode | None:

        with self._lock:

            self._ensure_open()

            validate_text(
                entity_id,
                "entity_id",
            )

            return self._get_node(entity_id)

    def get_edge(
        self,
        edge_id: str,
    ) -> GraphEdge | None:

        with self._lock:

            self._ensure_open()

            validate_text(
                edge_id,
                "edge_id",
            )

            return self._get_edge(edge_id)

    def find_nodes(
        self,
        name: str,
        namespace: str = "default",
        entity_type: str | None = None,
    ) -> list[GraphNode]:

        with self._lock:

            self._ensure_open()

            normalized = normalize_name(name)

            namespace = validate_text(
                namespace,
                "namespace",
            )

            if (
                entity_type is not None
                and entity_type not in ENTITY_TYPES
            ):

                raise GraphStoreError(
                    "Unsupported entity type."
                )

            identifiers = self._name_index.get(
                (namespace, normalized),
                set(),
            )

            result = []

            for identifier in identifiers:

                node = self._get_node(identifier)

                if node is None:

                    continue

                if (
                    entity_type is not None
                    and node.entity_type != entity_type
                ):

                    continue

                result.append(node)

            return sorted(
                result,
                key=lambda node: node.entity_id,
            )

    def outgoing_edges(
        self,
        entity_id: str,
        predicate: str | None = None,
    ) -> list[GraphEdge]:

        with self._lock:

            self._ensure_open()

            validate_text(
                entity_id,
                "entity_id",
            )

            if predicate is not None:

                predicate = (
                    self._canonical_predicate(predicate)
                )

            if entity_id not in self._graph:

                return []

            result = []

            for _, _, _, data in (
                self._graph.out_edges(
                    entity_id,
                    keys=True,
                    data=True,
                )
            ):

                edge = data["record"]

                if (
                    predicate is None
                    or edge.predicate == predicate
                ):

                    result.append(edge)

            return sorted(
                result,
                key=lambda edge: edge.edge_id,
            )

    def incoming_edges(
        self,
        entity_id: str,
        predicate: str | None = None,
    ) -> list[GraphEdge]:

        with self._lock:

            self._ensure_open()

            validate_text(
                entity_id,
                "entity_id",
            )

            if predicate is not None:

                predicate = (
                    self._canonical_predicate(predicate)
                )

            if entity_id not in self._graph:

                return []

            result = []

            for _, _, _, data in (
                self._graph.in_edges(
                    entity_id,
                    keys=True,
                    data=True,
                )
            ):

                edge = data["record"]

                if (
                    predicate is None
                    or edge.predicate == predicate
                ):

                    result.append(edge)

            return sorted(
                result,
                key=lambda edge: edge.edge_id,
            )

    def bounded_edges(
        self, entity_id: str, predicate: str | None = None,
        *, incoming: bool = False, limit: int = 513,
    ) -> list[GraphEdge]:
        """Scan adjacency with a bounded heap of existing edge references."""
        self._validate_adjacency_limit(limit, incoming)
        validate_text(entity_id, "entity_id")
        with self._lock:
            self._ensure_open()
            if predicate is not None:
                predicate = self._canonical_predicate(predicate)
            if entity_id not in self._graph:
                return []
            view = self._graph.in_edges if incoming else self._graph.out_edges
            records = (data["record"] for _, _, _, data in
                       view(entity_id, keys=True, data=True)
                       if predicate is None or data["record"].predicate == predicate)
            return nsmallest(limit, records, key=lambda edge: edge.edge_id)

    def remove_edge(
        self,
        edge_id: str,
    ) -> bool:

        with self._lock:

            self._ensure_open()

            validate_text(edge_id, "edge_id")

            edge = self._get_edge(edge_id)

            if edge is None:

                return False

            self._graph.remove_edge(
                edge.source_id,
                edge.target_id,
                edge.edge_id,
            )

            self._edge_index.pop(
                edge.edge_id,
                None,
            )

            self._evidence_bytes -= (
                self._record_bytes(edge)
            )

            self._revision += 1

            return True

    def remove_node(
        self,
        entity_id: str,
    ) -> bool:

        with self._lock:

            self._ensure_open()

            validate_text(
                entity_id,
                "entity_id",
            )

            node = self._get_node(entity_id)

            if node is None:

                return False

            incident = {
                edge.edge_id: edge
                for edge in (
                    self.outgoing_edges(entity_id)
                    + self.incoming_edges(entity_id)
                )
            }

            for edge in incident.values():

                self._edge_index.pop(
                    edge.edge_id,
                    None,
                )

                self._evidence_bytes -= (
                    self._record_bytes(edge)
                )

            self._unindex_node(node)

            self._graph.remove_node(entity_id)

            self._evidence_bytes -= (
                self._record_bytes(node)
            )

            self._revision += 1

            return True

    @property
    def revision(self) -> int:

        with self._lock:

            self._ensure_open()

            return self._revision

    @property
    def evidence_bytes(self) -> int:

        with self._lock:

            self._ensure_open()

            return self._evidence_bytes

    def stats(self) -> GraphStats:

        with self._lock:

            self._ensure_open()

            evidence_ids = set()

            for _, data in self._graph.nodes(
                data=True
            ):

                evidence_ids.update(
                    item.evidence_id
                    for item in data["record"].evidence
                )

            for _, _, data in self._graph.edges(
                data=True
            ):

                evidence_ids.update(
                    item.evidence_id
                    for item in data["record"].evidence
                )

            return GraphStats(
                node_count=(
                    self._graph.number_of_nodes()
                ),
                edge_count=(
                    self._graph.number_of_edges()
                ),
                evidence_count=len(evidence_ids),
                corpus_version=0,
            )

    def close(self) -> None:

        with self._lock:

            if self._closed:

                return

            self._graph.clear()

            self._name_index.clear()

            self._edge_index.clear()

            self._evidence_bytes = 0

            self._closed = True