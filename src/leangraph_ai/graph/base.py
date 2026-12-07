"""Abstract knowledge graph storage interface."""

from abc import ABC, abstractmethod

from leangraph_ai.exceptions import GraphStoreError

from .schemas import (
    GraphEdge,
    GraphNode,
    GraphStats,
    GraphTriple,
)


class BaseGraphStore(ABC):
    """Backend-independent graph storage contract."""

    @abstractmethod
    def add_node(
        self,
        node: GraphNode,
    ) -> GraphNode:
        """Insert a node or merge compatible evidence."""
        raise NotImplementedError

    @abstractmethod
    def add_edge(
        self,
        edge: GraphEdge,
    ) -> GraphEdge:
        """Insert a relationship between existing nodes."""
        raise NotImplementedError

    @abstractmethod
    def add_triple(
        self,
        triple: GraphTriple,
    ) -> GraphTriple:
        """Insert a complete graph triple atomically."""
        raise NotImplementedError

    @abstractmethod
    def get_node(
        self,
        entity_id: str,
    ) -> GraphNode | None:
        """Retrieve an entity by identifier."""
        raise NotImplementedError

    @abstractmethod
    def get_edge(
        self,
        edge_id: str,
    ) -> GraphEdge | None:
        """Retrieve a relationship by identifier."""
        raise NotImplementedError

    @abstractmethod
    def find_nodes(
        self,
        name: str,
        namespace: str = "default",
        entity_type: str | None = None,
    ) -> list[GraphNode]:
        """Find exact normalized names or aliases."""
        raise NotImplementedError

    @abstractmethod
    def outgoing_edges(
        self,
        entity_id: str,
        predicate: str | None = None,
    ) -> list[GraphEdge]:
        """Retrieve outgoing relationships."""
        raise NotImplementedError

    @abstractmethod
    def incoming_edges(
        self,
        entity_id: str,
        predicate: str | None = None,
    ) -> list[GraphEdge]:
        """Retrieve incoming relationships."""
        raise NotImplementedError

    @staticmethod
    def _validate_adjacency_limit(limit: int, incoming: bool) -> None:
        if type(limit) is not int or not 1 <= limit <= 50_001:
            raise GraphStoreError("Adjacency limit must be in [1, 50001].")
        if type(incoming) is not bool:
            raise GraphStoreError("incoming must be boolean.")

    def bounded_edges(
        self, entity_id: str, predicate: str | None = None,
        *, incoming: bool = False, limit: int = 513,
    ) -> list[GraphEdge]:
        """Stable edge-ID prefix; native backends avoid loading all records.

        The compatible fallback may materialize full adjacency for third-party
        stores. Callers can request one extra edge to detect a budget stop.
        """
        self._validate_adjacency_limit(limit, incoming)
        edges = (self.incoming_edges(entity_id, predicate) if incoming
                 else self.outgoing_edges(entity_id, predicate))
        return sorted(edges, key=lambda edge: edge.edge_id)[:limit]

    @abstractmethod
    def remove_edge(
        self,
        edge_id: str,
    ) -> bool:
        """Remove a relationship and its evidence links."""
        raise NotImplementedError

    @abstractmethod
    def remove_node(
        self,
        entity_id: str,
    ) -> bool:
        """Remove an entity and all incident relationships."""
        raise NotImplementedError

    @abstractmethod
    def stats(self) -> GraphStats:
        """Return current graph statistics."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release backend resources."""
        raise NotImplementedError

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.close()

        return False