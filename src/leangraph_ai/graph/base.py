"""Abstract knowledge graph storage interface."""

from abc import ABC, abstractmethod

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