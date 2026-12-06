"""Base interface for retrieval cache backends."""

from abc import ABC, abstractmethod

from .schemas import CacheEntry


class BaseCache(ABC):
    """Contract for persistent cache implementations."""

    @abstractmethod
    def get(
        self,
        key: str,
    ) -> CacheEntry | None:
        ...

    @abstractmethod
    def put(
        self,
        entry: CacheEntry,
    ) -> None:
        ...

    @abstractmethod
    def candidates(
        self,
        context_key: str,
        limit: int,
    ) -> list[CacheEntry]:
        ...

    @abstractmethod
    def invalidate_scope(
        self,
        scope_key: str,
    ) -> int:
        ...

    @abstractmethod
    def purge_expired(self) -> int:
        ...

    @abstractmethod
    def count(self) -> int:
        ...