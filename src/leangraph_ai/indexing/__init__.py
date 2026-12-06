"""Persistent document indexing interfaces."""

from .engine import IndexEngine

from .registry import IndexRegistry

from .schemas import (
    IndexedDocument,
    IndexResult,
    IndexSnapshot,
)


__all__ = [
    "IndexEngine",
    "IndexRegistry",
    "IndexedDocument",
    "IndexResult",
    "IndexSnapshot",
]