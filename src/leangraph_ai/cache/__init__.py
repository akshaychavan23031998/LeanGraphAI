"""Persistent and semantic caching public interface."""

from .base import BaseCache

from .engine import CacheEngine

from .exact_cache import SQLiteExactCache

from .schemas import (
    CacheEntry,
    CacheScope,
    SemanticCacheMatch,
    build_scope_key,
    build_context_key,
    build_exact_key,
)

from .semantic_cache import SemanticCache


__all__ = [
    "BaseCache",
    "CacheEngine",
    "SQLiteExactCache",
    "SemanticCache",
    "CacheEntry",
    "CacheScope",
    "SemanticCacheMatch",
    "build_scope_key",
    "build_context_key",
    "build_exact_key",
]