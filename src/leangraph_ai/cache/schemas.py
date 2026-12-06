"""Schemas and deterministic keys for retrieval caching."""

import hashlib
import json

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from leangraph_ai.retrieval import SearchRequest

from leangraph_ai.vector_store import SearchResult


@dataclass(frozen=True, slots=True)
class CacheScope:
    """Isolate cache entries between different contexts."""

    collection_name: str

    corpus_version: str

    embedding_model: str

    embedding_revision: str

    embedding_dimensions: int

    namespace: str

    principal_id: str = "local-user"

    def __post_init__(self):

        values = [
            self.collection_name,
            self.corpus_version,
            self.embedding_model,
            self.embedding_revision,
            self.namespace,
            self.principal_id,
        ]

        if any(
            not isinstance(value, str)
            or not value.strip()
            for value in values
        ):
            raise ValueError(
                "Cache scope fields cannot be empty."
            )

        if self.embedding_dimensions < 1:
            raise ValueError(
                "Embedding dimensions must be positive."
            )


@dataclass(slots=True)
class CacheEntry:
    """Persistent cached retrieval results."""

    key: str

    scope_key: str

    context_key: str

    query: str

    results: list[SearchResult]

    query_embedding: NDArray[np.float32] | None

    candidate_embeddings: NDArray[np.float32] | None

    candidates: list[SearchResult]

    created_at: float

    expires_at: float


@dataclass(slots=True)
class SemanticCacheMatch:
    """Eligible approximate cache match."""

    entry: CacheEntry

    similarity: float


def stable_hash(value) -> str:
    """Generate a deterministic SHA-256 cache identifier."""

    serialized = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def build_scope_key(
    scope: CacheScope,
) -> str:

    return stable_hash(
        asdict(scope)
    )


def build_context_key(
    scope: CacheScope,
    request: SearchRequest,
    search_settings: dict,
) -> str:

    return stable_hash(
        {
            "schema_version": 1,
            "scope": asdict(scope),
            "top_k": request.top_k,
            "min_similarity": request.min_similarity,
            "where": request.where,
            "search_settings": search_settings,
        }
    )


def build_exact_key(
    context_key: str,
    query: str,
) -> str:

    return stable_hash(
        {
            "context_key": context_key,
            "query": query,
        }
    )