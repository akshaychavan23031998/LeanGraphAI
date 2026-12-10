"""Explicit compatibility wrapper for the removed Chroma-backed provider."""

import warnings

from .sqlite_store import SQLiteVectorStore, _safe_path

class ChromaVectorStore(SQLiteVectorStore):
    """Deprecated name that explicitly constructs the SQLite provider."""

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "ChromaVectorStore is deprecated: ChromaDB is no longer used; this "
            "class uses LeanGraphAI's SQLite provider. Legacy Chroma persistence "
            "is not automatically migrated. Use SQLiteVectorStore for new code.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)
_validate_persist_directory = _safe_path

__all__ = ["ChromaVectorStore", "_validate_persist_directory"]
