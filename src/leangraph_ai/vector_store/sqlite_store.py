"""Small, dependency-free persistent vector store using SQLite and NumPy."""

import json
import heapq
import os
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from leangraph_ai.config import VectorStoreConfig
from leangraph_ai.exceptions import ConfigurationError, VectorStoreError

from .base import BaseVectorStore
from .schemas import CollectionInfo, SearchResult, StoredDocument, VectorRecord


class _ReverseId:
    def __init__(self, value: str) -> None:
        self.value = value

    def __lt__(self, other: "_ReverseId") -> bool:
        return self.value > other.value


def _safe_path(path: Path) -> Path:
    original = Path(path)
    if not original.is_absolute():
        original = Path.cwd() / original
    original = Path(os.path.abspath(original))
    current = original
    while current != current.parent:
        if current.is_symlink() or getattr(current, "is_junction", lambda: False)():
            raise ConfigurationError("Vector storage paths may not be symbolic links or junctions.")
        current = current.parent
    return original.resolve()


def _scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool)) and not (
        isinstance(value, float) and not np.isfinite(value)
    )


def _matches(metadata: dict[str, Any], expression: dict[str, Any]) -> bool:
    if not isinstance(expression, dict) or not expression:
        raise VectorStoreError("Metadata filter must be a non-empty object.")
    if "$and" in expression or "$or" in expression:
        if len(expression) != 1 or not isinstance(next(iter(expression.values())), list):
            raise VectorStoreError("Logical metadata filters must contain only a list.")
        parts = next(iter(expression.values()))
        if not parts or not all(isinstance(part, dict) for part in parts):
            raise VectorStoreError("Logical metadata filters require filter objects.")
        return all(_matches(metadata, part) for part in parts) if "$and" in expression else any(_matches(metadata, part) for part in parts)
    for key, expected in expression.items():
        if not isinstance(key, str) or not key.strip() or not _scalar(expected) and not isinstance(expected, dict):
            raise VectorStoreError("Metadata filter contains an invalid key or value.")
        actual = metadata.get(key)
        if isinstance(expected, dict):
            if len(expected) != 1:
                raise VectorStoreError("Metadata filter operators must be unambiguous.")
            op, value = next(iter(expected.items()))
            if op not in {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin"}:
                raise VectorStoreError("Unsupported metadata filter operator.")
            if op in {"$in", "$nin"}:
                if not isinstance(value, list) or not value or not all(_scalar(item) for item in value):
                    raise VectorStoreError("Metadata membership filters require scalar lists.")
                result = actual in value
                if op == "$nin": result = not result
            else:
                if not _scalar(value):
                    raise VectorStoreError("Metadata comparison requires a scalar.")
                try:
                    result = {"$eq": actual == value, "$ne": actual != value, "$gt": actual is not None and actual > value,
                              "$gte": actual is not None and actual >= value, "$lt": actual is not None and actual < value,
                              "$lte": actual is not None and actual <= value}[op]
                except TypeError:
                    result = False
        else:
            result = actual == expected
        if not result:
            return False
    return True


class SQLiteVectorStore(BaseVectorStore):
    """Persistent exact cosine search with collection-scoped SQLite records."""

    schema_version = 1

    def __init__(self, embedding_model: str, embedding_dimensions: int, config: VectorStoreConfig | None = None, embedding_revision: str = "unspecified") -> None:
        self.config = config or VectorStoreConfig()
        self.embedding_model = embedding_model
        self.embedding_dimensions = embedding_dimensions
        self.embedding_revision = embedding_revision
        if not embedding_model.strip() or embedding_dimensions < 1 or self.config.distance_metric != "cosine":
            raise ConfigurationError("Invalid vector store configuration.")
        if self.config.default_top_k < 1 or self.config.max_batch_size < 1 or self.config.hnsw_num_threads < 1:
            raise ConfigurationError("Vector store limits must be positive.")
        self.directory = _safe_path(self.config.persist_directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.directory = _safe_path(self.config.persist_directory)
        legacy_markers = (self.directory / "chroma.sqlite3", self.directory / "chroma-collections.parquet")
        if any(marker.exists() for marker in legacy_markers):
            raise ConfigurationError(
                "A legacy Chroma vector store was detected. It was not migrated or overwritten; "
                "reindex verified source documents into a new workspace."
            )
        self.database_path = self.directory / "vectors.sqlite3"
        if self.database_path.exists() and (self.database_path.is_symlink() or getattr(self.database_path, "is_junction", lambda: False)()):
            raise ConfigurationError("Vector database file may not be a symbolic link or junction.")
        self._connection = sqlite3.connect(self.database_path, timeout=10, isolation_level=None)
        self._connection.execute("PRAGMA foreign_keys=ON")
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA busy_timeout=10000")
        self._initialize()

    def _initialize(self) -> None:
        try:
            self._connection.execute("CREATE TABLE IF NOT EXISTS vector_schema (id INTEGER PRIMARY KEY CHECK(id=1), version INTEGER NOT NULL)")
            row = self._connection.execute("SELECT version FROM vector_schema WHERE id=1").fetchone()
            if row is None:
                self._connection.execute("INSERT INTO vector_schema VALUES(1, ?)", (self.schema_version,))
            elif row[0] != self.schema_version:
                raise VectorStoreError("Unsupported vector database schema version.")
            self._connection.execute("CREATE TABLE IF NOT EXISTS collections (name TEXT PRIMARY KEY, model TEXT NOT NULL, dimensions INTEGER NOT NULL, revision TEXT NOT NULL, metric TEXT NOT NULL, metadata TEXT NOT NULL)")
            self._connection.execute("CREATE TABLE IF NOT EXISTS vectors (collection TEXT NOT NULL REFERENCES collections(name) ON DELETE CASCADE, id TEXT NOT NULL, text TEXT NOT NULL, embedding BLOB NOT NULL, metadata TEXT NOT NULL, PRIMARY KEY(collection, id))")
            metadata = json.dumps({"embedding_model": self.embedding_model, "embedding_dimensions": self.embedding_dimensions, "embedding_revision": self.embedding_revision, "distance_metric": self.config.distance_metric, "schema_version": self.schema_version}, sort_keys=True)
            existing = self._connection.execute("SELECT model, dimensions, revision, metric, metadata FROM collections WHERE name=?", (self.config.collection_name,)).fetchone()
            if existing is None:
                self._connection.execute("INSERT INTO collections VALUES(?,?,?,?,?,?)", (self.config.collection_name, self.embedding_model, self.embedding_dimensions, self.embedding_revision, self.config.distance_metric, metadata))
            else:
                self._decode_collection_metadata(existing[4], existing[:4])
                if existing[:4] != (self.embedding_model, self.embedding_dimensions, self.embedding_revision, self.config.distance_metric):
                    raise VectorStoreError("Incompatible collection metadata. Use a new collection or reindex the existing documents.")
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize SQLite vector store: {exc}") from exc

    def _decode_collection_metadata(self, raw: str, columns: tuple[Any, ...]) -> dict[str, Any]:
        try:
            value = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            raise VectorStoreError("Persisted collection metadata is malformed.") from exc
        required = {"embedding_model", "embedding_dimensions", "embedding_revision", "distance_metric", "schema_version"}
        if not isinstance(value, dict) or set(value) != required:
            raise VectorStoreError("Persisted collection metadata is incomplete or unsupported.")
        if (not isinstance(value["embedding_model"], str) or not isinstance(value["embedding_dimensions"], int)
                or isinstance(value["embedding_dimensions"], bool) or not isinstance(value["embedding_revision"], str)
                or not isinstance(value["distance_metric"], str) or not isinstance(value["schema_version"], int)
                or isinstance(value["schema_version"], bool)):
            raise VectorStoreError("Persisted collection metadata has invalid field types.")
        expected = (value["embedding_model"], value["embedding_dimensions"], value["embedding_revision"], value["distance_metric"])
        if expected != tuple(columns[:4]) or value["schema_version"] != self.schema_version:
            raise VectorStoreError("Persisted collection metadata contradicts its schema or columns.")
        return value

    def _embedding(self, value: NDArray[np.float32]) -> np.ndarray:
        try: vector = np.asarray(value, dtype=np.float32)
        except (TypeError, ValueError) as exc: raise VectorStoreError("Embedding must contain numerical values.") from exc
        if vector.ndim != 1 or vector.size != self.embedding_dimensions or not np.isfinite(vector).all() or not np.any(vector):
            raise VectorStoreError("Embedding has invalid dimensions or values.")
        return vector

    def _metadata(self, value: dict[str, Any]) -> str:
        if not isinstance(value, dict) or any(not isinstance(k, str) or not k.strip() or not _scalar(v) for k, v in value.items()):
            raise VectorStoreError("Metadata must contain scalar values.")
        try: return json.dumps(value, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc: raise VectorStoreError("Metadata is not valid JSON.") from exc

    def _ids(self, ids: list[str]) -> None:
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i.strip() for i in ids) or len(ids) != len(set(ids)):
            raise VectorStoreError("Provide a non-empty list of unique string IDs.")

    def add(self, records: list[VectorRecord]) -> None: self._write(records, False)
    def upsert(self, records: list[VectorRecord]) -> None: self._write(records, True)

    def _write(self, records: list[VectorRecord], upsert: bool) -> None:
        if not isinstance(records, list) or not records or any(not isinstance(r, VectorRecord) or not r.text.strip() for r in records): raise VectorStoreError("Provide valid non-empty vector records.")
        self._ids([r.id for r in records]); prepared = [(r.id, r.text, self._embedding(r.embedding).tobytes(), self._metadata(r.metadata)) for r in records]
        try:
            self._connection.execute("BEGIN IMMEDIATE")
            sql = "INSERT OR REPLACE INTO vectors(collection,id,text,embedding,metadata) VALUES(?,?,?,?,?)" if upsert else "INSERT INTO vectors(collection,id,text,embedding,metadata) VALUES(?,?,?,?,?)"
            self._connection.executemany(sql, [(self.config.collection_name, *r) for r in prepared])
            self._connection.execute("COMMIT")
        except Exception as exc:
            try: self._connection.execute("ROLLBACK")
            except Exception: pass
            if isinstance(exc, sqlite3.IntegrityError) and not upsert: raise VectorStoreError("Records already exist. Use upsert to replace them.") from exc
            raise VectorStoreError(f"Database write failed: {exc}") from exc

    def _rows(self, ids: list[str] | None = None):
        if ids is None: return self._connection.execute("SELECT id,text,embedding,metadata FROM vectors WHERE collection=?", (self.config.collection_name,))
        marks=','.join('?' for _ in ids); return self._connection.execute(f"SELECT id,text,embedding,metadata FROM vectors WHERE collection=? AND id IN ({marks})", (self.config.collection_name, *ids)).fetchall()

    def search(self, query_embedding: NDArray[np.float32], top_k: int = 5, where: dict[str, Any] | None = None) -> list[SearchResult]:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1: raise VectorStoreError("top_k must be a positive integer.")
        query=self._embedding(query_embedding).astype(np.float64); qnorm=float(np.linalg.norm(query)); heap=[]
        cursor = self._rows()
        while True:
            rows = cursor.fetchmany(128)
            if not rows:
                break
            for rid,text,blob,raw in rows:
                try: metadata=json.loads(raw); vector=np.frombuffer(blob,dtype=np.float32)
                except (ValueError, json.JSONDecodeError, TypeError) as exc: raise VectorStoreError("Stored vector state is malformed.") from exc
                if not isinstance(metadata, dict) or any(not isinstance(k, str) or not k.strip() or not _scalar(v) for k, v in metadata.items()):
                    raise VectorStoreError("Stored metadata state is malformed.")
                if len(blob) != self.embedding_dimensions * np.dtype(np.float32).itemsize or vector.size != self.embedding_dimensions or not np.isfinite(vector).all() or not np.any(vector): raise VectorStoreError("Stored vector state is incompatible.")
                if where is not None and not _matches(metadata, where): continue
                similarity=float(np.dot(query, vector.astype(np.float64))/(qnorm*np.linalg.norm(vector.astype(np.float64))))
                similarity=float(np.clip(similarity,-1.0,1.0)); candidate=(similarity, rid, SearchResult(rid,text,float(1.0-similarity),similarity,metadata))
                if len(heap) < top_k: heapq.heappush(heap, (similarity, _ReverseId(rid), candidate[2]))
                elif (similarity > heap[0][0]) or (similarity == heap[0][0] and rid < heap[0][1].value): heapq.heapreplace(heap, (similarity, _ReverseId(rid), candidate[2]))
        results=[item[2] for item in heap]; results.sort(key=lambda r: (-r.similarity, r.id)); return results

    def _decode_metadata(self, raw: str) -> dict[str, Any]:
        try: value=json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc: raise VectorStoreError("Stored metadata state is malformed.") from exc
        if not isinstance(value, dict) or any(not isinstance(k, str) or not k.strip() or not _scalar(v) for k, v in value.items()): raise VectorStoreError("Stored metadata state is malformed.")
        return value

    def _decode_embedding(self, blob: bytes) -> np.ndarray:
        if len(blob) != self.embedding_dimensions * np.dtype(np.float32).itemsize: raise VectorStoreError("Stored vector state is incompatible.")
        vector=np.frombuffer(blob,dtype=np.float32)
        if not np.isfinite(vector).all() or not np.any(vector): raise VectorStoreError("Stored vector state is incompatible.")
        return vector

    def get(self, ids: list[str]) -> list[StoredDocument]:
        self._ids(ids); return [StoredDocument(rid,text,self._decode_metadata(raw)) for rid,text,blob,raw in self._rows(ids) if not self._decode_embedding(blob) is None]
    def delete(self, ids: list[str]) -> None:
        self._ids(ids)
        try:
            self._connection.execute("BEGIN IMMEDIATE"); marks=','.join('?' for _ in ids); self._connection.execute(f"DELETE FROM vectors WHERE collection=? AND id IN ({marks})", (self.config.collection_name,*ids)); self._connection.execute("COMMIT")
        except Exception as exc:
            try: self._connection.execute("ROLLBACK")
            except Exception: pass
            raise VectorStoreError(f"Database delete failed: {exc}") from exc
    def count(self) -> int: return int(self._connection.execute("SELECT COUNT(*) FROM vectors WHERE collection=?", (self.config.collection_name,)).fetchone()[0])
    def info(self) -> CollectionInfo: return CollectionInfo(self.config.collection_name,self.count(),self.embedding_model,self.embedding_dimensions,self.config.distance_metric,str(self.config.persist_directory))
    def inspect_vector(self, record_id: str, include_embedding: bool = False) -> dict[str, Any] | None:
        row=self._connection.execute("SELECT id,text,embedding,metadata FROM vectors WHERE collection=? AND id=?",(self.config.collection_name,record_id)).fetchone()
        if row is None: return None
        metadata=self._decode_metadata(row[3]); self._decode_embedding(row[2])
        result={"id":row[0],"text":row[1],"metadata":metadata}
        if include_embedding: result["embedding"]=np.frombuffer(row[2],dtype=np.float32).tolist()
        return result
    def close(self) -> None:
        if getattr(self,"_connection",None) is not None: self._connection.close(); self._connection=None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
