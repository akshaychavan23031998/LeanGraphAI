"""Transactional SQLite knowledge graph storage."""

import sqlite3

from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from time import monotonic, sleep

from leangraph_ai.config import GraphConfig, StorageConfig
from leangraph_ai.exceptions import GraphStoreError

from .base import BaseGraphStore
from .networkx_store import NetworkXGraphStore

from .schemas import (
    ENTITY_TYPES,
    GraphEdge,
    GraphEvidence,
    GraphNode,
    GraphStats,
    GraphTriple,
    normalize_name,
    validate_text,
)

from .serialization import (
    deserialize_edge,
    deserialize_evidence,
    deserialize_node,
    serialize_edge,
    serialize_evidence,
    serialize_node,
)


SCHEMA_VERSION = 2


SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS graph_state (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        schema_version INTEGER NOT NULL,
        revision INTEGER NOT NULL DEFAULT 0,
        node_count INTEGER NOT NULL DEFAULT 0,
        edge_count INTEGER NOT NULL DEFAULT 0,
        evidence_bytes INTEGER NOT NULL DEFAULT 0
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS graph_nodes (
        entity_id TEXT PRIMARY KEY,
        namespace TEXT NOT NULL,
        entity_type TEXT NOT NULL,
        payload TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS graph_edges (
        edge_id TEXT PRIMARY KEY,
        source_id TEXT NOT NULL,
        target_id TEXT NOT NULL,
        namespace TEXT NOT NULL,
        predicate TEXT NOT NULL,
        payload TEXT NOT NULL,
        FOREIGN KEY (source_id)
            REFERENCES graph_nodes(entity_id)
            ON DELETE CASCADE,
        FOREIGN KEY (target_id)
            REFERENCES graph_nodes(entity_id)
            ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS node_names (
        entity_id TEXT NOT NULL,
        namespace TEXT NOT NULL,
        normalized_name TEXT NOT NULL,
        PRIMARY KEY (entity_id, normalized_name),
        FOREIGN KEY (entity_id)
            REFERENCES graph_nodes(entity_id)
            ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS graph_evidence (
        evidence_id TEXT PRIMARY KEY,
        payload TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS node_evidence (
        entity_id TEXT NOT NULL,
        evidence_id TEXT NOT NULL,
        position INTEGER NOT NULL,
        citation_label TEXT NOT NULL,
        PRIMARY KEY (entity_id, evidence_id),
        FOREIGN KEY (entity_id)
            REFERENCES graph_nodes(entity_id)
            ON DELETE CASCADE,
        FOREIGN KEY (evidence_id)
            REFERENCES graph_evidence(evidence_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS edge_evidence (
        edge_id TEXT NOT NULL,
        evidence_id TEXT NOT NULL,
        position INTEGER NOT NULL,
        citation_label TEXT NOT NULL,
        PRIMARY KEY (edge_id, evidence_id),
        FOREIGN KEY (edge_id)
            REFERENCES graph_edges(edge_id)
            ON DELETE CASCADE,
        FOREIGN KEY (evidence_id)
            REFERENCES graph_evidence(evidence_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_node_names_lookup
    ON node_names(namespace, normalized_name)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_edges_source
    ON graph_edges(source_id, predicate)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_edges_target
    ON graph_edges(target_id, predicate)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_node_evidence_id
    ON node_evidence(evidence_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_edge_evidence_id
    ON edge_evidence(evidence_id)
    """,
)


class SQLiteGraphStore(BaseGraphStore):
    """Persistent graph backend with atomic SQLite mutations."""

    def __init__(
        self,
        database_path: str | Path | None = None,
        config: GraphConfig | None = None,
    ):

        self.config = config or GraphConfig()

        # Reuse existing record validation and merge policies.
        # This helper never stores the persistent graph.
        self._rules = NetworkXGraphStore(self.config)

        self.database_path = Path(
            database_path
            if database_path is not None
            else StorageConfig().graph_db_dir / "graph.sqlite3"
        ).expanduser().resolve()

        self._lock = RLock()
        self._closed = False

        self._connection = None

        try:

            self.database_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            self._connection = sqlite3.connect(
                str(self.database_path),
                timeout=30.0,
                isolation_level=None,
                check_same_thread=False,
            )

            self._connection.row_factory = sqlite3.Row

            self._connection.execute(
                "PRAGMA foreign_keys = ON"
            )

            self._connection.execute(
                "PRAGMA busy_timeout = 30000"
            )

            self._enable_wal()

            self._connection.execute(
                "PRAGMA synchronous = FULL"
            )

            self._initialize()

        except Exception:

            if self._connection is not None:
                self._connection.close()

            self._rules.close()
            self._closed = True

            raise

    def _enable_wal(self) -> None:
        """Enable WAL with bounded retries during concurrent opening."""

        connection = self._connection
        deadline = monotonic() + 30.0
        delay = 0.01
        last_error = None

        try:
            while True:
                remaining = deadline - monotonic()

                if remaining <= 0:
                    raise GraphStoreError(
                        "Timed out enabling SQLite WAL mode."
                    ) from last_error

                # Bound each SQLite busy-handler wait so the outer
                # retry deadline is not multiplied by a full timeout.
                timeout_ms = max(1, min(250, int(remaining * 1000)))
                connection.execute(
                    f"PRAGMA busy_timeout = {timeout_ms}"
                )

                try:
                    mode = connection.execute(
                        "PRAGMA journal_mode"
                    ).fetchone()[0]

                    if mode.lower() == "wal":
                        return

                    mode = connection.execute(
                        "PRAGMA journal_mode = WAL"
                    ).fetchone()[0]

                    if mode.lower() == "wal":
                        return

                    last_error = None

                except sqlite3.OperationalError as exc:
                    code = getattr(exc, "sqlite_errorcode", None)

                    if code is None or (code & 0xFF) not in (
                        sqlite3.SQLITE_BUSY,
                        sqlite3.SQLITE_LOCKED,
                    ):
                        raise

                    last_error = exc

                remaining = deadline - monotonic()
                if remaining > 0:
                    sleep(min(delay, remaining))
                    delay = min(delay * 2, 0.25)

        finally:
            # Restore the normal timeout for graph transactions.
            connection.execute("PRAGMA busy_timeout = 30000")

    def _ensure_open(self):

        if self._closed:

            raise GraphStoreError(
                "Graph store is closed."
            )

    @contextmanager
    def _transaction(self, *, write=False):

        with self._lock:

            self._ensure_open()

            connection = self._connection

            try:

                connection.execute(
                    "BEGIN IMMEDIATE" if write else "BEGIN"
                )

                yield connection

                connection.commit()

            except BaseException as exc:

                if connection.in_transaction:
                    connection.rollback()

                if isinstance(exc, sqlite3.Error):

                    raise GraphStoreError(
                        f"SQLite graph operation failed: {exc}"
                    ) from exc

                raise

    def _initialize(self):

        with self._transaction(write=True) as db:

            db.execute(SCHEMA[0])

            state = db.execute(
                "SELECT * FROM graph_state WHERE id = 1"
            ).fetchone()

            if state is not None:

                if state["schema_version"] != SCHEMA_VERSION:

                    raise GraphStoreError(
                        "Unsupported graph database schema version. "
                        "Version 2 requires full source provenance. "
                        "Use a new database or rebuild from original sources; "
                        "the existing database has not been migrated."
                    )

            for statement in SCHEMA[1:]:
                db.execute(statement)

            db.execute(
                """
                INSERT OR IGNORE INTO graph_state
                (id, schema_version)
                VALUES (1, ?)
                """,
                (SCHEMA_VERSION,),
            )

    @staticmethod
    def _state(db):

        return db.execute(
            "SELECT * FROM graph_state WHERE id = 1"
        ).fetchone()

    @staticmethod
    def _record_bytes(record):

        if record is None:
            return 0

        return sum(
            len(item.text.encode("utf-8"))
            for item in record.evidence
        )

    def _read_evidence(
        self,
        db,
        record_id,
        *,
        is_node,
    ):

        from dataclasses import replace

        if is_node:

            sql = """
                SELECT e.payload, l.citation_label
                FROM node_evidence AS l
                JOIN graph_evidence AS e
                  ON e.evidence_id = l.evidence_id
                WHERE l.entity_id = ?
                ORDER BY l.position
            """

        else:

            sql = """
                SELECT e.payload, l.citation_label
                FROM edge_evidence AS l
                JOIN graph_evidence AS e
                  ON e.evidence_id = l.evidence_id
                WHERE l.edge_id = ?
                ORDER BY l.position
            """

        records = []

        for row in db.execute(sql, (record_id,)):

            evidence = deserialize_evidence(
                row["payload"]
            )

            evidence = replace(
                evidence,
                citation=replace(
                    evidence.citation,
                    citation_id=row["citation_label"],
                ),
            )

            records.append(evidence)

        return tuple(records)

    def _get_node(self, db, entity_id):

        row = db.execute(
            """
            SELECT payload FROM graph_nodes
            WHERE entity_id = ?
            """,
            (entity_id,),
        ).fetchone()

        if row is None:
            return None

        return deserialize_node(
            row["payload"],
            self._read_evidence(
                db,
                entity_id,
                is_node=True,
            ),
        )

    def _get_edge(self, db, edge_id):

        row = db.execute(
            """
            SELECT payload FROM graph_edges
            WHERE edge_id = ?
            """,
            (edge_id,),
        ).fetchone()

        if row is None:
            return None

        return deserialize_edge(
            row["payload"],
            self._read_evidence(
                db,
                edge_id,
                is_node=False,
            ),
        )

    def _write_evidence(
        self,
        db,
        record_id,
        evidence,
        *,
        is_node,
    ):

        if is_node:

            delete_sql = """
                DELETE FROM node_evidence
                WHERE entity_id = ?
            """

            insert_sql = """
                INSERT INTO node_evidence
                (entity_id, evidence_id, position, citation_label)
                VALUES (?, ?, ?, ?)
            """

        else:

            delete_sql = """
                DELETE FROM edge_evidence
                WHERE edge_id = ?
            """

            insert_sql = """
                INSERT INTO edge_evidence
                (edge_id, evidence_id, position, citation_label)
                VALUES (?, ?, ?, ?)
            """

        db.execute(delete_sql, (record_id,))

        for position, item in enumerate(evidence):

            db.execute(
                """
                INSERT OR IGNORE INTO graph_evidence
                (evidence_id, payload)
                VALUES (?, ?)
                """,
                (
                    item.evidence_id,
                    serialize_evidence(item),
                ),
            )

            db.execute(
                insert_sql,
                (
                    record_id,
                    item.evidence_id,
                    position,
                    item.citation.citation_id,
                ),
            )

    def _put_node(self, db, node):

        db.execute(
            """
            INSERT INTO graph_nodes
            (entity_id, namespace, entity_type, payload)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(entity_id)
            DO UPDATE SET
                namespace = excluded.namespace,
                entity_type = excluded.entity_type,
                payload = excluded.payload
            """,
            (
                node.entity_id,
                node.namespace,
                node.entity_type,
                serialize_node(node),
            ),
        )

        db.execute(
            """
            DELETE FROM node_names
            WHERE entity_id = ?
            """,
            (node.entity_id,),
        )

        names = {
            normalize_name(node.name),
            *(
                normalize_name(alias)
                for alias in node.aliases
            ),
        }

        db.executemany(
            """
            INSERT INTO node_names
            (entity_id, namespace, normalized_name)
            VALUES (?, ?, ?)
            """,
            [
                (
                    node.entity_id,
                    node.namespace,
                    name,
                )
                for name in sorted(names)
            ],
        )

        self._write_evidence(
            db,
            node.entity_id,
            node.evidence,
            is_node=True,
        )

    def _put_edge(self, db, edge):

        db.execute(
            """
            INSERT INTO graph_edges
            (
                edge_id, source_id, target_id,
                namespace, predicate, payload
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(edge_id)
            DO UPDATE SET payload = excluded.payload
            """,
            (
                edge.edge_id,
                edge.source_id,
                edge.target_id,
                edge.namespace,
                edge.predicate,
                serialize_edge(edge),
            ),
        )

        self._write_evidence(
            db,
            edge.edge_id,
            edge.evidence,
            is_node=False,
        )

    @staticmethod
    def _cleanup_evidence(db):

        db.execute(
            """
            DELETE FROM graph_evidence
            WHERE NOT EXISTS (
                SELECT 1 FROM node_evidence
                WHERE node_evidence.evidence_id
                    = graph_evidence.evidence_id
            )
            AND NOT EXISTS (
                SELECT 1 FROM edge_evidence
                WHERE edge_evidence.evidence_id
                    = graph_evidence.evidence_id
            )
            """
        )

    @staticmethod
    def _advance_state(
        db,
        *,
        nodes=0,
        edges=0,
        evidence_bytes=0,
    ):

        db.execute(
            """
            UPDATE graph_state
            SET revision = revision + 1,
                node_count = node_count + ?,
                edge_count = edge_count + ?,
                evidence_bytes = evidence_bytes + ?
            WHERE id = 1
            """,
            (nodes, edges, evidence_bytes),
        )

    def _apply(self, db, nodes, edge=None):

        old_nodes = {
            identifier: self._get_node(db, identifier)
            for identifier in nodes
        }

        changed_nodes = {
            identifier: node
            for identifier, node in nodes.items()
            if node != old_nodes[identifier]
        }

        old_edge = (
            self._get_edge(db, edge.edge_id)
            if edge is not None
            else None
        )

        edge_changed = (
            edge is not None and edge != old_edge
        )

        if not changed_nodes and not edge_changed:
            return

        node_delta = sum(
            old_nodes[identifier] is None
            for identifier in changed_nodes
        )

        edge_delta = int(
            edge_changed and old_edge is None
        )

        byte_delta = sum(
            self._record_bytes(node)
            - self._record_bytes(old_nodes[identifier])
            for identifier, node in changed_nodes.items()
        )

        if edge_changed:

            byte_delta += (
                self._record_bytes(edge)
                - self._record_bytes(old_edge)
            )

        state = self._state(db)

        if (
            state["node_count"] + node_delta
            > self.config.max_nodes
        ):

            raise GraphStoreError(
                "Graph node limit exceeded."
            )

        if (
            state["edge_count"] + edge_delta
            > self.config.max_edges
        ):

            raise GraphStoreError(
                "Graph edge limit exceeded."
            )

        if (
            state["evidence_bytes"] + byte_delta
            > self.config.max_total_evidence_bytes
        ):

            raise GraphStoreError(
                "Graph evidence byte limit exceeded."
            )

        for node in changed_nodes.values():
            self._put_node(db, node)

        if edge_changed:
            self._put_edge(db, edge)

        self._advance_state(
            db,
            nodes=node_delta,
            edges=edge_delta,
            evidence_bytes=byte_delta,
        )

    def add_node(self, node: GraphNode) -> GraphNode:

        if not isinstance(node, GraphNode):

            raise GraphStoreError(
                "Expected a GraphNode instance."
            )

        with self._transaction(write=True) as db:

            prepared = self._rules._prepare_node(
                node,
                self._get_node(db, node.entity_id),
            )

            self._apply(
                db,
                {prepared.entity_id: prepared},
            )

            return prepared

    def add_edge(self, edge: GraphEdge) -> GraphEdge:

        if not isinstance(edge, GraphEdge):

            raise GraphStoreError(
                "Expected a GraphEdge instance."
            )

        with self._transaction(write=True) as db:

            prepared = self._rules._prepare_edge(
                edge,
                self._get_edge(db, edge.edge_id),
                self._get_node(db, edge.source_id),
                self._get_node(db, edge.target_id),
            )

            self._apply(db, {}, prepared)

            return prepared

    def add_triple(
        self,
        triple: GraphTriple,
    ) -> GraphTriple:

        if not isinstance(triple, GraphTriple):

            raise GraphStoreError(
                "Expected a GraphTriple instance."
            )

        with self._transaction(write=True) as db:

            prepared_nodes = {}

            for node in (triple.subject, triple.object):

                existing = prepared_nodes.get(
                    node.entity_id
                )

                if existing is None:

                    existing = self._get_node(
                        db,
                        node.entity_id,
                    )

                prepared_nodes[node.entity_id] = (
                    self._rules._prepare_node(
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

            edge = self._rules._prepare_edge(
                triple.relationship,
                self._get_edge(
                    db,
                    triple.relationship.edge_id,
                ),
                source,
                target,
            )

            result = GraphTriple(
                subject=source,
                relationship=edge,
                object=target,
            )

            self._apply(db, prepared_nodes, edge)

            return result

    def get_node(
        self,
        entity_id: str,
    ) -> GraphNode | None:

        validate_text(entity_id, "entity_id")

        with self._transaction() as db:

            return self._get_node(db, entity_id)

    def get_edge(
        self,
        edge_id: str,
    ) -> GraphEdge | None:

        validate_text(edge_id, "edge_id")

        with self._transaction() as db:

            return self._get_edge(db, edge_id)

    def find_nodes(
        self,
        name: str,
        namespace: str = "default",
        entity_type: str | None = None,
    ) -> list[GraphNode]:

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

        sql = """
            SELECT n.entity_id
            FROM node_names AS a
            JOIN graph_nodes AS n
              ON n.entity_id = a.entity_id
            WHERE a.namespace = ?
              AND a.normalized_name = ?
        """

        params = [namespace, normalized]

        if entity_type is not None:

            sql += " AND n.entity_type = ?"
            params.append(entity_type)

        sql += " ORDER BY n.entity_id"

        with self._transaction() as db:

            return [
                self._get_node(db, row["entity_id"])
                for row in db.execute(sql, params)
            ]

    def _find_edges(
        self,
        db,
        entity_id,
        predicate,
        *,
        incoming,
        limit=None,
    ):

        # Column names are selected internally, never
        # interpolated from user input.
        column = "target_id" if incoming else "source_id"

        sql = f"""
            SELECT edge_id FROM graph_edges
            WHERE {column} = ?
        """

        params = [entity_id]

        if predicate is not None:

            sql += " AND predicate = ?"

            params.append(
                self._rules._canonical_predicate(predicate)
            )

        sql += " ORDER BY edge_id"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)

        return [
            self._get_edge(db, row["edge_id"])
            for row in db.execute(sql, params)
        ]

    def outgoing_edges(
        self,
        entity_id: str,
        predicate: str | None = None,
    ) -> list[GraphEdge]:

        validate_text(entity_id, "entity_id")

        with self._transaction() as db:

            return self._find_edges(
                db,
                entity_id,
                predicate,
                incoming=False,
            )

    def incoming_edges(
        self,
        entity_id: str,
        predicate: str | None = None,
    ) -> list[GraphEdge]:

        validate_text(entity_id, "entity_id")

        with self._transaction() as db:

            return self._find_edges(
                db,
                entity_id,
                predicate,
                incoming=True,
            )

    def bounded_edges(
        self, entity_id: str, predicate: str | None = None,
        *, incoming: bool = False, limit: int = 513,
    ) -> list[GraphEdge]:
        """Limit SQL rows before loading edge payloads and evidence."""
        self._validate_adjacency_limit(limit, incoming)
        validate_text(entity_id, "entity_id")
        with self._transaction() as db:
            return self._find_edges(db, entity_id, predicate, incoming=incoming, limit=limit)

    def remove_edge(self, edge_id: str) -> bool:

        validate_text(edge_id, "edge_id")

        with self._transaction(write=True) as db:

            edge = self._get_edge(db, edge_id)

            if edge is None:
                return False

            db.execute(
                "DELETE FROM graph_edges WHERE edge_id = ?",
                (edge_id,),
            )

            self._cleanup_evidence(db)

            self._advance_state(
                db,
                edges=-1,
                evidence_bytes=-self._record_bytes(edge),
            )

            return True

    def remove_node(self, entity_id: str) -> bool:

        validate_text(entity_id, "entity_id")

        with self._transaction(write=True) as db:

            node = self._get_node(db, entity_id)

            if node is None:
                return False

            incident = {
                edge.edge_id: edge
                for edge in (
                    self._find_edges(
                        db,
                        entity_id,
                        None,
                        incoming=False,
                    )
                    + self._find_edges(
                        db,
                        entity_id,
                        None,
                        incoming=True,
                    )
                )
            }

            removed_bytes = (
                self._record_bytes(node)
                + sum(
                    self._record_bytes(edge)
                    for edge in incident.values()
                )
            )

            # Foreign keys cascade to incident edges,
            # alias indexes and evidence associations.
            db.execute(
                "DELETE FROM graph_nodes WHERE entity_id = ?",
                (entity_id,),
            )

            self._cleanup_evidence(db)

            self._advance_state(
                db,
                nodes=-1,
                edges=-len(incident),
                evidence_bytes=-removed_bytes,
            )

            return True

    @property
    def revision(self) -> int:

        with self._transaction() as db:

            return self._state(db)["revision"]

    @property
    def evidence_bytes(self) -> int:

        with self._transaction() as db:

            return self._state(db)["evidence_bytes"]

    def stats(self) -> GraphStats:

        with self._transaction() as db:

            state = self._state(db)

            evidence_count = db.execute(
                "SELECT COUNT(*) FROM graph_evidence"
            ).fetchone()[0]

            return GraphStats(
                node_count=state["node_count"],
                edge_count=state["edge_count"],
                evidence_count=evidence_count,
                corpus_version=0,
            )

    def verify_integrity(self) -> bool:
        """Check database structure and stored accounting."""

        with self._transaction() as db:

            checks = db.execute(
                "PRAGMA integrity_check"
            ).fetchall()

            if any(row[0] != "ok" for row in checks):
                return False

            if db.execute(
                "PRAGMA foreign_key_check"
            ).fetchone() is not None:

                return False

            state = self._state(db)

            nodes = db.execute(
                "SELECT entity_id FROM graph_nodes"
            ).fetchall()

            edges = db.execute(
                "SELECT edge_id FROM graph_edges"
            ).fetchall()

            if len(nodes) != state["node_count"]:
                return False

            if len(edges) != state["edge_count"]:
                return False

            calculated_bytes = sum(
                self._record_bytes(
                    self._get_node(db, row["entity_id"])
                )
                for row in nodes
            )

            calculated_bytes += sum(
                self._record_bytes(
                    self._get_edge(db, row["edge_id"])
                )
                for row in edges
            )

            if calculated_bytes != state["evidence_bytes"]:
                return False

            orphan = db.execute(
                """
                SELECT 1 FROM graph_evidence AS e
                WHERE NOT EXISTS (
                    SELECT 1 FROM node_evidence AS n
                    WHERE n.evidence_id = e.evidence_id
                )
                AND NOT EXISTS (
                    SELECT 1 FROM edge_evidence AS r
                    WHERE r.evidence_id = e.evidence_id
                )
                LIMIT 1
                """
            ).fetchone()

            return orphan is None

    def close(self) -> None:

        with self._lock:

            if self._closed:
                return

            self._connection.close()
            self._rules.close()

            self._closed = True
