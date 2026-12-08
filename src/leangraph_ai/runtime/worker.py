
"""Spawned, single-corpus worker.

All heavyweight imports live in the child.

Each worker owns fresh derived stores; only the parent
publishes a manifest.

Windows Chroma handles are released by process exit
before directory cleanup.

The default application engine supports deterministic
automatic graph-to-vector fallback.

Local model generation remains explicitly opt-in.
"""

from contextlib import ExitStack, closing
from dataclasses import asdict, fields
from hashlib import sha256

import json
import os

from pathlib import Path

import sqlite3
import tempfile

from time import perf_counter


# =====================================================================
# Application constants
# =====================================================================


MODES = (
    "auto",
    "vector",
    "graph",
    "hybrid",
)


TOOLS = (
    "calculate",
    "list_documents",
    "ask_documents",
)


NAMESPACE = "app"


from .resources import PROJECT, require_evaluation_root


# =====================================================================
# Local model registry
# =====================================================================


def _models(registrations):
    """Create a local-only model registry.

    Cloud models and models that are not installed
    locally are not eligible for generation.
    """

    from leangraph_ai.config import (
        GenerationConfig,
    )

    from leangraph_ai.models import (
        ModelRegistry,
        ModelRegistration,
        OllamaProvider,
    )

    from leangraph_ai.exceptions import (
        ModelNotFoundError,
    )

    class LocalModelProvider(OllamaProvider):

        def generate(self, request):

            name = request.model

            if (
                not name

                or "cloud"
                in name.casefold().split(":")[-1]

                or not any(
                    model.name == name

                    and model.size_bytes > 0

                    and model.digest

                    for model in self.list_models()
                )
            ):

                raise ModelNotFoundError(
                    "Only a locally installed "
                    "model is eligible."
                )

            return super().generate(
                request
            )

    registry = ModelRegistry()

    registry.add_provider(
        LocalModelProvider(
            GenerationConfig(
                allow_cloud=False,
                timeout_seconds=120,
            )
        )
    )

    for row in registrations:

        registry.register(
            ModelRegistration(**row),
            verify_installed=False,
        )

    return registry


# =====================================================================
# Graph path serialization
# =====================================================================


def _path(path):
    """Convert a graph traversal path into JSON-compatible data."""

    return {

        "nodes": [

            {
                "entity_id": node.entity_id,

                "name": node.name,

                "entity_type": node.entity_type,
            }

            for node in path.nodes
        ],

        "edges": [

            {
                "edge_id": edge.edge_id,

                "source_id": edge.source_id,

                "target_id": edge.target_id,

                "predicate": edge.predicate,

                "direction": direction,
            }

            for edge, direction in zip(
                path.edges,
                path.directions,
            )
        ],

        "hops": path.hop_count,
    }


# =====================================================================
# Hybrid answer serialization
# =====================================================================


def _answer(result):
    """Convert HybridResult into a JSON-compatible API response.

    Automatically includes dataclass fields such as:

        selected_route
        fallback_attempted
        fallback_reason

    Evidence, citations and graph paths are serialized
    separately to preserve their structure.
    """

    data = {

        field.name: getattr(
            result,
            field.name,
        )

        for field in fields(result)

        if field.name not in (
            "paths",
            "evidence",
        )
    }

    data["evidence"] = [

        asdict(evidence)

        for evidence in result.evidence
    ]

    data["paths"] = [

        _path(path)

        for path in result.paths
    ]

    data["citations"] = [

        asdict(citation)

        for citation in result.citations
    ]

    return data


# =====================================================================
# Empty corpus response
# =====================================================================


def _empty_answer(data):
    """Return a consistent response when no PDFs are indexed.

    No retrieval, graph traversal, embedding inference or
    generation has occurred.
    """

    return {

        "question": data["question"],

        "mode": data["mode"],

        "status": "unresolved",

        "answer": (
            "No indexed documents. "
            "Upload a PDF first."
        ),

        "reason": "Empty corpus.",

        "citations": [],

        "evidence": [],

        "paths": [],

        "elapsed_ms": 0,

        "embedding_calls": 0,

        "vector_queries": 0,

        "llm_calls": 0,

        "tokens": 0,

        "graph_searches": 0,

        "graph_expansions": 0,

        "graph_edges_examined": 0,

        "literal_scan_chunks": 0,

        "vector_source": None,

        # -------------------------------------------------------------
        # Project 12.24 — Routing diagnostics
        # -------------------------------------------------------------

        "selected_route": "none",

        "fallback_attempted": False,

        "fallback_reason": "",
    }


# =====================================================================
# Single-corpus application runtime
# =====================================================================


class Runtime:
    """Own an isolated derived corpus and retrieval runtime.

    Each runtime owns:

        Document processing
        Vector indexing
        Knowledge graph
        Semantic document search
        Hybrid retrieval
        Tools and agents

    The parent process controls manifest publication.
    """

    def __init__(
        self,
        root,
        entries,
        stack,
    ):

        self.root = Path(root)
        self.inspector_entries = {e["id"]: dict(e) for e in entries}

        self.engine = None

        self.search = None

        self.graph = None

        self.documents = []

        self.chunks = {}

        self.warnings = []

        self.stats = {

            "node_count": 0,

            "edge_count": 0,

            "evidence_count": 0,

            "chunk_count": 0,
        }

        # -------------------------------------------------------------
        # Empty workspace
        # -------------------------------------------------------------

        if not entries:

            return

        # -------------------------------------------------------------
        # Heavyweight imports remain inside the child process
        # -------------------------------------------------------------

        from leangraph_ai.config import (

            CacheConfig,

            DocumentConfig,

            IndexConfig,

            VectorStoreConfig,

            IntelligentRAGConfig,
        )

        from leangraph_ai.documents import (
            DocumentEngine,
        )

        from leangraph_ai.extraction import (
            IngestionConfig,
        )

        from leangraph_ai.graph import (
            SQLiteGraphStore,
        )

        from leangraph_ai.hybrid import (
            HybridEngine,
        )

        from leangraph_ai.indexing import (
            IndexEngine,
        )

        from leangraph_ai.rag import (
            IntelligentRAGEngine,
        )

        from leangraph_ai.resolution import (

            ContextualRelationshipExtractor,

        )

        from leangraph_ai.retrieval.document_search import (
            DocumentSearch,
        )

        from leangraph_ai.vector_store import (
            VectorStoreEngine,
        )

        from leangraph_ai.models.resources import (
            ResourceGuard,
        )

        start = perf_counter()

        # -------------------------------------------------------------
        # Resource protection
        # -------------------------------------------------------------

        ResourceGuard().check()

        # -------------------------------------------------------------
        # Document processing configuration
        # -------------------------------------------------------------

        document_config = DocumentConfig(

            registry_path=(
                self.root
                / "documents.sqlite3"
            ),

            local_files_only=True,
        )

        # -------------------------------------------------------------
        # Index configuration
        # -------------------------------------------------------------

        index_config = IndexConfig(

            registry_path=(
                self.root
                / "index.sqlite3"
            ),
        )

        # -------------------------------------------------------------
        # Vector store configuration
        # -------------------------------------------------------------

        vector_config = VectorStoreConfig(

            persist_directory=(
                self.root
                / "vectors"
            ),

            collection_name=(
                index_config.collection_name
            ),
        )

        # -------------------------------------------------------------
        # Initialize document engine
        # -------------------------------------------------------------

        self.inspector_processing = {
            'chunk_size_tokens': document_config.chunk_size_tokens,
            'chunk_overlap_tokens': document_config.chunk_overlap_tokens,
            'tokenizer_model': document_config.tokenizer_model,
            'tokenizer_revision': document_config.tokenizer_revision,
            'embedding_max_sequence_length': document_config.embedding_max_sequence_length,
            'default_top_k': index_config.default_top_k,
            'min_similarity': index_config.min_similarity,
        }
        documents = stack.enter_context(

            DocumentEngine(
                config=document_config,
            )
        )

        self.inspector_loader = documents.loader

        # -------------------------------------------------------------
        # Initialize persistent knowledge graph
        # -------------------------------------------------------------

        self.graph = stack.enter_context(

            SQLiteGraphStore(
                self.root
                / "graph.sqlite3"
            )
        )

        # -------------------------------------------------------------
        # Initialize general-purpose contextual extraction
        #
        # No project-specific vocabulary is hardcoded.
        # -------------------------------------------------------------

        # -------------------------------------------------------------
        # Initialize vector store
        # -------------------------------------------------------------

        vectors = stack.enter_context(

            VectorStoreEngine(

                config=vector_config,

                embedding_revision="unspecified",
            )
        )

        # -------------------------------------------------------------
        # Initialize indexing engine
        # -------------------------------------------------------------

        index = IndexEngine(

            document_engine=documents,

            vector_engine=vectors,

            config=index_config,
        )

        # -------------------------------------------------------------
        # Initialize graph ingestion engine
        # -------------------------------------------------------------

        processed_documents = []

        # =============================================================
        # Process every source document
        # =============================================================

        for entry in entries:

            path = Path(
                entry["path"]
            )

            # ---------------------------------------------------------
            # Extract PDF text and create source chunks
            # ---------------------------------------------------------

            processed = documents.process(

                path,

                force_reprocess=True,
            )

            # ---------------------------------------------------------
            # Verify source identity
            # ---------------------------------------------------------

            if (
                processed.record.content_hash
                != entry["sha256"]
            ):

                raise ValueError(
                    "Source changed"
                )

            # ---------------------------------------------------------
            # Store exact source chunks in the runtime catalog
            # ---------------------------------------------------------

            self.chunks.update(

                (
                    chunk.id,
                    chunk,
                )

                for chunk in processed.chunks
            )

            # ---------------------------------------------------------
            # Create embeddings and publish vector index records
            # ---------------------------------------------------------

            indexed = index.index(
                path
            )

            if (
                indexed.indexed_chunks
                != len(processed.chunks)
            ):

                raise ValueError(
                    "Chunk count mismatch"
                )

            # ---------------------------------------------------------
            # Extract entities and relationships
            # ---------------------------------------------------------

            processed_documents.append(processed)

            # ---------------------------------------------------------
            # Register application document metadata
            # ---------------------------------------------------------

            self.documents.append({

                "id": entry["id"],

                "engine_document_id": (
                    processed.record.document_id
                ),

                "filename": entry["filename"],

                "sha256": entry["sha256"],

                "pages": (
                    processed.record.page_count
                ),

                "chunks": len(
                    processed.chunks
                ),
            })

        # -------------------------------------------------------------
        # Validate graph integrity before publishing runtime
        # -------------------------------------------------------------

        from leangraph_ai.extraction.corpus_profile import (
            discover_vocabulary, CorpusGraphIngestionEngine,
        )
        vocabulary = discover_vocabulary(self.chunks.values(), namespace=NAMESPACE)
        extractor = stack.enter_context(ContextualRelationshipExtractor(vocabulary, use_default_rules=True))
        ingestion = CorpusGraphIngestionEngine(documents, self.graph, extractor, IngestionConfig(namespace=NAMESPACE))
        for processed in processed_documents:
            result = ingestion.ingest_processed(processed)
            self.warnings.extend(result.warnings)

        if not self.graph.verify_integrity():

            raise ValueError(
                "Graph integrity failure"
            )

        # =============================================================
        # Initialize document search
        # =============================================================

        self.search = DocumentSearch(

            index_engine=index,

            cache_config=CacheConfig(

                enabled=True,

                semantic_cache_enabled=False,

                database_path=(
                    self.root
                    / "cache.sqlite3"
                ),
            ),
        )

        # =============================================================
        # Initialize deterministic RAG
        # =============================================================

        rag = IntelligentRAGEngine(

            document_search=self.search,

            config=IntelligentRAGConfig(

                generation_enabled=False,
                detailed_inference_enabled=True,
            ),
        )

        # =============================================================
        # Project 12.24 — Automatic retrieval routing
        #
        # The application explicitly enables bounded vector
        # fallback for eligible unresolved graph queries.
        #
        # Generation remains disabled.
        #
        # Graph conflicts, ambiguous identities and incomplete
        # traversals cannot be overridden by fallback.
        # =============================================================

        self.engine = HybridEngine(

            self.graph,

            rag,

            self.chunks,

            namespace=NAMESPACE,

            auto_vector_fallback=True,
            extended_facts=True,
        )

        # -------------------------------------------------------------
        # Publish runtime statistics
        # -------------------------------------------------------------

        self.stats = (

            asdict(
                self.graph.stats()
            )

            | {

                "chunk_count": len(
                    self.chunks
                ),

                "build_ms": (
                    perf_counter()
                    - start
                ) * 1000,
            }
        )

    # =================================================================
    # Graph visualization data
    # =================================================================

    def graph_data(self):
        """Return a bounded read-only graph projection.

        Detailed graph evidence is fetched on demand.
        """

        if self.graph is None:

            return {

                "nodes": [],

                "edges": [],

                "truncated": False,
            }

        with closing(

            sqlite3.connect(
                self.root
                / "graph.sqlite3"
            )

        ) as database:

            database.execute(
                "PRAGMA query_only=ON"
            )

            nodes = [

                json.loads(row[0])

                for row in database.execute(

                    "SELECT payload "
                    "FROM graph_nodes "
                    "ORDER BY entity_id "
                    "LIMIT 1000"
                )
            ]

            ids = {

                node["entity_id"]

                for node in nodes
            }

            edges = [

                edge

                for (payload,) in database.execute(

                    "SELECT payload "
                    "FROM graph_edges "
                    "ORDER BY edge_id"
                )

                if (

                    edge := json.loads(
                        payload
                    )
                )["source_id"] in ids

                and edge["target_id"] in ids

            ][:3000]

        return {

            "nodes": nodes,

            "edges": edges,

            "truncated": (

                len(nodes)
                < self.stats["node_count"]

                or len(edges)
                < self.stats["edge_count"]
            ),
        }

    # =================================================================
    # Runtime operation dispatcher
    # =================================================================

    def dispatch(
        self,
        op,
        data,
    ):
        """Dispatch an approved runtime operation."""

        # =============================================================
        # Workspace overview
        # =============================================================

        if op.startswith("inspector_"):
            from .inspector import Inspector
            return Inspector(self).dispatch(op.removeprefix("inspector_"), data)

        if op == "overview":

            return self.stats | {

                "documents": self.documents,

                "warnings": self.warnings[:100],
            }

        # =============================================================
        # Knowledge graph visualization
        # =============================================================

        if op == "graph":

            return self.graph_data()

        # =============================================================
        # Individual graph node or edge
        # =============================================================

        if op == "graph_item":

            if self.graph is None:

                return None

            item = (

                self.graph.get_node(
                    data["id"]
                )

                if data["kind"] == "node"

                else self.graph.get_edge(
                    data["id"]
                )
            )

            return (

                asdict(item)

                if item is not None

                else None
            )

        # =============================================================
        # Graph traversal
        # =============================================================

        if op == "traverse":

            from leangraph_ai.traversal import (

                GraphTraversalEngine,

                TraversalRequest,

                TraversalConfig,
            )

            if self.graph is None:

                return {

                    "paths": [],

                    "complete": True,

                    "stop_reason": None,

                    "expansions": 0,

                    "edges_examined": 0,
                }

            result = GraphTraversalEngine(

                self.graph

            ).search(

                TraversalRequest(

                    start_id=data["start_id"],

                    target_id=data["target_id"],

                    namespace=NAMESPACE,

                    direction=data["direction"],

                    shortest_only=True,

                    config=TraversalConfig(

                        max_hops=data["max_hops"],

                        max_paths=16,
                    ),
                )
            )

            return {

                "paths": [

                    _path(path)

                    for path in result.paths
                ],

                "complete": result.complete,

                "stop_reason": result.stop_reason,

                "expansions": result.expansions,

                "edges_examined": (
                    result.edges_examined
                ),
            }

        # =============================================================
        # Installed local models
        # =============================================================

        if op == "models_installed":

            return [

                asdict(model)

                for model in (

                    _models([])

                    .get_provider("ollama")

                    .list_models()
                )
            ]

        # =============================================================
        # Empty corpus question handling
        # =============================================================

        if (
            op == "ask"

            and self.engine is None
        ):

            return _empty_answer(
                data
            )

        # =============================================================
        # Tools, agents and observability
        # =============================================================

        from leangraph_ai.tools import (

            create_registry,

            ToolSession,
        )

        from leangraph_ai.agents import (
            AgentEngine,
        )

        from leangraph_ai.observability import (
            TraceRecorder,
        )

        registry = create_registry(
            self.engine
        )

        allowed = (

            TOOLS

            if self.engine is not None

            else ("calculate",)
        )

        # =============================================================
        # Available tool schemas
        # =============================================================

        if op == "tools":

            return registry.schemas(
                allowed
            )

        # =============================================================
        # Tool execution
        # =============================================================

        if op in (
            "tool",
            "tool_json",
        ):

            session = ToolSession(

                registry,

                allowed=allowed,
            )

            result = (

                session.execute_json(
                    data["call"]
                )

                if op == "tool_json"

                else session.execute(

                    data["name"],

                    data["arguments"],
                )
            )

            return asdict(result) | {

                "output": result.output,
            }

        # =============================================================
        # Agent execution
        # =============================================================

        if op == "agent":

            result = AgentEngine(

                registry,

                allowed=allowed,

            ).run(
                data["task"]
            )

            return asdict(result) | {

                "outputs": result.outputs,

                "document_metrics": (
                    result.document_metrics
                ),

                "observations": [

                    asdict(observation) | {

                        "output": observation.output,
                    }

                    for observation in result.observations
                ],
            }

        # =============================================================
        # Question answering
        # =============================================================

        if op == "ask":

            engine = self.engine

            # ---------------------------------------------------------
            # Explicitly requested local generation
            #
            # Never select, download or start a model implicitly.
            # ---------------------------------------------------------

            if data["allow_generation"]:

                from leangraph_ai.hybrid import (
                    HybridEngine,
                )

                from leangraph_ai.rag import (
                    IntelligentRAGEngine,
                )

                from leangraph_ai.config import (
                    IntelligentRAGConfig,
                )

                model_registry = _models(
                    data["models"]
                )

                # Require an explicitly registered fast role.

                model_registry.select(
                    "fast"
                )

                rag = IntelligentRAGEngine(

                    document_search=self.search,

                    model_registry=model_registry,

                    config=IntelligentRAGConfig(

                        generation_enabled=True,
                        verified_claim_recovery=True,
                        proof_first_enabled=True,
                        context_windows_enabled=True,
                        detailed_inference_enabled=True,
                        generalized_proofs_enabled=True,
                        generated_equivalence_enabled=True,
                    ),
                )

                # Match the deterministic runtime's retrieval features.
                # Only eligible direct or verified-chain Auto misses can fall back;
                # the request and runtime must both authorize generation.
                # IntelligentRAGEngine still validates all answers.

                engine = HybridEngine(

                    self.graph,

                    rag,

                    self.chunks,

                    namespace=NAMESPACE,

                    auto_vector_fallback=True,
                    extended_facts=True,
                    adaptive_generation_fallback=True,
                )

            # ---------------------------------------------------------
            # Trace actual retrieval execution
            # ---------------------------------------------------------

            trace = TraceRecorder(
                max_events=8,
            )

            from leangraph_ai.rag.inference_policy import capture_inference

            with capture_inference() as inference, trace.span("rag") as span:

                result = engine.ask(

                    data["question"],

                    mode=data["mode"],

                    allow_generation=(
                        data["allow_generation"]
                    ),
                )

                # -----------------------------------------------------
                # Existing numeric execution metrics
                #
                # Preserve the existing TraceRecorder metric contract.
                # -----------------------------------------------------

                span.record({

                    key: getattr(
                        result,
                        key,
                    )

                    for key in (

                        "embedding_calls",

                        "vector_queries",

                        "graph_searches",

                        "llm_calls",

                        "tokens",

                        "literal_scan_chunks",

                        "graph_expansions",

                        "graph_edges_examined",
                    )
                })

            # ---------------------------------------------------------
            # Serialize the complete result.
            #
            # Routing diagnostics are returned as ordinary response
            # fields by _answer(). String diagnostic values are not
            # inserted into the numeric trace metric map.
            # ---------------------------------------------------------

            return _answer(result) | {

                "trace": trace.snapshot(),
                "inference_events": inference.events,
                "inference_events_dropped": inference.dropped,
            }

        # =============================================================
        # Reject unsupported operations
        # =============================================================

        raise ValueError(
            "Unknown operation"
        )


# =====================================================================
# Evaluation execution
# =====================================================================


def run_evaluation(
    data,
    scratch,
):
    """Reuse the checked-in evaluator.

    No user-supplied executable or arbitrary dataset path
    is accepted by this evaluation workflow.
    """

    from runpy import (
        run_path,
    )

    from leangraph_ai.evaluation import (

        EvaluationHistory,

        compare_runs,

        write_reports,

        write_comparison,
    )

    tempfile.tempdir = str(
        scratch
    )

    require_evaluation_root(PROJECT)

    runner = run_path(

        str(

            PROJECT

            / "examples"

            / "35_evaluation.py"
        )
    )

    suite = data["suite"]

    root = Path(
        data["source_root"]
    )

    # -----------------------------------------------------------------
    # Verify and copy public evaluation fixtures
    # -----------------------------------------------------------------

    if suite != "transfer":

        from leangraph_ai.evaluation import (
            load_dataset,
        )

        dataset = load_dataset(

            PROJECT

            / "datasets"

            / "project11"

            / f"{runner['SUITES'][suite]}.json"
        )

        root = (

            Path(scratch)

            / "fixtures"
        )

        root.mkdir()

        entries = {

            entry["filename"]: entry

            for entry in data["entries"]
        }

        for fixture in dataset.corpus:

            row = entries.get(
                fixture.filename
            )

            if (

                row is None

                or row["sha256"]
                != fixture.sha256
            ):

                raise ValueError(
                    "Required public evaluation "
                    "fixtures are missing"
                )

            raw = Path(
                row["path"]
            ).read_bytes()

            if (

                sha256(raw).hexdigest()

                != fixture.sha256
            ):

                raise ValueError(
                    "Fixture hash mismatch"
                )

            (

                root

                / fixture.filename

            ).write_bytes(raw)

    # -----------------------------------------------------------------
    # Execute evaluation
    # -----------------------------------------------------------------

    report = runner["run_suite"](

        suite,

        root,

        rounds=1,
    )

    output = Path(
        data["output"]
    )

    # -----------------------------------------------------------------
    # Load comparable previous evaluation
    # -----------------------------------------------------------------

    history = EvaluationHistory(

        output

        / "history.sqlite3"
    )

    previous = next(

        (

            previous_report

            for run_id in history.list(

                dataset_fingerprint=(
                    report["dataset_fingerprint"]
                )
            )

            if (

                previous_report := history.get(
                    run_id
                )
            )

            and previous_report["profile"]
            == report["profile"]

            and previous_report["rounds"]
            == report["rounds"]

            and previous_report["k"]
            == report["k"]
        ),

        None,
    )

    # -----------------------------------------------------------------
    # Compare evaluation runs
    # -----------------------------------------------------------------

    comparison = (

        compare_runs(
            previous,
            report,
        )

        if previous

        else None
    )

    # -----------------------------------------------------------------
    # Persist evaluation history and reports
    # -----------------------------------------------------------------

    history.save(
        report
    )

    write_reports(

        report,

        output / "reports",
    )

    if comparison is not None:

        write_comparison(

            comparison,

            output / "reports",
        )

    return report | {

        "comparison": comparison,
    }


# =====================================================================
# Spawned worker process entry point
# =====================================================================


def worker_main(
    connection,
    scratch,
    entries,
    evaluation=None,
):
    """Run the isolated single-corpus worker process."""

    # -----------------------------------------------------------------
    # Local-only model and embedding execution
    #
    # No model downloads or telemetry exporter.
    # Ollama generation is explicitly opt-in.
    # -----------------------------------------------------------------

    os.environ["HF_HUB_OFFLINE"] = "1"

    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    os.environ["ANONYMIZED_TELEMETRY"] = "False"

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    try:

        # -------------------------------------------------------------
        # Dedicated evaluation operation
        # -------------------------------------------------------------

        if evaluation is not None:

            connection.send(

                (

                    "ok",

                    run_evaluation(
                        evaluation,
                        scratch,
                    ),
                )
            )

            return

        # -------------------------------------------------------------
        # Initialize isolated corpus runtime
        # -------------------------------------------------------------

        with ExitStack() as stack:

            runtime = Runtime(

                scratch,

                entries,

                stack,
            )

            # ---------------------------------------------------------
            # Publish initial runtime overview to parent process
            # ---------------------------------------------------------

            connection.send(

                (

                    "ok",

                    runtime.dispatch(

                        "overview",

                        {},
                    ),
                )
            )

            # =========================================================
            # Process operation requests
            # =========================================================

            while True:

                try:

                    op, data = connection.recv()

                except EOFError:

                    return

                # -----------------------------------------------------
                # Graceful worker shutdown
                # -----------------------------------------------------

                if op == "stop":

                    return

                try:

                    result = runtime.dispatch(

                        op,

                        data,
                    )

                    # -------------------------------------------------
                    # Bound output size and reject non-finite values
                    # before crossing the process boundary.
                    # -------------------------------------------------

                    encoded = json.dumps(

                        result,

                        ensure_ascii=True,

                        allow_nan=False,
                    )

                    if (

                        len(encoded)

                        > 12 * 1024 * 1024
                    ):

                        raise ValueError(
                            "Response exceeds local budget"
                        )

                    # -------------------------------------------------
                    # Return successful response
                    # -------------------------------------------------

                    connection.send(

                        (

                            "ok",

                            result,
                        )
                    )

                except Exception as exc:

                    # Return only the exception type.
                    # Avoid exposing local source data or file paths.

                    connection.send(

                        (

                            "error",

                            type(exc).__name__,
                        )
                    )

    except (
        EOFError,
        BrokenPipeError,
    ):

        pass

    except Exception as exc:

        try:

            connection.send(

                (

                    "error",

                    type(exc).__name__,
                )
            )

        except (
            OSError,
            EOFError,
        ):

            pass

    finally:

        connection.close()
