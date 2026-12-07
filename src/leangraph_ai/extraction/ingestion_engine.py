"""Convert validated extraction candidates into graph records.

Append-only snapshot ingestion; callers must rebuild for changed corpora.
Each triple is atomic, not the entire document.
"""
from pathlib import Path
from time import perf_counter
from threading import RLock

from leangraph_ai.documents.schemas import ProcessingResult
from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.graph.base import BaseGraphStore
from leangraph_ai.graph.schemas import GraphNode, GraphEdge, GraphTriple, normalize_name
from .base import BaseExtractionProvider
from .schemas import ExtractionRequest, ExtractionResult
from .ingestion_schemas import IngestionConfig, IngestionResult


class GraphIngestionEngine:
    def __init__(self, document_engine, graph_store: BaseGraphStore,
                 provider: BaseExtractionProvider, config: IngestionConfig | None = None):
        if not isinstance(graph_store, BaseGraphStore):
            raise GraphStoreError("Expected BaseGraphStore.")
        if not isinstance(provider, BaseExtractionProvider) or provider.requires_llm:
            raise GraphStoreError("Expected a non-LLM extraction provider.")
        self.document_engine = document_engine
        self.graph_store = graph_store
        self.provider = provider
        self.config = config or IngestionConfig()
        if not isinstance(self.config, IngestionConfig):
            raise GraphStoreError("Expected IngestionConfig.")
        self._lock = RLock()

    def ingest(self, path: str | Path) -> IngestionResult:
        """Recreate unchanged chunks; use canonical source for duplicate PDFs."""
        with self._lock:
            started = perf_counter()
            processed = self.document_engine.process(Path(path), force_reprocess=True)
            if processed.status == "duplicate":
                canonical = processed.record
                processed = self.document_engine.process(
                    Path(canonical.source_path), force_reprocess=True)
                if (processed.record.document_id != canonical.document_id
                        or processed.record.content_hash != canonical.content_hash
                        or processed.record.version != canonical.version):
                    raise GraphStoreError("Canonical duplicate source changed; rebuild the snapshot.")
            return self._ingest_processed(processed, started)

    def ingest_processed(self, processed: ProcessingResult) -> IngestionResult:
        """Ingest a trusted document processor result, not arbitrary PDF claims."""
        with self._lock:
            return self._ingest_processed(processed, perf_counter())

    def _ingest_processed(self, processed, started):
        if not isinstance(processed, ProcessingResult):
            raise GraphStoreError("Expected ProcessingResult.")
        record = processed.record
        chunks = processed.chunks
        cfg = self.config
        if processed.status == "updated":
            raise GraphStoreError("Document changed; build a fresh graph snapshot before ingestion.")
        if processed.status not in {"created", "reprocessed"}:
            raise GraphStoreError("Complete processed chunks required.")
        if not chunks or len(chunks) != record.chunk_count or len(chunks) > cfg.max_chunks:
            raise GraphStoreError("Incomplete or oversized document chunk set.")
        requests = []
        seen_chunks = set()
        total_chars = 0
        for chunk in chunks:
            request = ExtractionRequest(chunk, namespace=cfg.namespace, config=cfg.extraction)
            if (chunk.document_id != record.document_id or chunk.document_version != record.version
                    or chunk.content_hash != record.content_hash or chunk.filename != record.filename
                    or chunk.page_number > record.page_count or chunk.id in seen_chunks):
                raise GraphStoreError("Chunk provenance does not match document record.")
            seen_chunks.add(chunk.id)
            total_chars += len(chunk.text)
            if total_chars > cfg.max_total_characters:
                raise GraphStoreError("Document character limit exceeded.")
            requests.append(request)
        nodes = []
        triples = []
        warnings = []
        mention_count = 0
        relationship_count = 0
        # Validate all extraction results before any graph mutation.
        for request in requests:
            result = self.provider.extract(request)
            if not isinstance(result, ExtractionResult) or result.request != request:
                raise GraphStoreError("Invalid extraction result.")
            if (result.metrics.generative_llm_calls or result.metrics.total_tokens
                    or result.metrics.embedding_calls or result.metrics.vector_store_queries):
                raise GraphStoreError("Only deterministic extraction is supported.")
            mention_count += result.entity_count
            relationship_count += result.relationship_count
            if mention_count > cfg.max_mentions or relationship_count > cfg.max_relationships:
                raise GraphStoreError("Document extraction limit exceeded.")
            warnings.extend(f"{request.chunk.id}: {w}" for w in result.warnings)
            mention_nodes = {}
            for mention in result.entities:
                node = self._node_for_mention(request, mention)
                mention_nodes[mention.mention_id] = node
                nodes.append(node)
            for candidate in result.relationships:
                subject = mention_nodes[candidate.subject_mention_id]
                object_ = mention_nodes[candidate.object_mention_id]
                edge = GraphEdge.create(subject, candidate.predicate, object_,
                                        (candidate.evidence,), candidate.confidence)
                triples.append(GraphTriple(subject, edge, object_))
        self._validate_plan(nodes, triples, warnings)
        before = self.graph_store.stats()
        # A document-level failure can leave earlier writes committed. Retrying
        # the same unchanged source is idempotent with the supplied backends.
        for node in nodes:
            self.graph_store.add_node(node)
        for triple in triples:
            self.graph_store.add_triple(triple)
        return IngestionResult(
            document_id=record.document_id, document_version=record.version,
            chunks_processed=len(chunks), entity_mentions=mention_count,
            relationship_candidates=relationship_count,
            distinct_nodes=len({node.entity_id for node in nodes}),
            distinct_edges=len({triple.relationship.edge_id for triple in triples}),
            before=before, after=self.graph_store.stats(),
            execution_time_ms=(perf_counter()-started)*1000, warnings=tuple(warnings),
        )

    def _node_for_mention(self, request, mention):
        return GraphNode.create(
            name=normalize_name(mention.text), entity_type=mention.entity_type,
            namespace=request.namespace, evidence=(request.build_evidence(mention.span),),
        )

    def _validate_plan(self, nodes, triples, warnings):
        """Optional pre-write validation hook; legacy behavior unchanged."""
