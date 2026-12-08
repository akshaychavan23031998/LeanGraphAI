
"""Conservative graph/vector QA over a caller-owned source snapshot.

Supports explicit graph, vector and hybrid retrieval, together with
automatic routing and optional deterministic graph-to-vector fallback.

All evidence must match the active source catalog and published
vector-index snapshot.
"""

from copy import deepcopy
from dataclasses import dataclass, replace
import re
from threading import RLock
from time import perf_counter
from types import MappingProxyType

from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.exceptions import RetrievalError
from leangraph_ai.graph.schemas import normalize_name, validate_text
from leangraph_ai.rag import RAGRequest
from leangraph_ai.rag.context_builder import ABSTENTION_TEXT
from leangraph_ai.rag.inference_policy import (
    InferenceCode, decide_graph_fallback, record_inference,
)
from leangraph_ai.retrieval.citations import Citation
from leangraph_ai.traversal import (
    GraphTraversalEngine,
    TraversalRequest,
    TraversalStep,
    TraversalConfig,
)


# =====================================================================
# Query interpretation
# =====================================================================


@dataclass(frozen=True, slots=True)
class QueryPlan:
    subject: str

    steps: tuple[TraversalStep, ...]

    subject_type: str | None = None

    alternatives: tuple[
        tuple[TraversalStep, ...], ...
    ] = ()

    embedding_only: bool = False

    pipeline_only: bool = False

    chain_kind: str = "direct"


def _steps(specs):
    """Convert compact predicate/type specifications into traversal steps."""

    return tuple(
        TraversalStep(
            predicate,
            target_type=entity_type,
        )
        for predicate, entity_type in (
            specification.split(":")
            for specification in specs
        )
    )


def interpret(question):
    """Full-match, bounded English templates.

    No fuzzy identity selection or unsupported natural-language
    inference is performed.
    """

    if (
        not isinstance(question, str)
        or not question.strip()
        or len(question) > 1024
    ):
        raise RetrievalError(
            "Invalid question."
        )

    from leangraph_ai.retrieval.question_intent import graph_intent
    intent = graph_intent(question)
    if intent is None:
        return None
    return QueryPlan(
        subject=normalize_name(intent.subject),
        steps=_steps(intent.steps),
        subject_type=intent.subject_type,
        alternatives=tuple(_steps(specs) for specs in intent.alternatives),
        embedding_only=intent.embedding_only,
        pipeline_only=intent.pipeline_only,
        chain_kind=intent.chain_kind,
    )


# =====================================================================
# Evidence and result schemas
# =====================================================================


@dataclass(frozen=True, slots=True)
class FusedEvidence:

    text: str

    citation: Citation

    channels: tuple[str, ...]

    similarity: float | None = None

    supports_answer: bool = False


@dataclass(frozen=True, slots=True)
class HybridResult:

    question: str

    mode: str

    status: str

    answer: str

    evidence: tuple[FusedEvidence, ...] = ()

    paths: tuple = ()

    reason: str = ""

    elapsed_ms: float = 0.0

    embedding_calls: int = 0

    vector_queries: int = 0

    llm_calls: int = 0

    tokens: int = 0

    graph_searches: int = 0

    graph_expansions: int = 0

    graph_edges_examined: int = 0

    vector_source: str | None = None

    literal_scan_chunks: int = 0

    # -----------------------------------------------------------------
    # Project 12.24 routing diagnostics
    # -----------------------------------------------------------------

    selected_route: str = ""

    fallback_attempted: bool = False

    fallback_reason: str = ""

    @property
    def citations(self):
        """Return answer-support sources only.

        Other passages may be useful retrieval context,
        but must not be presented as proof of an answer.
        """

        if self.status != "answered":
            return ()

        return tuple(
            evidence.citation
            for evidence in self.evidence
            if evidence.supports_answer
        )


# =====================================================================
# Hybrid retrieval engine
# =====================================================================


class HybridEngine:
    """Bind graph and published vector index to a source chunk catalog.

    The caller must construct the graph from the same corpus
    and supply every active chunk.

    Revision checks reject subsequent corpus changes.

    Every returned evidence item is validated against exact
    source chunk text, not merely document identifiers.

    This is not a graph-wide completeness proof or a cross-store
    transactional snapshot.

    Automatic vector fallback is disabled by default for backward
    compatibility. Applications can explicitly enable it.
    """

    def __init__(
        self,
        graph,
        vector_rag,
        chunks,
        *,
        namespace="default",
        config=None,
        max_evidence=256,
        max_evidence_bytes=2 * 1024 * 1024,
        literal_lookup_enabled=True,
        auto_vector_fallback=False,
        extended_facts=False,
        adaptive_generation_fallback=False,
    ):

        if type(adaptive_generation_fallback) is not bool:
            raise RetrievalError("adaptive_generation_fallback must be boolean.")
        self.adaptive_generation_fallback = adaptive_generation_fallback

        if type(extended_facts) is not bool:
            raise RetrievalError("extended_facts must be boolean.")
        self.extended_facts = extended_facts
        self.traversal = GraphTraversalEngine(
            graph
        )

        self.vector = vector_rag

        self.namespace = validate_text(
            namespace,
            "namespace",
        )

        self.config = (
            config or TraversalConfig()
        )

        if not isinstance(
            self.config,
            TraversalConfig,
        ):
            raise RetrievalError(
                "Expected TraversalConfig."
            )

        # -------------------------------------------------------------
        # Evidence budget validation
        # -------------------------------------------------------------

        for value, maximum in (
            (max_evidence, 1024),
            (
                max_evidence_bytes,
                16 * 1024 * 1024,
            ),
        ):

            if (
                type(value) is not int
                or not 1 <= value <= maximum
            ):
                raise RetrievalError(
                    "Invalid evidence budget."
                )

        # -------------------------------------------------------------
        # Routing configuration
        # -------------------------------------------------------------

        if type(literal_lookup_enabled) is not bool:
            raise RetrievalError(
                "literal_lookup_enabled must be boolean."
            )

        if type(auto_vector_fallback) is not bool:
            raise RetrievalError(
                "auto_vector_fallback must be boolean."
            )

        self.literal_lookup_enabled = (
            literal_lookup_enabled
        )

        self.auto_vector_fallback = (
            auto_vector_fallback
        )

        self.max_evidence = max_evidence

        self.max_evidence_bytes = (
            max_evidence_bytes
        )

        self._lock = RLock()

        # -------------------------------------------------------------
        # Immutable source catalog
        # -------------------------------------------------------------

        self.chunks = MappingProxyType(
            dict(chunks)
        )

        if (
            not 0 < len(self.chunks) <= 10000

            or not all(
                isinstance(chunk, DocumentChunk)
                for chunk in self.chunks.values()
            )

            or sum(
                len(chunk.text.encode("utf-8"))
                for chunk in self.chunks.values()
            ) > 64 * 1024 * 1024
        ):
            raise RetrievalError(
                "Invalid source catalog or source "
                "chunk budget exceeded."
            )

        # -------------------------------------------------------------
        # Capture graph revision and active vector snapshot
        # -------------------------------------------------------------

        self.revision = graph.revision

        self.snapshot = deepcopy(
            self._snapshot()
        )

        active = {}

        for document in self.snapshot.documents:

            for stored_id in document.chunk_ids:

                prefix = (
                    document.index_batch_id + ":"
                )

                if not stored_id.startswith(prefix):
                    raise RetrievalError(
                        "Invalid published chunk identity."
                    )

                chunk_id = stored_id[
                    len(prefix):
                ]

                if chunk_id in active:
                    raise RetrievalError(
                        "Duplicate active chunk identity."
                    )

                active[chunk_id] = document

        if set(active) != set(self.chunks):
            raise RetrievalError(
                "Source catalog and vector index differ."
            )

        # -------------------------------------------------------------
        # Validate active source identity and exact boundaries
        # -------------------------------------------------------------

        for chunk_id, chunk in self.chunks.items():

            document = active[chunk_id]

            chunk_identity = (
                chunk.id,
                chunk.document_id,
                chunk.filename,
                chunk.document_version,
                chunk.content_hash,
            )

            expected_identity = (
                chunk_id,
                document.document_id,
                document.filename,
                document.document_version,
                document.content_hash,
            )

            if chunk_identity != expected_identity:
                raise RetrievalError(
                    "Source catalog version mismatch."
                )

            if (
                chunk.page_number < 1
                or chunk.start_char < 0
                or (
                    chunk.end_char
                    - chunk.start_char
                    != len(chunk.text)
                )
            ):
                raise RetrievalError(
                    "Invalid chunk source boundaries."
                )

        self._check()

    # =================================================================
    # Snapshot validation
    # =================================================================

    def _snapshot(self):
        """Read the currently published vector-index snapshot."""

        return (
            self.vector
            .document_search
            .index_engine
            .snapshot()
        )

    def _check(self):
        """Reject stale graph/vector/source snapshot combinations."""

        if (
            self.traversal.graph.revision
            != self.revision

            or self._snapshot()
            != self.snapshot
        ):
            raise RetrievalError(
                "Corpus changed; rebuild hybrid engine."
            )

    # =================================================================
    # Evidence validation
    # =================================================================

    def _validate(self, item):
        """Validate source provenance and exact source text."""

        citation = item.citation

        chunk = self.chunks.get(
            citation.chunk_id
        )

        if chunk is None:
            raise RetrievalError(
                "Evidence outside active corpus."
            )

        citation_identity = (
            citation.document_id,
            citation.filename,
            citation.page_number,
            citation.document_version,
            citation.content_hash,
        )

        chunk_identity = (
            chunk.document_id,
            chunk.filename,
            chunk.page_number,
            chunk.document_version,
            chunk.content_hash,
        )

        if citation_identity != chunk_identity:
            raise RetrievalError(
                "Evidence outside active corpus."
            )

        left = (
            citation.start_char
            - chunk.start_char
        )

        right = (
            citation.end_char
            - chunk.start_char
        )

        if (
            not 0 <= left < right <= len(chunk.text)

            or chunk.text[left:right]
            != item.text
        ):
            raise RetrievalError(
                "Evidence source text mismatch."
            )

    # =================================================================
    # Evidence fusion
    # =================================================================

    def _fuse(
        self,
        graph_items=(),
        vector_items=(),
        vector_support_ids=(),
        literal_items=(),
    ):
        """Stable graph-first union using exact source-span identity.

        Retains the channels that retrieved each evidence item.
        Does not silently discard mandatory source evidence.
        """

        result = {}

        total_bytes = 0

        for channel, items in (
            ("graph", graph_items),
            ("literal", literal_items),
            ("vector", vector_items),
        ):

            for item in items:

                self._validate(item)

                citation = item.citation

                key = (
                    citation.chunk_id,
                    citation.start_char,
                    citation.end_char,
                )

                score = (
                    getattr(
                        item,
                        "similarity",
                        None,
                    )
                    if channel == "vector"
                    else None
                )

                supports = (
                    channel in (
                        "graph",
                        "literal",
                    )

                    or citation.citation_id
                    in vector_support_ids

                    or getattr(
                        item,
                        "supports_answer",
                        False,
                    )
                )

                if key in result:

                    previous = result[key]

                    channels = tuple(
                        dict.fromkeys(
                            previous.channels
                            + (channel,)
                        )
                    )

                    result[key] = replace(
                        previous,

                        channels=channels,

                        similarity=(
                            score
                            if score is not None
                            else previous.similarity
                        ),

                        supports_answer=(
                            previous.supports_answer
                            or supports
                        ),
                    )

                    continue

                total_bytes += len(
                    item.text.encode("utf-8")
                )

                if (
                    len(result)
                    >= self.max_evidence

                    or total_bytes
                    > self.max_evidence_bytes
                ):
                    raise RetrievalError(
                        "Fused evidence budget exceeded."
                    )

                result[key] = FusedEvidence(
                    text=item.text,

                    citation=replace(
                        citation,
                        citation_id=(
                            f"S{len(result) + 1}"
                        ),
                    ),

                    channels=(channel,),

                    similarity=score,

                    supports_answer=supports,
                )

        return tuple(
            result.values()
        )

    # =================================================================
    # Graph traversal planning
    # =================================================================

    @staticmethod
    def _sequences(plan, kind):
        """Return eligible traversal sequences for an entity type."""

        if plan.chain_kind == "embedding_maintainer":

            direct = _steps(
                (
                    "uses:model",
                    "maintained_by:person",
                )
            )

            via_collection = _steps(
                (
                    "uses:collection",
                    "uses:model",
                    "maintained_by:person",
                )
            )

            if kind == "project":

                return (
                    (plan.steps,)
                    + plan.alternatives
                    + (
                        direct,
                        via_collection,
                    )
                )

            if kind == "component":

                return (
                    direct,
                    via_collection,
                )

            if kind == "collection":

                return (direct,)

            return ()

        if plan.chain_kind == "collection_owner":

            if kind == "project":

                return (
                    (plan.steps,)
                    + plan.alternatives
                )

            if kind == "component":

                return plan.alternatives

            return ()

        return (
            (plan.steps,)
            + plan.alternatives
        )

    # =================================================================
    # Graph subtype validation
    # =================================================================

    @staticmethod
    def _matches_subtypes(path, plan):
        """Verify pipeline and embedding-model subtype requirements."""

        for edge, node in zip(
            path.edges,
            path.nodes[1:],
        ):

            if (
                plan.pipeline_only

                and edge.predicate == "contains"

                and not re.search(
                    r"\bpipeline\b",
                    node.name,
                    re.IGNORECASE,
                )
            ):
                return False

            if (
                plan.embedding_only

                and edge.predicate == "uses"

                and node.entity_type == "model"
            ):

                name = r"\s+".join(
                    re.escape(word)
                    for word in node.name.split()
                )

                descriptor = (
                    r"(?:embeddings?|encoder)"
                )

                # Require the exact model name immediately
                # next to an embedding descriptor.
                #
                # An unrelated descriptor elsewhere
                # in a long source is insufficient.

                pattern = (
                    rf"(?<![\w-])"
                    rf"(?:"
                    rf"{name}\s+{descriptor}"
                    rf"|"
                    rf"{descriptor}\s+{name}"
                    rf")"
                    rf"(?![\w-])"
                )

                if not any(
                    re.search(
                        pattern,
                        evidence.text,
                        re.IGNORECASE,
                    )
                    for evidence in edge.evidence
                ):
                    return False

        return True

    # =================================================================
    # Graph execution
    # =================================================================

    def _graph_detail(self, code):
        if getattr(getattr(self.vector, "config", None), "detailed_inference_enabled", False) is True:
            record_inference(code)

    def _graph(self, question, plan):
        """Execute bounded source-backed graph traversal."""

        base = HybridResult(
            question=question,
            mode="graph",
            status="unresolved",
            answer=ABSTENTION_TEXT,
        )

        # -------------------------------------------------------------
        # Unsupported graph query
        # -------------------------------------------------------------

        if plan is None:

            return replace(
                base,
                status="unsupported",
                reason=(
                    "Unsupported graph query grammar."
                ),
            )

        # -------------------------------------------------------------
        # Resolve requested source entity
        # -------------------------------------------------------------

        nodes = self.traversal.graph.find_nodes(
            plan.subject,

            namespace=self.namespace,

            entity_type=None if self.extended_facts and plan.pipeline_only and plan.subject_type == "project" else plan.subject_type,
        )

        if len(nodes) != 1:
            self._graph_detail(InferenceCode.GRAPH_ENTITY_AMBIGUOUS if nodes
                               else InferenceCode.GRAPH_ENTITY_NOT_FOUND)

            return replace(
                base,

                status=(
                    "ambiguous"
                    if nodes
                    else "unresolved"
                ),

                reason=(
                    "Unknown or ambiguous entity."
                ),
            )

        paths = {}

        searches = 0

        expansions = 0

        examined = 0

        # All eligible alternative traversal templates
        # must be completed before asserting a unique answer.
        #
        # Resource budgets apply across all alternative searches.

        kind = nodes[0].entity_type
        if self.extended_facts and kind == 'component' and plan.chain_kind in ('embedding_maintainer', 'collection_owner'):
            # Named applications are often typed as components. Only actual
            # contains edges, not the entity type alone, establish a path.
            sequences = self._sequences(plan, 'project')
        else:
            sequences = self._sequences(plan, kind)

        for steps in sequences:

            # ---------------------------------------------------------
            # Enforce shared traversal budgets
            # ---------------------------------------------------------

            if len(steps) > self.config.max_hops:

                return replace(
                    base,

                    status="incomplete",

                    reason=(
                        "Hop budget too small."
                    ),
                )

            remaining_expansions = (
                self.config.max_expansions
                - expansions
            )

            remaining_edges = (
                self.config.max_edges_examined
                - examined
            )

            if min(
                remaining_expansions,
                remaining_edges,
            ) < 1:

                return replace(
                    base,

                    status="incomplete",

                    reason=(
                        "Shared traversal budget exhausted."
                    ),

                    graph_searches=searches,

                    graph_expansions=expansions,

                    graph_edges_examined=examined,
                )

            configuration = replace(
                self.config,

                max_expansions=remaining_expansions,

                max_edges_examined=remaining_edges,
            )

            request = TraversalRequest(
                nodes[0].entity_id,

                namespace=self.namespace,

                steps=steps,

                config=configuration,
            )

            result = self.traversal.search(
                request
            )

            searches += 1

            expansions += result.expansions

            examined += result.edges_examined

            base = replace(
                base,

                graph_searches=searches,

                graph_expansions=expansions,

                graph_edges_examined=examined,
            )

            if not result.complete:

                return replace(
                    base,

                    status="incomplete",

                    reason=(
                        result.stop_reason
                        or "Traversal incomplete."
                    ),
                )

            # ---------------------------------------------------------
            # Validate every returned graph proof
            # ---------------------------------------------------------

            for path in result.paths:

                for proof in path.evidence:

                    self._validate(proof)

                if self._matches_subtypes(
                    path,
                    plan,
                ):

                    paths[path.rank_key] = path

                if (
                    len(paths)
                    > self.config.max_paths
                ):

                    return replace(
                        base,

                        status="incomplete",

                        reason=(
                            "Shared path budget exhausted."
                        ),
                    )

        # -------------------------------------------------------------
        # Fuse evidence across eligible paths
        # -------------------------------------------------------------

        paths = tuple(
            sorted(
                paths.values(),
                key=lambda path: path.rank_key,
            )
        )

        evidence = self._fuse(
            graph_items=(
                evidence_item
                for path in paths
                for evidence_item in path.evidence
            )
        )

        endpoints = {
            path.nodes[-1].entity_id
            for path in paths
        }

        # -------------------------------------------------------------
        # Missing paths and conflicting endpoints
        # -------------------------------------------------------------

        if len(endpoints) != 1:
            self._graph_detail(InferenceCode.GRAPH_MULTIPLE_ENDPOINTS if paths
                               else InferenceCode.GRAPH_NO_QUALIFYING_PATH)

            return replace(
                base,

                status=(
                    "conflict"
                    if paths
                    else "unresolved"
                ),

                evidence=evidence,

                paths=paths,

                reason=(
                    "Multiple endpoints "
                    "or no qualifying path."
                ),
            )

        # -------------------------------------------------------------
        # Unique source-backed graph answer
        # -------------------------------------------------------------

        return replace(
            base,

            status="answered",

            answer=paths[0].nodes[-1].name,

            evidence=evidence,

            paths=paths,

            reason=(
                "Complete source-backed paths."
            ),
        )

    # =================================================================
    # Vector execution
    # =================================================================

    def _review_active_claim(self, request, retrieval, original, proof):
        from leangraph_ai.rag.claim_support import ClaimProof, verify_catalog_claim

        self._check()
        if (request.document_ids is not None or retrieval.query != request.query
                or retrieval.corpus_version != self.snapshot.corpus_version
                or retrieval.approximate):
            return ClaimProof("unverified", "Claim retrieval does not match the active publication scope.")
        result = verify_catalog_claim(request.query, original, proof, self.chunks)
        self._check()
        return result

    def _vector(
        self,
        question,
        allow_generation,
    ):
        """Delegate semantic retrieval to the existing RAG engine.

        IntelligentRAGEngine owns:

        - Vector retrieval.
        - Exact-cache scope.
        - Resource guards.
        - Model selection.
        - Factual extraction.
        - Answer validation.

        These responsibilities must not be duplicated here.
        """

        if (
            not allow_generation
            and self.vector.config.generation_enabled
        ):

            raise RetrievalError(
                "Use a generation-disabled vector engine "
                "or explicitly opt in."
            )

        from leangraph_ai.rag.claim_support import bind_active_claim_review

        with bind_active_claim_review(self.vector, self._review_active_claim):
            response = self.vector.ask(
                RAGRequest(
                    question,
                    mode="auto",
                )
            )

        if (
            response.query != question

            or response.corpus_version
            != self.snapshot.corpus_version
        ):

            raise RetrievalError(
                "Vector response question "
                "or corpus version mismatch."
            )

        valid = (
            response.route in (
                "deterministic",
                "generate",
            )

            and response.validation_status
            == "supported"

            and bool(response.evidence)
        )

        support_ids = set()

        # -------------------------------------------------------------
        # Validate answer citations
        # -------------------------------------------------------------

        if valid:

            labels = {
                evidence.citation.citation_id:
                evidence.citation

                for evidence in response.evidence
            }

            used = set(
                re.findall(
                    r"\[((?:S|P)[1-9][0-9]*)\]",
                    response.answer,
                )
            )

            support_ids = {
                citation.citation_id
                for citation in response.citations
            }

            if (
                len(labels)
                != len(response.evidence)

                or not used

                or used != support_ids

                or any(
                    labels.get(
                        citation.citation_id
                    ) != citation

                    for citation in response.citations
                )
            ):

                raise RetrievalError(
                    "Vector answer citations "
                    "do not match validated evidence."
                )

        evidence = self._fuse(
            vector_items=response.evidence,

            vector_support_ids=support_ids,
        )

        # -------------------------------------------------------------
        # Remove local citation labels from answer text.
        #
        # Actual citations remain available through
        # HybridResult.evidence and HybridResult.citations.
        # -------------------------------------------------------------

        answer = (
            re.sub(
                r"\[(?:S|P)[1-9][0-9]*\]",
                "",
                response.answer,
            ).strip()

            if valid

            else ABSTENTION_TEXT
        )

        status = (
            "answered"

            if valid

            else "conflict"

            if response.validation_status
            == "conflicting"

            else "unresolved"
        )

        return HybridResult(
            question=question,

            mode="vector",

            status=status,

            answer=answer,

            evidence=evidence,

            reason=response.reason,

            embedding_calls=(
                response.metrics.embedding_calls
            ),

            vector_queries=(
                response.metrics.vector_store_queries
            ),

            llm_calls=(
                response.metrics.generative_llm_calls
            ),

            tokens=(
                response.metrics.total_tokens
            ),

            vector_source=(
                response.retrieval_source
            ),
        )

    # =================================================================
    # Project 12.24 — Automatic fallback eligibility
    # =================================================================

    def _can_vector_fallback(
        self,
        plan,
        graph_result,
        question=None,
    ):
        """Return whether an unresolved graph result can use fallback.

        Fallback is intentionally conservative.

        Default behavior is limited to direct, single-hop queries.
        Opted-in verified recovery can additionally try a named
        collection-owner chain; vector RAG must prove every edge.

        Conflicts, ambiguous identities and incomplete traversals
        must never be hidden by a vector answer.
        """

        if (self.auto_vector_fallback and plan is not None
                and graph_result.status == "unresolved" and not graph_result.paths
                and plan.chain_kind == "collection_owner"
                and self.adaptive_generation_fallback
                and self.vector.config.generation_enabled
                and getattr(self.vector.config, "verified_claim_recovery", False) is True):
            from leangraph_ai.rag.claim_support import claim_intent
            intent = claim_intent(question)
            if intent is not None and intent.kind == "collection_owner":
                return True

        return (

            self.auto_vector_fallback

            and plan is not None

            and graph_result.status
            == "unresolved"

            and plan.chain_kind
            == "direct"

            and len(plan.steps) == 1

            and not plan.alternatives

            and not plan.embedding_only

            and not plan.pipeline_only
        )

    # =================================================================
    # Project 12.24 — Main execution and automatic routing
    # =================================================================

    def ask(
        self,
        question,
        *,
        mode="auto",
        allow_generation=False,
    ):
        """Execute graph, vector, hybrid or automatic retrieval.

        Supported modes:

        graph:
            Graph-only execution.

        vector:
            Existing vector retrieval and validation.

        hybrid:
            Compare graph/literal and vector evidence.

        auto:
            Prefer supported graph templates or literal lookup.
            Optionally perform bounded vector fallback when an eligible
            direct graph query is unresolved. Generation requires explicit
            request permission and opt-in runtime policy.

        No fallback is permitted for graph conflicts,
        ambiguous identities or incomplete traversals.
        """

        if (
            mode not in (
                "auto",
                "graph",
                "vector",
                "hybrid",
            )

            or type(allow_generation) is not bool
        ):

            raise RetrievalError(
                "Invalid hybrid execution options."
            )

        plan = interpret(question)

        started = perf_counter()

        selected_route = ""

        fallback_attempted = False

        fallback_reason = ""

        with self._lock:

            # ---------------------------------------------------------
            # Stage 1 — Validate active source snapshot
            # ---------------------------------------------------------

            self._check()

            # ---------------------------------------------------------
            # Stage 2 — Literal role lookup
            # ---------------------------------------------------------

            from .role_lookup import lookup_role

            literal, scanned = (

                lookup_role(
                    self,
                    question,
                )

                if (
                    self.literal_lookup_enabled

                    and plan is None

                    and mode in (
                        "auto",
                        "hybrid",
                    )
                )

                else (None, 0)
            )

            # ---------------------------------------------------------
            # Stage 3 — Graph execution
            # ---------------------------------------------------------

            graph_result = (

                self._graph(
                    question,
                    plan,
                )

                if mode != "vector"

                else None
            )

            if graph_result is not None and graph_result.status == "incomplete":
                self._graph_detail(InferenceCode.GRAPH_TRAVERSAL_INCOMPLETE)

            if (self.extended_facts and self.literal_lookup_enabled and mode == 'auto'
                    and literal is None and graph_result.status in ('unresolved', 'unsupported', 'answered')):
                from .fact_lookup import lookup_fact
                literal, extra_scanned = lookup_fact(self, question)
                scanned += extra_scanned

            # Optional source-proof recovery is not a graph answer and does
            # not change persisted graph facts. Preserve existing literal
            # answers/uncertainty, graph conflicts, ambiguous identities,
            # incomplete traversals and explicit-mode behavior.
            if (mode == "auto" and allow_generation and self.extended_facts
                    and literal is None and graph_result.status in ("unresolved", "unsupported")
                    and not graph_result.paths
                    and self.vector.config.generation_enabled
                    and getattr(self.vector.config, "proof_first_enabled", False)
                    and getattr(self.vector.config, "generalized_proofs_enabled", False)
                    and getattr(self.vector.config, "trusted_scope", None) is None):
                from leangraph_ai.rag.bounded_claims import parse_plan, prove_active_catalog
                if parse_plan(question) is not None:
                    record_inference(InferenceCode.BOUNDED_PROOF_ATTEMPTED)
                    proof, proof_scanned = prove_active_catalog(question, self.chunks)
                    scanned += proof_scanned
                    self._check()
                    if (proof.status == "supported" and proof.sources
                            and len(proof.sources) <= min(self.max_evidence, self.vector.config.max_context_chunks)
                            and sum(len(s.text.encode("utf-8")) for s in proof.sources) <= self.max_evidence_bytes):
                        literal = HybridResult(question, "auto", "answered", proof.value,
                            self._fuse(literal_items=proof.sources), reason=proof.reason)
                        record_inference(InferenceCode.BOUNDED_PROOF_ANSWER)
                    elif proof.status == "conflicting":
                        literal = HybridResult(question, "auto", "conflict", ABSTENTION_TEXT, reason=proof.reason)
                        record_inference(InferenceCode.BOUNDED_PROOF_CONFLICT)
                    else:
                        # A failed new proof never authorizes generation or
                        # weakens an existing terminal policy. Legacy routes
                        # still decide what can be recovered safely.
                        record_inference(InferenceCode.BOUNDED_PROOF_INSUFFICIENT
                                         if proof.status == "insufficient" else InferenceCode.BOUNDED_PROOF_UNVERIFIED)

            # ---------------------------------------------------------
            # Stage 4 — Explicit graph-only mode
            # ---------------------------------------------------------

            if mode == "graph":

                record_inference(InferenceCode.EXPLICIT_GRAPH_ONLY)
                result = graph_result

                selected_route = "graph"

            # ---------------------------------------------------------
            # Stage 5 — Auto mode with supported graph query
            # ---------------------------------------------------------

            elif (
                mode == "auto"
                and plan is not None
            ):

                result = graph_result

                selected_route = "graph"

                # ---------------------------------------------
                # Controlled graph-to-vector fallback
                # ---------------------------------------------

                if (literal is not None and self.extended_facts and graph_result.status == 'answered'):
                    # A graph edge is not a corpus-wide consistency proof.
                    if literal.status != 'answered' or normalize_name(literal.answer) != normalize_name(graph_result.answer):
                        result = replace(graph_result, status='conflict', answer=ABSTENTION_TEXT,
                                         reason='Graph and direct source facts conflict or are uncertain.')
                elif literal is not None and self.extended_facts:
                    result = replace(literal, graph_searches=graph_result.graph_searches,
                                     graph_expansions=graph_result.graph_expansions,
                                     graph_edges_examined=graph_result.graph_edges_examined)
                    selected_route = 'graph_to_literal'
                    fallback_attempted = True
                    fallback_reason = graph_result.reason

                elif self._can_vector_fallback(
                    plan,
                    graph_result,
                    question,
                ):

                    fallback_reason = (
                        graph_result.reason
                    )

                    # Eligibility has already been established by the
                    # conservative direct or verified-chain predicate. The
                    # runtime policy and request must both authorize
                    # generation before a generation-enabled RAG is called.
                    decision = decide_graph_fallback(
                        eligible=True,
                        generation_enabled=self.vector.config.generation_enabled,
                        generation_requested=allow_generation,
                        adaptive_generation_fallback=self.adaptive_generation_fallback,
                    )
                    record_inference(decision.code)

                    if not decision.permitted:

                        result = replace(
                            graph_result,

                            reason=(
                                "Graph unresolved; "
                                "deterministic fallback "
                                "requires a generation-disabled "
                                "vector engine."
                            ),
                        )

                        fallback_attempted = False

                        selected_route = "graph"

                    else:

                        fallback_attempted = True

                        selected_route = (
                            "graph_to_vector"
                        )

                        vector_result = self._vector(
                            question,

                            allow_generation=decision.allow_generation,
                        )

                        # Preserve actual graph work that
                        # occurred before vector fallback.

                        result = replace(
                            vector_result,

                            paths=graph_result.paths,

                            graph_searches=(
                                graph_result.graph_searches
                            ),

                            graph_expansions=(
                                graph_result.graph_expansions
                            ),

                            graph_edges_examined=(
                                graph_result.graph_edges_examined
                            ),

                            reason=(
                                "Graph unresolved; "
                                "vector fallback: "
                                + vector_result.reason
                            ),
                        )

            # ---------------------------------------------------------
            # Stage 6 — Auto literal answer
            # ---------------------------------------------------------

            elif (
                mode == "auto"
                and literal is not None
            ):

                result = literal

                selected_route = "literal"

            # ---------------------------------------------------------
            # Stage 7 — Preserve terminal graph outcomes
            # ---------------------------------------------------------

            elif (
                mode == "hybrid"

                and graph_result.status in (
                    "conflict",
                    "ambiguous",
                    "incomplete",
                )
            ):

                result = graph_result

                selected_route = "graph"

            # ---------------------------------------------------------
            # Stage 8 — Vector or combined Hybrid execution
            # ---------------------------------------------------------

            else:

                vector_result = self._vector(
                    question,
                    allow_generation,
                )

                result = vector_result

                selected_route = "vector"

                # ---------------------------------------------
                # Compare literal and vector answers
                # ---------------------------------------------

                if (
                    mode == "hybrid"

                    and literal is not None
                ):

                    selected_route = (
                        "literal_vector"
                    )

                    disagreement = (

                        literal.status
                        == "conflict"

                        or vector_result.status
                        == "conflict"

                        or (

                            literal.status
                            == vector_result.status
                            == "answered"

                            and normalize_name(
                                vector_result.answer.rstrip(".")
                            )

                            != normalize_name(
                                literal.answer.rstrip(".")
                            )
                        )
                    )

                    evidence = self._fuse(

                        literal_items=(
                            literal.evidence
                        ),

                        vector_items=(
                            vector_result.evidence
                        ),
                    )

                    result = replace(
                        literal,

                        evidence=evidence,

                        embedding_calls=(
                            vector_result.embedding_calls
                        ),

                        vector_queries=(
                            vector_result.vector_queries
                        ),

                        llm_calls=(
                            vector_result.llm_calls
                        ),

                        tokens=(
                            vector_result.tokens
                        ),

                        vector_source=(
                            vector_result.vector_source
                        ),
                    )

                    if disagreement:

                        result = replace(
                            result,

                            status="conflict",

                            answer=ABSTENTION_TEXT,

                            reason=(
                                "Literal and vector "
                                "evidence conflict."
                            ),
                        )

                # ---------------------------------------------
                # Compare graph and vector answers
                # ---------------------------------------------

                if (
                    mode == "hybrid"

                    and plan is not None
                ):

                    selected_route = (
                        "graph_vector"
                    )

                    evidence = self._fuse(

                        graph_items=(
                            graph_result.evidence
                        ),

                        vector_items=(
                            vector_result.evidence
                        ),
                    )

                    disagreement = (

                        vector_result.status
                        == "conflict"

                        or (

                            graph_result.status
                            == vector_result.status
                            == "answered"

                            and normalize_name(
                                vector_result.answer.rstrip(".")
                            )

                            != normalize_name(
                                graph_result.answer.rstrip(".")
                            )
                        )
                    )

                    if disagreement:

                        result = replace(
                            graph_result,

                            status="conflict",

                            answer=ABSTENTION_TEXT,

                            reason=(
                                "Graph and vector "
                                "answers disagree."
                            ),

                            evidence=evidence,
                        )

                    else:

                        result = replace(
                            graph_result,

                            evidence=evidence,
                        )

                    result = replace(
                        result,

                        embedding_calls=(
                            vector_result.embedding_calls
                        ),

                        vector_queries=(
                            vector_result.vector_queries
                        ),

                        llm_calls=(
                            vector_result.llm_calls
                        ),

                        tokens=(
                            vector_result.tokens
                        ),

                        vector_source=(
                            vector_result.vector_source
                        ),
                    )

            # ---------------------------------------------------------
            # Stage 9 — Revalidate snapshot before returning
            # ---------------------------------------------------------

            self._check()

            # Record terminal route decisions without source or query text.
            if selected_route in ("literal", "graph_to_literal"):
                if result.status == "answered":
                    record_inference(InferenceCode.LITERAL_ANSWER)
            elif selected_route == "graph" and mode != "graph":
                if result.status == "answered":
                    record_inference(InferenceCode.GRAPH_ANSWER)
                else:
                    record_inference(InferenceCode.GRAPH_TERMINAL)

            # ---------------------------------------------------------
            # Stage 10 — Publish actual execution metrics
            # ---------------------------------------------------------

            return replace(
                result,

                mode=mode,

                literal_scan_chunks=scanned,

                elapsed_ms=(
                    perf_counter()
                    - started
                ) * 1000,

                selected_route=selected_route,

                fallback_attempted=(
                    fallback_attempted
                ),

                fallback_reason=(
                    fallback_reason
                ),
            )
