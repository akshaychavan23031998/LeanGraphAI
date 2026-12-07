"""Conservative graph/vector QA over a caller-owned source snapshot."""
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
from leangraph_ai.retrieval.citations import Citation
from leangraph_ai.traversal import (
    GraphTraversalEngine, TraversalRequest, TraversalStep, TraversalConfig,
)


@dataclass(frozen=True, slots=True)
class QueryPlan:
    subject: str
    steps: tuple[TraversalStep, ...]
    subject_type: str | None = None
    alternatives: tuple[tuple[TraversalStep, ...], ...] = ()
    embedding_only: bool = False
    pipeline_only: bool = False
    chain_kind: str = "direct"


def _steps(specs):
    return tuple(TraversalStep(p, target_type=t) for p, t in
                 (s.split(':') for s in specs))


def interpret(question):
    """Full-match, bounded English templates; no fuzzy identity selection."""
    if not isinstance(question, str) or not question.strip() or len(question) > 1024:
        raise RetrievalError('Invalid question.')
    q = normalize_name(question).rstrip('?').strip()
    # The graph distinguishes generic components/models, not every subtype.
    # Additional checks below require a pipeline name and embedding terminology
    # in the source for templates that ask for those specific subtypes.
    rules = (
        (r'who maintains the embedding model used by (.+)',
         ('contains:component', 'uses:model', 'maintained_by:person'), None,
         (('contains:component', 'uses:collection', 'uses:model', 'maintained_by:person'),), True, True),
        (r'who owns the collection used by (.+)',
         ('contains:component', 'uses:collection', 'owned_by:person'), None,
         (('uses:collection', 'owned_by:person'),), False, True),
        (r'who owns the pipeline in (.+)', ('contains:component', 'owned_by:person'),
         'project', (), False, True),
        (r'who owns (.+)', ('owned_by:person',), None, (), False, False),
        (r'who is the owner of (.+)', ('owned_by:person',), None, (), False, False),
        (r'who maintains (.+)', ('maintained_by:person',), None, (), False, False),
        (r'what embedding model does (.+) use', ('uses:model',), None, (), True, False),
        (r'what model does (.+) use', ('uses:model',), None, (), False, False),
    )
    for pattern, specs, kind, alternatives, embedding, pipeline in rules:
        match = re.fullmatch(pattern, q)
        if match:
            return QueryPlan(match[1], _steps(specs), kind,
                             tuple(_steps(a) for a in alternatives), embedding, pipeline,
                             'embedding_maintainer' if embedding and alternatives else
                             'collection_owner' if alternatives else 'direct')
    return None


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
    reason: str = ''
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

    @property
    def citations(self):
        """Only answer-support sources; other passages are retrieval context."""
        if self.status != 'answered':
            return ()
        return tuple(e.citation for e in self.evidence if e.supports_answer)


class HybridEngine:
    """Bind graph and published vector index to a caller-owned chunk catalog.

    Caller must construct graph from this same corpus and supply every active
    chunk. Revision checks reject subsequent changes. All returned evidence is
    checked against exact chunk text, not merely document IDs. This is not a
    graph-wide completeness proof or a cross-store transactional snapshot.
    """
    def __init__(self, graph, vector_rag, chunks, *, namespace='default', config=None,
                 max_evidence=256, max_evidence_bytes=2*1024*1024,
                 literal_lookup_enabled=True):
        self.traversal = GraphTraversalEngine(graph)
        self.vector = vector_rag
        self.namespace = validate_text(namespace, 'namespace')
        self.config = config or TraversalConfig()
        if not isinstance(self.config, TraversalConfig):
            raise RetrievalError('Expected TraversalConfig.')
        for value, maximum in ((max_evidence, 1024), (max_evidence_bytes, 16*1024*1024)):
            if type(value) is not int or not 1 <= value <= maximum:
                raise RetrievalError('Invalid evidence budget.')
        if type(literal_lookup_enabled) is not bool:
            raise RetrievalError("literal_lookup_enabled must be boolean.")
        self.literal_lookup_enabled = literal_lookup_enabled
        self.max_evidence = max_evidence
        self.max_evidence_bytes = max_evidence_bytes
        self._lock = RLock()
        self.chunks = MappingProxyType(dict(chunks))
        if (not 0 < len(self.chunks) <= 10000
                or not all(isinstance(c, DocumentChunk) for c in self.chunks.values())
                or sum(len(c.text.encode('utf-8')) for c in self.chunks.values()) > 64*1024*1024):
            raise RetrievalError('Invalid source catalog or source chunk budget exceeded.')
        self.revision = graph.revision
        self.snapshot = deepcopy(self._snapshot())
        active = {}
        for doc in self.snapshot.documents:
            for stored_id in doc.chunk_ids:
                prefix = doc.index_batch_id + ':'
                if not stored_id.startswith(prefix):
                    raise RetrievalError('Invalid published chunk identity.')
                cid = stored_id[len(prefix):]
                if cid in active:
                    raise RetrievalError('Duplicate active chunk identity.')
                active[cid] = doc
        if set(active) != set(self.chunks):
            raise RetrievalError('Source catalog and vector index differ.')
        for cid, c in self.chunks.items():
            d = active[cid]
            if (c.id, c.document_id, c.filename, c.document_version, c.content_hash) != (
                    cid, d.document_id, d.filename, d.document_version, d.content_hash):
                raise RetrievalError('Source catalog version mismatch.')
            if c.page_number < 1 or c.start_char < 0 or c.end_char-c.start_char != len(c.text):
                raise RetrievalError('Invalid chunk source boundaries.')
        self._check()

    def _snapshot(self):
        return self.vector.document_search.index_engine.snapshot()

    def _check(self):
        if self.traversal.graph.revision != self.revision or self._snapshot() != self.snapshot:
            raise RetrievalError('Corpus changed; rebuild hybrid engine.')

    def _validate(self, item):
        c = item.citation
        chunk = self.chunks.get(c.chunk_id)
        if chunk is None or (c.document_id, c.filename, c.page_number, c.document_version, c.content_hash) != (
                chunk.document_id, chunk.filename, chunk.page_number, chunk.document_version, chunk.content_hash):
            raise RetrievalError('Evidence outside active corpus.')
        a, b = c.start_char-chunk.start_char, c.end_char-chunk.start_char
        if not 0 <= a < b <= len(chunk.text) or chunk.text[a:b] != item.text:
            raise RetrievalError('Evidence source text mismatch.')

    def _fuse(self, graph_items=(), vector_items=(), vector_support_ids=(), literal_items=()):
        """Stable graph-first union; exact span identity; retain source channels."""
        result = {}; total_bytes = 0
        for channel, items in (('graph', graph_items), ('literal', literal_items), ('vector', vector_items)):
            for item in items:
                self._validate(item)
                c = item.citation
                key = (c.chunk_id, c.start_char, c.end_char)
                score = getattr(item, 'similarity', None) if channel == 'vector' else None
                supports = (channel in ('graph', 'literal') or c.citation_id in vector_support_ids
                            or getattr(item, 'supports_answer', False))
                if key in result:
                    old = result[key]
                    channels = tuple(dict.fromkeys(old.channels+(channel,)))
                    result[key] = replace(old, channels=channels,
                                          similarity=score if score is not None else old.similarity,
                                          supports_answer=old.supports_answer or supports)
                    continue
                total_bytes += len(item.text.encode('utf-8'))
                if len(result) >= self.max_evidence or total_bytes > self.max_evidence_bytes:
                    # Never silently drop mandatory graph proof.
                    raise RetrievalError('Fused evidence budget exceeded.')
                result[key] = FusedEvidence(item.text, replace(c, citation_id=f'S{len(result)+1}'),
                                            (channel,), score, supports)
        return tuple(result.values())

    @staticmethod
    def _sequences(plan, kind):
        if plan.chain_kind == 'embedding_maintainer':
            direct = _steps(('uses:model', 'maintained_by:person'))
            via_collection = _steps(('uses:collection', 'uses:model', 'maintained_by:person'))
            if kind == 'project':
                return (plan.steps,)+plan.alternatives+(direct, via_collection)
            if kind == 'component':
                return (direct, via_collection)
            if kind == 'collection':
                return (direct,)
            return ()
        if plan.chain_kind == 'collection_owner':
            if kind == 'project':
                return (plan.steps,)+plan.alternatives
            if kind == 'component':
                return plan.alternatives
            return ()
        return (plan.steps,)+plan.alternatives

    @staticmethod
    def _matches_subtypes(path, plan):
        for edge, node in zip(path.edges, path.nodes[1:]):
            if plan.pipeline_only and edge.predicate == 'contains' and not re.search(r'\bpipeline\b', node.name, re.I):
                return False
            if plan.embedding_only and edge.predicate == 'uses' and node.entity_type == 'model':
                name = r'\s+'.join(re.escape(word) for word in node.name.split())
                descriptor = r'(?:embeddings?|encoder)'
                # Exact model name immediately next to an embedding descriptor;
                # a descriptor elsewhere in a long source is not enough.
                pattern = rf'(?<![\w-])(?:{name}\s+{descriptor}|{descriptor}\s+{name})(?![\w-])'
                if not any(re.search(pattern, e.text, re.I) for e in edge.evidence):
                    return False
        return True

    def _graph(self, question, plan):
        base = HybridResult(question, 'graph', 'unresolved', ABSTENTION_TEXT)
        if plan is None:
            return replace(base, status='unsupported', reason='Unsupported graph query grammar.')
        nodes = self.traversal.graph.find_nodes(plan.subject, namespace=self.namespace, entity_type=plan.subject_type)
        if len(nodes) != 1:
            return replace(base, status='ambiguous' if nodes else 'unresolved', reason='Unknown or ambiguous entity.')
        paths = {}; searches = expansions = examined = 0
        # All alternative templates must be completed before a unique answer
        # can be asserted. Budgets are per request across alternative searches.
        sequences = self._sequences(plan, nodes[0].entity_type)
        for steps in sequences:
            if len(steps) > self.config.max_hops:
                return replace(base, status='incomplete', reason='Hop budget too small.')
            remaining_expansions = self.config.max_expansions-expansions
            remaining_edges = self.config.max_edges_examined-examined
            if min(remaining_expansions, remaining_edges) < 1:
                return replace(base, status='incomplete', reason='Shared traversal budget exhausted.',
                               graph_searches=searches, graph_expansions=expansions, graph_edges_examined=examined)
            cfg = replace(self.config, max_expansions=remaining_expansions, max_edges_examined=remaining_edges)
            req = TraversalRequest(nodes[0].entity_id, namespace=self.namespace, steps=steps, config=cfg)
            result = self.traversal.search(req)
            searches += 1; expansions += result.expansions; examined += result.edges_examined
            base = replace(base, graph_searches=searches, graph_expansions=expansions, graph_edges_examined=examined)
            if not result.complete:
                return replace(base, status='incomplete', reason=result.stop_reason or 'Traversal incomplete.')
            for path in result.paths:
                for proof in path.evidence:
                    self._validate(proof)
                if self._matches_subtypes(path, plan):
                    paths[path.rank_key] = path
                if len(paths) > self.config.max_paths:
                    return replace(base, status='incomplete', reason='Shared path budget exhausted.')
        paths = tuple(sorted(paths.values(), key=lambda p: p.rank_key))
        evidence = self._fuse(graph_items=(ev for path in paths for ev in path.evidence))
        endpoints = {p.nodes[-1].entity_id for p in paths}
        if len(endpoints) != 1:
            return replace(base, status='conflict' if paths else 'unresolved', evidence=evidence,
                           paths=paths, reason='Multiple endpoints or no qualifying path.')
        return replace(base, status='answered', answer=paths[0].nodes[-1].name,
                       evidence=evidence, paths=paths, reason='Complete source-backed paths.')

    def _vector(self, question, allow_generation):
        if not allow_generation and self.vector.config.generation_enabled:
            raise RetrievalError('Use a generation-disabled vector engine or explicitly opt in.')
        # Existing IntelligentRAGEngine owns vector retrieval, exact-cache scope,
        # resource guard, BYOM and answer validation. Do not reimplement these.
        v = self.vector.ask(RAGRequest(question, mode='auto'))
        if v.query != question or v.corpus_version != self.snapshot.corpus_version:
            raise RetrievalError('Vector response question or corpus version mismatch.')
        valid = (v.route in ('deterministic', 'generate') and v.validation_status == 'supported'
                 and bool(v.evidence))
        support_ids = set()
        if valid:
            labels = {e.citation.citation_id: e.citation for e in v.evidence}
            used = set(re.findall(r'\[((?:S|P)[1-9][0-9]*)\]', v.answer))
            support_ids = {c.citation_id for c in v.citations}
            if (len(labels) != len(v.evidence) or not used or used != support_ids
                    or any(labels.get(c.citation_id) != c for c in v.citations)):
                raise RetrievalError('Vector answer citations do not match validated evidence.')
        evidence = self._fuse(vector_items=v.evidence, vector_support_ids=support_ids)
        answer = re.sub(r'\[(?:S|P)[1-9][0-9]*\]', '', v.answer).strip() if valid else ABSTENTION_TEXT
        return HybridResult(question, 'vector', 'answered' if valid else
                            ('conflict' if v.validation_status == 'conflicting' else 'unresolved'),
                            answer, evidence, reason=v.reason,
                            embedding_calls=v.metrics.embedding_calls,
                            vector_queries=v.metrics.vector_store_queries,
                            llm_calls=v.metrics.generative_llm_calls, tokens=v.metrics.total_tokens,
                            vector_source=v.retrieval_source)

    def ask(self, question, *, mode='auto', allow_generation=False):
        """Auto prefers graph for supported templates; hybrid compares both.

        Auto/hybrid also support bounded unscoped literal role lookup.
        Vector-only mode remains the original retrieval baseline. No-path graph
        queries do not fall through to a guessed vector answer. Graph conflicts
        are not hidden by vector selection. Vector evidence is fused only when
        returned by the existing vector engine (not a second vector search).
        """
        if mode not in ('auto', 'graph', 'vector', 'hybrid') or type(allow_generation) is not bool:
            raise RetrievalError('Invalid hybrid execution options.')
        plan = interpret(question)
        start = perf_counter()
        with self._lock:
            self._check()
            from .role_lookup import lookup_role
            literal, scanned = (lookup_role(self, question) if self.literal_lookup_enabled
                                and plan is None and mode in ('auto', 'hybrid') else (None, 0))
            g = self._graph(question, plan) if mode != 'vector' else None
            if mode == 'graph' or (mode == 'auto' and plan is not None):
                result = g
            elif mode == 'auto' and literal is not None:
                result = literal
            elif mode == 'hybrid' and g.status in ('conflict', 'ambiguous', 'incomplete'):
                result = g
            else:
                v = self._vector(question, allow_generation)
                result = v
                if mode == 'hybrid' and literal is not None:
                    disagreement = (literal.status == 'conflict' or v.status == 'conflict' or
                                    (literal.status == v.status == 'answered' and normalize_name(v.answer.rstrip('.')) != normalize_name(literal.answer.rstrip('.'))))
                    evidence = self._fuse(literal_items=literal.evidence, vector_items=v.evidence)
                    result = replace(literal, evidence=evidence, embedding_calls=v.embedding_calls, vector_queries=v.vector_queries,
                                     llm_calls=v.llm_calls, tokens=v.tokens, vector_source=v.vector_source)
                    if disagreement:
                        result = replace(result, status='conflict', answer=ABSTENTION_TEXT, reason='Literal and vector evidence conflict.')
                if mode == 'hybrid' and plan is not None:
                    evidence = self._fuse(graph_items=g.evidence, vector_items=v.evidence)
                    disagreement = (v.status == 'conflict' or (g.status == v.status == 'answered'
                                    and normalize_name(v.answer.rstrip('.')) != normalize_name(g.answer.rstrip('.'))))
                    if disagreement:
                        result = replace(g, status='conflict', answer=ABSTENTION_TEXT,
                                         reason='Graph and vector answers disagree.', evidence=evidence)
                    else:
                        result = replace(g, evidence=evidence)
                    result = replace(result, embedding_calls=v.embedding_calls, vector_queries=v.vector_queries,
                                     llm_calls=v.llm_calls, tokens=v.tokens, vector_source=v.vector_source)
            self._check()
            return replace(result, mode=mode, literal_scan_chunks=scanned, elapsed_ms=(perf_counter()-start)*1000)
