"""Read-only, bounded traversal contracts. Reverse walks retain original edges."""
from dataclasses import dataclass, field
import math
from typing import Literal

from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.graph.schemas import (
    ENTITY_TYPES, GraphEdge, GraphNode, GraphEvidence, normalize_name, validate_text,
)

Direction = Literal['outgoing', 'incoming', 'both']
Algorithm = Literal['bfs', 'dfs']


def canonical_predicate(value):
    return '_'.join(normalize_name(value).split())


def _bounded(value, name, maximum, minimum=1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise GraphStoreError(f'{name} must be an integer in [{minimum}, {maximum}].')


@dataclass(frozen=True, slots=True)
class TraversalConfig:
    max_hops: int = 4
    max_expansions: int = 512
    max_edges_examined: int = 4096
    max_frontier: int = 512
    max_paths: int = 64
    min_confidence: float = 0.0

    def __post_init__(self):
        for name, maximum, minimum in (
            ('max_hops', 12, 0), ('max_expansions', 10000, 1),
            ('max_edges_examined', 50000, 1), ('max_frontier', 4096, 1),
            ('max_paths', 512, 1),
        ):
            _bounded(getattr(self, name), name, maximum, minimum)
        c = self.min_confidence
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) or not 0 <= c <= 1:
            raise GraphStoreError('Invalid minimum confidence.')


@dataclass(frozen=True, slots=True)
class TraversalStep:
    """Optional exact hop constraint; predicate, direction and destination type."""
    predicate: str
    direction: Direction = 'outgoing'
    target_type: str | None = None

    def __post_init__(self):
        object.__setattr__(self, 'predicate', canonical_predicate(self.predicate))
        if self.direction not in ('outgoing', 'incoming', 'both'):
            raise GraphStoreError('Invalid step direction.')
        if self.target_type is not None and (not isinstance(self.target_type, str) or self.target_type not in ENTITY_TYPES):
            raise GraphStoreError('Invalid step target type.')


@dataclass(frozen=True, slots=True)
class TraversalRequest:
    start_id: str
    namespace: str = 'default'
    target_id: str | None = None
    target_type: str | None = None
    algorithm: Algorithm = 'bfs'
    direction: Direction = 'outgoing'
    predicates: tuple[str, ...] = ()
    steps: tuple[TraversalStep, ...] = ()
    shortest_only: bool = False
    config: TraversalConfig = field(default_factory=TraversalConfig)

    def __post_init__(self):
        for name in ('start_id', 'namespace', 'target_id'):
            value = getattr(self, name)
            if name == 'target_id' and value is None:
                continue
            if validate_text(value, name) != value:
                raise GraphStoreError(f'{name} cannot have surrounding whitespace.')
        if not isinstance(self.config, TraversalConfig):
            raise GraphStoreError('Expected TraversalConfig.')
        if self.algorithm not in ('bfs', 'dfs') or self.direction not in ('outgoing', 'incoming', 'both'):
            raise GraphStoreError('Invalid traversal algorithm or direction.')
        if self.target_type is not None and (not isinstance(self.target_type, str) or self.target_type not in ENTITY_TYPES):
            raise GraphStoreError('Invalid target type.')
        if type(self.shortest_only) is not bool:
            raise GraphStoreError('shortest_only must be boolean.')
        if self.shortest_only and (self.algorithm != 'bfs' or (self.target_id is None and self.target_type is None)):
            raise GraphStoreError('Shortest search requires BFS and a target.')
        if not isinstance(self.predicates, tuple) or len(self.predicates) > 32:
            raise GraphStoreError('Predicates must be a tuple of at most 32 values.')
        object.__setattr__(self, 'predicates', tuple(sorted(set(map(canonical_predicate, self.predicates)))))
        if not isinstance(self.steps, tuple) or not all(isinstance(s, TraversalStep) for s in self.steps):
            raise GraphStoreError('Steps must be TraversalStep records in a tuple.')
        if len(self.steps) > self.config.max_hops:
            raise GraphStoreError('Step sequence exceeds hop limit.')
        if self.steps and (self.predicates or self.direction != 'outgoing'):
            raise GraphStoreError('Use step constraints OR global direction/predicates.')


@dataclass(frozen=True, slots=True)
class TraversalPath:
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...] = ()
    directions: tuple[Literal['outgoing', 'incoming'], ...] = ()

    def __post_init__(self):
        if not all(isinstance(t, tuple) for t in (self.nodes, self.edges, self.directions)):
            raise GraphStoreError('Path fields must be tuples.')
        if not self.nodes or not all(isinstance(n, GraphNode) for n in self.nodes):
            raise GraphStoreError('Expected path nodes.')
        if len(self.nodes) != len(self.edges)+1 or len(self.edges) != len(self.directions):
            raise GraphStoreError('Path length mismatch.')
        ns = self.nodes[0].namespace
        if any(n.namespace != ns for n in self.nodes) or len({n.entity_id for n in self.nodes}) != len(self.nodes):
            raise GraphStoreError('Path contains a cycle or mixed namespace.')
        for i, (edge, direction) in enumerate(zip(self.edges, self.directions)):
            if not isinstance(edge, GraphEdge) or edge.namespace != ns or direction not in ('outgoing', 'incoming'):
                raise GraphStoreError('Invalid path edge.')
            pair = (self.nodes[i].entity_id, self.nodes[i+1].entity_id)
            expected = (edge.source_id, edge.target_id) if direction == 'outgoing' else (edge.target_id, edge.source_id)
            if pair != expected:
                raise GraphStoreError('Disconnected traversal edge.')

    @property
    def hop_count(self):
        return len(self.edges)

    @property
    def confidence(self):
        """Weakest edge heuristic, not calibrated probability."""
        return min((e.confidence for e in self.edges), default=1.0)

    @property
    def evidence(self) -> tuple[GraphEvidence, ...]:
        return tuple({ev.evidence_id: ev for e in self.edges for ev in e.evidence}.values())

    @property
    def rank_key(self):
        return (self.hop_count, -self.confidence, tuple(e.edge_id for e in self.edges), self.directions)


@dataclass(frozen=True, slots=True)
class TraversalResult:
    request: TraversalRequest
    paths: tuple[TraversalPath, ...]
    expansions: int
    edges_examined: int
    peak_frontier: int
    execution_time_ms: float
    complete: bool
    stop_reason: str | None = None
    graph_revision: int | None = None

    def __post_init__(self):
        if not isinstance(self.request, TraversalRequest):
            raise GraphStoreError('Expected TraversalRequest.')
        cfg = self.request.config
        for value, name, maximum in (
            (self.expansions, 'expansions', cfg.max_expansions),
            (self.edges_examined, 'edges_examined', cfg.max_edges_examined),
            (self.peak_frontier, 'peak_frontier', cfg.max_frontier),
        ):
            _bounded(value, name, maximum, 0)
        elapsed = self.execution_time_ms
        if isinstance(elapsed, bool) or not isinstance(elapsed, (float, int)) or not math.isfinite(elapsed) or elapsed < 0:
            raise GraphStoreError('Invalid traversal elapsed time.')
        if type(self.complete) is not bool:
            raise GraphStoreError('complete must be boolean.')
        if self.complete and self.stop_reason is not None:
            raise GraphStoreError('Complete search cannot report a budget stop.')
        if not self.complete and self.stop_reason not in ('max_paths', 'max_expansions', 'max_edges_examined', 'max_frontier'):
            raise GraphStoreError('Incomplete search requires a budget stop reason.')
        if self.graph_revision is not None and (type(self.graph_revision) is not int or self.graph_revision < 0):
            raise GraphStoreError('Invalid graph revision.')
        if not isinstance(self.paths, tuple) or len(self.paths) > cfg.max_paths or not all(isinstance(p, TraversalPath) for p in self.paths):
            raise GraphStoreError('Invalid result paths.')
        keys = tuple(p.rank_key for p in self.paths)
        if keys != tuple(sorted(set(keys))):
            raise GraphStoreError('Result paths must be unique and ranked.')
        req = self.request
        for path in self.paths:
            end = path.nodes[-1]
            if (path.nodes[0].entity_id != req.start_id or end.namespace != req.namespace
                    or path.hop_count > cfg.max_hops or path.confidence < cfg.min_confidence
                    or (req.target_id is not None and end.entity_id != req.target_id)
                    or (req.target_type is not None and end.entity_type != req.target_type)
                    or (path.hop_count == 0 and req.target_id is None and req.target_type is None)):
                raise GraphStoreError('Path does not satisfy request.')
            if req.steps and len(req.steps) != path.hop_count:
                raise GraphStoreError('Path does not satisfy sequence length.')
            for i, (edge, direction) in enumerate(zip(path.edges, path.directions)):
                step = req.steps[i] if req.steps else None
                allowed = (step.predicate,) if step else req.predicates
                wanted = step.direction if step else req.direction
                if ((allowed and edge.predicate not in allowed) or (wanted != 'both' and wanted != direction)
                        or (step and step.target_type and path.nodes[i+1].entity_type != step.target_type)):
                    raise GraphStoreError('Path does not satisfy hop constraints.')
        if req.shortest_only and len({p.hop_count for p in self.paths}) > 1:
            raise GraphStoreError('Shortest-only paths must share one depth.')

    @property
    def evidence(self):
        return tuple({ev.evidence_id: ev for p in self.paths for ev in p.evidence}.values())

    @property
    def endpoint_ids(self):
        return tuple(sorted({p.nodes[-1].entity_id for p in self.paths}))

    @property
    def shortest_proven(self):
        return self.request.shortest_only and self.complete and bool(self.paths)
