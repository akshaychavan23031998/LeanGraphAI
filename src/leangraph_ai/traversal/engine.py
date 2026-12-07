"""Deterministic simple-path search over the public graph storage interface."""
from collections import deque
from time import perf_counter

from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.graph.base import BaseGraphStore
from .schemas import TraversalPath, TraversalRequest, TraversalResult


class GraphTraversalEngine:
    def __init__(self, graph: BaseGraphStore):
        if not isinstance(graph, BaseGraphStore):
            raise GraphStoreError('Expected BaseGraphStore.')
        self.graph = graph

    def resolve_node(self, name, *, namespace='default', entity_type=None):
        """Strict exact/registered-alias lookup; never silently select a collision."""
        nodes = self.graph.find_nodes(name, namespace=namespace, entity_type=entity_type)
        if (len(nodes) != 1 or nodes[0].namespace != namespace
                or (entity_type is not None and nodes[0].entity_type != entity_type)):
            raise GraphStoreError('Unknown or ambiguous graph identity.')
        return nodes[0]

    def search(self, request: TraversalRequest) -> TraversalResult:
        if not isinstance(request, TraversalRequest):
            raise GraphStoreError('Expected TraversalRequest.')
        start_time = perf_counter()
        revision = getattr(self.graph, 'revision', None)
        cfg = request.config
        start = self.graph.get_node(request.start_id)
        if start is None or start.namespace != request.namespace:
            raise GraphStoreError('Unknown start identity in namespace.')
        if request.target_id is not None:
            target = self.graph.get_node(request.target_id)
            if target is None or target.namespace != request.namespace:
                raise GraphStoreError('Unknown target identity in namespace.')
        frontier = deque([TraversalPath((start,))])
        paths = []
        expansions = examined = 0
        peak = 1
        reason = None
        checked_depth = -1
        depth_limit = len(request.steps) if request.steps else cfg.max_hops
        targeted = request.target_id is not None or request.target_type is not None
        def matches(path):
            node = path.nodes[-1]
            return ((request.target_id is None or node.entity_id == request.target_id)
                    and (request.target_type is None or node.entity_type == request.target_type)
                    and (not request.steps or path.hop_count == depth_limit)
                    and (targeted or path.hop_count > 0 or bool(request.steps)))

        while frontier:
            # BFS finishes generating the entire next level before examining
            # it. Check target matches before expanding any paths at that level.
            if request.shortest_only and frontier[0].hop_count != checked_depth:
                checked_depth = frontier[0].hop_count
                level_matches = []
                for candidate in frontier:
                    if candidate.hop_count != checked_depth:
                        break
                    if matches(candidate):
                        level_matches.append(candidate)
                if level_matches:
                    ranked = sorted(level_matches, key=lambda p: p.rank_key)
                    paths.extend(ranked[:cfg.max_paths])
                    if len(ranked) > cfg.max_paths:
                        reason = 'max_paths'
                    break
            path = frontier.popleft() if request.algorithm == 'bfs' else frontier.pop()
            depth = path.hop_count
            node = path.nodes[-1]
            if matches(path):
                if len(paths) >= cfg.max_paths:
                    reason = 'max_paths'
                    break
                paths.append(path)
                if targeted or request.steps:
                    continue
            if depth >= depth_limit:
                continue
            if expansions >= cfg.max_expansions:
                reason = 'max_expansions'
                break
            expansions += 1
            step = request.steps[depth] if request.steps else None
            direction = step.direction if step else request.direction
            allowed = (step.predicate,) if step else request.predicates
            # Fetch only remaining budget + one sentinel. Both native backends
            # implement bounded adjacency; a third-party fallback may load more.
            predicate = allowed[0] if len(allowed) == 1 else None
            adjacent = []
            fetch_limit = cfg.max_edges_examined-examined+1
            if direction in ('outgoing', 'both'):
                adjacent.extend((e, 'outgoing') for e in self.graph.bounded_edges(
                    node.entity_id, predicate, limit=fetch_limit))
            if direction in ('incoming', 'both') and len(adjacent) < fetch_limit:
                adjacent.extend((e, 'incoming') for e in self.graph.bounded_edges(
                    node.entity_id, predicate, incoming=True, limit=fetch_limit-len(adjacent)))
            adjacent.sort(key=lambda pair: (pair[0].edge_id, pair[1]))
            visited = {n.entity_id for n in path.nodes}
            children = []
            for edge, walk in adjacent:
                if examined >= cfg.max_edges_examined:
                    reason = 'max_edges_examined'
                    break
                examined += 1
                if edge.namespace != request.namespace:
                    raise GraphStoreError('Cross-namespace adjacency.')
                origin, neighbor_id = ((edge.source_id, edge.target_id) if walk == 'outgoing'
                                       else (edge.target_id, edge.source_id))
                if origin != node.entity_id:
                    raise GraphStoreError('Invalid adjacency endpoint.')
                if neighbor_id in visited or (allowed and edge.predicate not in allowed) or edge.confidence < cfg.min_confidence:
                    continue
                neighbor = self.graph.get_node(neighbor_id)
                if neighbor is None or neighbor.namespace != request.namespace:
                    raise GraphStoreError('Missing or cross-namespace neighbor.')
                if step and step.target_type and neighbor.entity_type != step.target_type:
                    continue
                if len(frontier)+len(children) >= cfg.max_frontier:
                    reason = 'max_frontier'
                    break
                children.append(TraversalPath(path.nodes+(neighbor,), path.edges+(edge,), path.directions+(walk,)))
            if reason:
                break
            frontier.extend(children if request.algorithm == 'bfs' else reversed(children))
            peak = max(peak, len(frontier))
        if revision is not None and getattr(self.graph, 'revision', None) != revision:
            raise GraphStoreError('Graph changed during traversal; retry against a stable snapshot.')
        return TraversalResult(request, tuple(sorted(paths, key=lambda p: p.rank_key)), expansions,
                               examined, peak, (perf_counter()-start_time)*1000,
                               reason is None, reason, revision)
