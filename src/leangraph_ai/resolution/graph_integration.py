"""Opt-in resolution-aware ingestion, for a single writer and trusted aliases."""
from dataclasses import replace
from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.extraction import GraphIngestionEngine
from .exact_resolver import ExactEntityResolver
from .schemas import ResolutionConfig, ResolutionRequest


class ResolvingGraphIngestionEngine(GraphIngestionEngine):
    def __init__(self, document_engine, graph_store, provider, config=None, *, resolution_config=None):
        super().__init__(document_engine, graph_store, provider, config)
        self.resolution_config = ResolutionConfig() if resolution_config is None else resolution_config
        if not isinstance(self.resolution_config, ResolutionConfig):
            raise GraphStoreError('Expected ResolutionConfig.')
        self.resolver = ExactEntityResolver()

    def _node_for_mention(self, request, mention):
        nodes = tuple(self.graph_store.find_nodes(mention.text, namespace=request.namespace,
                                                 entity_type=mention.entity_type))
        decision = self.resolver.resolve(ResolutionRequest(request, mention, nodes, self.resolution_config))
        if decision.status == 'ambiguous' or len(nodes) > 1:
            raise GraphStoreError('Ambiguous entity identity; no document writes performed.')
        if decision.selected_node is not None:
            return replace(decision.selected_node, evidence=(request.build_evidence(mention.span),))
        if nodes:
            raise GraphStoreError('Existing name/alias is not eligible; review identity before ingestion.')
        node = super()._node_for_mention(request, mention)
        if self.graph_store.get_node(node.entity_id) is not None:
            raise GraphStoreError('Existing identity missing from name lookup; review graph.')
        return node

    def _validate_plan(self, nodes, triples, warnings):
        # Multiple owners may be legitimate. Preserve evidence but flag competing claims.
        owners = {}
        for triple in triples:
            if triple.predicate not in ('owned_by', 'maintained_by'):
                continue
            key = (triple.subject.entity_id, triple.predicate)
            if key not in owners:
                owners[key] = {e.target_id for e in self.graph_store.outgoing_edges(*key)}
            owners[key].add(triple.object.entity_id)
        for (source, predicate), targets in sorted(owners.items()):
            if len(targets) > 1:
                warnings.append(f'Competing {predicate} claims for {source}; preserved for review.')
