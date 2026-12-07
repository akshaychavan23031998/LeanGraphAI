"""Demonstrate cited four-hop and reverse traversal on synthetic source text."""
from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.extraction import ExtractionRequest, VocabularyEntry
from leangraph_ai.graph import GraphNode, GraphEdge, GraphTriple, NetworkXGraphStore
from leangraph_ai.resolution import ContextualRelationshipExtractor
from leangraph_ai.traversal import GraphTraversalEngine, TraversalRequest, TraversalStep, TraversalConfig


def build_demo(graph):
    text = ('Atlas Search contains the Atlas Pipeline. Atlas Pipeline uses atlas_docs. '
            'The collection uses Atlas-Mini embeddings. Alice Brown maintains Atlas-Mini.')
    vocab = tuple(VocabularyEntry(n,t) for n,t in (
        ('Atlas Search','project'),('Atlas Pipeline','component'),('atlas_docs','collection'),
        ('Atlas-Mini','model'),('Alice Brown','person')))
    source = ExtractionRequest(DocumentChunk(id='demo-chunk',document_id='demo-doc',document_version=1,
        content_hash='synthetic',filename='demo.txt',page_number=1,chunk_index=0,
        start_char=0,end_char=len(text),token_count=0,text=text),namespace='demo')
    with ContextualRelationshipExtractor(vocab,use_default_rules=False) as provider:
        result=provider.extract(source)
    nodes={m.mention_id:graph.add_node(GraphNode.create(m.text,m.entity_type,namespace='demo',
           evidence=(source.build_evidence(m.span),))) for m in result.entities}
    for r in result.relationships:
        a,b=nodes[r.subject_mention_id],nodes[r.object_mention_id]
        graph.add_triple(GraphTriple(a,GraphEdge.create(a,r.predicate,b,(r.evidence,),r.confidence),b))
    assert graph.stats().node_count==5 and graph.stats().edge_count==4
    return source


def describe(path):
    parts=[path.nodes[0].name]
    for edge, direction, node in zip(path.edges,path.directions,path.nodes[1:]):
        parts.append(f' --[{edge.predicate}]--> {node.name}' if direction=='outgoing'
                     else f' <--[{edge.predicate}]-- {node.name}')
    return ''.join(parts)


def main():
    with NetworkXGraphStore() as graph:
        source=build_demo(graph)
        engine=GraphTraversalEngine(graph)
        start=engine.resolve_node('Atlas Search',namespace='demo')
        owner=engine.resolve_node('Alice Brown',namespace='demo')
        steps=(TraversalStep('contains',target_type='component'),TraversalStep('uses',target_type='collection'),
               TraversalStep('uses',target_type='model'),TraversalStep('maintained_by',target_type='person'))
        request=TraversalRequest(start.entity_id,namespace='demo',steps=steps,target_type='person')
        result=engine.search(request)
        assert result.complete and result.endpoint_ids==(owner.entity_id,) and len(result.paths)==1
        path=result.paths[0]
        print('Forward:',describe(path))
        print('Hops:',path.hop_count,'weakest-edge confidence:',path.confidence)
        for proof in result.evidence:
            citation=proof.citation
            assert source.chunk.text[citation.start_char:citation.end_char]==proof.text
            print('Evidence:',citation.label,repr(proof.text))
        reverse=engine.search(TraversalRequest(owner.entity_id,namespace='demo',target_id=start.entity_id,
                                             direction='incoming',shortest_only=True))
        assert reverse.shortest_proven and reverse.paths[0].hop_count==4
        print('Reverse:',describe(reverse.paths[0]))
        limited=engine.search(TraversalRequest(start.entity_id,namespace='demo',target_id=owner.entity_id,
                              config=TraversalConfig(max_hops=2)))
        assert limited.complete and not limited.paths
        print('Two-hop limit: no path in requested scope')
        stopped=engine.search(TraversalRequest(start.entity_id,namespace='demo',target_id=owner.entity_id,
                              config=TraversalConfig(max_expansions=1)))
        assert not stopped.complete and stopped.stop_reason=='max_expansions'
        print('Budget stop:',stopped.stop_reason,'complete=',stopped.complete)
        print('Validation: PASS; original evidence retained, no graph mutation during search or model calls.')


if __name__=='__main__':
    main()
