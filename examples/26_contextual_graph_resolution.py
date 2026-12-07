"""Recover a definite reference while retaining both original source sentences."""
from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.extraction import ExtractionRequest, VocabularyEntry
from leangraph_ai.graph import GraphNode, GraphEdge, GraphTriple, NetworkXGraphStore
from leangraph_ai.resolution import ContextualRelationshipExtractor


def main():
    text = 'Atlas Pipeline uses atlas_docs. The collection uses Atlas-Mini embeddings.'
    request = ExtractionRequest(DocumentChunk(id='demo-chunk',document_id='demo-doc',document_version=1,
        content_hash='synthetic',filename='demo.txt',page_number=1,chunk_index=0,
        start_char=0,end_char=len(text),token_count=0,text=text),namespace='demo')
    vocabulary = tuple(VocabularyEntry(n,t) for n,t in (
        ('Atlas Pipeline','component'),('atlas_docs','collection'),('Atlas-Mini','model')))
    with ContextualRelationshipExtractor(vocabulary,use_default_rules=False) as provider, NetworkXGraphStore() as graph:
        result = provider.extract(request)
        nodes = {m.mention_id:graph.add_node(GraphNode.create(m.text,m.entity_type,
                 namespace=request.namespace,evidence=(request.build_evidence(m.span),))) for m in result.entities}
        for r in result.relationships:
            source,target = nodes[r.subject_mention_id],nodes[r.object_mention_id]
            graph.add_triple(GraphTriple(source,GraphEdge.create(source,r.predicate,target,(r.evidence,),r.confidence),target))
            print(source.name,r.predicate,target.name,'confidence=',r.confidence)
            print('  Evidence:',repr(r.evidence.text),r.evidence.citation.label)
        assert graph.stats().node_count == 3 and graph.stats().edge_count == 2
        assert result.relationships[-1].evidence.text == text
        assert result.metrics.total_tokens == result.metrics.generative_llm_calls == 0
        print('Validation: PASS; original antecedent and target retained, no invented alias.')


if __name__ == '__main__':
    main()
