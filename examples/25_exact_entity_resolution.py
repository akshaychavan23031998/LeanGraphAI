"""Demonstrate automatic exact/alias matching and read-only lexical suggestions."""
from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.extraction import ExtractionRequest, EntityMention, SourceSpan
from leangraph_ai.graph import GraphNode
from leangraph_ai.resolution import ExactEntityResolver, SimilarityEntityResolver, ResolutionConfig, ResolutionRequest


def make_request(text, candidates, config=None):
    source = ExtractionRequest(DocumentChunk(
        id='demo-chunk', document_id='demo-doc', document_version=1,
        content_hash='synthetic', filename='demo.txt', page_number=1,
        chunk_index=0, start_char=0, end_char=len(text), token_count=0, text=text,
    ), namespace='demo')
    mention = EntityMention.create(source, SourceSpan(0,len(text)), 'component')
    return ResolutionRequest(source,mention,candidates,config or ResolutionConfig())


def cases():
    node = GraphNode.create('RAG Pipeline','component',namespace='demo',aliases=('Retrieval Pipeline',))
    other = GraphNode.create('RAG Pipeline','component',namespace='demo',identity_key='distinct-pipeline')
    cfg = ResolutionConfig(allow_similarity=True)
    return (
        ('exact', make_request('RAG PIPELINE',(node,)), 'matched', node.entity_id),
        ('alias', make_request('Retrieval Pipeline',(node,)), 'matched', node.entity_id),
        ('collision', make_request('RAG Pipeline',(node,other)), 'ambiguous', None),
        ('unknown', make_request('Other Service',(node,)), 'unresolved', None),
        ('lexical', make_request('RAG Pipelines',(node,),cfg), 'unresolved', None),
    )


def main():
    resolver = SimilarityEntityResolver()
    for label, request, status, selected in cases():
        result = resolver.resolve(request)
        assert result.status == status and result.selected_entity_id == selected
        if label == 'lexical':
            assert result.matches and result.matches[0].method == 'similarity'
        assert not result.metrics.total_tokens and not result.metrics.generative_llm_calls
        print(label, result.status, result.selected_node.name if result.selected_node else None,
              [(m.method,round(m.score,4)) for m in result.matches])
    print('Validation: PASS; no graph writes or model calls.')


if __name__ == '__main__':
    main()
