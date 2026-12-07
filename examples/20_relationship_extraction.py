"""Demonstrate automatic extraction including the supported subject modifier."""
from time import perf_counter
from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.extraction import DeterministicRelationshipExtractor, ExtractionRequest, VocabularyEntry


def main():
    text = ('Mira Rao owns Cedar Search. Cedar Search contains the RAG Pipeline. '
            'The RAG Pipeline uses the cedar_manuals collection. '
            'The cedar_manuals collection uses Cedar-Mini. Dev Sen maintains Cedar-Mini.')
    vocabulary = tuple(VocabularyEntry(n,t) for n,t in (
        ('Mira Rao','person'),('Dev Sen','person'),('Cedar Search','project'),
        ('RAG Pipeline','component'),('cedar_manuals','collection'),('Cedar-Mini','model')))
    chunk = DocumentChunk(id='synthetic-relationship-chunk',document_id='synthetic-relationship-document',
        document_version=1,content_hash='synthetic-demo',filename='synthetic_relationships.txt',
        page_number=1,chunk_index=0,start_char=0,end_char=len(text),token_count=0,text=text)
    with DeterministicRelationshipExtractor(vocabulary) as provider:
        start = perf_counter()
        result = provider.extract(ExtractionRequest(chunk))
        elapsed = (perf_counter()-start)*1000
    names = {e.mention_id:e.text for e in result.entities}
    print('SOURCE:',text)
    for r in result.relationships:
        print(names[r.subject_mention_id],f'--[{r.predicate}]-->',names[r.object_mention_id])
        print('Evidence:',r.evidence.text,r.evidence.citation.label)
    print('Entity mentions:',result.entity_count,'Relationships:',result.relationship_count)
    print(f'Elapsed time: {elapsed:.4f} ms')
    print('Resource metrics:',result.metrics)
    assert result.relationship_count == 5 and result.metrics.total_tokens == 0
    print('Validation: PASS')

if __name__ == '__main__':
    main()
