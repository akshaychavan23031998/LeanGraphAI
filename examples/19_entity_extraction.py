"""Demonstrate configurable deterministic extraction on synthetic text."""
from hashlib import sha256
from time import perf_counter
from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.extraction import DeterministicEntityExtractor, ExtractionRequest, VocabularyEntry


def main():
    text='Mira Rao owns Cedar Search. The RAG Pipeline uses the cedar_manuals collection and the Cedar-Mini embedding model.'
    chunk=DocumentChunk(id='demo-chunk',document_id='demo-doc',document_version=1,content_hash=sha256(text.encode()).hexdigest(),filename='synthetic_entities.txt',page_number=1,chunk_index=0,start_char=0,end_char=len(text),token_count=0,text=text)
    provider=DeterministicEntityExtractor((VocabularyEntry('Cedar Search','project'),))
    start=perf_counter()
    result=provider.extract(ExtractionRequest(chunk))
    print('SOURCE:',text)
    for entity in result.entities:
        print(entity.text,entity.entity_type,entity.span,entity.confidence)
    expected=[('Mira Rao','person'),('Cedar Search','project'),('RAG Pipeline','component'),('cedar_manuals','collection'),('Cedar-Mini','model')]
    assert [(e.text,e.entity_type) for e in result.entities]==expected
    print('Entities:',result.entity_count)
    print('Relationships:',result.relationship_count)
    print('End-to-end latency (ms):',round((perf_counter()-start)*1000,4))
    print('Metrics:',result.metrics)
    print('Validation: PASS')


if __name__=='__main__':
    main()
