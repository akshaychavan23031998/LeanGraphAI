"""Small labeled synthetic evaluation and repeated extraction timings."""
import argparse
from hashlib import sha256
from statistics import median
from time import perf_counter
from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.extraction import DeterministicEntityExtractor, ExtractionRequest, VocabularyEntry

# Labels are explicit character spans built from unique literal annotations.
CASES=(
    ('Alice Brown maintains the Search Engine.', [('Alice Brown','person'),('Search Engine','component')]),
    ('The orbit_docs collection uses the Orbit-Mini embedding model.', [('orbit_docs','collection'),('Orbit-Mini','model')]),
    ('Project Orbit Search is active.', [('Orbit Search','project')]),
    ('The Vector Database stores records.', [('Vector Database','database')]),
    ('Ordinary text without named entities.', []),
    ('OpenAI develops software.', [('OpenAI','organization')]),
    ('Bob Jones visited Paris.', [('Bob Jones','person'),('Paris','location')]),
    ('The report mentions Nimbus.', [('Nimbus','project')]),
    ('Dr. Alice Brown owns the Search Engine.', [('Alice Brown','person'),('Search Engine','component')]),
    ('Nothing changed. The Runtime Service is available.', [('Runtime Service','component')]),
)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--iterations',type=int,default=100)
    args=parser.parse_args()
    if args.iterations<1: parser.error('iterations must be positive')
    provider=DeterministicEntityExtractor((VocabularyEntry('Nimbus','project'),))
    fixtures=[]
    tp=fp=fn=0
    for i,(text,labels) in enumerate(CASES):
        chunk=DocumentChunk(id=f'chunk-{i}',document_id=f'doc-{i}',document_version=1,content_hash=sha256(text.encode()).hexdigest(),filename='synthetic_eval.txt',page_number=1,chunk_index=0,start_char=0,end_char=len(text),token_count=0,text=text)
        request=ExtractionRequest(chunk)
        fixtures.append(request)
        gold={(text.index(name),text.index(name)+len(name),kind) for name,kind in labels}
        result=provider.extract(request)
        predicted={(e.span.start,e.span.end,e.entity_type) for e in result.entities}
        tp+=len(gold & predicted); fp+=len(predicted-gold); fn+=len(gold-predicted)
        print(f'Case {i+1}: TP={len(gold&predicted)} FP={len(predicted-gold)} FN={len(gold-predicted)}')
        for left,right,kind in sorted(gold-predicted): print('  missed:',text[left:right],kind)
        for left,right,kind in sorted(predicted-gold): print('  unexpected:',text[left:right],kind)
    precision=tp/(tp+fp) if tp+fp else 0
    recall=tp/(tp+fn) if tp+fn else 0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0
    timings=[]
    for _ in range(args.iterations):
        for request in fixtures:
            start=perf_counter(); result=provider.extract(request); timings.append((perf_counter()-start)*1000)
            assert result.metrics.generative_llm_calls==result.metrics.total_tokens==result.metrics.embedding_calls==result.metrics.vector_store_queries==0
    print(f'TP={tp} FP={fp} FN={fn}')
    print(f'Precision={precision:.4f} Recall={recall:.4f} F1={f1:.4f}')
    print('Timed requests:',len(timings))
    print(f'Median latency (ms): {median(timings):.4f}')
    print(f'P95 latency (ms): {sorted(timings)[int(.95*(len(timings)-1))]:.4f}')
    print('Model calls and generation tokens: 0')
    print('Synthetic benchmark completed.')


if __name__=='__main__':
    main()
