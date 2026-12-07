"""Build an isolated graph/vector QA system from the six development PDFs.

No existing index, graph, document registry or cache is opened. By default
no generative model is registered. The pinned local MiniLM tokenizer and
embedding model are used, with no downloads.
"""
if __name__ == '__main__':
    from hybrid_cli_isolation import isolate_cli
    isolate_cli()

import argparse
from contextlib import contextmanager, ExitStack
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from time import perf_counter

from leangraph_ai.config import (
    CacheConfig, DocumentConfig, GenerationConfig, IndexConfig,
    IntelligentRAGConfig, VectorStoreConfig,
)
from leangraph_ai.documents import DocumentEngine
from leangraph_ai.extraction import IngestionConfig
from leangraph_ai.graph import SQLiteGraphStore
from leangraph_ai.hybrid import HybridEngine
from leangraph_ai.indexing import IndexEngine
from leangraph_ai.models import ModelRegistry, ModelRegistration, OllamaProvider
from leangraph_ai.rag import IntelligentRAGEngine
from leangraph_ai.resolution import ContextualRelationshipExtractor, ResolvingGraphIngestionEngine
from leangraph_ai.retrieval.document_search import DocumentSearch
from leangraph_ai.vector_store import VectorStoreEngine

BASE = run_path(str(Path(__file__).with_name('27_pdf_resolution_evaluation.py')))
FILES, VOCAB = BASE['FILES'], BASE['VOCAB']
NAMESPACE = 'hybrid-evaluation'


@contextmanager
def build_system(root, *, cache_enabled=False, generation_enabled=False,
                 model_registry=None, chunker=None, vector_factory=VectorStoreEngine,
                 files=None, vocabulary=None):
    """Build from one input set; dependency injection is for diagnostics/tests.

    Production callers normally leave chunker and vector_factory unset.
    A custom BYOM registry can be supplied by the caller. A generation-enabled
    build does not implicitly select or download any provider or model.
    """
    if (files is None) != (vocabulary is None):
        raise ValueError("Custom files and vocabulary must be supplied together.")
    custom = files is not None
    paths = [Path(root)/name for name in (files if custom else FILES)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(', '.join(missing))
    if generation_enabled and model_registry is None:
        raise ValueError('Explicit model registry required for optional generation.')
    with TemporaryDirectory(prefix='leangraph-hybrid-', ignore_cleanup_errors=True) as directory, ExitStack() as stack:
        temp = Path(directory)
        dc = DocumentConfig(registry_path=temp/'documents.sqlite3', local_files_only=True)
        ic = IndexConfig(registry_path=temp/'index.sqlite3')
        vc = VectorStoreConfig(persist_directory=temp/'vectors', collection_name=ic.collection_name)
        docs = stack.enter_context(DocumentEngine(config=dc, chunker=chunker))
        graph = stack.enter_context(SQLiteGraphStore(temp/'graph.sqlite3'))
        provider = stack.enter_context(ContextualRelationshipExtractor(vocabulary if custom else VOCAB, use_default_rules=custom))
        vectors = stack.enter_context(vector_factory(config=vc, embedding_revision='unspecified'))
        index = IndexEngine(document_engine=docs, vector_engine=vectors, config=ic)
        ingestion = ResolvingGraphIngestionEngine(docs, graph, provider, IngestionConfig(namespace=NAMESPACE))
        chunks = {}
        processing_ms = index_ms = graph_ms = 0.0
        index_embedding_calls = 0
        for path in paths:
            start = perf_counter()
            processed = docs.process(path, force_reprocess=True)
            processing_ms += (perf_counter()-start)*1000
            chunks.update((c.id,c) for c in processed.chunks)
            start = perf_counter()
            indexed = index.index(path)
            index_ms += (perf_counter()-start)*1000
            index_embedding_calls += indexed.embedding_calls
            start = perf_counter()
            ingested = ingestion.ingest_processed(processed)
            graph_ms += (perf_counter()-start)*1000
            print(path.name, 'chunks=',len(processed.chunks), 'indexed=',indexed.indexed_chunks,
                  'relationships=',ingested.relationship_candidates)
        assert graph.verify_integrity()
        if custom:
            print('Graph:', graph.stats())
        else:
            predictions = BASE['collect_predictions'](graph, chunks, NAMESPACE)
            summary = BASE['summarize'](predictions)
            print('Graph:',graph.stats(),'target matches:',len(summary['matched']),'/',len(BASE['EXPECTED']))
        print(f'Build ms: documents={processing_ms:.4f} vector_index={index_ms:.4f} graph={graph_ms:.4f}; '
              f'index embedding batches={index_embedding_calls}; chunks={len(chunks)}')
        search = DocumentSearch(index_engine=index, cache_config=CacheConfig(
            enabled=cache_enabled, semantic_cache_enabled=False, database_path=temp/'cache.sqlite3'))
        rag = IntelligentRAGEngine(document_search=search, model_registry=model_registry,
                                  config=IntelligentRAGConfig(generation_enabled=generation_enabled))
        engine = HybridEngine(graph, rag, chunks, namespace=NAMESPACE)
        revision = graph.revision
        yield engine
        assert graph.revision == revision and graph.verify_integrity()
    if Path(directory).exists():
        print('Worker directory awaits parent cleanup (open database handles):', directory)
    else:
        print('Temporary directory removed.')
    print('Existing project stores untouched.')


def print_answer(result):
    print(f'{result.mode} / {result.status}: {result.answer}')
    print('Reason:',result.reason)
    for path in result.paths:
        print('Path:', ' -> '.join(n.name for n in path.nodes), 'hops=',path.hop_count)
    for e in result.evidence:
        print(e.citation.label, '/'.join(e.channels), 'support' if e.citation in result.citations else 'context', repr(e.text))
    print(f'{result.elapsed_ms:.4f} ms; embeddings={result.embedding_calls}; '
          f'vector queries={result.vector_queries}; graph searches={result.graph_searches}; '
          f'LLM calls={result.llm_calls}; tokens={result.tokens}; literal scan chunks={result.literal_scan_chunks}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/uploads'))
    parser.add_argument('--query', default='Who maintains the embedding model used by Cedar Search?')
    parser.add_argument('--mode', choices=['auto','graph','vector','hybrid'], default='auto')
    parser.add_argument('--cache', action='store_true')
    parser.add_argument('--with-llm', action='store_true')
    parser.add_argument('--model', choices=['qwen2.5-coder:1.5b','qwen2.5-coder:3b'], default='qwen2.5-coder:1.5b')
    args = parser.parse_args()
    registry = None
    if args.with_llm:
        registry = ModelRegistry()
        registry.add_provider(OllamaProvider(GenerationConfig(
            allow_cloud=False, num_threads=2, context_length=4096, max_output_tokens=256, keep_alive=0)))
        registry.register(ModelRegistration(name=args.model, role='fast'), verify_installed=False)
    with build_system(args.root, cache_enabled=args.cache, generation_enabled=args.with_llm,
                      model_registry=registry) as engine:
        print_answer(engine.ask(args.query, mode=args.mode, allow_generation=args.with_llm))


if __name__ == '__main__':
    main()
