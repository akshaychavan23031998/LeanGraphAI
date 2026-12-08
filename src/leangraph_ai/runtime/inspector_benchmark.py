"""Application-profile benchmark inside a disposable, isolated worker."""
from .resources import PROJECT, require_evaluation_root

SUITES = {'development':'cedar_development', 'new_questions':'cedar_new_questions', 'transfer':'iris_transfer'}
DATASETS = PROJECT / 'datasets' / 'project11'
MODES = ('vector','graph','hybrid','auto')


def evaluate_runtime(runtime, suite, rounds):
    from leangraph_ai.config import CacheConfig, IntelligentRAGConfig
    from leangraph_ai.evaluation import Evaluator, RAGAdapter, load_dataset, compare_runs
    from leangraph_ai.hybrid import HybridEngine
    from leangraph_ai.rag import IntelligentRAGEngine
    from leangraph_ai.retrieval.document_search import DocumentSearch
    from .worker import NAMESPACE

    if suite not in SUITES or type(rounds) is not int or not 1 <= rounds <= 5:
        raise ValueError('Invalid benchmark options')
    require_evaluation_root(PROJECT)
    dataset = load_dataset(DATASETS / f'{SUITES[suite]}.json')
    if runtime.engine is None:
        raise ValueError('Benchmark corpus is empty')
    expected = {(d.filename,d.sha256) for d in dataset.corpus}
    actual = {(d['filename'],d['sha256']) for d in runtime.documents}
    if actual != expected:
        raise ValueError('Benchmark corpus differs from dataset manifest')
    search = DocumentSearch(runtime.search.index_engine, cache_config=CacheConfig(
        enabled=False, semantic_cache_enabled=False, database_path=runtime.root/'benchmark_cache.sqlite3'))
    rag = IntelligentRAGEngine(document_search=search, config=IntelligentRAGConfig(generation_enabled=False))
    engine = HybridEngine(runtime.graph, rag, runtime.chunks, namespace=NAMESPACE, auto_vector_fallback=False, extended_facts=runtime.engine.extended_facts)
    adapter = RAGAdapter(engine)
    adapters = {mode:adapter for mode in MODES}
    reports = {}
    # Run a fixed warmup outside scored trials so model loading isn't charged to only one profile.
    engine.ask('What is the project owner?', mode='vector', allow_generation=False)
    # Identical current extraction, embeddings and evidence validation in both arms.
    # Profile label is intentionally identical for the existing compare_runs identity check.
    for name, enabled in (('fallback_off',False),('fallback_on',True)):
        engine.auto_vector_fallback = enabled
        reports[name] = Evaluator().run(dataset, adapters, rounds=rounds, k=5,
                                        profile='app_phase12_31_ab', sample_memory=True)
    comparison = compare_runs(reports['fallback_off'], reports['fallback_on'])
    return {'suite':suite, 'protocol':{'cache_enabled':False, 'generation_enabled':False,
            'extraction':'current application corpus-derived rules (no fixture vocabulary)',
            'order':'one vector warmup; fallback-off then fallback-on; evaluator rotates route order',
            'scope':'fallback configuration A/B, not a historical version comparison'},
            'index_stats':runtime.stats, 'reports':reports, 'comparison':comparison}
