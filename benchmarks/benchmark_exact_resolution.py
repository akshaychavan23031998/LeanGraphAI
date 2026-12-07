"""Small deterministic benchmark, plus a 64-candidate lexical ranking workload."""
from pathlib import Path
from runpy import run_path
from statistics import median
from time import perf_counter
from leangraph_ai.graph import GraphNode
from leangraph_ai.resolution import ExactEntityResolver, SimilarityEntityResolver, ResolutionConfig


def measure(label, resolver, cases, iterations=1000):
    durations = []
    for i in range(iterations):
        _, request, status, selected = cases[i % len(cases)]
        started = perf_counter()
        result = resolver.resolve(request)
        durations.append((perf_counter()-started)*1000)
        assert result.status == status and result.selected_entity_id == selected
        assert not any((result.metrics.embedding_calls,result.metrics.vector_store_queries,
                        result.metrics.generative_llm_calls,result.metrics.total_tokens))
    durations.sort()
    print(f'{label}: {iterations} verified requests; median_ms={median(durations):.4f}; p95_ms={durations[(95*iterations+99)//100-1]:.4f}')


def main():
    demo = run_path(str(Path(__file__).resolve().parents[1]/'examples'/'25_exact_entity_resolution.py'))
    cases = demo['cases']()
    measure('Exact/alias/abstention', ExactEntityResolver(), cases)
    measure('Exact plus lexical ranking', SimilarityEntityResolver(), cases)
    nodes = tuple(GraphNode.create(f'RAG Pipeline {i}','component',namespace='demo') for i in range(64))
    req = demo['make_request']('RAG Pipelines',nodes,ResolutionConfig(allow_similarity=True))
    measure('64-candidate lexical ranking',SimilarityEntityResolver(),(('bounded',req,'unresolved',None),))
    print('Embedding calls: 0; vector queries: 0; LLM calls: 0; generation tokens: 0')
    print('Latency excludes candidate retrieval and request construction.')


if __name__ == '__main__':
    main()
