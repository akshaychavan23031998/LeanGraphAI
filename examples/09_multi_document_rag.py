"""Interactive local multi-document RAG demonstration."""

import argparse

from contextlib import contextmanager
from pathlib import Path

from leangraph_ai.config import (
    CacheConfig,
    DocumentConfig,
    GenerationConfig,
    IndexConfig,
    RAGConfig,
    VectorStoreConfig,
)

from leangraph_ai.documents import DocumentEngine

from leangraph_ai.indexing import IndexEngine

from leangraph_ai.models import (
    ModelRegistration,
    ModelRegistry,
    OllamaProvider,
)

from leangraph_ai.rag import (
    RAGEngine,
    RAGRequest,
)

from leangraph_ai.retrieval.document_search import (
    DocumentSearch,
)

from leangraph_ai.vector_store import VectorStoreEngine


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"


@contextmanager
def build_system(
    generation_enabled=True,
    cache_enabled=True,
    cache_path=None,
    fast_model="qwen2.5-coder:1.5b",
    reasoning_model="qwen2.5-coder:3b",
):

    index_config = IndexConfig(
        registry_path=(
            DATA / "indexing" / "registry.sqlite3"
        ),
    )

    document_config = DocumentConfig(
        registry_path=(
            DATA / "documents" / "registry.sqlite3"
        ),
    )

    vector_config = VectorStoreConfig(
        persist_directory=DATA / "vector_db",

        collection_name=index_config.collection_name,
    )

    with DocumentEngine(
        document_config
    ) as documents:

        with VectorStoreEngine(
            config=vector_config
        ) as vectors:

            index = IndexEngine(
                document_engine=documents,

                vector_engine=vectors,

                config=index_config,
            )

            snapshot = index.snapshot()

            if not snapshot.documents:

                raise RuntimeError(
                    "No indexed documents. Run "
                    "examples/07_multi_document_search.py first."
                )

            search = DocumentSearch(
                index_engine=index,

                cache_config=CacheConfig(
                    enabled=cache_enabled,

                    database_path=(
                        cache_path

                        if cache_path is not None

                        else DATA / "cache"
                        / "rag_retrieval.sqlite3"
                    ),
                ),
            )

            registry = ModelRegistry()

            if generation_enabled:

                provider = OllamaProvider(
                    GenerationConfig(
                        context_length=4096,

                        max_output_tokens=256,

                        num_threads=2,

                        keep_alive=0,

                        allow_cloud=False,
                    )
                )

                registry.add_provider(provider)

                # Example-specific registrations.
                # No model downloads or discovery calls.

                if fast_model:

                    registry.register(
                        ModelRegistration(
                            name=fast_model,
                            role="fast",
                            priority=10,
                        ),

                        verify_installed=False,
                    )

                if reasoning_model:

                    if reasoning_model != fast_model:

                        registry.register(
                            ModelRegistration(
                                name=reasoning_model,
                                role="reasoning",
                                priority=20,
                            ),

                            verify_installed=False,
                        )

            engine = RAGEngine(
                document_search=search,

                model_registry=registry,

                config=RAGConfig(
                    generation_enabled=generation_enabled,
                ),
            )

            yield engine


def print_response(response):

    print("\n" + "=" * 60)

    print(f"Question: {response.query}")

    print(f"Route: {response.route}")

    print(f"Reason: {response.reason}")

    print(
        f"Corpus version: {response.corpus_version}"
    )

    print(
        f"Model: {response.model or 'None'}"
    )

    print(
        f"Retrieval source: "
        f"{response.retrieval_source or 'None'}"
    )

    print("\nANSWER")

    print("-" * 60)

    print(response.answer)

    if response.citations:

        print("\nSOURCE CITATIONS")

        print("-" * 60)

        for citation in response.citations:

            print(citation.label)

    print("\nEXECUTION METRICS")

    print("-" * 60)

    metrics = response.metrics

    print(
        f"Total latency: "
        f"{metrics.execution_time_ms:.2f} ms"
    )

    print(
        f"Retrieval latency: "
        f"{metrics.retrieval_time_ms:.2f} ms"
    )

    print(
        f"Context build latency: "
        f"{metrics.context_build_time_ms:.2f} ms"
    )

    print(
        f"Embedding calls: {metrics.embedding_calls}"
    )

    print(
        f"Vector queries: {metrics.vector_store_queries}"
    )

    print(
        f"Generative LLM calls: "
        f"{metrics.generative_llm_calls}"
    )

    print(
        f"Retrieved chunks: {metrics.evidence_chunks}"
    )

    print(
        f"Context chunks: {metrics.context_chunks}"
    )

    print(
        f"Prompt bytes: {metrics.prompt_bytes}"
    )

    print(
        f"Total generation tokens: {metrics.total_tokens}"
    )

    print(
        f"Citation status: {response.citation_status}"
    )

    if metrics.available_ram_gb is not None:

        print(
            f"Available RAM before generation: "
            f"{metrics.available_ram_gb:.2f} GiB"
        )

    if metrics.generation:

        generation = metrics.generation

        print(
            f"Model loading: "
            f"{generation.load_time_ms:.2f} ms"
        )

        print(
            f"Prompt processing: "
            f"{generation.prompt_time_ms:.2f} ms"
        )

        print(
            f"Generation time: "
            f"{generation.generation_time_ms:.2f} ms"
        )

        print(
            f"Prompt tokens: {generation.prompt_tokens}"
        )

        print(
            f"Output tokens: {generation.output_tokens}"
        )

        print(
            f"Tokens per second: "
            f"{generation.tokens_per_second:.2f}"
        )


def main():

    parser = argparse.ArgumentParser(
        description="LeanGraphAI local RAG"
    )

    parser.add_argument(
        "--query",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--mode",
        choices=[
            "auto",
            "extractive",
            "generate",
        ],
        default="auto",
    )

    parser.add_argument(
        "--role",
        default="fast",
    )

    parser.add_argument(
        "--no-llm",
        action="store_true",
    )

    parser.add_argument(
        "--fast-model",
        default="qwen2.5-coder:1.5b",
    )

    parser.add_argument(
        "--reasoning-model",
        default="qwen2.5-coder:3b",
    )

    args = parser.parse_args()

    generation_enabled = (
        not args.no_llm
        and args.mode != "extractive"
    )

    with build_system(
        generation_enabled=generation_enabled,

        fast_model=args.fast_model,

        reasoning_model=args.reasoning_model,
    ) as engine:

        print("=" * 60)

        print("LeanGraphAI - Multi-document RAG")

        print("=" * 60)

        print(f"Mode: {args.mode}")

        print(f"Model role: {args.role}")

        print(
            f"Generation enabled: {generation_enabled}"
        )

        def execute(question):

            response = engine.ask(
                RAGRequest(
                    query=question,

                    mode=args.mode,

                    model_role=args.role,
                )
            )

            print_response(response)

        if args.query:

            execute(args.query)

            return

        print(
            "\nEnter a question, or type exit to stop."
        )

        while True:

            try:

                question = input(
                    "\nYou: "
                ).strip()

            except (EOFError, KeyboardInterrupt):

                print("\nSession ended.")

                break

            if question.lower() in {
                "exit",
                "quit",
            }:

                break

            if not question:

                continue

            execute(question)


if __name__ == "__main__":

    main()