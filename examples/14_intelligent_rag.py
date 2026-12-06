"""Interactive intelligent multi-document RAG."""

import argparse
import importlib

from contextlib import contextmanager

from leangraph_ai.config import IntelligentRAGConfig

from leangraph_ai.rag import (
    IntelligentRAGEngine,
    RAGRequest,
)


demo = importlib.import_module(
    "09_multi_document_rag"
)


@contextmanager
def build_intelligent_system(
    generation_enabled=False,
    trusted_scope=None,
    cache_enabled=True,
    cache_path=None,
    fast_model="qwen2.5-coder:1.5b",
    reasoning_model="qwen2.5-coder:3b",
):

    with demo.build_system(
        generation_enabled=generation_enabled,
        cache_enabled=cache_enabled,
        cache_path=cache_path,
        fast_model=fast_model,
        reasoning_model=reasoning_model,
    ) as base_engine:

        engine = IntelligentRAGEngine(
            document_search=base_engine.document_search,
            model_registry=base_engine.model_registry,
            config=IntelligentRAGConfig(
                generation_enabled=generation_enabled,
                trusted_scope=trusted_scope,
            ),
        )

        yield engine


def print_response(response):

    demo.print_response(response)

    metrics = response.metrics

    print("\nQUALITY METRICS")
    print("-" * 60)

    print(
        f"Validation status: "
        f"{response.validation_status}"
    )

    print(
        f"Reranking: "
        f"{metrics.reranking_time_ms:.4f} ms"
    )

    print(
        f"Fact extraction: "
        f"{metrics.fact_extraction_time_ms:.4f} ms"
    )

    print(
        f"Passage selection: "
        f"{metrics.passage_selection_time_ms:.4f} ms"
    )

    print(
        f"Answer validation: "
        f"{metrics.validation_time_ms:.4f} ms"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        default=None,
    )

    parser.add_argument(
        "--scope",
        default=None,
    )

    parser.add_argument(
        "--with-llm",
        action="store_true",
    )

    parser.add_argument(
        "--mode",
        choices=["auto", "extractive", "generate"],
        default="auto",
    )

    parser.add_argument(
        "--role",
        default="fast",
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

    if args.mode == "generate" and not args.with_llm:

        parser.error(
            "Generate mode requires --with-llm."
        )

    with build_intelligent_system(
        generation_enabled=args.with_llm,
        trusted_scope=args.scope,
        fast_model=args.fast_model,
        reasoning_model=args.reasoning_model,
    ) as engine:

        print("=" * 60)

        print("LeanGraphAI - Intelligent RAG")

        print("=" * 60)

        print(
            f"Generation enabled: {args.with_llm}"
        )

        print(f"Trusted scope: {args.scope}")

        print(f"Execution mode: {args.mode}")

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

        while True:

            try:

                question = input(
                    "\nYou: "
                ).strip()

            except (KeyboardInterrupt, EOFError):

                break

            if question.lower() in {"exit", "quit"}:

                break

            if question:

                execute(question)


if __name__ == "__main__":

    main()