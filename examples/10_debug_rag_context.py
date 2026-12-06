"""Inspect retrieval ranking and RAG context selection."""

import argparse
import importlib
import json


demo = importlib.import_module(
    "09_multi_document_rag"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        default="Who is the project owner of Project Cedar?",
    )

    args = parser.parse_args()

    query = args.query

    with demo.build_system(
        generation_enabled=False
    ) as engine:

        retrieval = engine.document_search.search(
            query=query,
            top_k=8,
            min_similarity=0.25,
            allow_semantic_cache=False,
        )

        print("=" * 60)
        print("LeanGraphAI - RAG Context Debugger")
        print("=" * 60)

        print(f"\nQuestion: {query}")
        print(f"Corpus version: {retrieval.corpus_version}")
        print(f"Retrieval source: {retrieval.source}")

        context = engine.context_builder.build(
            query,
            retrieval.evidence,
        )

        selected_ids = {
            item.citation.citation_id
            for item in context.evidence
        }

        print("\nRETRIEVAL RANKING")
        print("=" * 60)

        for rank, item in enumerate(
            retrieval.evidence,
            start=1,
        ):

            selected = (
                item.citation.citation_id
                in selected_ids
            )

            print(f"\nRank: {rank}")
            print(f"Citation: {item.citation.label}")
            print(f"Similarity: {item.similarity:.4f}")
            print(f"Characters: {len(item.text)}")
            print(f"Selected for prompt: {selected}")

        print("\nSELECTED EVIDENCE")
        print("=" * 60)

        for item in context.evidence:

            print(f"\n{item.citation.label}")
            print("-" * 60)
            print(item.text)

        print("\nOMITTED EVIDENCE")
        print("=" * 60)

        for item in retrieval.evidence:

            if item.citation.citation_id not in selected_ids:

                print(f"\n{item.citation.label}")
                print("-" * 60)
                print(item.text)

        print("\nSYSTEM PROMPT")
        print("=" * 60)

        print(context.messages[0].content)

        print("\nUSER PROMPT")
        print("=" * 60)

        print(
            json.dumps(
                json.loads(
                    context.messages[1].content
                ),
                indent=2,
                ensure_ascii=False,
            )
        )

        print("\nDEBUG SUMMARY")
        print("=" * 60)

        print(f"Retrieved chunks: {len(retrieval.evidence)}")
        print(f"Selected chunks: {len(context.evidence)}")
        print(f"Omitted chunks: {context.omitted_chunks}")
        print(f"Prompt bytes: {context.prompt_bytes}")

        print(
            f"Embedding calls: "
            f"{retrieval.metrics.embedding_calls}"
        )

        print(
            f"Vector queries: "
            f"{retrieval.metrics.vector_store_queries}"
        )

        print("Generative LLM calls: 0")

        print("\nDebugging completed.")


if __name__ == "__main__":
    main()