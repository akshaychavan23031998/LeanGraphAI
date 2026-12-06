"""First local embedding experiment."""

from leangraph_ai import EmbeddingEngine


def main() -> None:

    engine = EmbeddingEngine()

    text = "I want to become an AI Engineer."

    try:

        print("=" * 60)
        print("LeanGraphAI - First Embedding")
        print("=" * 60)

        print(f"\nInput: {text}")

        result = engine.embed(text)

        print(f"Model: {result.model_name}")
        print(f"Dimensions: {result.dimensions}")
        print(f"Shape: {result.vector.shape}")
        print(f"Data type: {result.vector.dtype}")
        print(f"Size: {result.size_bytes} bytes")

        print(
            f"Execution time: "
            f"{result.execution_time_ms:.2f} ms"
        )

        print("\nFirst 10 vector values:")
        print(result.vector[:10])

        print("\nEmbedding generated successfully!")

    finally:

        engine.unload()


if __name__ == "__main__":
    main()