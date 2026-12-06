"""Demonstrate model discovery and local generation."""

from dataclasses import replace

from leangraph_ai.config import GenerationConfig

from leangraph_ai.models import (
    ChatMessage,
    GenerationRequest,
    ModelRegistration,
    ModelRegistry,
    OllamaProvider,
)


def main():

    print("=" * 60)

    print("LeanGraphAI - Local Model Provider")

    print("=" * 60)

    config = GenerationConfig(
        default_model="qwen2.5-coder:1.5b",

        context_length=4096,

        max_output_tokens=128,

        num_threads=2,

        keep_alive=0,
    )

    provider = OllamaProvider(config)

    if not provider.is_available():

        print(
            "Ollama is not available."
        )

        print(
            "Start Ollama and execute again."
        )

        return

    print("\nOllama connection: SUCCESS")

    models = provider.list_models()

    print(
        f"Installed models: {len(models)}"
    )

    for model in models:

        print("\n" + "-" * 60)

        print(f"Model: {model.name}")

        print(
            f"Size: "
            f"{model.size_bytes / 1024 ** 3:.2f} GiB"
        )

        print(
            f"Parameters: "
            f"{model.parameter_size}"
        )

        print(
            f"Quantization: "
            f"{model.quantization_level}"
        )

    registry = ModelRegistry()

    registry.add_provider(provider)

    preferred_models = [
        ModelRegistration(
            name="qwen2.5-coder:1.5b",

            role="fast",

            priority=10,
        ),

        ModelRegistration(
            name="qwen2.5-coder:3b",

            role="reasoning",

            priority=20,
        ),
    ]

    installed = {
        model.name for model in models
    }

    for registration in preferred_models:

        if registration.name in installed:

            registry.register(
                registration,

                verify_installed=False,
            )

    print("\n" + "=" * 60)

    print("REGISTERED MODELS")

    print("=" * 60)

    for model in registry.list_models():

        print(
            f"{model.name} | "
            f"role={model.role} | "
            f"enabled={model.enabled}"
        )

    if not registry.count():

        print("No preferred test models installed.")

        return

    for registration in (
        registry.list_models(
            enabled_only=True
        )
    ):

        print("\n" + "=" * 60)

        print(
            f"Testing: {registration.name}"
        )

        print("=" * 60)

        request = GenerationRequest(
            model=registration.name,

            messages=[
                ChatMessage(
                    role="system",

                    content=(
                        "Explain technical concepts "
                        "clearly and concisely."
                    ),
                ),

                ChatMessage(
                    role="user",

                    content=(
                        "What is retrieval-augmented "
                        "generation? Explain in three "
                        "short sentences."
                    ),
                ),
            ],

            max_output_tokens=128,
        )

        response = provider.generate(
            request
        )

        print("\nGenerated answer:")

        print(response.text)

        metrics = response.metrics

        print("\nExecution metrics:")

        print(
            f"Model: {response.model}"
        )

        print(
            f"Total latency: "
            f"{metrics.execution_time_ms:.2f} ms"
        )

        print(
            f"Model loading: "
            f"{metrics.load_time_ms:.2f} ms"
        )

        print(
            f"Prompt processing: "
            f"{metrics.prompt_time_ms:.2f} ms"
        )

        print(
            f"Generation time: "
            f"{metrics.generation_time_ms:.2f} ms"
        )

        print(
            f"Prompt tokens: "
            f"{metrics.prompt_tokens}"
        )

        print(
            f"Output tokens: "
            f"{metrics.output_tokens}"
        )

        print(
            f"Total tokens: "
            f"{metrics.total_tokens}"
        )

        print(
            f"Generation speed: "
            f"{metrics.tokens_per_second:.2f} tokens/sec"
        )

        print(
            f"Finish reason: "
            f"{response.finish_reason}"
        )

    print("\n" + "=" * 60)

    print("MODEL REGISTRY MANAGEMENT")

    print("=" * 60)

    first = registry.list_models()[0]

    registry.set_enabled(
        first.name,

        False,

        first.provider,
    )

    print(
        f"Disabled: {first.name}"
    )

    registry.set_enabled(
        first.name,

        True,

        first.provider,
    )

    print(
        f"Re-enabled: {first.name}"
    )

    print(
        f"Running models: "
        f"{provider.running_models()}"
    )

    print("\nLocal model experiment completed.")


if __name__ == "__main__":

    main()