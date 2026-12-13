"""Tests for model providers and model registration."""

from dataclasses import replace

import pytest

from leangraph_ai.config import GenerationConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
    ModelNotFoundError,
    ModelProviderError,
)

from leangraph_ai.models import (
    ChatMessage,
    GenerationRequest,
    ModelRegistry,
    ModelRegistration,
    OllamaProvider,
)


def test_ollama_endpoint_can_be_overridden_explicitly(monkeypatch):
    monkeypatch.setenv("LEANGRAPH_OLLAMA_URL", "http://host.docker.internal:11434")
    provider = OllamaProvider()
    assert provider.base_url == "http://host.docker.internal:11434"


def test_ollama_endpoint_defaults_to_loopback(monkeypatch):
    monkeypatch.delenv("LEANGRAPH_OLLAMA_URL", raising=False)
    assert OllamaProvider().base_url == "http://127.0.0.1:11434"


@pytest.fixture
def provider(monkeypatch):

    instance = OllamaProvider()

    def fake_request(
        endpoint,
        payload=None,
    ):

        if endpoint == "/api/tags":

            return {
                "models": [
                    {
                        "name": "test-model:1b",

                        "size": 1000000,

                        "digest": "test-digest",

                        "details": {
                            "parameter_size": "1B",

                            "quantization_level": "Q4",

                            "family": "test",
                        },
                    },

                    {
                        "name": "test-model:3b",

                        "size": 3000000,
                    },
                ],
            }

        if endpoint == "/api/ps":

            return {
                "models": []
            }

        if endpoint == "/api/chat":

            return {
                "model": payload["model"],

                "message": {
                    "role": "assistant",

                    "content": "Generated answer.",
                },

                "done": True,

                "done_reason": "stop",

                "load_duration": 100000000,

                "prompt_eval_duration": 50000000,

                "eval_duration": 1000000000,

                "prompt_eval_count": 20,

                "eval_count": 10,
            }

        raise ModelProviderError(
            "Unknown endpoint."
        )

    monkeypatch.setattr(
        instance,
        "_request",
        fake_request,
    )

    return instance


@pytest.fixture
def registry(provider):

    instance = ModelRegistry()

    instance.add_provider(provider)

    return instance


def make_request():

    return GenerationRequest(
        model="test-model:1b",

        messages=[
            ChatMessage(
                role="user",

                content="Explain AI.",
            )
        ],
    )


def test_provider_name(provider):

    assert provider.name == "ollama"


def test_provider_available(provider):

    assert provider.is_available()


def test_provider_unavailable(
    provider,
    monkeypatch,
):

    def fail(*args, **kwargs):

        raise ModelProviderError(
            "Server unavailable."
        )

    monkeypatch.setattr(
        provider,
        "_request",
        fail,
    )

    assert not provider.is_available()


def test_model_discovery(provider):

    models = provider.list_models()

    assert len(models) == 2

    assert models[0].name == "test-model:1b"

    assert models[0].parameter_size == "1B"


def test_model_exists(provider):

    assert provider.model_exists(
        "test-model:1b"
    )


def test_model_missing(provider):

    assert not provider.model_exists(
        "missing-model"
    )


def test_running_models(provider):

    assert provider.running_models() == []


def test_generation_response(provider):

    result = provider.generate(
        make_request()
    )

    assert result.text == "Generated answer."

    assert result.model == "test-model:1b"

    assert result.provider == "ollama"

    assert result.finish_reason == "stop"


def test_generation_metrics(provider):

    result = provider.generate(
        make_request()
    )

    assert result.metrics.prompt_tokens == 20

    assert result.metrics.output_tokens == 10

    assert result.metrics.total_tokens == 30

    assert result.metrics.load_time_ms == 100

    assert result.metrics.generation_time_ms == 1000

    assert result.metrics.tokens_per_second == 10

    assert result.metrics.generative_llm_calls == 1


def test_generation_payload(
    provider,
    monkeypatch,
):

    original = provider._request

    captured = {}

    def capture(endpoint, payload=None):

        captured.update(payload or {})

        return original(
            endpoint,
            payload,
        )

    monkeypatch.setattr(
        provider,
        "_request",
        capture,
    )

    provider.generate(make_request())

    assert captured["stream"] is False

    assert captured["keep_alive"] == 0

    assert captured["options"]["num_ctx"] == 4096

    assert captured["options"]["num_predict"] == 256

    assert captured["options"]["num_thread"] == 2


def test_empty_messages(provider):

    with pytest.raises(ConfigurationError):

        provider.generate(
            GenerationRequest(
                messages=[]
            )
        )


def test_empty_message_content(provider):

    with pytest.raises(ConfigurationError):

        provider.generate(
            GenerationRequest(
                messages=[
                    ChatMessage(
                        role="user",
                        content=" ",
                    )
                ],
            )
        )


def test_invalid_role(provider):

    with pytest.raises(ConfigurationError):

        provider.generate(
            GenerationRequest(
                messages=[
                    ChatMessage(
                        role="invalid",
                        content="Hello",
                    )
                ],
            )
        )


def test_remote_endpoint_blocked():

    with pytest.raises(ConfigurationError):

        OllamaProvider(
            GenerationConfig(
                base_url="https://example.com"
            )
        )


def test_invalid_context_budget():

    with pytest.raises(ConfigurationError):

        OllamaProvider(
            GenerationConfig(
                context_length=0
            )
        )


def test_invalid_output_budget():

    with pytest.raises(ConfigurationError):

        OllamaProvider(
            GenerationConfig(
                context_length=4096,

                max_output_tokens=5000,
            )
        )


def test_request_context_limit(provider):

    request = make_request()

    request.context_length = 8192

    with pytest.raises(ConfigurationError):

        provider.generate(request)


def test_request_output_limit(provider):

    request = make_request()

    request.max_output_tokens = 512

    with pytest.raises(ConfigurationError):

        provider.generate(request)


def test_incomplete_generation(
    provider,
    monkeypatch,
):

    monkeypatch.setattr(
        provider,

        "_request",

        lambda *args, **kwargs: {
            "done": False,
        },
    )

    with pytest.raises(ModelProviderError):

        provider.generate(
            make_request()
        )


def test_registry_empty(registry):

    assert registry.count() == 0


def test_registry_register(registry):

    registry.register(
        ModelRegistration(
            name="test-model:1b"
        )
    )

    assert registry.count() == 1


def test_registry_unknown_model(registry):

    with pytest.raises(ModelNotFoundError):

        registry.register(
            ModelRegistration(
                name="missing-model"
            )
        )


def test_registry_remove(registry):

    registry.register(
        ModelRegistration(
            name="test-model:1b"
        )
    )

    assert registry.remove(
        "test-model:1b"
    )

    assert registry.count() == 0


def test_registry_disable(registry):

    registry.register(
        ModelRegistration(
            name="test-model:1b"
        )
    )

    registry.set_enabled(
        "test-model:1b",

        False,
    )

    assert registry.list_models(
        enabled_only=True
    ) == []


def test_registry_enable(registry):

    registry.register(
        ModelRegistration(
            name="test-model:1b",

            enabled=False,
        )
    )

    registry.set_enabled(
        "test-model:1b",

        True,
    )

    assert len(
        registry.list_models(
            enabled_only=True
        )
    ) == 1


def test_registry_role_selection(registry):

    registry.register(
        ModelRegistration(
            name="test-model:1b",

            role="fast",
        )
    )

    registry.register(
        ModelRegistration(
            name="test-model:3b",

            role="reasoning",
        )
    )

    assert registry.select(
        "fast"
    ).name == "test-model:1b"

    assert registry.select(
        "reasoning"
    ).name == "test-model:3b"


def test_registry_priority_selection(registry):

    registry.register(
        ModelRegistration(
            name="test-model:1b",

            priority=20,
        )
    )

    registry.register(
        ModelRegistration(
            name="test-model:3b",

            priority=10,
        )
    )

    assert registry.select().name == (
        "test-model:3b"
    )


def test_registry_no_enabled_model(registry):

    with pytest.raises(ModelNotFoundError):

        registry.select()


def test_registry_custom_model(registry):

    registry.register(
        ModelRegistration(
            name="custom-model",

            role="custom",
        ),

        verify_installed=False,
    )

    assert registry.select(
        "custom"
    ).name == "custom-model"


def test_registry_unknown_provider(registry):

    with pytest.raises(ConfigurationError):

        registry.get_provider(
            "unknown-provider"
        )
