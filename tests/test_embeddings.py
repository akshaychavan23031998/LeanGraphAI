"""Unit tests for the embedding engine."""

import numpy as np
import pytest

from leangraph_ai import (
    BaseEmbeddingProvider,
    EmbeddingEngine,
    SentenceTransformerProvider,
)

from leangraph_ai.config import EmbeddingConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
    EmbeddingError,
)


class FakeEmbeddingProvider(BaseEmbeddingProvider):
    """Lightweight provider for isolated testing."""

    def __init__(self):
        self.loaded = False

    @property
    def model_name(self):
        return "fake-embedding-model"

    @property
    def dimensions(self):
        return 3

    def load(self):
        self.loaded = True

    def embed(self, text):
        self.load()

        return np.array(
            [0.1, 0.2, 0.3],
            dtype=np.float32,
        )

    def embed_batch(self, texts):
        self.load()

        return np.array(
            [self.embed(text) for text in texts],
            dtype=np.float32,
        )

    def unload(self):
        self.loaded = False


def test_single_embedding():

    provider = FakeEmbeddingProvider()

    engine = EmbeddingEngine(
        provider=provider
    )

    result = engine.embed("Artificial intelligence")

    assert result.dimensions == 3
    assert result.vector.shape == (3,)
    assert result.vector.dtype == np.float32
    assert result.size_bytes == 12
    assert result.model_name == "fake-embedding-model"
    assert result.execution_time_ms >= 0


def test_batch_embedding():

    engine = EmbeddingEngine(
        provider=FakeEmbeddingProvider()
    )

    result = engine.embed_batch(
        ["Hello", "Artificial intelligence"]
    )

    assert result.count == 2
    assert result.dimensions == 3
    assert result.vectors.shape == (2, 3)
    assert result.size_bytes == 24


def test_context_manager():

    provider = FakeEmbeddingProvider()

    with EmbeddingEngine(provider=provider) as engine:
        assert provider.loaded is True
        engine.embed("Test")

    assert provider.loaded is False


def test_explicit_load_and_unload():

    provider = FakeEmbeddingProvider()

    engine = EmbeddingEngine(
        provider=provider
    )

    assert provider.loaded is False

    engine.load()

    assert provider.loaded is True

    engine.unload()

    assert provider.loaded is False


def test_invalid_batch_size():

    with pytest.raises(ConfigurationError):

        SentenceTransformerProvider(
            EmbeddingConfig(batch_size=0)
        )


def test_invalid_thread_count():

    with pytest.raises(ConfigurationError):

        SentenceTransformerProvider(
            EmbeddingConfig(num_threads=0)
        )


def test_lazy_loading():

    provider = SentenceTransformerProvider()

    assert provider.is_loaded is False


@pytest.mark.parametrize(
    "invalid_input",
    ["", "   ", None, 123],
)
def test_invalid_text(invalid_input):

    provider = SentenceTransformerProvider()

    with pytest.raises(EmbeddingError):
        provider.embed(invalid_input)

    assert provider.is_loaded is False


def test_empty_batch():

    provider = SentenceTransformerProvider()

    with pytest.raises(EmbeddingError):
        provider.embed_batch([])

    assert provider.is_loaded is False


def test_invalid_batch_item():

    provider = SentenceTransformerProvider()

    with pytest.raises(EmbeddingError):
        provider.embed_batch(
            ["Valid text", ""]
        )

    assert provider.is_loaded is False