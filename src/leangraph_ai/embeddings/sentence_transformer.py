"""Local Sentence Transformers embedding provider."""

import gc
from typing import Any

import numpy as np
from numpy.typing import NDArray

from leangraph_ai.config import EmbeddingConfig
from leangraph_ai.exceptions import (
    ConfigurationError,
    EmbeddingError,
)

from .base import BaseEmbeddingProvider


class SentenceTransformerProvider(BaseEmbeddingProvider):
    """Configurable local embedding provider."""

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
    ) -> None:

        self.config = config or EmbeddingConfig()

        if self.config.batch_size < 1:
            raise ConfigurationError(
                "Batch size must be positive."
            )

        if self.config.num_threads < 1:
            raise ConfigurationError(
                "Thread count must be positive."
            )

        self._model: Any = None
        self._dimensions: int | None = None

    @property
    def model_name(self) -> str:
        return self.config.model_name

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def dimensions(self) -> int:

        if self._dimensions is None:
            self.load()

        if self._dimensions is None:
            raise EmbeddingError(
                "Unable to determine embedding dimensions."
            )

        return self._dimensions

    def load(self) -> None:

        if self.is_loaded:
            return

        try:
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(
                self.config.num_threads
            )

            model = SentenceTransformer(
                self.config.model_name,
                device=self.config.device,
                local_files_only=self.config.local_files_only,
                trust_remote_code=False,
            )

            dimensions = model.get_embedding_dimension()

            if dimensions is None:
                raise EmbeddingError(
                    "Model did not report embedding dimensions."
                )

            self._model = model
            self._dimensions = int(dimensions)

        except Exception as exc:

            self._model = None
            self._dimensions = None

            raise EmbeddingError(
                f"Failed to load model {self.model_name}: {exc}"
            ) from exc

    def embed(
        self,
        text: str,
    ) -> NDArray[np.float32]:

        return self.embed_batch([text])[0]

    def embed_batch(
        self,
        texts: list[str],
    ) -> NDArray[np.float32]:

        if not isinstance(texts, list) or not texts:
            raise EmbeddingError(
                "Provide a non-empty list of texts."
            )

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise EmbeddingError(
                "Every input must be a non-empty string."
            )

        self.load()

        try:

            vectors = self._model.encode(
                texts,
                batch_size=self.config.batch_size,
                normalize_embeddings=(
                    self.config.normalize_embeddings
                ),
                convert_to_numpy=True,
                show_progress_bar=False,
            )

            result = np.asarray(
                vectors,
                dtype=np.float32,
            )

            expected_shape = (
                len(texts),
                self.dimensions,
            )

            if result.shape != expected_shape:
                raise EmbeddingError(
                    f"Unexpected embedding shape: {result.shape}"
                )

            if not np.isfinite(result).all():
                raise EmbeddingError(
                    "Embeddings contain invalid values."
                )

            return result

        except Exception as exc:
            raise EmbeddingError(
                f"Embedding generation failed: {exc}"
            ) from exc

    def unload(self) -> None:

        self._model = None
        self._dimensions = None

        gc.collect()