"""Provider-independent language model interface."""

from abc import ABC, abstractmethod

from .schemas import (
    GenerationRequest,
    GenerationResponse,
    ModelInfo,
)


class BaseModelProvider(ABC):
    """Contract for language model providers."""

    @property
    @abstractmethod
    def name(self) -> str:

        ...

    @abstractmethod
    def is_available(self) -> bool:

        ...

    @abstractmethod
    def list_models(self) -> list[ModelInfo]:

        ...

    @abstractmethod
    def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:

        ...