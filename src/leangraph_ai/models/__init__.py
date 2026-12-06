"""Model-independent language generation interfaces."""

from .base import BaseModelProvider

from .ollama_provider import OllamaProvider

from .registry import ModelRegistry

from .schemas import (
    ChatMessage,
    GenerationMetrics,
    GenerationRequest,
    GenerationResponse,
    ModelInfo,
    ModelRegistration,
)


__all__ = [
    "BaseModelProvider",
    "OllamaProvider",
    "ModelRegistry",
    "ChatMessage",
    "GenerationMetrics",
    "GenerationRequest",
    "GenerationResponse",
    "ModelInfo",
    "ModelRegistration",
]