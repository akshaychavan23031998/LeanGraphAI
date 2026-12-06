"""Schemas for model discovery and text generation."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """Information about an available model."""

    name: str

    provider: str

    size_bytes: int = 0

    digest: str = ""

    parameter_size: str = ""

    quantization_level: str = ""

    family: str = ""


@dataclass(frozen=True, slots=True)
class ModelRegistration:
    """Application-level model registration."""

    name: str

    provider: str = "ollama"

    role: str = "fast"

    enabled: bool = True

    priority: int = 100


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """A message supplied to a language model."""

    role: Literal["system", "user", "assistant"]

    content: str


@dataclass(slots=True)
class GenerationRequest:
    """Provider-independent generation request."""

    messages: list[ChatMessage]

    model: str | None = None

    temperature: float | None = None

    context_length: int | None = None

    max_output_tokens: int | None = None


@dataclass(slots=True)
class GenerationMetrics:
    """Model execution and token metrics."""

    execution_time_ms: float = 0.0

    load_time_ms: float = 0.0

    prompt_time_ms: float = 0.0

    generation_time_ms: float = 0.0

    prompt_tokens: int = 0

    output_tokens: int = 0

    generative_llm_calls: int = 1

    @property
    def total_tokens(self) -> int:

        return (
            self.prompt_tokens
            + self.output_tokens
        )

    @property
    def tokens_per_second(self) -> float:

        if self.generation_time_ms <= 0:
            return 0.0

        return (
            self.output_tokens
            / (self.generation_time_ms / 1000)
        )


@dataclass(slots=True)
class GenerationResponse:
    """Result returned by a model provider."""

    text: str

    model: str

    provider: str

    finish_reason: str = ""

    metrics: GenerationMetrics = field(
        default_factory=GenerationMetrics
    )