"""Provider-independent knowledge extraction interface."""

from abc import ABC, abstractmethod

from leangraph_ai.exceptions import GraphStoreError

from .schemas import (
    ExtractionRequest,
    ExtractionResult,
)


class BaseExtractionProvider(ABC):
    """Common interface for knowledge extraction providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the provider identifier."""
        raise NotImplementedError

    @property
    @abstractmethod
    def requires_llm(self) -> bool:
        """Return whether the provider requires an LLM."""
        raise NotImplementedError

    @abstractmethod
    def _extract(
        self,
        request: ExtractionRequest,
    ) -> ExtractionResult:
        """Implement provider-specific extraction."""
        raise NotImplementedError

    def extract(
        self,
        request: ExtractionRequest,
    ) -> ExtractionResult:
        """Validate request, enforce policy and check output."""

        if not isinstance(
            request,
            ExtractionRequest,
        ):
            raise GraphStoreError(
                "Expected an ExtractionRequest."
            )

        if (
            self.requires_llm
            and not request.config.allow_llm
        ):
            raise GraphStoreError(
                "LLM extraction is disabled."
            )

        result = self._extract(request)

        if not isinstance(
            result,
            ExtractionResult,
        ):
            raise GraphStoreError(
                "Provider returned an invalid extraction result."
            )

        if result.request != request:
            raise GraphStoreError(
                "Provider returned a result for another request."
            )

        if result.provider != self.name:
            raise GraphStoreError(
                "Extraction provider identity mismatch."
            )

        if (
            not self.requires_llm
            and result.metrics.generative_llm_calls > 0
        ):
            raise GraphStoreError(
                "Non-LLM provider reported LLM usage."
            )

        return result

    def close(self) -> None:
        """Release optional provider resources."""

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.close()

        return False