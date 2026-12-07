"""Provider contract for read-only resolution decisions."""
from abc import ABC, abstractmethod
from leangraph_ai.exceptions import GraphStoreError
from .schemas import ResolutionRequest, ResolutionResult


class BaseResolutionProvider(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def _resolve(self, request: ResolutionRequest) -> ResolutionResult:
        raise NotImplementedError

    def resolve(self, request: ResolutionRequest) -> ResolutionResult:
        if not isinstance(request, ResolutionRequest):
            raise GraphStoreError("Expected ResolutionRequest.")
        result = self._resolve(request)
        if not isinstance(result, ResolutionResult):
            raise GraphStoreError("Invalid resolution result.")
        if result.request != request or result.provider != self.name:
            raise GraphStoreError("Resolution request/provider mismatch.")
        return result

    def close(self) -> None:
        """Release optional provider resources."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
