"""Configurable language model registration."""

from dataclasses import replace
from threading import RLock

from leangraph_ai.exceptions import (
    ConfigurationError,
    ModelNotFoundError,
)

from .base import BaseModelProvider

from .schemas import ModelRegistration


class ModelRegistry:
    """Manage application-level model availability."""

    def __init__(self):

        self._providers = {}

        self._models = {}

        self._lock = RLock()

    def add_provider(
        self,
        provider: BaseModelProvider,
    ) -> None:

        with self._lock:

            self._providers[
                provider.name
            ] = provider

    def get_provider(
        self,
        name: str,
    ) -> BaseModelProvider:

        with self._lock:

            provider = self._providers.get(
                name
            )

            if provider is None:

                raise ConfigurationError(
                    f"Unknown model provider: {name}"
                )

            return provider

    def register(
        self,
        model: ModelRegistration,
        verify_installed: bool = True,
    ) -> None:

        if (
            not model.name.strip()
            or not model.role.strip()
        ):

            raise ConfigurationError(
                "Model name and role are required."
            )

        provider = self.get_provider(
            model.provider
        )

        if verify_installed:

            installed = {
                item.name

                for item in provider.list_models()
            }

            if model.name not in installed:

                raise ModelNotFoundError(
                    f"Model is not installed: "
                    f"{model.name}"
                )

        key = (
            model.provider,
            model.name,
        )

        with self._lock:

            self._models[key] = model

    def remove(
        self,
        name: str,
        provider: str = "ollama",
    ) -> bool:

        with self._lock:

            key = (
                provider,
                name,
            )

            return (
                self._models.pop(
                    key, None
                ) is not None
            )

    def set_enabled(
        self,
        name: str,
        enabled: bool,
        provider: str = "ollama",
    ) -> None:

        with self._lock:

            key = (
                provider,
                name,
            )

            if key not in self._models:

                raise ModelNotFoundError(
                    f"Unregistered model: {name}"
                )

            self._models[key] = replace(
                self._models[key],

                enabled=enabled,
            )

    def list_models(
        self,
        enabled_only: bool = False,
    ) -> list[ModelRegistration]:

        with self._lock:

            models = list(
                self._models.values()
            )

            if enabled_only:

                models = [
                    model

                    for model in models

                    if model.enabled
                ]

            return sorted(
                models,

                key=lambda item: (
                    item.priority,
                    item.provider,
                    item.name,
                ),
            )

    def select(
        self,
        role: str = "fast",
    ) -> ModelRegistration:

        models = [
            model

            for model in self.list_models(
                enabled_only=True
            )

            if model.role == role
        ]

        if not models:

            raise ModelNotFoundError(
                f"No enabled model for role: {role}"
            )

        return models[0]

    def count(self) -> int:

        with self._lock:

            return len(self._models)