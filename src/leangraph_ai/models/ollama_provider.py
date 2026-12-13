"""Local Ollama language model provider."""

import json

from dataclasses import asdict
from threading import Lock
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import (
    Request,
    ProxyHandler,
    HTTPRedirectHandler,
    build_opener,
)

from leangraph_ai.config import GenerationConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
    ModelNotFoundError,
    ModelProviderError,
)

from .base import BaseModelProvider

from .schemas import (
    GenerationMetrics,
    GenerationRequest,
    GenerationResponse,
    ModelInfo,
)


class NoRedirectHandler(HTTPRedirectHandler):
    """Prevent redirects to unexpected destinations."""

    def redirect_request(
        self,
        req,
        fp,
        code,
        msg,
        headers,
        newurl,
    ):

        return None


class OllamaProvider(BaseModelProvider):
    """Generate text using a local Ollama server."""

    def __init__(
        self,
        config: GenerationConfig | None = None,
    ) -> None:

        self.config = config or GenerationConfig()

        self._validate_config()

        self.base_url = (
            self.config.base_url.rstrip("/")
        )

        self._generation_lock = Lock()

        # Disable environment proxies and redirects
        # for local inference requests.

        self._opener = build_opener(
            ProxyHandler({}),
            NoRedirectHandler(),
        )

    @property
    def name(self) -> str:

        return "ollama"

    def _validate_config(self):

        parsed = urlparse(
            self.config.base_url
        )

        if parsed.scheme not in {
            "http",
            "https",
        }:

            raise ConfigurationError(
                "Invalid Ollama URL scheme."
            )

        if not parsed.hostname:

            raise ConfigurationError(
                "Ollama hostname is required."
            )

        if (
            parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path not in {"", "/"}
        ):

            raise ConfigurationError(
                "Invalid Ollama base URL."
            )

        if not self.config.allow_cloud:

            if parsed.hostname not in {
                "localhost",
                "127.0.0.1",
                "::1",
                # Docker Desktop's documented host bridge for an explicitly
                # configured host-local Ollama service.
                "host.docker.internal",
            }:

                raise ConfigurationError(
                    "Non-local inference endpoints "
                    "are disabled."
                )

        if self.config.context_length < 256:

            raise ConfigurationError(
                "Context length is too small."
            )

        if not (
            0
            < self.config.max_output_tokens
            < self.config.context_length
        ):

            raise ConfigurationError(
                "Invalid output token budget."
            )

        if not (
            0 <= self.config.temperature <= 2
        ):

            raise ConfigurationError(
                "Invalid generation temperature."
            )

        if self.config.timeout_seconds < 1:

            raise ConfigurationError(
                "Invalid request timeout."
            )

        if self.config.num_threads < 1:

            raise ConfigurationError(
                "Invalid CPU thread count."
            )

    def _request(
        self,
        endpoint: str,
        payload: dict | None = None,
    ) -> dict:

        url = (
            self.base_url + endpoint
        )

        body = None

        if payload is not None:

            body = json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")

        request = Request(
            url=url,

            data=body,

            headers={
                "Content-Type": "application/json",
            },

            method=(
                "POST"
                if payload is not None
                else "GET"
            ),
        )

        try:

            with self._opener.open(
                request,

                timeout=(
                    self.config.timeout_seconds
                ),
            ) as response:

                raw = response.read(
                    4 * 1024 * 1024 + 1
                )

            if len(raw) > 4 * 1024 * 1024:

                raise ModelProviderError(
                    "Ollama response exceeded "
                    "the configured safety limit."
                )

            result = json.loads(
                raw.decode("utf-8")
            )

            if not isinstance(result, dict):

                raise ModelProviderError(
                    "Invalid Ollama response."
                )

            if result.get("error"):

                raise ModelProviderError(
                    str(result["error"])
                )

            return result

        except HTTPError as exc:

            if (
                exc.code == 404
                and endpoint == "/api/chat"
            ):

                raise ModelNotFoundError(
                    "Requested model or endpoint "
                    "was not found."
                ) from exc

            raise ModelProviderError(
                f"Ollama HTTP error: {exc.code}"
            ) from exc

        except (
            URLError,
            TimeoutError,
            OSError,
        ) as exc:

            raise ModelProviderError(
                "Could not communicate with Ollama. "
                "Verify that the local server is running."
            ) from exc

        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
        ) as exc:

            raise ModelProviderError(
                "Invalid Ollama JSON response."
            ) from exc

    def is_available(self) -> bool:

        try:

            self.list_models()

            return True

        except ModelProviderError:

            return False

    def list_models(self) -> list[ModelInfo]:

        response = self._request(
            "/api/tags"
        )

        models = response.get("models")

        if not isinstance(models, list):

            raise ModelProviderError(
                "Invalid installed model list."
            )

        results = []

        for item in models:

            if not isinstance(item, dict):
                continue

            name = (
                item.get("name")
                or item.get("model")
            )

            if not name:
                continue

            details = item.get("details") or {}

            results.append(
                ModelInfo(
                    name=name,

                    provider=self.name,

                    size_bytes=int(
                        item.get("size", 0)
                    ),

                    digest=item.get(
                        "digest", ""
                    ),

                    parameter_size=details.get(
                        "parameter_size", ""
                    ),

                    quantization_level=details.get(
                        "quantization_level", ""
                    ),

                    family=details.get(
                        "family", ""
                    ),
                )
            )

        return results

    def model_exists(
        self,
        name: str,
    ) -> bool:

        return any(
            model.name == name

            for model in self.list_models()
        )

    def running_models(self) -> list[dict]:

        response = self._request(
            "/api/ps"
        )

        return response.get(
            "models", []
        )

    def _validate_request(
        self,
        request: GenerationRequest,
    ):

        if not request.messages:

            raise ConfigurationError(
                "At least one message is required."
            )

        for message in request.messages:

            if message.role not in {
                "system",
                "user",
                "assistant",
            }:

                raise ConfigurationError(
                    "Invalid chat message role."
                )

            if (
                not isinstance(
                    message.content, str
                )
                or not message.content.strip()
            ):

                raise ConfigurationError(
                    "Message content cannot be empty."
                )

        if not any(
            message.role == "user"

            for message in request.messages
        ):

            raise ConfigurationError(
                "A user message is required."
            )

    def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:

        self._validate_request(request)

        model = (
            request.model
            if request.model is not None
            else self.config.default_model
        )

        if (
            not isinstance(model, str)
            or not model.strip()
        ):

            raise ConfigurationError(
                "A valid model name is required."
            )

        context_length = (
            request.context_length
            if request.context_length is not None
            else self.config.context_length
        )

        max_output_tokens = (
            request.max_output_tokens
            if request.max_output_tokens is not None
            else self.config.max_output_tokens
        )

        temperature = (
            request.temperature
            if request.temperature is not None
            else self.config.temperature
        )

        if (
            not isinstance(context_length, int)
            or isinstance(context_length, bool)
            or not 256 <= context_length
            <= self.config.context_length
        ):

            raise ConfigurationError(
                "Invalid request context length."
            )

        if (
            not isinstance(max_output_tokens, int)
            or isinstance(max_output_tokens, bool)
            or not 0 < max_output_tokens
            < context_length
            or max_output_tokens
            > self.config.max_output_tokens
        ):

            raise ConfigurationError(
                "Invalid request output token budget."
            )

        if not 0 <= temperature <= 2:

            raise ConfigurationError(
                "Invalid request temperature."
            )

        payload = {
            "model": model,

            "messages": [
                asdict(message)
                for message in request.messages
            ],

            "stream": False,

            "keep_alive": (
                self.config.keep_alive
            ),

            "options": {
                "num_ctx": context_length,

                "num_predict": max_output_tokens,

                "temperature": temperature,

                "num_thread": (
                    self.config.num_threads
                ),
            },
        }

        with self._generation_lock:

            start = perf_counter()

            response = self._request(
                "/api/chat",

                payload,
            )

            execution_time_ms = (
                perf_counter() - start
            ) * 1000

        if response.get("done") is not True:

            raise ModelProviderError(
                "Ollama did not return "
                "a completed generation."
            )

        message = response.get("message")

        if not isinstance(message, dict):

            raise ModelProviderError(
                "Missing generated message."
            )

        text = message.get("content")

        if (
            not isinstance(text, str)
            or not text.strip()
        ):

            raise ModelProviderError(
                "Model returned an empty response."
            )

        metrics = GenerationMetrics(
            execution_time_ms=execution_time_ms,

            load_time_ms=(
                response.get(
                    "load_duration", 0
                ) / 1_000_000
            ),

            prompt_time_ms=(
                response.get(
                    "prompt_eval_duration", 0
                ) / 1_000_000
            ),

            generation_time_ms=(
                response.get(
                    "eval_duration", 0
                ) / 1_000_000
            ),

            prompt_tokens=int(
                response.get(
                    "prompt_eval_count", 0
                )
            ),

            output_tokens=int(
                response.get(
                    "eval_count", 0
                )
            ),
        )

        return GenerationResponse(
            text=text.strip(),

            model=response.get(
                "model", model
            ),

            provider=self.name,

            finish_reason=response.get(
                "done_reason", ""
            ),

            metrics=metrics,
        )
