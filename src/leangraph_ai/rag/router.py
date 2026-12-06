"""Deterministic execution routing."""

import re

from leangraph_ai.config import RAGConfig

from leangraph_ai.exceptions import ConfigurationError

from .schemas import (
    RAGRequest,
    RouteDecision,
)


class ExecutionRouter:

    METADATA_ACTIONS = {
        "how many documents are indexed": "document_count",

        "how many pdfs are indexed": "document_count",

        "how many indexed documents are there": "document_count",

        "list indexed documents": "list_documents",

        "list all indexed documents": "list_documents",

        "how many chunks are indexed": "chunk_count",

        "what is the indexed corpus version": "corpus_version",
    }

    EVIDENCE_PREFIXES = (
        "show evidence for ",
        "show sources for ",
        "find passages about ",
        "retrieve passages about ",
    )

    def __init__(
        self,
        config: RAGConfig | None = None,
    ) -> None:

        self.config = config or RAGConfig()

    @staticmethod
    def normalize(query: str) -> str:

        return re.sub(
            r"\s+",
            " ",
            query.strip().lower(),
        ).rstrip("?.!")

    def validate(
        self,
        request: RAGRequest,
    ) -> None:

        if (
            not isinstance(request.query, str)
            or not request.query.strip()
        ):
            raise ConfigurationError(
                "Question cannot be empty."
            )

        if request.mode not in {
            "auto",
            "extractive",
            "generate",
        }:
            raise ConfigurationError(
                "Unsupported RAG execution mode."
            )

    def route(
        self,
        request: RAGRequest,
    ) -> RouteDecision:

        self.validate(request)

        query = self.normalize(request.query)

        if request.mode == "auto":

            action = self.METADATA_ACTIONS.get(
                query
            )

            if action:

                return RouteDecision(
                    route="metadata",
                    reason="Exact metadata operation.",
                    metadata_action=action,
                )

        if request.mode == "extractive":

            return RouteDecision(
                route="extractive",
                reason="Extractive execution requested.",
            )

        if not self.config.generation_enabled:

            return RouteDecision(
                route="extractive",
                reason="Generation is disabled.",
            )

        if (
            request.mode == "auto"

            and query.startswith(
                self.EVIDENCE_PREFIXES
            )
        ):
            return RouteDecision(
                route="extractive",
                reason="User requested source evidence.",
            )

        return RouteDecision(
            route="generate",
            reason="Question requires optional synthesis.",
        )