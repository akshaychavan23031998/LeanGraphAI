"""Extract explicit relationships without model inference."""

import re
from time import perf_counter

from leangraph_ai.exceptions import GraphStoreError

from .base import BaseExtractionProvider
from .entity_extractor import DeterministicEntityExtractor
from .relationship_rules import (
    default_relationship_rules,
    is_supported_statement,
)
from .schemas import (
    ExtractionMetrics,
    ExtractionResult,
    RelationshipCandidate,
)
from .sentence_splitter import SentenceSplitter


_PREFIX = re.compile(
    r"\s*(?:(?:the|a|an|project)\s+)?",
    re.IGNORECASE,
)

_SUFFIX = re.compile(
    r"\s*(?:(?:collection|embedding\s+model|model|project)"
    r"\s*)?\.\s*",
    re.IGNORECASE,
)

_ARTICLE = re.compile(
    r"\s+(?:the|a|an)\s*$",
    re.IGNORECASE,
)


class DeterministicRelationshipExtractor(
    BaseExtractionProvider
):
    """Extract explicit single-sentence binary relationships."""

    def __init__(
        self,
        vocabulary=(),
        *,
        use_default_rules=True,
    ):
        self._entities = DeterministicEntityExtractor(
            vocabulary,
            use_default_rules=use_default_rules,
        )

        self._splitter = SentenceSplitter()
        self._rules = default_relationship_rules()

    @property
    def name(self):
        return "deterministic-relationships"

    @property
    def requires_llm(self):
        return False

    def _extract(self, request):
        started = perf_counter()

        entity_result = self._entities.extract(request)
        entities = entity_result.entities
        text = request.chunk.text

        relationships = []
        seen = set()
        warnings = list(entity_result.warnings)

        limit = request.config.max_relationships_per_chunk

        for sentence in self._splitter.split(text):
            statement = sentence.extract(text)

            if not is_supported_statement(statement):
                continue

            if (
                sentence.length
                > request.config.max_evidence_characters
            ):
                continue

            mentions = sorted(
                (
                    entity
                    for entity in entities
                    if sentence.contains(entity.span)
                ),
                key=lambda entity: entity.span.start,
            )

            # Only accept explicit binary statements.
            # Coordination and coreference are future work.
            if len(mentions) != 2:
                continue

            left, right = mentions

            prefix = text[
                sentence.start:left.span.start
            ]

            suffix = text[
                right.span.end:sentence.end
            ]

            if not _PREFIX.fullmatch(prefix):
                continue

            if not _SUFFIX.fullmatch(suffix):
                continue

            bridge = text[
                left.span.end:right.span.start
            ]

            bridge = _ARTICLE.sub(" ", bridge)

            for rule in self._rules:
                if not rule.pattern.fullmatch(bridge):
                    continue

                subject, object_ = (
                    (right, left)
                    if rule.reverse
                    else (left, right)
                )

                if rule.predicate in (
                    "owned_by",
                    "maintained_by",
                ):
                    if object_.entity_type not in (
                        "person",
                        "organization",
                    ):
                        continue

                candidate = RelationshipCandidate.create(
                    request=request,
                    subject=subject,
                    predicate=rule.predicate,
                    object=object_,
                    evidence_span=sentence,
                    confidence=min(
                        rule.confidence,
                        subject.confidence,
                        object_.confidence,
                    ),
                    citation_id=(
                        f"E{len(relationships) + 1}"
                    ),
                )

                if candidate.relationship_id in seen:
                    continue

                if len(relationships) >= limit:
                    warnings.append(
                        "Relationship limit reached; "
                        "additional candidates omitted."
                    )

                    return self._build_result(
                        request,
                        entities,
                        relationships,
                        warnings,
                        started,
                    )

                relationships.append(candidate)
                seen.add(candidate.relationship_id)

                break

        return self._build_result(
            request,
            entities,
            relationships,
            warnings,
            started,
        )

    def _build_result(
        self,
        request,
        entities,
        relationships,
        warnings,
        started,
    ):
        return ExtractionResult(
            request=request,
            provider=self.name,
            entities=entities,
            relationships=tuple(relationships),
            warnings=tuple(warnings),
            metrics=ExtractionMetrics(
                execution_time_ms=(
                    perf_counter() - started
                ) * 1000,
            ),
        )

    def close(self):
        self._entities.close()