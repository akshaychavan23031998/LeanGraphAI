
"""Deterministic entity candidate extraction without model inference."""

import re
from time import perf_counter

from leangraph_ai.exceptions import GraphStoreError

from .base import BaseExtractionProvider
from .entity_rules import (
    VocabularyEntry,
    default_rules,
)
from .schemas import (
    EntityMention,
    ExtractionMetrics,
    ExtractionResult,
    SourceSpan,
)
from .sentence_splitter import SentenceSplitter


_LEADING_ARTICLE = re.compile(
    r"^(?:the|a|an)\s+",
    re.IGNORECASE,
)

_INVALID_STANDALONE = frozenset({
    "the",
    "a",
    "an",
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "they",
    "their",
    "fictional",
    "changing",
    "new",
    "old",
    "existing",
    "current",
    "default",
    "local",
    "unknown",
    "some",
    "any",
    "model",
    "project",
    "component",
    "pipeline",
    "database",
    "collection",
    "service",
    "system",
    "application",
    "assistant",
    "engine",
    "router",
    "owner",
    "maintainer",
    "manager",
    "director",
})


def _normalize_candidate(text: str) -> str:
    """Normalize only for candidate validation."""

    return " ".join(text.casefold().split())


def _is_valid_default_candidate(
    text: str,
    entity_type: str,
) -> bool:
    """Reject unsupported grammatical fragments.

    Explicit user vocabulary is validated separately and is not
    subjected to these default contextual heuristics.
    """

    normalized = _normalize_candidate(text)

    if not normalized:
        return False

    if normalized in _INVALID_STANDALONE:
        return False

    if not any(character.isalpha() for character in text):
        return False

    words = normalized.split()

    if entity_type == "person":
        if not 2 <= len(words) <= 3:
            return False

        if any(
            word in _INVALID_STANDALONE
            for word in words
        ):
            return False

    if entity_type == "collection":
        if "_" not in text:
            return False

    return True


class DeterministicEntityExtractor(BaseExtractionProvider):
    """Prefer explicit vocabulary, contextual patterns and longer spans."""

    def __init__(
        self,
        vocabulary: tuple[VocabularyEntry, ...] = (),
        *,
        use_default_rules: bool = True,
    ):
        if (
            not isinstance(vocabulary, tuple)
            or len(vocabulary) > 512
        ):
            raise GraphStoreError(
                "Vocabulary must be a tuple of at most 512 entries."
            )

        if type(use_default_rules) is not bool:
            raise GraphStoreError(
                "use_default_rules must be boolean."
            )

        seen = {}
        compiled = []

        for entry in vocabulary:

            if not isinstance(entry, VocabularyEntry):
                raise GraphStoreError(
                    "Expected VocabularyEntry."
                )

            key = " ".join(
                entry.text.casefold().split()
            )

            if key in seen:
                if seen[key] != entry.entity_type:
                    raise GraphStoreError(
                        "Conflicting vocabulary types."
                    )
                continue

            seen[key] = entry.entity_type

            literal = r"\s+".join(
                re.escape(word)
                for word in entry.text.split()
            )

            pattern = re.compile(
                r"(?<![\w-])(?:"
                + literal
                + r")(?![\w-])",
                re.IGNORECASE,
            )

            compiled.append(
                (entry.entity_type, pattern)
            )

        self._vocabulary = tuple(compiled)

        self._rules = (
            default_rules()
            if use_default_rules
            else ()
        )

        self._splitter = SentenceSplitter()

    @property
    def name(self):
        return "deterministic-entities"

    @property
    def requires_llm(self):
        return False

    def _extract(self, request):

        start = perf_counter()

        candidates = {}

        limit = min(
            request.config.max_mention_characters,
            request.config.max_evidence_characters,
            1024,
        )

        text = request.chunk.text
        warnings = []

        rejected_invalid = 0

        def add(
            left,
            right,
            kind,
            priority,
            confidence,
        ):
            nonlocal rejected_invalid

            # Explicit vocabulary retains its original exact span.
            if priority < 100:

                article = _LEADING_ARTICLE.match(
                    text[left:right]
                )

                if article:
                    left += article.end()

            if not 0 < right - left <= limit:
                return

            candidate_text = text[left:right]

            if priority < 100:

                if not _is_valid_default_candidate(
                    candidate_text,
                    kind,
                ):
                    rejected_invalid += 1
                    return

            key = (left, right, kind)
            score = (priority, confidence)

            if (
                key not in candidates
                or score > candidates[key]
            ):
                candidates[key] = score

        # -------------------------------------------------------------
        # Candidate discovery
        # -------------------------------------------------------------

        from .heading_rules import heading_ranges
        headings = set(heading_ranges(text))
        for sentence in self._splitter.split(text):
            if (sentence.start, sentence.end) in headings:
                continue

            segment = sentence.extract(text)

            for kind, pattern in self._vocabulary:

                for match in pattern.finditer(segment):

                    add(
                        sentence.start + match.start(),
                        sentence.start + match.end(),
                        kind,
                        100,
                        1.0,
                    )

            for rule in self._rules:

                for match in rule.pattern.finditer(segment):

                    left, right = match.span("entity")

                    add(
                        sentence.start + left,
                        sentence.start + right,
                        rule.entity_type,
                        rule.priority,
                        rule.confidence,
                    )

        # -------------------------------------------------------------
        # Resolve overlapping candidates
        # -------------------------------------------------------------

        ranked = sorted(
            candidates,
            key=lambda key: (
                -candidates[key][0],
                -(key[1] - key[0]),
                -candidates[key][1],
                key[0],
                key[1],
                key[2],
            ),
        )

        selected = []
        occupied = bytearray(len(text))

        for left, right, kind in ranked:

            if any(occupied[left:right]):
                continue

            if (
                len(selected)
                >= request.config.max_entities_per_chunk
            ):
                warnings.append(
                    "Entity limit reached; "
                    "additional candidates omitted."
                )
                break

            occupied[left:right] = (
                b"\x01" * (right - left)
            )

            selected.append(
                (left, right, kind)
            )

        # -------------------------------------------------------------
        # Construct source-backed entity mentions
        # -------------------------------------------------------------

        entities = tuple(
            EntityMention.create(
                request,
                SourceSpan(left, right),
                kind,
                candidates[(left, right, kind)][1],
            )
            for left, right, kind in sorted(selected)
        )

        if rejected_invalid:
            warnings.append(
                f"Rejected {rejected_invalid} invalid "
                "default entity candidate(s)."
            )

        return ExtractionResult(
            request=request,
            provider=self.name,
            entities=entities,
            metrics=ExtractionMetrics(
                execution_time_ms=(
                    perf_counter() - start
                ) * 1000,
            ),
            warnings=tuple(warnings),
        )
