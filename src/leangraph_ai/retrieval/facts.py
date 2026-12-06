"""Conservative deterministic fact extraction."""

import re

from dataclasses import dataclass, replace
from typing import Literal

from .citations import Evidence


FactStatus = Literal[
    "supported",
    "conflicting",
    "insufficient",
    "unsupported",
]


@dataclass(frozen=True, slots=True)
class FactQuery:
    attribute: str
    subject: str | None
    question_type: str


@dataclass(frozen=True, slots=True)
class ExtractedFact:
    attribute: str
    value: str
    evidence: Evidence


@dataclass(slots=True)
class FactResult:
    status: FactStatus
    reason: str
    value: str | None = None
    facts: list[ExtractedFact] | None = None


class DeterministicFactExtractor:
    """Extract explicit facts without language model inference."""

    QUESTION_PATTERN = re.compile(
        r"^(who|what)\s+(?:is|are)\s+"
        r"(?:the\s+)?(.+?)"
        r"(?:\s+of\s+(.+?))?\s*\??$",
        re.IGNORECASE,
    )

    UNSAFE_VALUES = re.compile(
        r"\b(?:not|unknown|unspecified|possibly|"
        r"probably|might|may|could|former|"
        r"previous|example|hypothetical)\b",
        re.IGNORECASE,
    )

    PERSON_PATTERN = re.compile(
        r"^[A-Z][\w'’-]*"
        r"(?:\s+[A-Z][\w'’-]*){0,5}$",
        re.UNICODE,
    )

    def parse(
        self,
        question: str,
    ) -> FactQuery | None:

        if not isinstance(question, str):
            return None

        question = " ".join(
            question.strip().split()
        )

        match = self.QUESTION_PATTERN.fullmatch(
            question
        )

        if not match:
            return None

        question_type, attribute, subject = (
            match.groups()
        )

        attribute = attribute.strip().rstrip("?")

        if not attribute:
            return None

        if len(attribute.split()) > 8:
            return None

        return FactQuery(
            attribute=attribute,
            subject=(
                subject.strip().rstrip("?")
                if subject
                else None
            ),
            question_type=question_type.lower(),
        )

    @staticmethod
    def normalize(text: str) -> str:

        return " ".join(
            text.casefold().split()
        )

    @staticmethod
    def _flexible_phrase(
        text: str,
    ) -> str:

        return r"\s+".join(
            re.escape(word)
            for word in text.split()
        )

    def _valid_value(
        self,
        value: str,
        question_type: str,
    ) -> bool:

        if not value or len(value) > 300:
            return False

        if self.UNSAFE_VALUES.search(value):
            return False

        if question_type == "who":

            return bool(
                self.PERSON_PATTERN.fullmatch(value)
            )

        return True

    def _extract_from_evidence(
        self,
        query: FactQuery,
        evidence: Evidence,
        trusted_scope: str | None,
    ) -> list[ExtractedFact]:

        text = evidence.text

        citation = evidence.citation

        if (
            citation.end_char
            - citation.start_char
            != len(text)
        ):
            return []

        attribute = self._flexible_phrase(
            query.attribute
        )

        patterns = []

        # Explicit subject binding is preferred.
        # Example: The storage owner of Project Atlas
        # is Alice Smith.

        if query.subject:

            subject = self._flexible_phrase(
                query.subject
            )

            patterns.append(
                rf"(?:^\s*|(?<=[.!?])\s+)"
                rf"(?:the\s+)?{attribute}"
                rf"\s+of\s+{subject}"
                rf"\s+(?:is|are)\s+"
                rf"(?P<value>[^.!?;\n]+)"
                rf"(?=[.!?]|$)"
            )

            # Example: Project Atlas's storage owner
            # is Alice Smith.

            patterns.append(
                rf"(?:^\s*|(?<=[.!?])\s+)"
                rf"{subject}['’]s\s+{attribute}"
                rf"\s+(?:is|are)\s+"
                rf"(?P<value>[^.!?;\n]+)"
                rf"(?=[.!?]|$)"
            )

        # An implicit subject is accepted only when
        # the caller explicitly supplies matching
        # trusted scope, or no subject is requested.

        scope_matches = (
            query.subject is None
            or (
                trusted_scope is not None
                and self.normalize(trusted_scope)
                == self.normalize(query.subject)
            )
        )

        if scope_matches:

            patterns.append(
                rf"(?:^\s*|(?<=[.!?])\s+)"
                rf"(?:the\s+)?{attribute}"
                rf"\s+(?:is|are)\s+"
                rf"(?P<value>[^.!?;\n]+)"
                rf"(?=[.!?]|$)"
            )

        facts = []

        for pattern in patterns:

            for match in re.finditer(
                pattern,
                text,
                flags=re.IGNORECASE,
            ):

                value = " ".join(
                    match.group("value").split()
                )

                if not self._valid_value(
                    value,
                    query.question_type,
                ):
                    continue

                start = match.start()
                end = match.end()

                # Remove leading whitespace consumed by
                # the sentence boundary without changing
                # the original source text.
                #
                # Adjusting the start offset preserves
                # exact citation provenance and allows
                # extracted facts to be validated again.

                while start < end and text[start].isspace():
                    start += 1

                if (
                    end < len(text)
                    and text[end] == "."
                ):
                    end += 1

                exact_text = text[start:end]

                if self.UNSAFE_VALUES.search(
                    exact_text
                ):
                    continue

                source = replace(
                    citation,
                    start_char=(
                        citation.start_char + start
                    ),
                    end_char=(
                        citation.start_char + end
                    ),
                )

                facts.append(
                    ExtractedFact(
                        attribute=query.attribute,
                        value=value,
                        evidence=Evidence(
                            text=exact_text,
                            similarity=evidence.similarity,
                            citation=source,
                        ),
                    )
                )

        return facts

    def extract(
        self,
        question: str,
        evidence: list[Evidence],
        *,
        trusted_scope: str | None = None,
    ) -> FactResult:

        query = self.parse(question)

        if query is None:

            return FactResult(
                status="unsupported",
                reason=(
                    "Question does not match a "
                    "supported extraction pattern."
                ),
                facts=[],
            )

        candidates = []

        seen = set()

        for item in evidence:

            facts = self._extract_from_evidence(
                query,
                item,
                trusted_scope,
            )

            for fact in facts:

                citation = fact.evidence.citation

                identity = (
                    citation.document_id,
                    citation.document_version,
                    citation.content_hash,
                    citation.page_number,
                    citation.start_char,
                    citation.end_char,
                    self.normalize(fact.value),
                )

                if identity in seen:
                    continue

                seen.add(identity)

                candidates.append(fact)

        if not candidates:

            return FactResult(
                status="insufficient",
                reason=(
                    "No explicit matching fact "
                    "was found in supplied evidence."
                ),
                facts=[],
            )

        values = {
            self.normalize(fact.value)
            for fact in candidates
        }

        if len(values) != 1:

            return FactResult(
                status="conflicting",
                reason=(
                    "Multiple different values "
                    "were found for the attribute."
                ),
                facts=candidates,
            )

        candidates.sort(
            key=lambda fact: (
                -fact.evidence.similarity,
                fact.evidence.citation.document_id,
                fact.evidence.citation.start_char,
            )
        )

        return FactResult(
            status="supported",
            reason=(
                "A consistent explicit fact was "
                "found in the supplied evidence."
            ),
            value=candidates[0].value,
            facts=candidates,
        )