
"""Conservative deterministic fact extraction.

Preserves source evidence, decimal numbers, units,
explicit subject binding and bounded contextual facts.
"""

import re

from dataclasses import dataclass, replace
from typing import Literal

from .citations import Evidence
from .contextual_facts import scan_contextual_project_role
from .question_intent import direct_intent, numeric_attribute, NUMERIC_UNITS
from .explicit_patterns import direct_matches, numeric_matches, uncertain_match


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
    requested_unit: str | None = None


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
        r"previous|example|hypothetical|"
        r"uncertain|unconfirmed|allegedly|"
        r"reportedly)\b",
        re.IGNORECASE,
    )

    PERSON_PATTERN = re.compile(
        r"^[A-Z][\w'’-]*"
        r"(?:\s+[A-Z][\w'’-]*){0,5}$",
        re.UNICODE,
    )

    # A decimal point between digits is not
    # a sentence boundary.
    #
    # Examples:
    # 0.25
    # 14.65 MiB
    # 99.95%
    #
    # Sentence punctuation and semicolons still
    # terminate the extracted value.

    VALUE_PATTERN = (
        r"(?P<value>"
        r"(?:[^.!?;\r\n]|(?<=\d)\.(?=\d))+"
        r")"
    )

    VALUE_END = r"(?=(?<!\d)\.|\.(?!\d)|[!?]|$)"

    def parse(
        self,
        question: str,
    ) -> FactQuery | None:

        if not isinstance(question, str):
            return None

        question = " ".join(
            question.strip().split()
        )

        direct = direct_intent(question)
        if direct is not None:
            return FactQuery(direct.attribute, direct.subject, "who")

        match = self.QUESTION_PATTERN.fullmatch(
            question
        )

        if not match:
            return None

        question_type, attribute, subject = (
            match.groups()
        )

        attribute = attribute.strip().rstrip("?")
        requested_unit = None
        if question_type.lower() == "what":
            original_attribute = attribute
            attribute = numeric_attribute(attribute)
            if attribute != original_attribute:
                requested_unit = NUMERIC_UNITS[attribute.casefold()]
            elif subject and attribute.casefold() in NUMERIC_UNITS:
                unit = NUMERIC_UNITS[attribute.casefold()]
                match_unit = re.search(rf'\s+in\s+{unit}$', subject.rstrip('?'), re.I)
                if match_unit:
                    subject = subject.rstrip('?')[:match_unit.start()]
                    requested_unit = unit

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
            requested_unit=requested_unit,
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
                self.PERSON_PATTERN.fullmatch(
                    value
                )
            )

        return True

    def _make_fact(
        self,
        query: FactQuery,
        evidence: Evidence,
        value: str,
        start: int,
        end: int,
    ) -> ExtractedFact | None:

        text = evidence.text
        citation = evidence.citation

        if not (
            0 <= start < end <= len(text)
        ):
            return None

        value = " ".join(value.split())
        if query.requested_unit:
            number = re.fullmatch(r'([+-]?\d+(?:\.\d+)?)\s+' + re.escape(query.requested_unit), value, re.I)
            if number:
                value = number[1]
            elif not re.fullmatch(r'[+-]?\d+(?:\.\d+)?', value):
                return None
            elif query.requested_unit != 'dimensions':
                # A naked source number does not establish seconds/tokens.
                return None
        if query.attribute.casefold() in ('embedding dimension', 'embedding dimensions'):
            dimension = re.fullmatch(r'(\d+)\s+dimensions?', value, re.I)
            if dimension:
                value = dimension[1]

        if query.attribute.casefold() == 'maximum sequence budget' and not query.requested_unit:
            count = re.fullmatch(r'(\d+)\s+tokens', value, re.I)
            if count:
                value = count[1]
        if not self._valid_value(
            value,
            query.question_type,
        ):
            return None

        while (
            start < end
            and text[start].isspace()
        ):
            start += 1

        exact_text = text[start:end]

        if self.UNSAFE_VALUES.search(
            exact_text
        ):
            return None

        source = replace(
            citation,
            start_char=(
                citation.start_char + start
            ),
            end_char=(
                citation.start_char + end
            ),
        )

        return ExtractedFact(
            attribute=query.attribute,
            value=value,
            evidence=Evidence(
                text=exact_text,
                similarity=evidence.similarity,
                citation=source,
            ),
        )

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

        boundary = (
            r"(?:^\s*|(?<=[.!?])\s+)"
        )

        value = self.VALUE_PATTERN

        ending = self.VALUE_END

        # Explicit subject binding.

        if query.subject:

            subject = self._flexible_phrase(
                query.subject
            )

            patterns.append(
                rf"{boundary}"
                rf"(?:the\s+)?{attribute}"
                rf"\s+of\s+{subject}"
                rf"\s+(?:is|are)\s+"
                rf"{value}{ending}"
            )

            # Possessive subject binding.

            patterns.append(
                rf"{boundary}"
                rf"{subject}['’]s\s+{attribute}"
                rf"\s+(?:is|are)\s+"
                rf"{value}{ending}"
            )

        # Implicit subject binding requires
        # matching trusted scope, unless the
        # question has no explicit subject.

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
                rf"{boundary}"
                rf"(?:the\s+)?{attribute}"
                rf"\s+(?:is|are)\s+"
                rf"{value}{ending}"
            )

        facts = []

        # ---------------------------------------------------------
        # Explicit source statements
        # ---------------------------------------------------------

        for pattern in patterns:

            for match in re.finditer(
                pattern,
                text,
                flags=re.IGNORECASE,
            ):

                start = match.start()
                end = match.end()

                if (
                    end < len(text)
                    and text[end] == "."
                ):

                    # Never interpret an internal
                    # decimal point as sentence end.

                    if (
                        end > 0
                        and text[end - 1].isdigit()
                        and end + 1 < len(text)
                        and text[end + 1].isdigit()
                    ):
                        continue

                    end += 1

                fact = self._make_fact(
                    query,
                    evidence,
                    match.group("value"),
                    start,
                    end,
                )

                if fact is not None:
                    facts.append(fact)

        # ---------------------------------------------------------
        # Conservative contextual project roles
        # ---------------------------------------------------------

        if (
            query.subject is not None
            and query.question_type == "who"
        ):

            contextual = (
                scan_contextual_project_role(
                    text,
                    query.subject,
                    query.attribute,
                )
            )

            for match in contextual.matches:

                fact = self._make_fact(
                    query,
                    evidence,
                    match.value,
                    match.start,
                    match.end,
                )

                if fact is not None:
                    facts.append(fact)

        extra = (direct_matches(text, query) if query.question_type == "who"
                 else numeric_matches(text, query))
        for value, start, end in extra:
            fact = self._make_fact(query, evidence, value, start, end)
            if fact is not None:
                facts.append(fact)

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

        contextual_uncertainty = False

        for item in evidence:

            citation = item.citation

            if (
                citation.end_char
                - citation.start_char
                != len(item.text)
            ):
                continue

            if (
                query.subject is not None
                and query.question_type == "who"
            ):

                contextual = (
                    scan_contextual_project_role(
                        item.text,
                        query.subject,
                        query.attribute,
                    )
                )

                contextual_uncertainty = (
                    contextual_uncertainty
                    or contextual.uncertain
                )

            contextual_uncertainty = contextual_uncertainty or uncertain_match(item.text, query)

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

            reason = (
                "No explicit matching fact "
                "was found in supplied evidence."
            )

            if contextual_uncertainty:

                reason = (
                    "The contextual fact is "
                    "uncertain or unsupported."
                )

            return FactResult(
                status="insufficient",
                reason=reason,
                facts=[],
            )

        values = {
            self.normalize(fact.value)
            for fact in candidates
        }

        if (
            len(values) != 1
            or contextual_uncertainty
        ):

            return FactResult(
                status="conflicting",
                reason=(
                    "Multiple different values "
                    "or uncertain contextual "
                    "statements were found "
                    "for the attribute."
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
