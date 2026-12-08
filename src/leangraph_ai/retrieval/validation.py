"""Conservative evidence-support validation."""

import re

from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal

from .citations import Citation, Evidence

from .facts import DeterministicFactExtractor


ValidationStatus = Literal[
    "supported",
    "contradicted",
    "insufficient",
    "conflicting",
    "invalid_citations",
    "unverified",
]


@dataclass(slots=True)
class ValidationResult:
    status: ValidationStatus
    reason: str

    expected_value: str | None = None

    citations: list[Citation] = field(
        default_factory=list
    )

    execution_time_ms: float = 0.0

    @property
    def accepted(self) -> bool:

        return self.status == "supported"


class AnswerSupportValidator:
    """Validate explicit factual answers without an LLM."""

    CITATION_PATTERN = re.compile(
        r"\[((?:S|P)[1-9][0-9]*)\]"
    )

    def __init__(
        self,
        extractor: DeterministicFactExtractor | None = None,
    ) -> None:

        self.extractor = (
            extractor or DeterministicFactExtractor()
        )

    @staticmethod
    def normalize(text: str) -> str:

        return " ".join(
            text.casefold().split()
        ).rstrip(".")

    @staticmethod
    def _finish(
        result: ValidationResult,
        start: float,
    ) -> ValidationResult:

        result.execution_time_ms = (
            perf_counter() - start
        ) * 1000

        return result

    @staticmethod
    def _identity(citation: Citation) -> tuple:

        return (
            citation.document_id,
            citation.document_version,
            citation.content_hash,
            citation.page_number,
            citation.chunk_id,
            citation.filename,
            citation.start_char,
            citation.end_char,
        )

    def _is_original_span(
        self,
        selected: Evidence,
        original: Evidence,
    ) -> bool:

        a = selected.citation

        b = original.citation

        if self._identity(a)[:6] != self._identity(b)[:6]:
            return False

        if (
            a.start_char < b.start_char

            or a.end_char > b.end_char

            or a.end_char <= a.start_char
        ):
            return False

        if (
            b.end_char - b.start_char
            != len(original.text)
        ):
            return False

        start = a.start_char - b.start_char

        end = a.end_char - b.start_char

        return (
            original.text[start:end]
            == selected.text
        )

    def _validate_evidence(
        self,
        available: list[Evidence],
        retrieved: list[Evidence],
    ) -> bool:

        identifiers = set()

        for item in available:

            citation = item.citation

            identifier = citation.citation_id

            if identifier in identifiers:
                return False

            identifiers.add(identifier)

            if not self.CITATION_PATTERN.fullmatch(
                f"[{identifier}]"
            ):
                return False

            if (
                citation.end_char
                - citation.start_char
                != len(item.text)
            ):
                return False

            if not any(
                self._is_original_span(item, parent)

                for parent in retrieved
            ):
                return False

        return True

    def _answer_forms(
        self,
        question: str,
        value: str,
    ) -> set[str]:

        parsed = self.extractor.parse(question)

        if parsed is None:
            return set()

        attribute = parsed.attribute

        forms = {
            value,

            f"The {attribute} is {value}",

            f"{attribute} is {value}",

            f"The {attribute} are {value}",

            f"{attribute} are {value}",
        }

        if parsed.subject:

            subject = parsed.subject

            forms.update({
                f"The {attribute} of "
                f"{subject} is {value}",

                f"{attribute} of "
                f"{subject} is {value}",

                f"{subject}'s "
                f"{attribute} is {value}",

                f"{subject}’s "
                f"{attribute} is {value}",
            })

        return {
            self.normalize(form)

            for form in forms
        }

    def validate(
        self,
        question: str,
        answer: str,
        evidence: list[Evidence],
        *,
        retrieved_evidence: list[Evidence] | None = None,
        trusted_scope: str | None = None,
    ) -> ValidationResult:

        start = perf_counter()

        result = self._validate(
            question=question,

            answer=answer,

            evidence=evidence,

            retrieved_evidence=(
                evidence
                if retrieved_evidence is None
                else retrieved_evidence
            ),

            trusted_scope=trusted_scope,
        )

        return self._finish(
            result,
            start,
        )

    def _validate(
        self,
        question: str,
        answer: str,
        evidence: list[Evidence],
        retrieved_evidence: list[Evidence],
        trusted_scope: str | None,
    ) -> ValidationResult:

        if (
            not isinstance(question, str)

            or not question.strip()

            or not isinstance(answer, str)

            or not answer.strip()
        ):
            return ValidationResult(
                status="unverified",

                reason="Question or answer is empty.",
            )

        if not self._validate_evidence(
            evidence,
            retrieved_evidence,
        ):
            return ValidationResult(
                status="invalid_citations",

                reason=(
                    "Evidence identifiers or source "
                    "provenance are invalid."
                ),
            )

        identifiers = list(
            dict.fromkeys(
                self.CITATION_PATTERN.findall(
                    answer
                )
            )
        )

        if not identifiers:

            return ValidationResult(
                status="invalid_citations",

                reason="No recognized citations found.",
            )

        available = {
            item.citation.citation_id: item

            for item in evidence
        }

        if any(
            identifier not in available

            for identifier in identifiers
        ):
            return ValidationResult(
                status="invalid_citations",

                reason=(
                    "Answer references an unavailable "
                    "citation identifier."
                ),
            )

        answer_body = self.CITATION_PATTERN.sub(
            "",
            answer,
        ).strip()

        # Reject unsupported citation syntax.

        if "[" in answer_body or "]" in answer_body:

            return ValidationResult(
                status="invalid_citations",

                reason="Unrecognized citation syntax.",
            )

        # Evaluate all retrieved candidates for conflicts,
        # not only the sources selected by the model.

        global_fact = self.extractor.extract(
            question,

            retrieved_evidence,

            trusted_scope=trusted_scope,
        )

        if global_fact.status == "unsupported":

            return ValidationResult(
                status="unverified",

                reason=(
                    "Question exceeds the supported "
                    "deterministic validation patterns."
                ),
            )

        if global_fact.status == "conflicting":

            return ValidationResult(
                status="conflicting",

                reason=(
                    "Retrieved candidates contain "
                    "different matching factual values."
                ),
            )

        if global_fact.status != "supported":

            return ValidationResult(
                status="insufficient",

                reason=(
                    "No explicit matching fact exists "
                    "in the retrieved candidates."
                ),
            )

        expected_value = global_fact.value

        if expected_value is None:

            return ValidationResult(
                status="unverified",

                reason="Expected value is unavailable.",
            )

        # Each cited passage must independently support
        # the requested explicit relationship.

        verified_citations = []

        for identifier in identifiers:

            source = available[identifier]

            source_fact = self.extractor.extract(
                question,

                [source],

                trusted_scope=trusted_scope,
            )

            if source_fact.status != "supported":

                return ValidationResult(
                    status="insufficient",

                    reason=(
                        f"Citation {identifier} does not "
                        "establish the requested fact."
                    ),

                    expected_value=expected_value,
                )

            if (
                self.normalize(source_fact.value or "")

                != self.normalize(expected_value)
            ):
                return ValidationResult(
                    status="conflicting",

                    reason=(
                        "Cited evidence disagrees with "
                        "the extracted factual value."
                    ),

                    expected_value=expected_value,
                )

            verified_citations.append(
                source.citation
            )

        valid_forms = self._answer_forms(
            question,

            expected_value,
        )

        normalized_answer = self.normalize(
            answer_body
        )

        if normalized_answer in valid_forms:

            return ValidationResult(
                status="supported",

                reason=(
                    "Answer matches an explicit fact "
                    "supported by its cited evidence."
                ),

                expected_value=expected_value,

                citations=verified_citations,
            )

        # Recognize a different concise factual value
        # where the restricted answer form permits it.

        parsed = self.extractor.parse(question)

        if parsed and parsed.question_type == "who":

            if self.extractor.PERSON_PATTERN.fullmatch(
                answer_body.rstrip(".")
            ):
                return ValidationResult(
                    status="contradicted",

                    reason=(
                        "Returned value differs from "
                        "the extracted factual value."
                    ),

                    expected_value=expected_value,
                )

        # Do not claim general semantic contradiction
        # merely because a textual comparison failed.

        return ValidationResult(
            status="unverified",

            reason=(
                "The complete answer does not match "
                "a supported explicit answer form."
            ),

            expected_value=expected_value,
        )