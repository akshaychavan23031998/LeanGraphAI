"""Lightweight semantic and lexical evidence reranking."""

import math
import re

from dataclasses import dataclass

from leangraph_ai.retrieval.citations import Evidence


STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were",
    "of", "to", "in", "on", "for", "with", "by",
    "and", "or", "who", "what", "which", "where",
    "when", "why", "how", "does", "do", "did",
    "can", "could", "would", "should", "it",
    "its", "this", "that", "from", "be",
    "has", "have", "had", "me", "about",
})


def tokenize(text: str) -> list[str]:

    return re.findall(
        r"[^\W_]+",
        text.casefold(),
        flags=re.UNICODE,
    )


def content_tokens(text: str) -> list[str]:

    return [
        token
        for token in tokenize(text)
        if token not in STOP_WORDS
    ]


def normalize(text: str) -> str:

    return " ".join(tokenize(text))


def lexical_coverage(
    query: str,
    text: str,
) -> float:

    query_terms = set(content_tokens(query))

    if not query_terms:
        return 0.0

    text_terms = set(tokenize(text))

    return (
        len(query_terms & text_terms)
        / len(query_terms)
    )


def phrase_coverage(
    query: str,
    text: str,
) -> float:

    query_terms = content_tokens(query)

    if len(query_terms) < 2:
        return 0.0

    phrases = {
        tuple(query_terms[i:i + 2])
        for i in range(len(query_terms) - 1)
    }

    text_terms = tokenize(text)

    text_phrases = {
        tuple(text_terms[i:i + 2])
        for i in range(len(text_terms) - 1)
    }

    return (
        len(phrases & text_phrases)
        / len(phrases)
    )


@dataclass(frozen=True, slots=True)
class RankedEvidence:

    evidence: Evidence

    semantic_score: float

    lexical_score: float

    phrase_score: float

    combined_score: float


class HybridReranker:
    """Rerank retrieved candidates without model inference."""

    def __init__(
        self,
        semantic_weight: float = 0.35,
        lexical_weight: float = 0.35,
        phrase_weight: float = 0.30,
    ) -> None:

        weights = (
            semantic_weight,
            lexical_weight,
            phrase_weight,
        )

        if any(
            not math.isfinite(weight)
            or weight < 0
            for weight in weights
        ):
            raise ValueError(
                "Weights must be finite and non-negative."
            )

        if not math.isclose(
            sum(weights),
            1.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "Reranking weights must sum to 1."
            )

        self.semantic_weight = semantic_weight

        self.lexical_weight = lexical_weight

        self.phrase_weight = phrase_weight

    def score(
        self,
        query: str,
        evidence: Evidence,
    ) -> RankedEvidence:

        if not math.isfinite(evidence.similarity):

            raise ValueError(
                "Evidence similarity must be finite."
            )

        semantic = max(
            0.0,
            min(1.0, evidence.similarity),
        )

        lexical = lexical_coverage(
            query,
            evidence.text,
        )

        phrase = phrase_coverage(
            query,
            evidence.text,
        )

        combined = (
            self.semantic_weight * semantic
            + self.lexical_weight * lexical
            + self.phrase_weight * phrase
        )

        return RankedEvidence(
            evidence=evidence,
            semantic_score=semantic,
            lexical_score=lexical,
            phrase_score=phrase,
            combined_score=combined,
        )

    def rerank(
        self,
        query: str,
        evidence: list[Evidence],
    ) -> list[RankedEvidence]:

        ranked = [
            self.score(query, item)
            for item in evidence
            if math.isfinite(item.similarity)
        ]

        return sorted(
            ranked,
            key=lambda item: (
                -item.combined_score,
                -item.semantic_score,
                item.evidence.citation.chunk_id,
            ),
        )