"""Select precise evidence passages with original offsets."""

import re

from dataclasses import dataclass, replace

from leangraph_ai.retrieval.citations import Evidence

from .reranker import HybridReranker


@dataclass(frozen=True, slots=True)
class RankedPassage:

    evidence: Evidence

    score: float

    parent_citation_id: str


class PassageSelector:
    """Split candidate chunks into smaller source passages."""

    def __init__(
        self,
        reranker: HybridReranker | None = None,
        max_passages: int = 5,
        min_characters: int = 20,
        max_characters: int = 600,
    ) -> None:

        if (
            max_passages < 1
            or min_characters < 1
            or max_characters < min_characters
        ):
            raise ValueError(
                "Invalid passage selection configuration."
            )

        self.reranker = reranker or HybridReranker()

        self.max_passages = max_passages

        self.min_characters = min_characters

        self.max_characters = max_characters

    def split(
        self,
        evidence: Evidence,
    ) -> list[Evidence]:

        text = evidence.text

        citation = evidence.citation

        if (
            citation.end_char - citation.start_char
            != len(text)
        ):
            raise ValueError(
                "Invalid original evidence offsets."
            )

        boundaries = [0]

        for match in re.finditer(
            r"(?<=[.!?])\s+",
            text,
        ):

            boundaries.append(match.end())

        boundaries.append(len(text))

        passages = []

        for start, end in zip(
            boundaries,
            boundaries[1:],
        ):

            while (
                start < end
                and text[start].isspace()
            ):
                start += 1

            while (
                end > start
                and text[end - 1].isspace()
            ):
                end -= 1

            length = end - start

            if not (
                self.min_characters
                <= length
                <= self.max_characters
            ):
                continue

            passage_text = text[start:end]

            passage_citation = replace(
                citation,

                start_char=(
                    citation.start_char + start
                ),

                end_char=(
                    citation.start_char + end
                ),
            )

            passages.append(
                Evidence(
                    text=passage_text,
                    similarity=evidence.similarity,
                    citation=passage_citation,
                )
            )

        return passages

    def select(
        self,
        query: str,
        evidence: list[Evidence],
    ) -> list[RankedPassage]:

        candidates = []

        seen = set()

        for parent in evidence:

            for passage in self.split(parent):

                citation = passage.citation

                identity = (
                    citation.document_id,
                    citation.document_version,
                    citation.content_hash,
                    citation.page_number,
                    citation.start_char,
                    citation.end_char,
                )

                if identity in seen:
                    continue

                seen.add(identity)

                ranked = self.reranker.score(
                    query,
                    passage,
                )

                candidates.append(
                    RankedPassage(
                        evidence=passage,

                        score=ranked.combined_score,

                        parent_citation_id=(
                            parent.citation.citation_id
                        ),
                    )
                )

        candidates.sort(
            key=lambda item: (
                -item.score,
                -item.evidence.similarity,
                item.evidence.citation.chunk_id,
                item.evidence.citation.start_char,
            )
        )

        selected = candidates[:self.max_passages]

        results = []

        for index, item in enumerate(
            selected,
            start=1,
        ):

            citation = replace(
                item.evidence.citation,
                citation_id=f"P{index}",
            )

            results.append(
                RankedPassage(
                    evidence=Evidence(
                        text=item.evidence.text,

                        similarity=(
                            item.evidence.similarity
                        ),

                        citation=citation,
                    ),

                    score=item.score,

                    parent_citation_id=(
                        item.parent_citation_id
                    ),
                )
            )

        return results