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
        *,
        context_windows_enabled: bool = False,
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

        if type(context_windows_enabled) is not bool:
            raise TypeError("context_windows_enabled must be boolean.")
        self.context_windows_enabled = context_windows_enabled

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

    @staticmethod
    def _source_identity(citation):
        return (citation.document_id, citation.filename, citation.document_version,
                citation.content_hash, citation.page_number, citation.chunk_id)

    def _window_candidates(self, query, parent):
        """Rank original sentence anchors; expand within the same chunk.

        Preserve one neighbor on either side when it fits the existing passage
        cap. Never synthesize a sentence, cross a blank paragraph or a recognized
        heading, or join separate chunks. Short neighbors are retained too.
        The window is evidence, not a resolved coreference or a proved claim.
        """
        # Reuse the extraction splitter at execution time, avoiding an import
        # dependency from the retrieval module to graph initialization.
        from leangraph_ai.extraction.sentence_splitter import SentenceSplitter
        from leangraph_ai.extraction.heading_rules import heading_ranges

        text, citation = parent.text, parent.citation
        if citation.start_char < 0 or citation.end_char - citation.start_char != len(text):
            raise ValueError("Invalid original evidence offsets.")
        spans = SentenceSplitter().split(text)
        headings = heading_ranges(text)

        def is_heading(span):
            return any(span.start < end and start < span.end for start, end in headings)

        def make_span(start, end):
            return Evidence(text=text[start:end], similarity=parent.similarity,
                            citation=replace(citation, start_char=citation.start_char + start,
                                             end_char=citation.start_char + end))

        def adjacent(left, right):
            gap = text[left.end:right.start]
            return (not is_heading(left) and not is_heading(right)
                    and (not gap or gap.isspace())
                    and not re.search(r"\r?\n[ \t\r]*\r?\n", gap))

        for i, anchor in enumerate(spans):
            if is_heading(anchor) or not self.min_characters <= anchor.length <= self.max_characters:
                continue
            anchor_evidence = make_span(anchor.start, anchor.end)
            score = self.reranker.score(query, anchor_evidence).combined_score
            start, end = anchor.start, anchor.end
            # Try both adjacent sentences, highest lexical/phrase/semantic
            # anchor relevance first if only one neighbor fits. Tie: previous.
            neighbors = []
            if i and adjacent(spans[i - 1], anchor):
                neighbors.append(spans[i - 1])
            if i + 1 < len(spans) and adjacent(anchor, spans[i + 1]):
                neighbors.append(spans[i + 1])
            neighbors = [s for s in neighbors
                         if max(anchor.end, s.end) - min(anchor.start, s.start) <= self.max_characters]
            neighbors.sort(key=lambda s: (-self.reranker.score(
                query, make_span(s.start, s.end)).combined_score, s.start))
            for neighbor in neighbors:
                left, right = min(start, neighbor.start), max(end, neighbor.end)
                if right - left <= self.max_characters:
                    start, end = left, right
            yield (RankedPassage(make_span(start, end), score, citation.citation_id),
                   anchor_evidence)

    def _select_windows(self, query, evidence):
        # An expanded window can already cover another ranked anchor. Keep
        # looking for independent anchors rather than spending all slots on
        # overlapping windows from one region. The score remains the anchor's.
        candidates = [pair for parent in evidence for pair in self._window_candidates(query, parent)]
        candidates.sort(key=lambda pair: (-pair[0].score, -pair[0].evidence.similarity,
                                          pair[0].evidence.citation.chunk_id,
                                          pair[0].evidence.citation.start_char,
                                          pair[0].evidence.citation.end_char))
        selected = []
        for item, anchor in candidates:
            a = anchor.citation
            covered = False
            for previous in selected:
                p = previous.evidence.citation
                if (self._source_identity(a) == self._source_identity(p)
                        and p.start_char <= a.start_char < a.end_char <= p.end_char
                        and previous.evidence.text[a.start_char-p.start_char:a.end_char-p.start_char] == anchor.text):
                    covered = True
                    break
            if covered:
                continue
            selected.append(item)
            if len(selected) >= self.max_passages:
                break
        return [replace(item, evidence=replace(item.evidence, citation=replace(
                    item.evidence.citation, citation_id=f"P{i}")))
                for i, item in enumerate(selected, 1)]

    def select(
        self,
        query: str,
        evidence: list[Evidence],
    ) -> list[RankedPassage]:

        if self.context_windows_enabled:
            return self._select_windows(query, evidence)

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