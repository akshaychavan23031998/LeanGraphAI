"""Source citations for retrieved document evidence."""

from dataclasses import dataclass

from leangraph_ai.exceptions import RetrievalError

from leangraph_ai.vector_store import SearchResult


@dataclass(frozen=True, slots=True)
class Citation:
    """Provenance of a retrieved document chunk."""

    citation_id: str
    document_id: str
    filename: str
    page_number: int
    document_version: int
    content_hash: str
    chunk_id: str
    start_char: int
    end_char: int

    @property
    def label(self) -> str:

        return (
            f"[{self.citation_id}] "
            f"{self.filename}, page {self.page_number}, "
            f"version {self.document_version}"
        )


@dataclass(slots=True)
class Evidence:
    """Retrieved source text and its citation."""

    text: str
    similarity: float
    citation: Citation


def build_evidence(
    results: list[SearchResult],
) -> list[Evidence]:

    evidence = []

    required_fields = {
        "document_id",
        "filename",
        "page_number",
        "document_version",
        "content_hash",
        "chunk_id",
        "start_char",
        "end_char",
    }

    for index, result in enumerate(
        results,
        start=1,
    ):

        metadata = result.metadata

        missing = required_fields - metadata.keys()

        if missing:
            raise RetrievalError(
                f"Missing citation metadata: {sorted(missing)}"
            )

        try:

            citation = Citation(
                citation_id=f"S{index}",
                document_id=str(metadata["document_id"]),
                filename=str(metadata["filename"]),
                page_number=int(metadata["page_number"]),
                document_version=int(
                    metadata["document_version"]
                ),
                content_hash=str(metadata["content_hash"]),
                chunk_id=str(metadata["chunk_id"]),
                start_char=int(metadata["start_char"]),
                end_char=int(metadata["end_char"]),
            )

        except (TypeError, ValueError) as exc:
            raise RetrievalError(
                "Invalid citation metadata."
            ) from exc

        if (
            citation.page_number < 1
            or citation.document_version < 1
            or citation.start_char < 0
            or citation.end_char <= citation.start_char
            or citation.end_char - citation.start_char
            != len(result.text)
        ):
            raise RetrievalError(
                "Invalid citation source boundaries."
            )

        evidence.append(
            Evidence(
                text=result.text,
                similarity=result.similarity,
                citation=citation,
            )
        )

    return evidence