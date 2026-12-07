"""Demonstrate validated extraction schemas."""

import hashlib

from time import perf_counter

from leangraph_ai.documents.schemas import DocumentChunk

from leangraph_ai.extraction import (
    BaseExtractionProvider,
    EntityMention,
    ExtractionMetrics,
    ExtractionRequest,
    ExtractionResult,
    RelationshipCandidate,
    SourceSpan,
)


class DemonstrationProvider(BaseExtractionProvider):
    """Fixed synthetic fixture, not a general extractor."""

    @property
    def name(self):

        return "demonstration"

    @property
    def requires_llm(self):

        return False

    def _extract(self, request):

        start = perf_counter()

        text = request.chunk.text

        expected_text = (
            "The RAG Pipeline uses the Vector Database."
        )

        if text != expected_text:

            return ExtractionResult(
                request=request,
                provider=self.name,
                warnings=(
                    "Unsupported demonstration fixture.",
                ),
            )

        subject_text = "RAG Pipeline"

        object_text = "Vector Database"

        subject_start = text.index(subject_text)

        object_start = text.index(object_text)

        subject = EntityMention.create(
            request=request,
            span=SourceSpan(
                subject_start,
                subject_start + len(subject_text),
            ),
            entity_type="component",
        )

        object = EntityMention.create(
            request=request,
            span=SourceSpan(
                object_start,
                object_start + len(object_text),
            ),
            entity_type="database",
        )

        relationship = RelationshipCandidate.create(
            request=request,
            subject=subject,
            predicate="uses",
            object=object,
            evidence_span=SourceSpan(
                0,
                len(text),
            ),
        )

        elapsed_ms = (
            perf_counter() - start
        ) * 1000

        return ExtractionResult(
            request=request,
            provider=self.name,
            entities=(subject, object),
            relationships=(relationship,),
            metrics=ExtractionMetrics(
                execution_time_ms=elapsed_ms,
            ),
        )


def main():

    text = (
        "The RAG Pipeline uses the Vector Database."
    )

    content_hash = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

    chunk = DocumentChunk(
        id="synthetic-chunk-1",
        document_id="synthetic-document",
        document_version=1,
        content_hash=content_hash,
        filename="synthetic_extraction.txt",
        page_number=1,
        chunk_index=0,
        start_char=0,
        end_char=len(text),
        token_count=0,
        text=text,
    )

    request = ExtractionRequest(
        chunk=chunk,
        namespace="extraction-demo",
    )

    print("=" * 60)
    print("LeanGraphAI - Extraction Foundation")
    print("=" * 60)

    print("\nSOURCE TEXT")
    print("-" * 60)

    print(text)

    with DemonstrationProvider() as provider:

        start = perf_counter()

        result = provider.extract(request)

        total_ms = (
            perf_counter() - start
        ) * 1000

    print("\nENTITY MENTIONS")
    print("-" * 60)

    for entity in result.entities:

        print(f"Entity: {entity.text}")

        print(f"Type: {entity.entity_type}")

        print(
            f"Span: "
            f"{entity.span.start}:{entity.span.end}"
        )

        print(
            f"Mention ID: {entity.mention_id}"
        )

        print()

    entity_map = {
        entity.mention_id: entity
        for entity in result.entities
    }

    print("\nRELATIONSHIP CANDIDATES")
    print("-" * 60)

    for relationship in result.relationships:

        subject = entity_map[
            relationship.subject_mention_id
        ]

        object = entity_map[
            relationship.object_mention_id
        ]

        print(
            f"{subject.text} "
            f"--[{relationship.predicate}]--> "
            f"{object.text}"
        )

        evidence = relationship.evidence

        print(f"Evidence: {evidence.text}")

        print(
            f"Source: {evidence.citation.filename}"
        )

        print(
            f"Page: {evidence.citation.page_number}"
        )

        print(
            f"Chunk: {evidence.citation.chunk_id}"
        )

        print(
            f"Offsets: "
            f"{evidence.citation.start_char}:"
            f"{evidence.citation.end_char}"
        )

    assert result.entity_count == 2

    assert result.relationship_count == 1

    assert result.entities[0].text == "RAG Pipeline"

    assert result.entities[1].text == "Vector Database"

    assert result.relationships[0].evidence.text == text

    print("\nEXTRACTION SUMMARY")
    print("-" * 60)

    print(f"Provider: {result.provider}")

    print(f"Entities: {result.entity_count}")

    print(
        f"Relationships: "
        f"{result.relationship_count}"
    )

    print(
        f"Provider execution latency: "
        f"{result.metrics.execution_time_ms:.4f} ms"
    )

    print(
        f"End-to-end extraction latency: "
        f"{total_ms:.4f} ms"
    )

    print(
        f"Embedding calls: "
        f"{result.metrics.embedding_calls}"
    )

    print(
        f"Vector queries: "
        f"{result.metrics.vector_store_queries}"
    )

    print(
        f"Generative LLM calls: "
        f"{result.metrics.generative_llm_calls}"
    )

    print(
        f"Generation tokens: "
        f"{result.metrics.total_tokens}"
    )

    print("Source validation: PASS")

    print("Foundation experiment completed.")


if __name__ == "__main__":

    main()