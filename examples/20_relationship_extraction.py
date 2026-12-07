"""Demonstrate automatic relationship extraction."""

from time import perf_counter

from leangraph_ai.documents.schemas import DocumentChunk

from leangraph_ai.extraction import (
    DeterministicRelationshipExtractor,
    ExtractionRequest,
    VocabularyEntry,
)


def main():
    text = (
        "Mira Rao owns Cedar Search. "
        "Cedar Search contains the RAG Pipeline. "
        "The RAG Pipeline uses the cedar_manuals collection. "
        "The cedar_manuals collection uses Cedar-Mini. "
        "Dev Sen maintains Cedar-Mini."
    )

    vocabulary = (
        VocabularyEntry("Mira Rao", "person"),
        VocabularyEntry("Dev Sen", "person"),
        VocabularyEntry("Cedar Search", "project"),
        VocabularyEntry("RAG Pipeline", "component"),
        VocabularyEntry("cedar_manuals", "collection"),
        VocabularyEntry("Cedar-Mini", "model"),
    )

    chunk = DocumentChunk(
        id="synthetic-relationship-chunk",
        document_id="synthetic-relationship-document",
        document_version=1,
        content_hash="synthetic-demo",
        filename="synthetic_relationships.txt",
        page_number=1,
        chunk_index=0,
        start_char=0,
        end_char=len(text),
        token_count=0,
        text=text,
    )

    request = ExtractionRequest(chunk=chunk)

    with DeterministicRelationshipExtractor(
        vocabulary
    ) as extractor:

        start = perf_counter()
        result = extractor.extract(request)
        elapsed = (perf_counter() - start) * 1000

    print("=" * 60)
    print("LeanGraphAI - Relationship Extraction")
    print("=" * 60)

    print("\nSOURCE TEXT")
    print(text)

    entity_map = {
        entity.mention_id: entity
        for entity in result.entities
    }

    print("\nEXTRACTED RELATIONSHIPS")

    for relationship in result.relationships:
        subject = entity_map[
            relationship.subject_mention_id
        ]

        object_ = entity_map[
            relationship.object_mention_id
        ]

        print(
            f"\n{subject.text} "
            f"--[{relationship.predicate}]--> "
            f"{object_.text}"
        )

        evidence = relationship.evidence

        print(f"Evidence: {evidence.text}")
        print(f"Source: {evidence.citation.label}")
        print(f"Chunk: {evidence.citation.chunk_id}")
        print(
            f"Offsets: {evidence.citation.start_char}:"
            f"{evidence.citation.end_char}"
        )

    print("\nSUMMARY")
    print(f"Entity mentions: {result.entity_count}")
    print(f"Relationships: {result.relationship_count}")
    print(f"Elapsed time: {elapsed:.4f} ms")
    print(f"Embedding calls: {result.metrics.embedding_calls}")
    print(f"Vector queries: {result.metrics.vector_store_queries}")
    print(f"LLM calls: {result.metrics.generative_llm_calls}")
    print(f"Generation tokens: {result.metrics.total_tokens}")

    assert result.relationship_count == 4
    assert result.metrics.total_tokens == 0

    print("Validation: PASS")


if __name__ == "__main__":
    main()