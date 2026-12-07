"""Measure deterministic relationship accuracy and latency."""

from statistics import median
from time import perf_counter

from leangraph_ai.documents.schemas import DocumentChunk

from leangraph_ai.extraction import (
    DeterministicRelationshipExtractor,
    ExtractionRequest,
    VocabularyEntry,
)


VOCABULARY = (
    VocabularyEntry("Mira Rao", "person"),
    VocabularyEntry("Dev Sen", "person"),
    VocabularyEntry("Cedar Search", "project"),
    VocabularyEntry("RAG Pipeline", "component"),
    VocabularyEntry("cedar_manuals", "collection"),
    VocabularyEntry("Cedar-Mini", "model"),
)


CASES = (
    (
        "Mira Rao owns Cedar Search.",
        {("Cedar Search", "owned_by", "Mira Rao")},
    ),
    (
        "Cedar Search is owned by Mira Rao.",
        {("Cedar Search", "owned_by", "Mira Rao")},
    ),
    (
        "Cedar Search contains the RAG Pipeline.",
        {("Cedar Search", "contains", "RAG Pipeline")},
    ),
    (
        "The RAG Pipeline uses cedar_manuals.",
        {("RAG Pipeline", "uses", "cedar_manuals")},
    ),
    (
        "Dev Sen maintains Cedar-Mini.",
        {("Cedar-Mini", "maintained_by", "Dev Sen")},
    ),
    (
        "Mira Rao does not own Cedar Search.",
        set(),
    ),
    (
        "Mira Rao might own Cedar Search.",
        set(),
    ),
    (
        "Mira Rao owns Cedar Search?",
        set(),
    ),
    (
        "The cedar_manuals collection uses Cedar-Mini.",
        {("cedar_manuals", "uses", "Cedar-Mini")},
    ),
    (
        "The RAG Pipeline relies on Cedar-Mini.",
        {("RAG Pipeline", "depends_on", "Cedar-Mini")},
    ),
)


def make_request(text, index):
    return ExtractionRequest(
        chunk=DocumentChunk(
            id=f"benchmark-{index}",
            document_id="benchmark-document",
            document_version=1,
            content_hash="synthetic-benchmark",
            filename="benchmark.txt",
            page_number=1,
            chunk_index=index,
            start_char=0,
            end_char=len(text),
            token_count=0,
            text=text,
        )
    )


def extract_triples(result):
    names = {
        entity.mention_id: entity.text
        for entity in result.entities
    }

    return {
        (
            names[item.subject_mention_id],
            item.predicate,
            names[item.object_mention_id],
        )
        for item in result.relationships
    }


def main():
    tp = fp = fn = 0

    requests = [
        make_request(text, index)
        for index, (text, _) in enumerate(CASES)
    ]

    timings = []

    with DeterministicRelationshipExtractor(
        VOCABULARY
    ) as extractor:

        for index, request in enumerate(requests):
            expected = CASES[index][1]

            result = extractor.extract(request)
            predicted = extract_triples(result)

            case_tp = len(predicted & expected)
            case_fp = len(predicted - expected)
            case_fn = len(expected - predicted)

            tp += case_tp
            fp += case_fp
            fn += case_fn

            print(
                f"Case {index + 1}: "
                f"TP={case_tp} FP={case_fp} FN={case_fn}"
            )

            for item in sorted(expected - predicted):
                print(f"  missed: {item}")

        for index in range(1000):
            request = requests[index % len(requests)]

            start = perf_counter()
            result = extractor.extract(request)
            timings.append(
                (perf_counter() - start) * 1000
            )

            assert result.metrics.total_tokens == 0
            assert result.metrics.generative_llm_calls == 0

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )

    timings.sort()

    print(f"\nTP={tp} FP={fp} FN={fn}")
    print(f"Precision={precision:.4f}")
    print(f"Recall={recall:.4f}")
    print(f"F1={f1:.4f}")
    print(f"Timed requests: {len(timings)}")
    print(f"Median latency (ms): {median(timings):.4f}")
    print(f"P95 latency (ms): {timings[949]:.4f}")
    print("Synthetic benchmark completed.")


if __name__ == "__main__":
    main()