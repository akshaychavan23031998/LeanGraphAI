# Deterministic Entity Extraction — Phase 8.4.3

## Design

DocumentChunk → ExtractionRequest → SentenceSplitter → vocabulary and contextual rules → overlap selection → EntityMention → validated ExtractionResult.

The provider recognizes a narrow set of English contextual patterns and configurable literal vocabulary. It does not contain Project Cedar names in its engine. Vocabulary is supplied by callers. Literal matching is case-insensitive and permits whitespace variations. Explicit vocabulary wins over heuristics, then longer spans within a priority win. Nonoverlapping occurrences are returned in source order; repeated occurrences retain distinct mention IDs. Capacity selection is deterministic and reports omitted candidates. Confidence values are heuristic metadata, not calibrated probabilities.

Sentence splitting preserves source offsets, decimals, common abbreviations and soft line wraps. It is not a complete linguistic segmenter. Chunk boundaries can split sentences and names. Unsupported entities may be missed; contextual rules can misclassify mentions. No coreference, entity resolution, factual entailment, relationship extraction or graph insertion is performed. Vocabulary is bounded to 512 entries; extraction request limits remain in effect. Candidate gathering is bounded by chunk and vocabulary size, not a strict RAM cap.

## Verification

Run `uv run --offline pytest tests/test_sentence_splitter.py tests/test_entity_extractor.py -q` and `uv run --offline pytest tests/ -q`.

Run `uv run --offline python examples/19_entity_extraction.py` and `uv run --offline python benchmarks/benchmark_entity_extraction.py`.

The benchmark uses ten synthetic labeled sentences, including unsupported person, organization and location examples to expose recall limitations. Scores compare exact character spans and entity types. Repeated timings are warm provider calls, not PDF ingestion latency. No generative model, vector database query or embedding call is required. No actual PDF corpus accuracy is claimed. Local measurements pending.
