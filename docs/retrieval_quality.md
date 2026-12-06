
# LeanGraphAI Retrieval Quality Optimization

## Motivation

The initial RAG experiments demonstrated that
correct evidence retrieval does not guarantee
correct answer generation.

For the Project Cedar ownership question, the
correct evidence appeared at semantic rank 2
and was included in the generation prompt.

Nevertheless, the 1.5B model incorrectly abstained
and the 3B model returned the runtime owner.

## Hybrid Reranking

Candidate evidence is rescored using:

- Semantic similarity: 35%
- Lexical query coverage: 35%
- Phrase coverage: 30%

These weights are initial experimental defaults.

The reranker does not modify original embedding
similarity scores or require additional inference.

## Passage Selection

Retrieved chunks are divided into smaller
sentence-like passages.

Each passage retains original document identity,
version, content fingerprint, page number, chunk
identity and precise character offsets.

Duplicate source spans are removed.

Passages are ranked independently using the
hybrid scoring function.

## Resource Requirements

- No additional dependencies.
- No additional model downloads.
- No generative LLM calls.
- No additional embedding inference for reranking.

## Current Scope

This implementation is an experimental retrieval
quality layer.

It does not yet modify the existing RAG engine.

Passage identifiers are independent of the existing
generated citation validation mechanism.

## Limitations

- Reranking only considers retrieved candidates.
- Relevant evidence outside the candidate set
  cannot be recovered by reranking.
- Lexical matching does not establish factual truth.
- Phrase matching is language dependent.
- Passage semantic scores are inherited from
  their parent chunks.
- Sentence splitting is punctuation based.
- Long passages may be skipped.
- Sentence extraction can lose surrounding context.
- Contradiction and entity resolution are pending.
- Ranking weights require empirical evaluation.
- Deterministic fact extraction is pending.
- Generated answer verification is pending.

## Model Independence

The existing BYOM architecture remains unchanged.

Local development uses only Qwen 2.5 Coder
1.5B and 3B when generation is necessary.

This retrieval quality layer requires neither model.



## Verified Retrieval Quality Benchmark

Benchmark date: December 6, 2026

### Automated Test Results

| Metric | Result |
|---|---:|
| Retrieval quality tests | 20 passed |
| Retrieval quality test duration | 1.96 seconds |
| Complete regression suite | 298 passed |
| Regression duration | 17.00 seconds |
| Failed tests | 0 |

### Ownership Ranking Improvement

Question:

Who is the project owner of Project Cedar?

| Evidence | Semantic Rank | Hybrid Rank |
|---|---:|---:|
| Mira Rao - project owner | 2 | 1 |
| Neha Iyer - runtime owner | 1 | 5 |

Correct evidence semantic similarity: 0.4844.
Correct evidence combined score: 0.6195.

The hybrid reranker successfully promoted the
correct ownership relationship to the first rank.

### Evidence Precision

| Question | First Selected Passage |
|---|---|
| Project owner | Mira Rao |
| Model runtime owner | Neha Iyer |
| RAG definition | Correct source definition |
| Annual revenue | No supporting revenue fact |

The first three answerable questions returned
the correct supporting passage at rank one.

The annual revenue question returned related
but non-supporting evidence.

This demonstrates that relevance ranking alone
does not establish answerability.

### Evidence Compression

| Question | Original Bytes | Selected Bytes | Reduction |
|---|---:|---:|---:|
| Project owner | 2050 | 635 | 69.02% |
| Runtime owner | 2050 | 619 | 69.80% |
| RAG definition | 2210 | 728 | 67.06% |
| Annual revenue | 1866 | 668 | 64.20% |

Average evidence text reduction: 67.52%.

These measurements exclude prompt serialization
overhead and do not establish actual generation
token or inference latency reductions.

### Performance

| Question | Reranking | Passage Selection |
|---|---:|---:|
| Project owner | 3.4460 ms | 2.9095 ms |
| Runtime owner | 1.4497 ms | 2.8161 ms |
| RAG definition | 2.2457 ms | 4.7331 ms |
| Annual revenue | 2.8895 ms | 3.2917 ms |
| Mean | 2.5077 ms | 3.4376 ms |

Mean additional processing latency: 5.9453 ms.

### Inference Consumption

- Generative LLM calls: 0
- Additional reranking embedding calls: 0
- Additional reranking vector queries: 0
- Additional dependencies: 0
- Additional models: 0

Three experiments reused the existing exact
retrieval cache.

The runtime ownership experiment performed one
normal embedding call and one vector query.

### Verified Improvements

- Correct ownership relationship ranking.
- Lightweight semantic and lexical rescoring.
- Sentence-level evidence selection.
- Original source character offset preservation.
- Significant evidence text compression.
- No additional model inference for reranking.
- Existing regression suite preserved.

### Remaining Limitations

- Evaluation uses a small synthetic corpus.
- Ranking weights are experimental.
- Unsupported questions can return related passages.
- Document headings can influence lexical scoring.
- Extracted sentences can lose surrounding context.
- Passage splitting is punctuation based.
- Passage similarity is inherited from parent chunks.
- Reranking cannot recover missing candidates.
- Passage selection is not integrated into RAG yet.
- Deterministic fact extraction remains pending.
- Claim-level answer validation remains pending.
- Actual generation token savings are not measured.
- Storage ownership experiment remains to be recorded.

### Conclusion

The retrieval quality layer improves evidence
ranking and precision using lightweight CPU
operations without additional model inference.

All 298 regression tests passed.

The next checkpoint introduces deterministic
fact extraction and conservative answerability
checks before optional language generation.
