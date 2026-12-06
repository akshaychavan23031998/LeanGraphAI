# LeanGraphAI Answer-Support Validation

## Objective

Validate explicit factual answers against their
cited source evidence without requiring another
generative language model.

Citation identifier integrity alone does not
establish factual correctness.

## Architecture

```mermaid
flowchart TD
    A[Question and Candidate Answer] --> B[Citation Validation]
    B --> C[Evidence Provenance Validation]
    C --> D[Deterministic Fact Extraction]
    D --> E[Conflict Detection]
    E --> F[Individual Citation Support]
    F --> G[Complete Answer Comparison]
    G -->|Supported| H[Accept]
    G -->|Not Established| I[Reject or Mark Unverified]
```

## Validation Statuses

| Status | Meaning |
|---|---|
| supported | Complete answer matches a supported explicit fact |
| contradicted | Recognized concise value differs from extracted value |
| insufficient | Requested fact or citation support is missing |
| conflicting | Retrieved matching facts disagree |
| invalid_citations | Invalid identifiers or evidence provenance |
| unverified | Complete answer exceeds supported validation rules |

Only supported answers are accepted by this
experimental validator.

## Citation Validation

The validator recognizes chunk citations such
as S1 and passage citations such as P1.

It rejects:

- Missing citations
- Unknown identifiers
- Duplicate available identifiers
- Unrecognized citation syntax
- Invalid source offsets
- Modified source passages
- Inconsistent document versions

## Evidence Provenance

Selected passages are checked against original
retrieved evidence.

Document identity, content fingerprint, version,
page number, chunk identity and source offsets
must match.

This validates consistency with supplied
retrieved evidence, not independently with
the original PDF bytes.

## Fact Support

The existing deterministic extractor establishes
the expected attribute and value.

Every cited source must independently establish
the requested explicit fact.

Conflict detection considers all supplied
retrieved candidates, including those omitted
from the selected generation context.

## Complete Answer Validation

The complete answer must match one of the
supported explicit answer forms.

Finding a correct name somewhere in a longer
answer is not sufficient for acceptance.

Unsupported additional claims cause the answer
to remain unverified.

## Resource Requirements

- No additional embedding model
- No additional generative model
- No additional dependencies
- No extra vector searches for validation
- Zero generative LLM calls for validation

Ordinary uncached document retrieval may still
require embedding inference and vector search.

## Testing

```bash
uv run --offline pytest tests/test_answer_validation.py -v
```

## Demonstration

```bash
uv run --offline python examples/13_answer_validation.py
```

The demonstration evaluates correct answers,
incorrect ownership relationships, invalid
citations and unsupported additional claims.

Historical model failures are reconstructed
as test inputs without running the models.

## Limitations

- Not a general natural-language entailment system.
- Inherits the limitations of deterministic extraction.
- English-oriented restricted answer forms.
- Correct paraphrases may remain unverified.
- Multi-hop reasoning is not supported.
- Each citation must independently support the fact.
- Conflict detection covers retrieved candidates only.
- Negated or qualified source statements may be missed.
- Trusted corpus scope must be correctly configured.
- Provenance validation assumes trusted retrieved inputs.
- Source statements may themselves be incorrect.
- Abstention responses require separate handling.
- Central RAG integration remains pending.

## Model Independence

Validation operates independently of the
generative model provider.

The existing BYOM architecture remains unchanged.

Local development remains limited to Qwen
2.5 Coder 1.5B and 3B.

Neither model is required for validation tests.




## Verified Answer-Support Validation Benchmark

Benchmark date: December 6, 2026

### Automated Tests

- Validator tests: 30 passed
- Validator test duration: 2.09 seconds
- Complete regression suite: 351 passed
- Regression duration: 21.48 seconds
- Failed tests: 0

### Evaluation Results

- Total validation cases: 11
- Passed: 11
- Failed: 0
- Expected outcome agreement: 100%
- Accepted answers: 2
- Non-accepted answers: 9
- Mean validation latency: 3.1879 ms
- Vector queries: 0
- Generative LLM calls: 0

### Verified Capabilities

- Correct explicit answer acceptance
- Incorrect ownership relationship rejection
- Incorrect factual value rejection
- Unrelated citation rejection
- Invented citation rejection
- Missing citation rejection
- Unsupported additional claim rejection
- Invented revenue rejection
- Source provenance validation
- Retrieved candidate conflict detection

### Limitations

The evaluation uses a small synthetic corpus
and reconstructed candidate answers.

The reported 100% agreement does not establish
general-purpose factual verification accuracy.

The validator remains limited to supported
explicit extraction and answer patterns.

Central RAG integration is the next checkpoint.
