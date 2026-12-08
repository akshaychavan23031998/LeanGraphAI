# Adaptive inference and bounded source reasoning

Current implementation: Batch 4, `90b571c`. This document supplements [RAG](rag.md), [hybrid GraphRAG](hybrid_graphrag.md) and [answer validation](answer_validation.md); it does not replace their historical component contracts.

## 1. First principles

A retrieval hit is a candidate source, not a verified answer. A graph edge is an extracted relationship, not automatically a valid answer to every question mentioning its endpoints. Generation is useful when text requires interpretation, but it can introduce formatting errors, unsupported facts and latency. Separate the decision to retrieve from the decision to reason, generate and publish.

Example: a document says the Crate Tracker uses `shipment_events`; another says Niko Ames owns `shipment_events`. The question asks who owns the collection used by the tracker. The two relations can be composed into a bounded proof, provided both source spans are active, the intermediate entity is unambiguous and the relation chain is supported. A new model invocation is unnecessary in that case.

```mermaid
sequenceDiagram
    participant UI as Assistant or benchmark
    participant API as FastAPI
    participant W as Workspace / worker
    participant H as HybridEngine
    participant R as IntelligentRAGEngine
    participant O as Local Ollama
    UI->>API: POST /api/v1/ask (mode, allow_generation, save_history)
    API->>W: Guarded request with active revision
    W->>H: Select authorized or deterministic runtime
    H->>H: Existing literal / graph routes and eligible bounded proof
    alt Supported source answer
        H-->>W: Verified answer with citations
    else Eligible vector route
        H->>R: Retrieve, extract and verify
        alt Independently supported answer
            R-->>H: Evidence-backed answer
        else Eligible generation
            R->>O: Bounded source context
            O-->>R: Candidate or abstention
            R-->>H: Validated answer or abstention
        else Terminal gate
            R-->>H: Abstention
        end
        H-->>W: Result and diagnostics
    else Terminal graph or safety decision
        H-->>W: Unresolved or conflict
    end
    W-->>API: Evidence and measured counters
    API-->>UI: Local response
```

The sequence is schematic: actual routing depends on explicit mode, query shape and current runtime. The Inspector's independent search is not the same as this answer path.

## 2. Implementation map

| File | Responsibility |
|---|---|
| `apps/backend/worker.py` | Runtime construction, model selection and feature configuration |
| `src/leangraph_ai/config.py` | RAG and resource settings, opt-in feature flags |
| `src/leangraph_ai/hybrid/engine.py` | Literal/graph/vector routing, eligible bounded recovery |
| `src/leangraph_ai/rag/bounded_claims.py` | `parse_plan`, `prove_active_catalog`: finite relation plans and source-backed composition |
| `src/leangraph_ai/rag/claim_support.py` | Scoped proof recovery, catalog consistency, generated equivalent-value verification |
| `src/leangraph_ai/rag/intelligent_engine.py` | Retrieval, proof-first, generation and validation decisions |
| `src/leangraph_ai/retrieval/passages.py` | Ranked passage selection with bounded neighboring sentences |
| `src/leangraph_ai/rag/context_builder.py` | Prompt budget and distinct source-span selection |
| `src/leangraph_ai/rag/inference_policy.py` | Request-scoped inference events |
| `src/leangraph_ai/retrieval/validation.py` | Existing answer-support and citation checks |

## 3. Authorization and routing

The Assistant sends `allow_generation` explicitly. It defaults to false. The benchmark sends true itself, so the frontend checkbox does not control benchmark requests. In the application the authorized runtime selects a registered enabled fast-role model and enables the verified recovery, proof-first, context-window, detailed-inference, generalized-proof and generated-equivalence flags. This does not imply an LLM call. The new generalized source-proof path specifically requires generation-authorized **Auto** mode, existing extended facts and proof-first configuration, no trusted-scope restriction, no existing literal result, unresolved/unsupported graph result and no graph paths. Library opt-in defaults remain conservative.

Explicit graph/vector/hybrid modes are not converted to Auto by this new proof path. Existing graph conflicts, ambiguous identities and incomplete traversals are not overridden. An unverified new proof does not itself authorize generation. The legacy fallback and validation policy still governs that decision. Therefore even authorized requests can correctly or incorrectly remain unresolved without model calls.

## 4. Bounded proof recovery

1. Parse a supported question into a finite plan with subject, relation steps and optional container scope.
2. Enforce catalog, character and sentence budgets; reconstruct source pages from active chunks with overlap consistency checks.
3. Check existing deterministic conflict status and establish each relation from source statements.
4. Resolve only supported bounded contextual references; reject missing, competing or uncertain relationships, invalid scope and cycles.
5. Require agreement with a supported existing deterministic value; preserve exact spans and deduplicate source citations.
6. Publish only if the proof is supported and fits engine evidence limits; otherwise preserve existing recovery/abstention behavior.

The implementation supports a limited grammar of ownership, maintenance, roles, explicit quantities/counts and relation paths (up to three evidence steps, including explicit containment when required). It does not perform unrestricted semantic parsing, arbitrary coreference, or mutate the persistent graph. It checks at most 5,000 split sentences in addition to existing catalog limits (256 chunks, 1,000,000 characters, 20,000 characters per chunk). Source reasoning may scan the active catalog rather than issue a vector query; this work is not free and can grow with corpus size.

## 5. Evidence preservation and generation

Single-sentence ranking can discard a nearby fact: `The Lantern Registry is the program's central record system. Its owner is Anton Vale.` The new passage selector can retain one neighboring sentence on either side, bounded by passage size and paragraph boundaries. Distinct spans of a single chunk are not automatically duplicates in the new non-proof context path. The exact original text and offsets remain intact. The strict proof-mode context behavior is retained.

The example demonstrates evidence preservation, not successful ownership proof: this particular Lantern question still failed in Batch 4. Larger contexts can improve availability but increase model computation. Final benchmark configuration: retrieval top-k 8, minimum similarity 0.25, maximum 5 context sources, 3,200 prompt bytes, model context 4,096, maximum output 256, temperature 0, two CPU threads, keep-alive 0; these are measured run settings, not universal defaults for every provider. RAM admission used minimum available 3 GiB and maximum system usage 80%.

Equivalent generated statements can be normalized in the existing claim-proof generation route only when the independently established fact and complete citations support them. This is not an unrestricted semantic validator. Missing citations, unsupported additional claims and invalid source IDs are not silently repaired by accepting arbitrary text.

## 6. Provenance and diagnostics

Citation identifiers bind a document ID, filename, version, content hash, chunk ID, page and exact source span. Active catalog checks and workspace revision protect against stale/mismatched evidence. Indexed citation validity does not prove all possible claims entailed by a page. The report audit checks indexed-source provenance, not a new independent extraction of every original PDF.

Example inference events: `bounded_proof_attempted`, `bounded_proof_answer`, `bounded_proof_unverified`, `bounded_proof_insufficient`, `graph_entity_not_found`, `graph_no_qualifying_path`, `fact_extraction_unsupported`, `context_windows_selected`, `generation_attempted`, `model_abstained`. Events explain observed branches, not every possible root cause. They are bounded and request-local; no raw prompts are persisted in telemetry. Optional chat history is a separate opt-in storage path that can include source text.

## 7. Measured example and limitations

Lantern Q21 returned Niko Ames with two supporting citations, zero LLM calls and 205.53 ms engine time. The stored graph remained at 21 nodes and five edges; the successful chain was a source proof rather than new persisted graph edges. All 24 correct Lantern factual answers and 20 reviewed Horizon answers needed no generation. Contextual role reasoning remains weak (Lantern 0/6), and all 12 actual generation-dependent requests in the final two benchmarks abstained. These are development results, not a guarantee for new corpora. See [research](project_12_research.md).
