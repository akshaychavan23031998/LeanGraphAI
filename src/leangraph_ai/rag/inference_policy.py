"""Bounded opt-in recovery policy and content-free inference diagnostics.

The policy controls execution, not semantic acceptance. Existing evidence
validators remain authoritative. No query text, source text, model output,
provider errors or other free-form values are captured by this module.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum


class InferenceCode(str, Enum):
    GRAPH_FALLBACK_DETERMINISTIC = "graph_fallback_deterministic"
    GRAPH_FALLBACK_GENERATION_OPT_IN = "graph_fallback_generation_opt_in"
    GRAPH_FALLBACK_GENERATION_NOT_AUTHORIZED = "graph_fallback_generation_not_authorized"
    GRAPH_FALLBACK_NOT_ELIGIBLE = "graph_fallback_not_eligible"
    EXPLICIT_GRAPH_ONLY = "explicit_graph_only"
    NO_EVIDENCE = "no_evidence"
    METADATA_ONLY = "metadata_only"
    EVIDENCE_ONLY = "evidence_only"
    CONFLICTING_FACTS = "conflicting_facts"
    DETERMINISTIC_FAST_PATH = "deterministic_fast_path"
    SCOPED_FACT_UNRESOLVED = "scoped_fact_unresolved"
    GENERATION_DISABLED = "generation_disabled"
    CONTEXT_EMPTY = "context_empty"
    GENERATION_ATTEMPTED = "generation_attempted"
    GENERATION_RETURNED = "generation_returned"
    GENERATION_UNAVAILABLE = "generation_unavailable"
    OUTPUT_LIMIT = "output_limit"
    MODEL_ABSTAINED = "model_abstained"
    GENERATED_VALIDATION_ACCEPTED = "generated_validation_accepted"
    GENERATED_VALIDATION_REJECTED = "generated_validation_rejected"
    GRAPH_ANSWER = "graph_answer"
    LITERAL_ANSWER = "literal_answer"
    GRAPH_TERMINAL = "graph_terminal"
    CLAIM_EXPANSION_ATTEMPTED = "claim_expansion_attempted"
    CLAIM_EXPANSION_COMPLETED = "claim_expansion_completed"
    CLAIM_EXPANSION_REJECTED = "claim_expansion_rejected"
    CLAIM_PROOF_READY = "claim_proof_ready"
    CLAIM_PROOF_UNAVAILABLE = "claim_proof_unavailable"
    CLAIM_PROOF_CONFLICT = "claim_proof_conflict"
    CLAIM_PROOF_CONTEXT_INCOMPLETE = "claim_proof_context_incomplete"
    CLAIM_PROOF_ACCEPTED = "claim_proof_accepted"
    CLAIM_PROOF_REJECTED = "claim_proof_rejected"
    PROOF_FIRST_REVIEW = "proof_first_review"
    PROOF_FIRST_REJECTED = "proof_first_rejected"
    PROOF_FIRST_ANSWER = "proof_first_answer"
    # Batch 4A: observed states only; no free text or inferred cause.
    FACT_EXTRACTION_UNSUPPORTED = "fact_extraction_unsupported"
    FACT_EXTRACTION_INSUFFICIENT = "fact_extraction_insufficient"
    CONTEXT_WINDOWS_SELECTED = "context_windows_selected"
    CONTEXT_REDUNDANCY_OMISSION = "context_redundancy_omission"
    CONTEXT_BYTE_BUDGET_OMISSION = "context_byte_budget_omission"
    CONTEXT_COUNT_LIMIT = "context_count_limit"
    GENERATION_MODEL_NOT_FOUND = "generation_model_not_found"
    GENERATION_RESOURCE_LIMIT = "generation_resource_limit"
    GENERATION_PROVIDER_ERROR = "generation_provider_error"
    GENERATION_CONFIGURATION_ERROR = "generation_configuration_error"
    VALIDATION_INVALID_CITATIONS = "validation_invalid_citations"
    VALIDATION_CONTRADICTED = "validation_contradicted"
    VALIDATION_INSUFFICIENT = "validation_insufficient"
    VALIDATION_CONFLICTING = "validation_conflicting"
    VALIDATION_UNVERIFIED = "validation_unverified"
    GRAPH_ENTITY_NOT_FOUND = "graph_entity_not_found"
    GRAPH_ENTITY_AMBIGUOUS = "graph_entity_ambiguous"
    GRAPH_NO_QUALIFYING_PATH = "graph_no_qualifying_path"
    GRAPH_MULTIPLE_ENDPOINTS = "graph_multiple_endpoints"
    GRAPH_TRAVERSAL_INCOMPLETE = "graph_traversal_incomplete"
    BOUNDED_PROOF_ATTEMPTED = "bounded_proof_attempted"
    BOUNDED_PROOF_ANSWER = "bounded_proof_answer"
    BOUNDED_PROOF_INSUFFICIENT = "bounded_proof_insufficient"
    BOUNDED_PROOF_UNVERIFIED = "bounded_proof_unverified"
    BOUNDED_PROOF_CONFLICT = "bounded_proof_conflict"


@dataclass(frozen=True, slots=True)
class GraphFallbackDecision:
    permitted: bool
    allow_generation: bool
    code: InferenceCode


def decide_graph_fallback(*, eligible: bool, generation_enabled: bool,
                          generation_requested: bool,
                          adaptive_generation_fallback: bool) -> GraphFallbackDecision:
    """Never expand the caller's graph eligibility or generation permission.

    The caller must establish direct, unresolved Auto eligibility first.
    A generation-enabled RAG runtime is not safe to call without opt-in.
    """
    for flag in (eligible, generation_enabled, generation_requested,
                 adaptive_generation_fallback):
        if type(flag) is not bool:
            raise TypeError("Inference policy flags must be boolean.")
    if not eligible:
        return GraphFallbackDecision(False, False, InferenceCode.GRAPH_FALLBACK_NOT_ELIGIBLE)
    if not generation_enabled:
        return GraphFallbackDecision(True, False, InferenceCode.GRAPH_FALLBACK_DETERMINISTIC)
    if generation_requested and adaptive_generation_fallback:
        return GraphFallbackDecision(True, True, InferenceCode.GRAPH_FALLBACK_GENERATION_OPT_IN)
    return GraphFallbackDecision(False, False, InferenceCode.GRAPH_FALLBACK_GENERATION_NOT_AUTHORIZED)


@dataclass(slots=True)
class InferenceCapture:
    events: list[str] = field(default_factory=list)
    dropped: int = 0


_CAPTURE = ContextVar("leangraph_inference_capture", default=None)
_MAX_EVENTS = 32


@contextmanager
def capture_inference():
    if _CAPTURE.get() is not None:
        raise RuntimeError("Nested inference capture is not supported.")
    capture = InferenceCapture()
    token = _CAPTURE.set(capture)
    try:
        yield capture
    finally:
        _CAPTURE.reset(token)


def record_inference(code: InferenceCode) -> None:
    """Record only a closed vocabulary of policy decisions, never free text."""
    if not isinstance(code, InferenceCode):
        raise TypeError("Expected InferenceCode.")
    capture = _CAPTURE.get()
    if capture is not None:
        if len(capture.events) < _MAX_EVENTS:
            capture.events.append(code.value)
        else:
            capture.dropped += 1
