"""Demonstrate validated decisions; no actual matching algorithm yet."""
from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.extraction.schemas import ExtractionRequest, EntityMention, SourceSpan
from leangraph_ai.graph.schemas import GraphNode
from leangraph_ai.resolution import ResolutionRequest, ResolutionCandidate, ResolutionResult


def main():
    text = "RAG Pipeline"
    source = ExtractionRequest(DocumentChunk(
        id="demo-chunk", document_id="demo-doc", document_version=1,
        content_hash="synthetic", filename="demo.txt", page_number=1,
        chunk_index=0, start_char=0, end_char=len(text), token_count=3, text=text,
    ), namespace="demo")
    mention = EntityMention.create(source, SourceSpan(0,len(text)), "component")
    node = GraphNode.create("rag pipeline", "component", namespace="demo")
    req = ResolutionRequest(source, mention, (node,))
    match = ResolutionCandidate(node.entity_id, "exact", 1.0)
    out = ResolutionResult(req, "manual-demo", "matched", "Normalized name agrees",
                           (match,), node.entity_id)
    print("Mention:", mention.text)
    print("Selected:", out.selected_node.name)
    print("Evidence:", req.evidence.text, req.evidence.citation.label)
    other = GraphNode.create("RAG Pipeline", "component", namespace="demo", identity_key="other")
    ambiguous = ResolutionResult(ResolutionRequest(source,mention,(node,other)),
        "manual-demo", "ambiguous", "Two distinct identities share a name",
        (match, ResolutionCandidate(other.entity_id,"exact",1.0)))
    assert ambiguous.selected_node is None and out.selected_node == node
    print("Ambiguous selection:", ambiguous.selected_node)
    print("Model calls and tokens:", out.metrics.generative_llm_calls, out.metrics.total_tokens)
    print("Validation: PASS (manual decisions; no graph writes)")


if __name__ == "__main__":
    main()
