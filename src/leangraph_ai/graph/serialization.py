"""JSON serialization for persistent graph records."""

import json

from dataclasses import asdict

from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.retrieval.citations import Citation

from .schemas import GraphEdge, GraphEvidence, GraphNode


def _dump(value: dict) -> str:

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _load(payload: str) -> dict:

    try:
        value = json.loads(payload)

        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object.")

        return value

    except (TypeError, ValueError) as exc:

        raise GraphStoreError(
            "Invalid graph record payload."
        ) from exc


def serialize_evidence(evidence: GraphEvidence) -> str:

    return _dump({
        "citation": asdict(evidence.citation),
        "text": evidence.text,
    })


def deserialize_evidence(payload: str) -> GraphEvidence:

    try:
        value = _load(payload)

        return GraphEvidence(
            citation=Citation(**value["citation"]),
            text=value["text"],
        )

    except (TypeError, ValueError, KeyError) as exc:

        raise GraphStoreError(
            "Invalid graph evidence payload."
        ) from exc


def serialize_node(node: GraphNode) -> str:

    return _dump({
        "entity_id": node.entity_id,
        "name": node.name,
        "entity_type": node.entity_type,
        "namespace": node.namespace,
        "aliases": list(node.aliases),
        "description": node.description,
    })


def deserialize_node(
    payload: str,
    evidence: tuple[GraphEvidence, ...] = (),
) -> GraphNode:

    try:
        value = _load(payload)

        value["aliases"] = tuple(value["aliases"])
        value["evidence"] = evidence

        return GraphNode(**value)

    except (TypeError, ValueError, KeyError) as exc:

        raise GraphStoreError(
            "Invalid graph node payload."
        ) from exc


def serialize_edge(edge: GraphEdge) -> str:

    return _dump({
        "edge_id": edge.edge_id,
        "source_id": edge.source_id,
        "target_id": edge.target_id,
        "predicate": edge.predicate,
        "namespace": edge.namespace,
        "confidence": edge.confidence,
    })


def deserialize_edge(
    payload: str,
    evidence: tuple[GraphEvidence, ...],
) -> GraphEdge:

    try:
        value = _load(payload)

        value["evidence"] = evidence

        return GraphEdge(**value)

    except (TypeError, ValueError, KeyError) as exc:

        raise GraphStoreError(
            "Invalid graph edge payload."
        ) from exc