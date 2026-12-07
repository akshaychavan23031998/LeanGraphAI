"""Conservative deterministic relationship rules."""

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RelationshipRule:
    predicate: str
    pattern: re.Pattern
    reverse: bool = False
    confidence: float = 0.90


def default_relationship_rules():
    specifications = (
        ("owned_by", r"owns", True),
        ("owned_by", r"is\s+owned\s+by", False),
        ("uses", r"uses", False),
        ("depends_on", r"depends\s+on", False),
        ("contains", r"contains", False),
        ("maintained_by", r"maintains", True),
        ("maintained_by", r"is\s+maintained\s+by", False),
        ("supports", r"supports", False),
        ("requires", r"requires", False),
    )

    return tuple(
        RelationshipRule(
            predicate=predicate,
            pattern=re.compile(
                rf"\s+{pattern}\s+",
                re.IGNORECASE,
            ),
            reverse=reverse,
        )
        for predicate, pattern, reverse in specifications
    )


_UNSAFE = re.compile(
    r"\b(?:not|never|no|cannot|may|might|could|"
    r"should|would|will|possibly|perhaps|"
    r"allegedly|if|unless|whether|"
    r"unlikely|previously|formerly)\b",
    re.IGNORECASE,
)


def is_supported_statement(text: str) -> bool:
    """Reject common ambiguous or non-assertive statements."""

    return (
        text.rstrip().endswith(".")
        and "?" not in text
        and _UNSAFE.search(text) is None
    )