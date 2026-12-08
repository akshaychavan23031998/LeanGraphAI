
"""Extract explicit binary relationships with exact source evidence."""

import re
from time import perf_counter

from .base import BaseExtractionProvider
from .entity_extractor import DeterministicEntityExtractor
from .relationship_rules import (
    DOCUMENT_REFERENCE,
    default_relationship_rules,
    is_supported_statement,
)
from .schemas import (
    ExtractionMetrics,
    ExtractionResult,
    RelationshipCandidate,
    SourceSpan,
)
from .sentence_splitter import SentenceSplitter


_PREFIX = re.compile(
    r"\s*(?:(?:the|a|an|project)\s+)?",
    re.IGNORECASE,
)

_ARTICLE = re.compile(
    r"\s+(?:the|a|an)\s*$",
    re.IGNORECASE,
)

_MODIFIERS = {
    "collection": r"collection",
    "model": r"(?:embedding\s+model|model|encoder|embeddings)",
    "project": r"project",
    "database": r"database",
}

_SCOPE = re.compile(
    r"In\s+Project\s+[A-Z][\w-]*"
    r"(?:\s+[A-Z][\w-]*){0,2},\s*"
)

_ROLE_PREFIX = re.compile(
    r"\s*(?:the\s+)?"
    r"(?P<role>owner|maintainer)\s+of\s+"
    r"(?:(?:the|a|an|project)\s+)?",
    re.IGNORECASE,
)

_ROLE_ASSIGNMENT = re.compile(
    r"\s+is\s+",
    re.IGNORECASE,
)

_POSSESSIVE_ROLE = re.compile(
    r"[’']s\s+"
    r"(?P<role>owner|maintainer)\s+is\s+",
    re.IGNORECASE,
)

_NESTED_USAGE = re.compile(
    r"\s+uses\s+(?:(?:the|a|an)\s+)?",
    re.IGNORECASE,
)

_ROLE_PREDICATES = {
    "owner": "owned_by",
    "maintainer": "maintained_by",
}

_AGENT_TYPES = frozenset({
    "person",
    "organization",
})

_RESOURCE_TYPES = frozenset({
    "project",
    "component",
    "collection",
    "model",
    "database",
    "organization",
    "concept",
})


# Only split coordination when a complete new named subject and verb follow.
_COORDINATED = re.compile(
    r'(?:,\s*while\s+|\s+and\s+)(?=[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\s+(?:owns|maintains)\b)'
)


def _clauses(sentence, text):
    """Yield complete, affirmative clauses with exact offsets.

    A semicolon may divide independent statements, but an
    unterminated source sentence is not treated as complete.
    """

    statement = sentence.extract(text)

    if not is_supported_statement(statement):
        return

    start = sentence.start

    # A coordinated clause must start with an explicit person and verb.
    # Preserve complete sentence proof separately for non-semicolon clauses.
    ends = sorted(sentence.start + match.end() for match in re.finditer(r";|" + _COORDINATED.pattern, statement))
    ends.append(sentence.end)

    for end in ends:

        left = start

        while left < end and text[left].isspace():
            left += 1

        if left < end:
            yield SourceSpan(left, end)

        start = end


def _strip_subject_modifier(bridge, entity_type):
    """Remove only a supported type modifier and trailing article."""

    modifier = _MODIFIERS.get(entity_type)

    if modifier:

        bridge = re.sub(
            rf"^\s+{modifier}(?=\s)",
            " ",
            bridge,
            count=1,
            flags=re.IGNORECASE,
        )

    return _ARTICLE.sub(" ", bridge)


def _valid_suffix(suffix, entity_type):
    """Accept only bounded grammatical suffixes."""

    modifier = _MODIFIERS.get(entity_type)

    optional = (
        rf"(?:\s+{modifier})?"
        if modifier
        else ""
    )

    suffix = DOCUMENT_REFERENCE.sub(
        "",
        suffix,
        count=1,
    )

    return re.fullmatch(
        optional
        + r"(?:\s+for\s+this\s+fictional\s+project)?"
        + r"\s*(?:[.;]|,\s*while|and)\s*",
        suffix,
        re.IGNORECASE,
    ) is not None


def _valid_endpoints(subject, predicate, object_):
    """Prevent invalid ownership and self-relationships."""

    if subject.mention_id == object_.mention_id:
        return False

    subject_name = " ".join(
        subject.text.casefold().split()
    )

    object_name = " ".join(
        object_.text.casefold().split()
    )

    if (
        subject_name == object_name
        and subject.entity_type == object_.entity_type
    ):
        return False

    if predicate in ("owned_by", "maintained_by"):

        if object_.entity_type not in _AGENT_TYPES:
            return False

    return True


def _explicit_role_match(prefix, bridge, left, right):
    """Resolve explicit owner/maintainer grammar.

    Examples:
        The owner of Resource is Person.
        Resource's owner is Person.
    """

    if right.entity_type not in _AGENT_TYPES:
        return None

    if left.entity_type not in _RESOURCE_TYPES:
        return None

    role_match = _ROLE_PREFIX.fullmatch(prefix)

    if role_match and _ROLE_ASSIGNMENT.fullmatch(bridge):

        role = role_match.group("role").casefold()

        return (
            left,
            _ROLE_PREDICATES[role],
            right,
            0.90,
        )

    if not _PREFIX.fullmatch(prefix):
        return None

    role_match = _POSSESSIVE_ROLE.fullmatch(bridge)

    if role_match:

        role = role_match.group("role").casefold()

        return (
            left,
            _ROLE_PREDICATES[role],
            right,
            0.90,
        )

    return None


def _nested_usage_matches(
    text,
    clause,
    body_start,
    mentions,
):
    """Extract two explicit facts from a nested usage clause.

    Example:
        Project Atlas uses the records collection
        owned by Elena Stone.

    Both relationships retain the complete source clause.
    """

    if len(mentions) != 3:
        return ()

    actor, resource, owner = mentions

    if actor.entity_type not in (
        "project",
        "component",
        "organization",
    ):
        return ()

    if resource.entity_type not in (
        "collection",
        "model",
        "database",
    ):
        return ()

    if owner.entity_type not in _AGENT_TYPES:
        return ()

    if not _PREFIX.fullmatch(
        text[body_start:actor.span.start]
    ):
        return ()

    first_bridge = text[
        actor.span.end:resource.span.start
    ]

    if not _NESTED_USAGE.fullmatch(first_bridge):
        return ()

    modifier = _MODIFIERS[resource.entity_type]

    second_bridge = text[
        resource.span.end:owner.span.start
    ]

    nested = re.fullmatch(
        rf"\s+{modifier}\s+"
        r"(?P<action>owned|maintained)\s+by\s+",
        second_bridge,
        re.IGNORECASE,
    )

    if nested is None:
        return ()

    suffix = text[
        owner.span.end:clause.end
    ]

    if not re.fullmatch(r"\s*[.;]\s*", suffix):
        return ()

    predicate = (
        "owned_by"
        if nested.group("action").casefold() == "owned"
        else "maintained_by"
    )

    return (
        (actor, "uses", resource, 0.90),
        (resource, predicate, owner, 0.90),
    )


class DeterministicRelationshipExtractor(
    BaseExtractionProvider
):
    """Extract explicit relationships between source mentions."""

    def __init__(
        self,
        vocabulary=(),
        *,
        use_default_rules=True,
    ):

        self._entities = DeterministicEntityExtractor(
            vocabulary,
            use_default_rules=use_default_rules,
        )

        self._splitter = SentenceSplitter()

        self._rules = default_relationship_rules()

    @property
    def name(self):
        return "deterministic-relationships"

    @property
    def requires_llm(self):
        return False

    def _extract(self, request):

        started = perf_counter()

        entity_result = self._entities.extract(request)

        entities = entity_result.entities

        text = request.chunk.text

        relationships = []

        seen = set()

        warnings = list(entity_result.warnings)

        for sentence in self._splitter.split(text):

            for clause in _clauses(sentence, text):
                proof_span = sentence if _COORDINATED.search(sentence.extract(text)) else clause

                if (
                    proof_span.length
                    > request.config.max_evidence_characters
                ):
                    continue

                # A project scope is not automatically
                # a relationship endpoint.
                scope = _SCOPE.match(
                    clause.extract(text)
                )

                body_start = (
                    clause.start
                    + (scope.end() if scope else 0)
                )

                mentions = sorted(
                    (
                        entity
                        for entity in entities
                        if clause.contains(entity.span)
                        and entity.span.start >= body_start
                    ),
                    key=lambda entity: entity.span.start,
                )

                matches = []

                # -----------------------------------------------------
                # Nested explicit relationships
                # -----------------------------------------------------

                if len(mentions) == 3:

                    matches.extend(
                        _nested_usage_matches(
                            text,
                            clause,
                            body_start,
                            mentions,
                        )
                    )

                # -----------------------------------------------------
                # Binary explicit relationships
                # -----------------------------------------------------

                elif len(mentions) == 2:

                    left, right = mentions

                    prefix = text[
                        body_start:left.span.start
                    ]

                    raw_bridge = text[
                        left.span.end:right.span.start
                    ]

                    suffix = text[
                        right.span.end:clause.end
                    ]

                    if not _valid_suffix(
                        suffix,
                        right.entity_type,
                    ):
                        continue

                    role_match = _explicit_role_match(
                        prefix,
                        raw_bridge,
                        left,
                        right,
                    )

                    if role_match is not None:

                        matches.append(role_match)

                    else:

                        if not _PREFIX.fullmatch(prefix):
                            continue

                        bridge = _strip_subject_modifier(
                            raw_bridge,
                            left.entity_type,
                        )

                        for rule in self._rules:

                            if not rule.pattern.fullmatch(
                                bridge
                            ):
                                continue

                            if rule.reverse:

                                subject = right
                                object_ = left

                            else:

                                subject = left
                                object_ = right

                            matches.append(
                                (
                                    subject,
                                    rule.predicate,
                                    object_,
                                    rule.confidence,
                                )
                            )

                            break

                # -----------------------------------------------------
                # Validate and publish candidate relationships
                # -----------------------------------------------------

                for (
                    subject,
                    predicate,
                    object_,
                    confidence,
                ) in matches:

                    if not _valid_endpoints(
                        subject,
                        predicate,
                        object_,
                    ):
                        continue

                    candidate = RelationshipCandidate.create(
                        request,
                        subject,
                        predicate,
                        object_,
                        proof_span,
                        confidence=min(
                            confidence,
                            subject.confidence,
                            object_.confidence,
                        ),
                        citation_id=(
                            f"E{len(relationships) + 1}"
                        ),
                    )

                    if candidate.relationship_id in seen:
                        continue

                    if (
                        len(relationships)
                        >= request.config.max_relationships_per_chunk
                    ):

                        warnings.append(
                            "Relationship limit reached; "
                            "additional candidates omitted."
                        )

                        return self._build_result(
                            request,
                            entities,
                            relationships,
                            warnings,
                            started,
                        )

                    relationships.append(candidate)

                    seen.add(candidate.relationship_id)

        return self._build_result(
            request,
            entities,
            relationships,
            warnings,
            started,
        )

    def _build_result(
        self,
        request,
        entities,
        relationships,
        warnings,
        started,
    ):

        return ExtractionResult(
            request=request,
            provider=self.name,
            entities=entities,
            relationships=tuple(relationships),
            warnings=tuple(warnings),
            metrics=ExtractionMetrics(
                execution_time_ms=(
                    perf_counter() - started
                ) * 1000,
            ),
        )

    def close(self):
        self._entities.close()
