
"""Bounded literal role lookup over the active chunk catalog."""

import re

from .engine import HybridResult

from leangraph_ai.rag.context_builder import (
    ABSTENTION_TEXT,
)

from leangraph_ai.retrieval.citations import (
    Citation,
    Evidence,
)

from leangraph_ai.retrieval.facts import (
    DeterministicFactExtractor,
)

from leangraph_ai.retrieval.contextual_facts import (
    scan_contextual_project_role,
)


MAX_SCAN_CHUNKS = 1000

MAX_SCAN_CHARACTERS = 2_000_000


_ROLE_PATTERN = re.compile(
    r"[A-Za-z]+"
    r"(?:[ -][A-Za-z]+){0,6} "
    r"(?:owner|lead|director|maintainer|manager)",
    re.IGNORECASE,
)


def _phrase(text):

    return r"\s+".join(
        re.escape(word)
        for word in text.split()
    )


def _make_evidence(chunk, start, end):

    citation = Citation(
        "S1",
        chunk.document_id,
        chunk.filename,
        chunk.page_number,
        chunk.document_version,
        chunk.content_hash,
        chunk.id,
        chunk.start_char + start,
        chunk.start_char + end,
    )

    return Evidence(
        chunk.text[start:end],
        1.0,
        citation,
    )


def _valid_boundary(chunk, match):

    before = chunk.text[
        :match.start()
    ].rstrip()

    if before:

        if before[-1] not in ".!?":
            return False

    elif chunk.start_char != 0:

        return False

    if (
        match.end() < len(chunk.text)
        and not chunk.text[
            match.end()
        ].isspace()
    ):
        return False

    return True


def _valid_person(extractor, value, text):

    return (
        len(value.split()) >= 2
        and extractor._valid_value(
            value,
            "who",
        )
        and not extractor.UNSAFE_VALUES.search(
            text
        )
    )


def _scan_patterns(
    chunk,
    patterns,
    extractor,
):

    matches = []

    uncertain = False

    for pattern in patterns:

        for match in pattern.finditer(
            chunk.text
        ):

            if not _valid_boundary(
                chunk,
                match,
            ):
                continue

            value = " ".join(
                match["value"].split()
            )

            if not _valid_person(
                extractor,
                value,
                match[0],
            ):

                uncertain = True

                continue

            matches.append(
                (
                    value,
                    _make_evidence(
                        chunk,
                        match.start(),
                        match.end(),
                    ),
                )
            )

    return matches, uncertain


def _scan_unscoped(
    chunk,
    query,
    extractor,
):

    phrase = _phrase(
        query.attribute
    )

    pattern = re.compile(
        rf"(?:the|its)\s+"
        rf"{phrase}\s+is\s+"
        rf"(?P<value>[^.!?;]+)\.",
        re.IGNORECASE,
    )

    return _scan_patterns(
        chunk,
        (pattern,),
        extractor,
    )


def _scan_scoped(
    chunk,
    query,
    extractor,
):

    attribute = _phrase(
        query.attribute
    )

    subject = _phrase(
        query.subject
    )

    patterns = (

        re.compile(
            rf"(?:the\s+)?"
            rf"{attribute}\s+of\s+"
            rf"{subject}\s+is\s+"
            rf"(?P<value>[^.!?;]+)\.",
            re.IGNORECASE,
        ),

        re.compile(
            rf"{subject}[’']s\s+"
            rf"{attribute}\s+is\s+"
            rf"(?P<value>[^.!?;]+)\.",
            re.IGNORECASE,
        ),
    )

    matches, uncertain = _scan_patterns(
        chunk,
        patterns,
        extractor,
    )

    contextual = scan_contextual_project_role(
        chunk.text,
        query.subject,
        query.attribute,
    )

    uncertain = (
        uncertain
        or contextual.uncertain
    )

    for match in contextual.matches:

        evidence = _make_evidence(
            chunk,
            match.start,
            match.end,
        )

        if not _valid_person(
            extractor,
            match.value,
            evidence.text,
        ):

            uncertain = True

            continue

        matches.append(
            (
                match.value,
                evidence,
            )
        )

    return matches, uncertain


def lookup_role(engine, question):
    """Find literal and conservatively scoped role assignments.

    Scan the complete bounded active catalog or decline.

    Never silently truncate the catalog and claim that
    a value is unique.

    Contextual evidence retains both the named project
    introduction and its role statement.
    """

    extractor = DeterministicFactExtractor()

    query = extractor.parse(
        question
    )

    if (
        query is None
        or query.question_type != "who"
    ):
        return None, 0

    if not _ROLE_PATTERN.fullmatch(
        query.attribute
    ):
        return None, 0

    chunks = engine.chunks.values()

    if len(chunks) > MAX_SCAN_CHUNKS:
        return None, 0

    if (
        sum(
            len(chunk.text)
            for chunk in chunks
        )
        > MAX_SCAN_CHARACTERS
    ):
        return None, 0

    found = {}

    uncertain = False

    for chunk in chunks:

        if query.subject is None:

            matches, ambiguity = (
                _scan_unscoped(
                    chunk,
                    query,
                    extractor,
                )
            )

        else:

            matches, ambiguity = (
                _scan_scoped(
                    chunk,
                    query,
                    extractor,
                )
            )

        uncertain = (
            uncertain
            or ambiguity
        )

        for value, item in matches:

            engine._validate(item)

            citation = item.citation

            key = (
                citation.document_id,
                citation.document_version,
                citation.page_number,
                citation.start_char,
                citation.end_char,
            )

            found[key] = (
                value,
                item,
            )

    if not found:

        if uncertain:

            return (
                HybridResult(
                    question,
                    "auto",
                    "unresolved",
                    ABSTENTION_TEXT,
                    reason=(
                        "Literal role statement "
                        "is uncertain."
                    ),
                ),
                len(chunks),
            )

        return None, len(chunks)

    values = {
        extractor.normalize(value)
        for value, _ in found.values()
    }

    evidence = tuple(
        item
        for _, item in found.values()
    )

    fused = engine._fuse(
        literal_items=evidence
    )

    if len(values) != 1 or uncertain:

        return (
            HybridResult(
                question,
                "auto",
                "conflict",
                ABSTENTION_TEXT,
                fused,
                reason=(
                    "Conflicting or uncertain "
                    "literal role statements "
                    "in active corpus."
                ),
            ),
            len(chunks),
        )

    return (
        HybridResult(
            question,
            "auto",
            "answered",
            next(iter(found.values()))[0],
            fused,
            reason=(
                "Unique source-backed role "
                "statement in bounded active corpus."
            ),
        ),
        len(chunks),
    )
