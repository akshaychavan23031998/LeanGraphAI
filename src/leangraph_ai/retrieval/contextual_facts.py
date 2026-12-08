
"""Conservative source-backed contextual project fact extraction.

The module does not perform general coreference resolution.

It supports bounded contextual project-role statements when
an explicit project introduction and the requested role appear
within the same source paragraph.

No language model or embedding inference is performed.
"""

import re

from dataclasses import dataclass


MAX_CONTEXT_CHARACTERS = 1200

MAX_CONTEXT_SENTENCES = 5


_PROJECT_NAME = (
    r"[A-Z][A-Za-z0-9_-]*"
    r"(?:[ \t]+[A-Z][A-Za-z0-9_-]*){0,3}"
)


_PROJECT_INTRODUCTION = re.compile(
    rf"(?i:\bIn\s+(?:the\s+fictional\s+)?Project\s+)"
    rf"(?P<name>{_PROJECT_NAME})"
    rf"\s*,"
)


_PROJECT_REFERENCE = re.compile(
    rf"(?i:\bProject\s+)"
    rf"(?P<name>{_PROJECT_NAME})"
)


_PROJECT_SUBJECT = re.compile(
    rf"(?i:Project\s+)"
    rf"(?P<name>{_PROJECT_NAME})"
)


_ROLE_ATTRIBUTE = re.compile(
    r"project\s+(?:owner|lead|manager|director|maintainer)",
    re.IGNORECASE,
)


_UNSAFE_CONTEXT = re.compile(
    r"\b(?:"
    r"not|never|"
    r"may|might|could|would|should|"
    r"possibly|probably|perhaps|"
    r"unknown|unspecified|"
    r"hypothetical|hypothetically|"
    r"assume|suppose|"
    r"allegedly|reportedly|"
    r"former|previous|previously|"
    r"claims|claimed|"
    r"uncertain|unconfirmed|"
    r"if|unless"
    r")\b",
    re.IGNORECASE,
)


_NEGATIVE_CONTRACTION = re.compile(
    r"\b(?:"
    r"isn|aren|wasn|weren|"
    r"doesn|don|didn|"
    r"hasn|haven|hadn|"
    r"can|couldn|wouldn|shouldn|"
    r"won|mustn"
    r")[’']t\b",
    re.IGNORECASE,
)


_PERSON = re.compile(
    r"[A-Z][A-Za-z'’-]+"
    r"(?:\s+[A-Z][A-Za-z'’-]+){1,3}"
)


_PARAGRAPH_BOUNDARY = re.compile(
    r"\r?\n[ \t]*\r?\n"
)


_SENTENCE_BOUNDARY = re.compile(
    r"[.!?](?=\s|$)"
)


def normalize(text: str) -> str:

    return " ".join(
        text.casefold().split()
    )


@dataclass(frozen=True, slots=True)
class ContextualMatch:

    value: str

    start: int

    end: int


@dataclass(frozen=True, slots=True)
class ContextualScan:

    matches: tuple[ContextualMatch, ...] = ()

    uncertain: bool = False


def _safe_context(text: str) -> bool:

    return not (
        _UNSAFE_CONTEXT.search(text)
        or _NEGATIVE_CONTRACTION.search(text)
        or "?" in text
    )


def _paragraph_ranges(text: str):

    start = 0

    for match in _PARAGRAPH_BOUNDARY.finditer(text):

        yield start, match.start()

        start = match.end()

    yield start, len(text)


def scan_contextual_project_role(
    text: str,
    subject: str,
    attribute: str,
) -> ContextualScan:
    """Find source-backed contextual project role assignments.

    Required conditions:

    1. Explicit named project introduction.
    2. Matching project subject.
    3. No competing named project in the context.
    4. Role statement in the same paragraph.
    5. Complete, affirmative source statement.
    6. Bounded source evidence.

    The returned offsets refer to the original input string.
    """

    if not all(
        isinstance(item, str)
        for item in (text, subject, attribute)
    ):
        return ContextualScan()

    if not text or len(text) > 20_000:
        return ContextualScan()

    subject_match = _PROJECT_SUBJECT.fullmatch(
        subject.strip()
    )

    if subject_match is None:
        return ContextualScan()

    if not _ROLE_ATTRIBUTE.fullmatch(
        attribute.strip()
    ):
        return ContextualScan()

    expected_project = normalize(
        subject_match.group("name")
    )

    attribute_pattern = r"\s+".join(
        re.escape(word)
        for word in attribute.split()
    )

    role_pattern = re.compile(
        rf"(?i:(?:the|its)\s+"
        rf"{attribute_pattern}\s+is\s+)"
        rf"(?P<value>[^.!?;]+)\."
    )

    results = []

    seen = set()

    uncertain = False

    for paragraph_start, paragraph_end in (
        _paragraph_ranges(text)
    ):

        paragraph = text[
            paragraph_start:paragraph_end
        ]

        introductions = tuple(
            _PROJECT_INTRODUCTION.finditer(
                paragraph
            )
        )

        if not introductions:
            continue

        project_names = {
            normalize(reference.group("name"))
            for reference in (
                _PROJECT_REFERENCE.finditer(
                    paragraph
                )
            )
        }

        # Reject competing project references rather
        # than guessing which project owns the role.

        if project_names != {expected_project}:
            continue

        for introduction in introductions:

            introduced_name = normalize(
                introduction.group("name")
            )

            if introduced_name != expected_project:
                continue

            # Avoid treating an embedded quotation or
            # reported statement as a direct assertion.

            prefix = paragraph[
                :introduction.start()
            ].rstrip()

            if prefix and prefix[-1] not in ".!?":

                # PDF headings may precede an
                # explicit introduction on a new line.

                if (
                    introduction.start() == 0
                    or paragraph[
                        introduction.start() - 1
                    ] not in "\n\r"
                ):
                    continue

            for role in role_pattern.finditer(
                paragraph,
                introduction.end(),
            ):

                before_role = paragraph[
                    :role.start()
                ].rstrip()

                if (
                    not before_role
                    or before_role[-1] != "."
                ):
                    continue

                if (
                    role.end() < len(paragraph)
                    and not paragraph[
                        role.end()
                    ].isspace()
                ):
                    continue

                context_start = introduction.start()

                context_end = role.end()

                context = paragraph[
                    context_start:context_end
                ]

                if (
                    len(context)
                    > MAX_CONTEXT_CHARACTERS
                ):
                    continue

                sentence_count = len(
                    _SENTENCE_BOUNDARY.findall(
                        context
                    )
                )

                if (
                    sentence_count
                    > MAX_CONTEXT_SENTENCES
                ):
                    continue

                if not _safe_context(context):

                    uncertain = True

                    continue

                value = " ".join(
                    role.group("value").split()
                )

                if not _PERSON.fullmatch(value):

                    uncertain = True

                    continue

                if not _safe_context(value):

                    uncertain = True

                    continue

                start = (
                    paragraph_start
                    + context_start
                )

                end = (
                    paragraph_start
                    + context_end
                )

                identity = (
                    start,
                    end,
                    normalize(value),
                )

                if identity in seen:
                    continue

                seen.add(identity)

                results.append(
                    ContextualMatch(
                        value=value,
                        start=start,
                        end=end,
                    )
                )

    return ContextualScan(
        matches=tuple(results),
        uncertain=uncertain,
    )
