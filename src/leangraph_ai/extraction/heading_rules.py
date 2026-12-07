"""Recognize explicitly structured fixture headings without changing source text."""
import re

# Deliberately narrow format; not a general PDF layout detector.
FIXTURE_HEADING = re.compile(
    r"(?m)^[ \t]*PROJECT[ \t]+[A-Z][A-Z0-9-]*"
    r"(?:[ \t]+[A-Z][A-Z0-9-]*){0,4}[ \t]*\|"
    r"[ \t]*FICTIONAL TEST FIXTURE[ \t]*\r?$"
)


def heading_ranges(text):
    """Return original character ranges of recognized metadata lines."""
    return tuple(match.span() for match in FIXTURE_HEADING.finditer(text))
