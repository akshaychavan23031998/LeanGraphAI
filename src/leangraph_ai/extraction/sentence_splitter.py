"""Conservative sentence segmentation retaining exact source offsets."""
import re
from .schemas import SourceSpan
from .heading_rules import heading_ranges


class SentenceSplitter:
    """Split on terminal punctuation and paragraph breaks, not soft wraps."""

    _boundary = re.compile(r'[.!?]+(?=\s|$)|\n[ \t\r]*\n+')
    _abbreviation = re.compile(r'(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|e\.g|i\.e)|\b[A-Za-z])\.$', re.IGNORECASE)

    def split(self, text: str) -> tuple[SourceSpan, ...]:
        if not isinstance(text, str):
            raise TypeError('Expected source text.')
        spans = []
        start = 0

        def emit(left, right):
            while left < right and text[left].isspace():
                left += 1
            while right > left and text[right - 1].isspace():
                right -= 1
            if left < right:
                spans.append(SourceSpan(left, right))

        # Process text regions independently; keep headings as separate spans.
        # The original source and every offset remain unchanged.
        regions = []
        cursor = 0
        for left, right in heading_ranges(text):
            regions.append((cursor, left, False))
            regions.append((left, right, True))
            cursor = right
        regions.append((cursor, len(text), False))
        for left, right, heading in regions:
            start = left
            if heading:
                emit(left, right)
                continue
            for match in self._boundary.finditer(text, left, right):
                if match.group().startswith('\n'):
                    emit(start, match.start())
                else:
                    if match.group() == '.' and self._abbreviation.search(text[max(start, match.end()-20):match.end()]):
                        continue
                    emit(start, match.end())
                start = match.end()
            emit(start, right)
        return tuple(spans)
