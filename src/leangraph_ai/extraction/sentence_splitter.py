"""Conservative sentence segmentation retaining exact source offsets."""
import re
from .schemas import SourceSpan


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

        for match in self._boundary.finditer(text):
            if match.group().startswith('\n'):
                emit(start, match.start())
            else:
                if match.group() == '.' and self._abbreviation.search(text[max(start, match.end()-20):match.end()]):
                    continue
                emit(start, match.end())
            start = match.end()
        emit(start, len(text))
        return tuple(spans)
