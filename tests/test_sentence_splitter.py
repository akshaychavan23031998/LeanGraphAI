import pytest
from leangraph_ai.extraction import SentenceSplitter


@pytest.mark.parametrize('text, expected', [
    ('', []), ('  \n ', []), ('Hello.', ['Hello.']),
    ('  First.  Second! ', ['First.', 'Second!']),
    ('Value is 0.80. Next.', ['Value is 0.80.', 'Next.']),
    ('Dr. Rao owns it. Next.', ['Dr. Rao owns it.', 'Next.']),
    ('Soft\nwrap remains.', ['Soft\nwrap remains.']),
    ('Heading\n\nParagraph.', ['Heading', 'Paragraph.']),
    ('Unfinished sentence', ['Unfinished sentence']),
    ('What?! Yes.', ['What?!', 'Yes.']),
    ('Use e.g. examples. Done.', ['Use e.g. examples.', 'Done.']),
])
def test_split(text, expected):
    spans = SentenceSplitter().split(text)
    assert [s.extract(text) for s in spans] == expected
    assert all(a.end <= b.start for a,b in zip(spans,spans[1:]))


def test_invalid_input():
    with pytest.raises(TypeError):
        SentenceSplitter().split(None)
