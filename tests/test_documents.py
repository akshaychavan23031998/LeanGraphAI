"""Tests for PDF loading, chunking and document lifecycle."""

import re
import shutil

from dataclasses import replace
from types import SimpleNamespace

import pytest

from pypdf import PdfWriter

from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from leangraph_ai.config import DocumentConfig

from leangraph_ai.documents import (
    DocumentEngine,
    DocumentPage,
    DocumentRegistry,
    LoadedDocument,
    PDFLoader,
    TokenAwareChunker,
)

from leangraph_ai.exceptions import (
    ConfigurationError,
    DocumentProcessingError,
)


class FakeTokenizer:
    """Simple deterministic tokenizer for isolated tests."""

    is_fast = True

    model_max_length = 256

    def num_special_tokens_to_add(
        self,
        pair=False,
    ):

        return 2

    def encode(
        self,
        text,
        **kwargs,
    ):

        return list(
            range(
                len(re.findall(r"\S+", text))
            )
        )

    def __call__(
        self,
        text,
        **kwargs,
    ):

        offsets = [
            (match.start(), match.end())

            for match in re.finditer(
                r"\S+",
                text,
            )
        ]

        return {
            "input_ids": list(range(len(offsets))),

            "offset_mapping": offsets,
        }


def create_pdf(
    path,
    texts,
    encrypted=False,
):

    writer = PdfWriter()

    for text in texts:

        page = writer.add_blank_page(
            width=612,
            height=792,
        )

        if not text:

            continue

        font = DictionaryObject(
            {
                NameObject("/Type"):
                    NameObject("/Font"),

                NameObject("/Subtype"):
                    NameObject("/Type1"),

                NameObject("/BaseFont"):
                    NameObject("/Helvetica"),
            }
        )

        page[NameObject("/Resources")] = (
            DictionaryObject(
                {
                    NameObject("/Font"):
                        DictionaryObject(
                            {
                                NameObject("/F1"): font,
                            }
                        ),
                }
            )
        )

        escaped = (
            text
            .replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
        )

        stream = DecodedStreamObject()

        stream.set_data(
            (
                "BT /F1 12 Tf 40 740 Td "
                f"({escaped}) Tj ET"
            ).encode("ascii")
        )

        page[NameObject("/Contents")] = stream

    if encrypted:

        writer.encrypt("test-password")

    with path.open("wb") as file:

        writer.write(file)

    return path


@pytest.fixture
def config(tmp_path):

    return DocumentConfig(
        registry_path=(
            tmp_path / "registry.sqlite3"
        ),

        chunk_size_tokens=10,

        chunk_overlap_tokens=2,
    )


@pytest.fixture
def pdf(tmp_path):

    return create_pdf(
        tmp_path / "document.pdf",

        [
            "Artificial intelligence helps engineers.",
            "Vector databases store embeddings.",
        ],
    )


@pytest.fixture
def engine(config):

    return DocumentEngine(
        config=config,

        chunker=TokenAwareChunker(
            config=config,
            tokenizer=FakeTokenizer(),
        ),
    )


def make_document(text):

    return LoadedDocument(
        source_path="test.pdf",

        filename="test.pdf",

        content_hash="test-hash",

        file_size_bytes=100,

        page_count=1,

        pages=[
            DocumentPage(
                page_number=1,
                text=text,
            )
        ],
    )


def test_pdf_loading(config, pdf):

    loaded = PDFLoader(config).load(pdf)

    assert loaded.page_count == 2

    assert len(loaded.pages) == 2

    assert "Artificial intelligence" in (
        loaded.pages[0].text
    )


def test_pdf_hash_is_stable(config, pdf):

    loader = PDFLoader(config)

    first = loader.load(pdf)

    second = loader.load(pdf)

    assert first.content_hash == second.content_hash

    assert len(first.content_hash) == 64


def test_pdf_page_numbers(config, pdf):

    document = PDFLoader(config).load(pdf)

    assert [
        page.page_number
        for page in document.pages
    ] == [1, 2]


def test_missing_file(config, tmp_path):

    with pytest.raises(DocumentProcessingError):

        PDFLoader(config).load(
            tmp_path / "missing.pdf"
        )


def test_invalid_extension(config, tmp_path):

    path = tmp_path / "document.txt"

    path.write_text("Hello")

    with pytest.raises(DocumentProcessingError):

        PDFLoader(config).load(path)


def test_invalid_pdf(config, tmp_path):

    path = tmp_path / "invalid.pdf"

    path.write_bytes(b"Not a PDF document")

    with pytest.raises(DocumentProcessingError):

        PDFLoader(config).load(path)


def test_empty_pdf_file(config, tmp_path):

    path = tmp_path / "empty.pdf"

    path.write_bytes(b"")

    with pytest.raises(DocumentProcessingError):

        PDFLoader(config).load(path)


def test_blank_pdf(config, tmp_path):

    path = create_pdf(
        tmp_path / "blank.pdf",
        [""],
    )

    with pytest.raises(
        DocumentProcessingError,
        match="No extractable text",
    ):

        PDFLoader(config).load(path)


def test_partial_blank_pdf(config, tmp_path):

    path = create_pdf(
        tmp_path / "partial.pdf",

        ["First page", "", "Third page"],
    )

    document = PDFLoader(config).load(path)

    assert document.empty_pages == [2]

    assert [
        page.page_number
        for page in document.pages
    ] == [1, 3]


def test_encrypted_pdf(config, tmp_path):

    path = create_pdf(
        tmp_path / "encrypted.pdf",

        ["Private content"],

        encrypted=True,
    )

    with pytest.raises(
        DocumentProcessingError,
        match="Encrypted",
    ):

        PDFLoader(config).load(path)


def test_file_size_limit(config, tmp_path):

    path = tmp_path / "large.pdf"

    with path.open("wb") as file:

        file.truncate(
            1024 * 1024 + 1
        )

    with pytest.raises(DocumentProcessingError):

        PDFLoader(
            replace(
                config,
                max_file_size_mb=1,
            )
        ).load(path)


def test_page_limit(config, pdf):

    with pytest.raises(DocumentProcessingError):

        PDFLoader(
            replace(
                config,
                max_pages=1,
            )
        ).load(pdf)


def test_character_limit(config, pdf):

    with pytest.raises(DocumentProcessingError):

        PDFLoader(
            replace(
                config,
                max_extracted_characters=5,
            )
        ).load(pdf)


def test_chunk_token_limit(config):

    document = make_document(
        " ".join(
            f"word{i}" for i in range(25)
        )
    )

    chunker = TokenAwareChunker(
        config,
        tokenizer=FakeTokenizer(),
    )

    chunks = chunker.chunk(
        document,
        "doc-1",
        1,
    )

    assert len(chunks) == 3

    assert all(
        chunk.token_count <= 10
        for chunk in chunks
    )


def test_chunk_overlap(config):

    document = make_document(
        " ".join(
            f"word{i}" for i in range(25)
        )
    )

    chunks = TokenAwareChunker(
        config,
        tokenizer=FakeTokenizer(),
    ).chunk(
        document,
        "doc-1",
        1,
    )

    assert (
        chunks[0].text.split()[-2:]
        == chunks[1].text.split()[:2]
    )


def test_chunk_preserves_original_text(config):

    text = (
        "Artificial Intelligence, Machine Learning, "
        "and Python Programming."
    )

    chunks = TokenAwareChunker(
        config,
        tokenizer=FakeTokenizer(),
    ).chunk(
        make_document(text),
        "doc-1",
        1,
    )

    for chunk in chunks:

        assert chunk.text == text[
            chunk.start_char:chunk.end_char
        ]


def test_chunk_ids_are_deterministic(config):

    document = make_document(
        "Artificial intelligence is useful."
    )

    chunker = TokenAwareChunker(
        config,
        tokenizer=FakeTokenizer(),
    )

    first = chunker.chunk(
        document,
        "doc-1",
        1,
    )

    second = chunker.chunk(
        document,
        "doc-1",
        1,
    )

    assert first[0].id == second[0].id


def test_chunk_id_changes_with_version(config):

    chunker = TokenAwareChunker(
        config,
        tokenizer=FakeTokenizer(),
    )

    document = make_document("Hello world")

    first = chunker.chunk(
        document,
        "doc-1",
        1,
    )

    second = chunker.chunk(
        document,
        "doc-1",
        2,
    )

    assert first[0].id != second[0].id


def test_chunk_metadata(config):

    chunk = TokenAwareChunker(
        config,
        tokenizer=FakeTokenizer(),
    ).chunk(
        make_document("Hello world"),
        "doc-1",
        2,
    )[0]

    metadata = chunk.metadata()

    assert metadata["document_id"] == "doc-1"

    assert metadata["document_version"] == 2

    assert metadata["page_number"] == 1


@pytest.mark.parametrize(
    "size, overlap",
    [
        (0, 0),
        (10, 10),
        (10, -1),
    ],
)
def test_invalid_chunk_config(
    config,
    size,
    overlap,
):

    with pytest.raises(ConfigurationError):

        TokenAwareChunker(
            replace(
                config,

                chunk_size_tokens=size,

                chunk_overlap_tokens=overlap,
            )
        )


def test_embedding_token_budget(config):

    chunker = TokenAwareChunker(
        replace(
            config,

            chunk_size_tokens=256,
        ),

        tokenizer=FakeTokenizer(),
    )

    with pytest.raises(ConfigurationError):

        chunker.load()


def test_maximum_chunk_limit(config):

    chunker = TokenAwareChunker(
        replace(
            config,

            max_chunks_per_document=1,
        ),

        tokenizer=FakeTokenizer(),
    )

    document = make_document(
        " ".join(["word"] * 30)
    )

    with pytest.raises(DocumentProcessingError):

        chunker.chunk(
            document,
            "doc-1",
            1,
        )


def test_new_document(engine, pdf):

    result = engine.process(pdf)

    assert result.status == "created"

    assert result.record.version == 1

    assert engine.count() == 1

    assert result.corpus_version == 1


def test_unchanged_document(engine, pdf):

    engine.process(pdf)

    result = engine.process(pdf)

    assert result.status == "unchanged"

    assert result.chunks == []

    assert result.corpus_version == 1


def test_duplicate_content(
    engine,
    pdf,
    tmp_path,
):

    first = engine.process(pdf)

    duplicate_path = (
        tmp_path / "duplicate.pdf"
    )

    shutil.copyfile(
        pdf,
        duplicate_path,
    )

    result = engine.process(
        duplicate_path
    )

    assert result.status == "duplicate"

    assert (
        result.record.document_id
        == first.record.document_id
    )

    assert engine.count() == 1


def test_updated_document(engine, pdf):

    first = engine.process(pdf)

    create_pdf(
        pdf,
        ["Updated content about AI engineering."],
    )

    second = engine.process(pdf)

    assert second.status == "updated"

    assert second.record.version == 2

    assert second.corpus_version == 2

    assert (
        first.record.document_id
        == second.record.document_id
    )

    assert (
        first.record.content_hash
        != second.record.content_hash
    )


def test_registry_persistence(
    engine,
    config,
    pdf,
):

    result = engine.process(pdf)

    registry = DocumentRegistry(config)

    stored = registry.get(
        result.record.document_id
    )

    assert stored == result.record


def test_registry_delete(engine, pdf):

    result = engine.process(pdf)

    assert engine.delete_document(
        result.record.document_id
    )

    assert engine.count() == 0

    assert engine.corpus_version() == 2

    # Deleting registry metadata must not
    # delete the source PDF.

    assert pdf.exists()


def test_missing_document_delete(engine):

    assert not engine.delete_document(
        "missing"
    )

    assert engine.corpus_version() == 0


def test_reprocess_unchanged_document(
    engine,
    pdf,
):

    first = engine.process(pdf)

    second = engine.process(
        pdf,

        force_reprocess=True,
    )

    assert second.status == "reprocessed"

    assert second.record.version == 1

    assert second.corpus_version == 1

    assert [
        chunk.id for chunk in first.chunks
    ] == [
        chunk.id for chunk in second.chunks
    ]


def test_processing_configuration_change(
    engine,
    config,
    pdf,
):

    engine.process(pdf)

    updated_config = replace(
        config,

        chunk_size_tokens=8,
    )

    updated_engine = DocumentEngine(
        updated_config,

        chunker=TokenAwareChunker(
            updated_config,

            tokenizer=FakeTokenizer(),
        ),
    )

    result = updated_engine.process(pdf)

    assert result.status == "updated"

    assert result.record.version == 2

    assert result.corpus_version == 2


def test_registry_capacity(
    config,
    pdf,
    tmp_path,
):

    limited_config = replace(
        config,

        max_documents=1,
    )

    engine = DocumentEngine(
        limited_config,

        chunker=TokenAwareChunker(
            limited_config,

            tokenizer=FakeTokenizer(),
        ),
    )

    engine.process(pdf)

    second = create_pdf(
        tmp_path / "second.pdf",

        ["Different document content."],
    )

    with pytest.raises(DocumentProcessingError):

        engine.process(second)

    assert engine.count() == 1


def test_failed_processing_does_not_register(
    engine,
    tmp_path,
):

    invalid = tmp_path / "invalid.pdf"

    invalid.write_bytes(
        b"Invalid PDF content"
    )

    with pytest.raises(DocumentProcessingError):

        engine.process(invalid)

    assert engine.count() == 0

    assert engine.corpus_version() == 0