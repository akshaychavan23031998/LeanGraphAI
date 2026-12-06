"""Local PDF document loading and text extraction."""

import hashlib

from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from leangraph_ai.config import DocumentConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
    DocumentProcessingError,
)

from .base import BaseDocumentLoader

from .schemas import (
    DocumentPage,
    LoadedDocument,
)


class PDFLoader(BaseDocumentLoader):
    """Extract page-wise text from local PDF documents."""

    def __init__(
        self,
        config: DocumentConfig | None = None,
    ) -> None:

        self.config = config or DocumentConfig()

        if (
            self.config.max_file_size_mb < 1
            or self.config.max_pages < 1
            or self.config.max_extracted_characters < 1
        ):

            raise ConfigurationError(
                "Invalid PDF processing limits."
            )

    def read_snapshot(
        self,
        path: Path,
    ) -> tuple[Path, bytes, str]:
        """Read and fingerprint the exact bytes to be parsed."""

        path = Path(path).resolve()

        if path.suffix.lower() != ".pdf":

            raise DocumentProcessingError(
                "Only PDF files are supported."
            )

        if not path.is_file():

            raise DocumentProcessingError(
                f"PDF file not found: {path}"
            )

        max_bytes = (
            self.config.max_file_size_mb
            * 1024
            * 1024
        )

        try:

            if path.stat().st_size > max_bytes:

                raise DocumentProcessingError(
                    "PDF exceeds the configured file-size limit."
                )

            with path.open("rb") as file:

                content = file.read(max_bytes + 1)

        except OSError as exc:

            raise DocumentProcessingError(
                f"Could not read PDF: {path.name}"
            ) from exc

        if not content:

            raise DocumentProcessingError(
                "PDF file is empty."
            )

        if len(content) > max_bytes:

            raise DocumentProcessingError(
                "PDF exceeds the configured file-size limit."
            )

        content_hash = hashlib.sha256(
            content
        ).hexdigest()

        return path, content, content_hash

    def load(
        self,
        path: Path,
    ) -> LoadedDocument:

        source, content, content_hash = (
            self.read_snapshot(path)
        )

        return self.load_snapshot(
            source,
            content,
            content_hash,
        )

    def load_snapshot(
        self,
        path: Path,
        content: bytes,
        content_hash: str,
    ) -> LoadedDocument:
        """Extract text from a previously read PDF snapshot."""

        if (
            hashlib.sha256(content).hexdigest()
            != content_hash
        ):

            raise DocumentProcessingError(
                "PDF fingerprint does not match its content."
            )

        if len(content) > (
            self.config.max_file_size_mb * 1024 * 1024
        ):

            raise DocumentProcessingError(
                "PDF exceeds the configured file-size limit."
            )

        pages = []

        empty_pages = []

        total_characters = 0

        try:

            with BytesIO(content) as stream:

                reader = PdfReader(
                    stream,
                    strict=False,
                )

                if reader.is_encrypted:

                    raise DocumentProcessingError(
                        "Encrypted PDFs are not supported."
                    )

                page_count = len(reader.pages)

                if page_count == 0:

                    raise DocumentProcessingError(
                        "PDF contains no pages."
                    )

                if (
                    page_count
                    > self.config.max_pages
                ):

                    raise DocumentProcessingError(
                        "PDF exceeds the page limit."
                    )

                for index, page in enumerate(
                    reader.pages,
                    start=1,
                ):

                    text = page.extract_text() or ""

                    total_characters += len(text)

                    if (
                        total_characters
                        > self.config.max_extracted_characters
                    ):

                        raise DocumentProcessingError(
                            "Extracted text exceeds the "
                            "configured character limit."
                        )

                    if not text.strip():

                        empty_pages.append(index)

                        continue

                    pages.append(
                        DocumentPage(
                            page_number=index,
                            text=text,
                        )
                    )

        except DocumentProcessingError:

            raise

        except Exception as exc:

            raise DocumentProcessingError(
                f"PDF extraction failed: {path.name}"
            ) from exc

        if not pages:

            raise DocumentProcessingError(
                "No extractable text found. "
                "The PDF may require OCR."
            )

        return LoadedDocument(
            source_path=str(path),

            filename=path.name,

            content_hash=content_hash,

            file_size_bytes=len(content),

            page_count=page_count,

            pages=pages,

            empty_pages=empty_pages,
        )