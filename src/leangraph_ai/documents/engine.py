"""High-level local document processing engine."""

import hashlib
import json
import os

from pathlib import Path
from time import perf_counter, time

from leangraph_ai.config import DocumentConfig

from leangraph_ai.exceptions import (
    DocumentProcessingError,
)

from .chunker import TokenAwareChunker

from .pdf_loader import PDFLoader

from .registry import DocumentRegistry

from .schemas import (
    DocumentRecord,
    ProcessingResult,
)


class DocumentEngine:
    """Coordinate document extraction and version management."""

    def __init__(
        self,
        config: DocumentConfig | None = None,
        loader: PDFLoader | None = None,
        chunker: TokenAwareChunker | None = None,
        registry: DocumentRegistry | None = None,
    ) -> None:

        self.config = config or DocumentConfig()

        self.loader = (
            loader
            if loader is not None
            else PDFLoader(self.config)
        )

        self.chunker = (
            chunker
            if chunker is not None
            else TokenAwareChunker(self.config)
        )

        self.registry = (
            registry
            if registry is not None
            else DocumentRegistry(self.config)
        )

        self.processing_signature = (
            self._build_processing_signature()
        )

    def _build_processing_signature(self) -> str:

        settings = {
            "schema_version": 1,

            "loader": "pypdf",

            "chunker": "token-aware-v1",

            "tokenizer_model": (
                self.config.tokenizer_model
            ),

            "tokenizer_revision": (
                self.config.tokenizer_revision
            ),

            "chunk_size_tokens": (
                self.config.chunk_size_tokens
            ),

            "chunk_overlap_tokens": (
                self.config.chunk_overlap_tokens
            ),

            "embedding_max_sequence_length": (
                self.config.embedding_max_sequence_length
            ),
        }

        serialized = json.dumps(
            settings,

            sort_keys=True,

            separators=(",", ":"),
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _document_id(
        source_path: str,
    ) -> str:

        normalized_path = os.path.normcase(
            str(
                Path(source_path).resolve()
            )
        )

        return hashlib.sha256(
            normalized_path.encode("utf-8")
        ).hexdigest()

    def process(
        self,
        path: Path,
        force_reprocess: bool = False,
    ) -> ProcessingResult:
        """Process a PDF or skip an unchanged document."""

        start = perf_counter()

        source, content, content_hash = (
            self.loader.read_snapshot(path)
        )

        document_id = self._document_id(
            str(source)
        )

        existing = self.registry.get(
            document_id
        )

        unchanged = (
            existing is not None

            and existing.content_hash == content_hash

            and existing.processing_signature
            == self.processing_signature
        )

        if unchanged and not force_reprocess:

            return ProcessingResult(
                record=existing,

                chunks=[],

                status="unchanged",

                corpus_version=(
                    self.registry.corpus_version()
                ),

                execution_time_ms=(
                    perf_counter() - start
                ) * 1000,
            )

        if existing is None:

            if (
                self.registry.count()
                >= self.config.max_documents
            ):

                raise DocumentProcessingError(
                    "Document registry capacity reached."
                )

            duplicates = self.registry.find_by_hash(
                content_hash
            )

            for duplicate in duplicates:

                if (
                    duplicate.processing_signature
                    == self.processing_signature
                ):

                    return ProcessingResult(
                        record=duplicate,

                        chunks=[],

                        status="duplicate",

                        corpus_version=(
                            self.registry.corpus_version()
                        ),

                        execution_time_ms=(
                            perf_counter() - start
                        ) * 1000,
                    )

        if existing is None:

            version = 1

            status = "created"

        elif unchanged:

            version = existing.version

            status = "reprocessed"

        else:

            version = existing.version + 1

            status = "updated"

        loaded = self.loader.load_snapshot(
            source,

            content,

            content_hash,
        )

        chunks = self.chunker.chunk(
            document=loaded,

            document_id=document_id,

            document_version=version,
        )

        now = time()

        record = DocumentRecord(
            document_id=document_id,

            source_path=str(source),

            filename=loaded.filename,

            content_hash=content_hash,

            processing_signature=(
                self.processing_signature
            ),

            version=version,

            page_count=loaded.page_count,

            chunk_count=len(chunks),

            file_size_bytes=loaded.file_size_bytes,

            created_at=(
                existing.created_at

                if existing is not None

                else now
            ),

            updated_at=now,
        )

        if unchanged:

            # Recreate chunks without changing
            # the document or corpus version.

            record = existing

            corpus_version = (
                self.registry.corpus_version()
            )

        else:

            corpus_version = self.registry.save(
                record
            )

        return ProcessingResult(
            record=record,

            chunks=chunks,

            status=status,

            corpus_version=corpus_version,

            execution_time_ms=(
                perf_counter() - start
            ) * 1000,

            empty_pages=loaded.empty_pages,
        )

    def list_documents(self):

        return self.registry.list_documents()

    def get_document(
        self,
        document_id: str,
    ):

        return self.registry.get(document_id)

    def delete_document(
        self,
        document_id: str,
    ) -> bool:
        """Remove registry metadata, not the original file."""

        return self.registry.delete(
            document_id
        )

    def count(self) -> int:

        return self.registry.count()

    def corpus_version(self) -> int:

        return self.registry.corpus_version()

    def unload(self):

        self.chunker.unload()

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:

        self.unload()