"""Token-aware document chunking with source offsets."""

import hashlib

from leangraph_ai.config import DocumentConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
    DocumentProcessingError,
)

from .base import BaseChunker

from .schemas import (
    DocumentChunk,
    LoadedDocument,
)


class TokenAwareChunker(BaseChunker):
    """Split extracted pages into overlapping token windows."""

    def __init__(
        self,
        config: DocumentConfig | None = None,
        tokenizer=None,
    ) -> None:

        self.config = config or DocumentConfig()

        if self.config.chunk_size_tokens < 1:

            raise ConfigurationError(
                "Chunk size must be positive."
            )

        if not (
            0
            <= self.config.chunk_overlap_tokens
            < self.config.chunk_size_tokens
        ):

            raise ConfigurationError(
                "Chunk overlap must be smaller "
                "than chunk size."
            )

        if (
            self.config.embedding_max_sequence_length
            < 1
        ):

            raise ConfigurationError(
                "Embedding sequence limit must be positive."
            )

        if (
            self.config.max_chunks_per_document < 1
        ):

            raise ConfigurationError(
                "Chunk count limit must be positive."
            )

        self._tokenizer = tokenizer

    def load(self):

        if self._tokenizer is None:

            try:

                from transformers import AutoTokenizer

                self._tokenizer = (
                    AutoTokenizer.from_pretrained(
                        self.config.tokenizer_model,

                        revision=(
                            self.config.tokenizer_revision
                        ),

                        local_files_only=(
                            self.config.local_files_only
                        ),

                        trust_remote_code=False,

                        use_fast=True,
                    )
                )

            except Exception as exc:

                raise DocumentProcessingError(
                    "Failed to load the local tokenizer."
                ) from exc

        if not self._tokenizer.is_fast:

            raise ConfigurationError(
                "A fast tokenizer with offset mappings "
                "is required."
            )

        special_tokens = (
            self._tokenizer.num_special_tokens_to_add(
                pair=False
            )
        )

        tokenizer_limit = int(
            self._tokenizer.model_max_length
        )

        effective_limit = min(
            tokenizer_limit,

            self.config.embedding_max_sequence_length,
        )

        if (
            self.config.chunk_size_tokens
            + special_tokens
            > effective_limit
        ):

            raise ConfigurationError(
                "Chunk size exceeds the embedding "
                "model's token budget."
            )

        return self._tokenizer

    def unload(self):

        self._tokenizer = None

    def _count_tokens(
        self,
        text: str,
    ) -> int:

        tokenizer = self.load()

        return len(
            tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )
        )

    def chunk(
        self,
        document: LoadedDocument,
        document_id: str,
        document_version: int,
    ) -> list[DocumentChunk]:

        tokenizer = self.load()

        chunks = []

        chunk_size = (
            self.config.chunk_size_tokens
        )

        overlap = (
            self.config.chunk_overlap_tokens
        )

        try:

            for page in document.pages:

                encoded = tokenizer(
                    page.text,

                    add_special_tokens=False,

                    truncation=False,

                    return_offsets_mapping=True,

                    verbose=False,
                )

                offsets = [

                    (start, end)

                    for start, end in
                    encoded["offset_mapping"]

                    if end > start
                ]

                total_tokens = len(offsets)

                start_token = 0

                while start_token < total_tokens:

                    end_token = min(
                        start_token + chunk_size,

                        total_tokens,
                    )

                    while end_token > start_token:

                        start_char = offsets[
                            start_token
                        ][0]

                        end_char = offsets[
                            end_token - 1
                        ][1]

                        text = page.text[
                            start_char:end_char
                        ]

                        token_count = (
                            self._count_tokens(text)
                        )

                        if token_count <= chunk_size:

                            break

                        end_token -= 1

                    else:

                        raise DocumentProcessingError(
                            "Could not construct a chunk "
                            "within the token budget."
                        )

                    if (
                        text.strip()
                        and token_count > 0
                    ):

                        chunk_index = len(chunks)

                        raw_id = (
                            f"{document_id}:"
                            f"{document_version}:"
                            f"{document.content_hash}:"
                            f"{page.page_number}:"
                            f"{start_char}:"
                            f"{end_char}"
                        )

                        chunk_id = hashlib.sha256(
                            raw_id.encode("utf-8")
                        ).hexdigest()

                        chunks.append(
                            DocumentChunk(
                                id=chunk_id,

                                document_id=document_id,

                                document_version=(
                                    document_version
                                ),

                                content_hash=(
                                    document.content_hash
                                ),

                                filename=document.filename,

                                page_number=(
                                    page.page_number
                                ),

                                chunk_index=chunk_index,

                                start_char=start_char,

                                end_char=end_char,

                                token_count=token_count,

                                text=text,
                            )
                        )

                        if (
                            len(chunks)
                            > self.config.max_chunks_per_document
                        ):

                            raise DocumentProcessingError(
                                "Document exceeds the "
                                "configured chunk limit."
                            )

                    if end_token == total_tokens:

                        break

                    start_token = max(
                        start_token + 1,

                        end_token - overlap,
                    )

        except DocumentProcessingError:

            raise

        except Exception as exc:

            raise DocumentProcessingError(
                "Token-aware chunking failed."
            ) from exc

        if not chunks:

            raise DocumentProcessingError(
                "No usable document chunks were generated."
            )

        return chunks