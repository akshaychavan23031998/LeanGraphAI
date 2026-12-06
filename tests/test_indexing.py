"""Tests for staged indexing and corpus publication."""

from dataclasses import replace
from time import time

import pytest

from leangraph_ai.config import IndexConfig

from leangraph_ai.exceptions import DocumentProcessingError

from leangraph_ai.indexing import (
    IndexedDocument,
    IndexRegistry,
)


def make_record(
    document_id="doc-1",
    batch_id="batch-1",
    version=1,
):

    return IndexedDocument(
        document_id=document_id,
        filename="test.pdf",
        content_hash=f"hash-{version}",
        document_version=version,
        processing_signature="signature-1",
        index_batch_id=batch_id,
        chunk_ids=[
            f"{batch_id}:chunk-1",
            f"{batch_id}:chunk-2",
        ],
        indexed_at=time(),
    )


@pytest.fixture
def config(tmp_path):

    return IndexConfig(
        registry_path=tmp_path / "index.sqlite3",
    )


@pytest.fixture
def registry(config):

    return IndexRegistry(config)


def publish(registry, record):

    registry.stage(
        record.index_batch_id,
        record.chunk_ids,
    )

    return registry.publish(record)


def test_empty_index(registry):

    snapshot = registry.snapshot()

    assert snapshot.documents == []
    assert snapshot.corpus_version == 0
    assert snapshot.chunk_count == 0


def test_stage_is_not_searchable(registry):

    record = make_record()

    registry.stage(
        record.index_batch_id,
        record.chunk_ids,
    )

    assert registry.snapshot().documents == []

    assert registry.snapshot().corpus_version == 0


def test_publish_document(registry):

    record = make_record()

    assert publish(registry, record) == 1

    assert registry.get("doc-1") == record

    assert registry.snapshot().chunk_count == 2


def test_publish_without_stage_fails(registry):

    with pytest.raises(DocumentProcessingError):

        registry.publish(make_record())

    assert registry.snapshot().corpus_version == 0


def test_stage_mismatch_fails(registry):

    record = make_record()

    registry.stage(
        record.index_batch_id,
        ["incorrect-id"],
    )

    with pytest.raises(DocumentProcessingError):

        registry.publish(record)


def test_publish_removes_pending_batch(registry):

    publish(registry, make_record())

    assert registry.pending_batches() == {}


def test_update_preserves_old_until_publication(registry):

    first = make_record()

    publish(registry, first)

    second = make_record(
        batch_id="batch-2",
        version=2,
    )

    registry.stage(
        second.index_batch_id,
        second.chunk_ids,
    )

    assert registry.get("doc-1") == first

    assert registry.snapshot().corpus_version == 1

    registry.publish(second)

    assert registry.get("doc-1") == second

    assert registry.snapshot().corpus_version == 2


def test_retired_batch_is_pending_cleanup(registry):

    first = make_record()

    publish(registry, first)

    publish(
        registry,
        make_record(
            batch_id="batch-2",
            version=2,
        ),
    )

    assert registry.pending_batches() == {
        first.index_batch_id: first.chunk_ids
    }


def test_cleanup_does_not_change_generation(registry):

    record = make_record()

    registry.stage(
        record.index_batch_id,
        record.chunk_ids,
    )

    registry.finish_cleanup(record.index_batch_id)

    assert registry.pending_batches() == {}

    assert registry.snapshot().corpus_version == 0


def test_remove_document(registry):

    record = make_record()

    publish(registry, record)

    assert registry.remove(record.document_id)

    assert registry.get(record.document_id) is None

    assert registry.snapshot().corpus_version == 2

    assert record.index_batch_id in (
        registry.pending_batches()
    )


def test_remove_missing_document(registry):

    assert not registry.remove("missing")

    assert registry.snapshot().corpus_version == 0


def test_registry_persistence(config, registry):

    record = make_record()

    publish(registry, record)

    reopened = IndexRegistry(config)

    assert reopened.get("doc-1") == record

    assert reopened.snapshot().corpus_version == 1


def test_registry_identity_persists(config, registry):

    first_id = registry.snapshot().registry_id

    reopened = IndexRegistry(config)

    assert reopened.snapshot().registry_id == first_id


def test_registry_binding(registry):

    registry.bind("vector-store-a")

    registry.bind("vector-store-a")

    with pytest.raises(DocumentProcessingError):

        registry.bind("vector-store-b")


def test_document_limit(config):

    registry = IndexRegistry(
        replace(
            config,
            max_indexed_documents=1,
        )
    )

    publish(registry, make_record())

    with pytest.raises(DocumentProcessingError):

        publish(
            registry,
            make_record(
                document_id="doc-2",
                batch_id="batch-2",
            ),
        )

    assert len(registry.snapshot().documents) == 1

    assert registry.snapshot().corpus_version == 1


def test_chunk_limit(config):

    registry = IndexRegistry(
        replace(
            config,
            max_indexed_chunks=1,
        )
    )

    with pytest.raises(DocumentProcessingError):

        publish(registry, make_record())

    assert registry.snapshot().chunk_count == 0

    assert registry.snapshot().corpus_version == 0


def test_multiple_documents(registry):

    publish(registry, make_record())

    publish(
        registry,
        make_record(
            document_id="doc-2",
            batch_id="batch-2",
        ),
    )

    snapshot = registry.snapshot()

    assert len(snapshot.documents) == 2

    assert snapshot.chunk_count == 4

    assert snapshot.corpus_version == 2

    assert set(snapshot.active_batch_ids) == {
        "batch-1",
        "batch-2",
    }