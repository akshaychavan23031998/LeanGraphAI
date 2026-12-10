import hashlib

import pytest

from leangraph_ai.runtime import workspace
from leangraph_ai.runtime.errors import AppError


class PublishedWorker:
    alive = True

    def __init__(self, scratch, entries, **kwargs):
        self.initial = {"documents": [
            {
                "id": item["id"], "filename": item["filename"],
                "sha256": item["sha256"], "engine_document_id": item["id"],
                "pages": 1, "chunks": 1,
            } for item in entries
        ]}

    def close(self):
        self.alive = False


def test_legacy_storage_without_verified_sources_fails_closed(tmp_path):
    root = tmp_path / "workspace"
    (root / "vectors").mkdir(parents=True)
    legacy = root / "vectors" / "chroma.sqlite3"
    legacy.write_bytes(b"legacy-state")
    app = workspace.Workspace(root, worker_factory=PublishedWorker)
    try:
        with pytest.raises(AppError, match="Verified original source documents"):
            app.ensure()
        assert legacy.read_bytes() == b"legacy-state"
    finally:
        app.close()


def test_verified_source_publication_preserves_legacy_bytes(tmp_path):
    root = tmp_path / "workspace"
    (root / "vectors").mkdir(parents=True)
    legacy = root / "vectors" / "chroma.sqlite3"
    legacy.write_bytes(b"legacy-state")
    digest = hashlib.sha256(b"%PDF-verified").hexdigest()
    app = workspace.Workspace(root, worker_factory=PublishedWorker)
    try:
        doc = {"id": "doc", "filename": "source.pdf", "sha256": digest,
               "size": len(b"%PDF-verified"), "version": 1, "updated_at": 1.0}
        path = app.blob_path(doc)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"%PDF-verified")
        result = app.publish([doc])
        assert result["revision"] == 1
        assert legacy.read_bytes() == b"legacy-state"
        assert app.state()[1][0]["id"] == "doc"
    finally:
        app.close()
