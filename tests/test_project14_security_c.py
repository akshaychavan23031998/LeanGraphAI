"""Root vector-store replacement and workspace boundary tests."""
import json
import os
import subprocess
from pathlib import Path
import tomllib
import pytest

from leangraph_ai.config import VectorStoreConfig
from leangraph_ai.exceptions import ConfigurationError, VectorStoreError
from leangraph_ai.runtime.workspace import validate_workspace_path
from leangraph_ai.vector_store import SQLiteVectorStore
from leangraph_ai.vector_store.sqlite_store import _safe_path

ROOT = Path(__file__).resolve().parents[1]


def test_vulnerable_chroma_dependency_is_not_in_runtime_source():
    for folder in (ROOT / "src/leangraph_ai", ROOT / "apps/backend"):
        for path in folder.rglob("*.py"):
            assert "import chromadb" not in path.read_text(encoding="utf-8")


def test_sqlite_provider_is_default_and_provider_neutral():
    source = (ROOT / "src/leangraph_ai/vector_store/engine.py").read_text(encoding="utf-8")
    assert "SQLiteVectorStore" in source and "ChromaVectorStore" not in source


def test_persist_directory_accepts_existing_and_missing_local_paths(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    assert _safe_path(existing) == existing.resolve()
    missing = tmp_path / "missing" / "nested"
    assert _safe_path(missing) == missing.resolve()


def test_persist_directory_symlink_is_rejected(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    redirected = tmp_path / "redirected"
    try:
        redirected.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")
    with pytest.raises(ConfigurationError):
        _safe_path(redirected)


@pytest.mark.parametrize("dangling", [False, True])
def test_persist_directory_rejects_direct_and_parent_symlinks(tmp_path, dangling):
    target = tmp_path / "target"
    if not dangling:
        target.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")
    with pytest.raises(ConfigurationError):
        _safe_path(link / "nested" if dangling else link)


def _make_junction(link: Path, target: Path) -> None:
    if os.name != "nt":
        pytest.skip("Windows junctions are unavailable on non-Windows")
    result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, text=True, check=False)
    if result.returncode:
        pytest.skip(f"junction creation unavailable: {result.stderr or result.stdout}")


def test_persist_directory_rejects_junction_and_parent_junction(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    direct = tmp_path / "direct-junction"
    _make_junction(direct, target)
    with pytest.raises(ConfigurationError):
        _safe_path(direct)
    parent = tmp_path / "parent-junction"
    _make_junction(parent, target)
    with pytest.raises(ConfigurationError):
        _safe_path(parent / "child")


def test_redirected_path_rejected_before_sqlite_open(monkeypatch, tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    redirected = tmp_path / "redirected-junction"
    _make_junction(redirected, target)
    called = False
    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("sqlite3.connect must not be called")
    monkeypatch.setattr("leangraph_ai.vector_store.sqlite_store.sqlite3.connect", fail_if_called)
    with pytest.raises(ConfigurationError):
        SQLiteVectorStore("synthetic", 3, VectorStoreConfig(persist_directory=redirected))
    assert called is False


def test_workspace_redirect_is_rejected_before_resolution(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    redirected = tmp_path / "workspace-junction"
    _make_junction(redirected, target)
    with pytest.raises(Exception, match="Workspace path"):
        validate_workspace_path(redirected)


def test_vex_is_draft_and_audit_is_fail_closed():
    draft = json.loads((ROOT / "docs/project14_vex_draft.json").read_text(encoding="utf-8"))
    assert draft["owner_approval"] is False and draft["release_allowed"] is False
    assert all(s["status"] == "not_affected_dependency_removed" for s in draft["statements"])
    workflow = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    assert "pip-audit --no-deps --disable-pip -r /tmp/runtime.txt" in workflow
    assert "--ignore-vuln" not in workflow and "continue-on-error" not in workflow


def test_lock_contains_no_chroma_package():
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert all(p["name"] != "chromadb" for p in lock["package"])
