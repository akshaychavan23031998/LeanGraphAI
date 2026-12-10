"""Static release boundary tests; not proof of dependency exploitability."""
import ast
import json
import os
import subprocess
from pathlib import Path
import tomllib
import pytest
from leangraph_ai.exceptions import ConfigurationError, VectorStoreError
from leangraph_ai.vector_store import ChromaVectorStore, VectorRecord
from leangraph_ai.vector_store.chroma_store import _validate_persist_directory
from leangraph_ai.config import VectorStoreConfig
from leangraph_ai.runtime.workspace import validate_workspace_path

ROOT = Path(__file__).resolve().parents[1]


def test_no_remote_chroma_constructor_calls():
    forbidden = {"HttpClient", "AsyncHttpClient", "CloudClient", "EphemeralClient"}
    for folder in (ROOT / "src/leangraph_ai", ROOT / "apps/backend"):
        for path in folder.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call):
                    assert getattr(node.func, "attr", getattr(node.func, "id", "")) not in forbidden, path


def test_collection_constructor_contract():
    tree = ast.parse((ROOT / "src/leangraph_ai/vector_store/chroma_store.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "get_or_create_collection"]
    assert len(calls) == 1
    kwargs = {k.arg: k.value for k in calls[0].keywords}
    assert isinstance(kwargs["embedding_function"], ast.Constant) and kwargs["embedding_function"].value is None
    assert isinstance(kwargs["configuration"], ast.Dict)


def test_persist_directory_accepts_existing_and_missing_local_paths(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    assert _validate_persist_directory(existing) == existing.resolve()
    missing = tmp_path / "missing" / "nested"
    assert _validate_persist_directory(missing) == missing.resolve()


def test_persist_directory_symlink_is_rejected(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    redirected = tmp_path / "redirected"
    try:
        redirected.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are unavailable in this test environment")
    with pytest.raises(ConfigurationError):
        _validate_persist_directory(redirected)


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
    candidate = link / "nested" if dangling else link
    with pytest.raises(ConfigurationError):
        _validate_persist_directory(candidate)


def _make_junction(link: Path, target: Path) -> None:
    if os.name != "nt":
        pytest.skip("Windows junctions are unavailable on non-Windows")
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        pytest.skip(f"junction creation unavailable: {result.stderr or result.stdout}")


def test_persist_directory_rejects_junction_and_parent_junction(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    direct = tmp_path / "direct-junction"
    _make_junction(direct, target)
    with pytest.raises(ConfigurationError):
        _validate_persist_directory(direct)
    parent = tmp_path / "parent-junction"
    _make_junction(parent, target)
    with pytest.raises(ConfigurationError):
        _validate_persist_directory(parent / "child")


def test_persist_directory_rejects_before_persistent_client(monkeypatch, tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    redirected = tmp_path / "redirected"
    try:
        redirected.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")
    called = False
    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("PersistentClient must not be called")
    monkeypatch.setattr("leangraph_ai.vector_store.chroma_store.chromadb.PersistentClient", fail_if_called)
    with pytest.raises(VectorStoreError, match="Failed to initialize ChromaDB"):
        ChromaVectorStore("synthetic", 3, VectorStoreConfig(persist_directory=redirected))
    assert called is False


def test_junction_rejected_before_persistent_client(monkeypatch, tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    redirected = tmp_path / "redirected-junction"
    _make_junction(redirected, target)
    called = False
    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("PersistentClient must not be called")
    monkeypatch.setattr("leangraph_ai.vector_store.chroma_store.chromadb.PersistentClient", fail_if_called)
    with pytest.raises(VectorStoreError, match="Failed to initialize ChromaDB"):
        ChromaVectorStore("synthetic", 3, VectorStoreConfig(persist_directory=redirected))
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
    assert len(draft["statements"]) == 4
    assert all(s["status"] == "candidate_not_reachable_owner_review_required" for s in draft["statements"])
    workflow = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    assert "pip-audit --no-deps --disable-pip -r /tmp/runtime.txt" in workflow
    assert "--ignore-vuln" not in workflow and "continue-on-error" not in workflow


def test_license_inventory_matches_lock():
    inventory = json.loads((ROOT / "docs/dependency_license_inventory.json").read_text(encoding="utf-8"))
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert {(p["name"], p["version"]) for p in inventory["packages"]} == {(p["name"], p["version"]) for p in lock["package"]}
