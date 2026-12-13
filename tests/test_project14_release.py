"""Release metadata and license integrity checks, without engine dependencies."""
from pathlib import Path
import importlib.util
import tomllib
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("distribution", ROOT / "scripts/project13_distribution.py")
dist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dist)


def test_release_contract():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["name"] == "leangraph-ai" and project["version"] == "0.1.1"
    assert project["license"] == "Apache-2.0" and project["license-files"] == ["LICENSE", "THIRD_PARTY_NOTICES.md"]
    assert "Apache License" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Development Status :: 3 - Alpha" in project["classifiers"]


def test_license_metadata_rejected():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    headers = [f"Name: {project['name']}", f"Version: {project['version']}",
               f"Requires-Python: {project['requires-python']}", "Description-Content-Type: text/markdown",
               *[f"Requires-Dist: {d}" for d in project['dependencies']]]
    with pytest.raises(RuntimeError, match="License expression mismatch"):
        dist.metadata_check(("\n".join(headers)+"\n\n").encode(), project)


def test_workflow_contract():
    workflow = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch:" in workflow and "default: false" in workflow
    assert "environment: pypi" in workflow and "id-token: write" in workflow
    assert "refs/heads/main" in workflow and "expected_sha" in workflow
    assert "password:" not in workflow and "pull_request" not in workflow


@pytest.mark.parametrize('kind', ['wheel', 'sdist'])
@pytest.mark.parametrize('fault', ['none', 'missing_license', 'modified_license', 'missing_notice', 'modified_notice'])
def test_license_archive_contract(tmp_path, kind, fault):
    import base64
    import csv
    import hashlib
    import io
    import tarfile
    import zipfile
    project, source = dist.project_contract(ROOT)
    stem = f"leangraph_ai-{project['version']}"
    headers = [f"Name: {project['name']}", f"Version: {project['version']}",
               f"Requires-Python: {project['requires-python']}", 'Description-Content-Type: text/markdown',
               f"License-Expression: {project['license']}", 'License-File: LICENSE',
               'License-File: THIRD_PARTY_NOTICES.md',
               f"Author: {project['authors'][0]['name']}", f"Summary: {project['description']}",
               *[f"Requires-Dist: {d}" for d in project['dependencies']],
               *[f"Classifier: {c}" for c in project['classifiers']],
               *[f"Project-URL: {k}, {v}" for k,v in project['urls'].items()]]
    meta = ('\n'.join(headers)+'\n\n').encode()
    license_bytes = (ROOT/'LICENSE').read_bytes()
    notice_bytes = (ROOT/'THIRD_PARTY_NOTICES.md').read_bytes()
    if kind == 'wheel':
        prefix = stem+'.dist-info/'
        files = source | {prefix+'METADATA':meta, prefix+'WHEEL':b'Root-Is-Purelib: true\nTag: py3-none-any\n',
                          prefix+'entry_points.txt':b'[console_scripts]\nleangraph-ai = leangraph_ai:main\n'}
        license_path = prefix+'licenses/LICENSE'
        notice_path = prefix+'licenses/THIRD_PARTY_NOTICES.md'
    else:
        prefix = stem+'/'
        files = {prefix+'src/'+n:b for n,b in source.items()} | {prefix+'PKG-INFO':meta,
                prefix+'README.md':(ROOT/'README.md').read_bytes(), prefix+'pyproject.toml':(ROOT/'pyproject.toml').read_bytes()}
        license_path = prefix+'LICENSE'
        notice_path = prefix+'THIRD_PARTY_NOTICES.md'
    if fault not in {'missing_license', 'modified_license'}:
        files[license_path] = license_bytes
    if fault not in {'missing_notice', 'modified_notice'}:
        files[notice_path] = notice_bytes
    if fault == 'modified_license':
        files[license_path] = b'changed license'
    if fault == 'modified_notice':
        files[notice_path] = b'changed notice'
    if kind == 'wheel':
        rows = io.StringIO()
        writer = csv.writer(rows)
        for n,b in files.items():
            writer.writerow([n, 'sha256='+base64.urlsafe_b64encode(hashlib.sha256(b).digest()).decode().rstrip('='), len(b)])
        writer.writerow([prefix+'RECORD','',''])
        files[prefix+'RECORD'] = rows.getvalue().encode()
        path = tmp_path/(stem+'-py3-none-any.whl')
        with zipfile.ZipFile(path,'w') as archive:
            for n,b in files.items(): archive.writestr(n,b)
    else:
        path = tmp_path/(stem+'.tar.gz')
        with tarfile.open(path,'w:gz') as archive:
            for n,b in files.items():
                info = tarfile.TarInfo(n); info.size=len(b); archive.addfile(info,io.BytesIO(b))
    if fault == 'none':
        assert license_path in dist.verify_artifact(path, ROOT)['files']
    else:
        with pytest.raises(RuntimeError): dist.verify_artifact(path,ROOT)
