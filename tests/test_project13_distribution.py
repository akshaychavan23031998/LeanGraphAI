"""Archive verifier contracts, no builds/downloads/models needed."""
import base64
import csv
import hashlib
import importlib.util
import io
from pathlib import Path
import tarfile
import zipfile

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'project13_distribution.py'
spec = importlib.util.spec_from_file_location('project13_distribution', SCRIPT)
dist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dist)


def fixture_repo(root):
    root.mkdir()
    (root / 'src/leangraph_ai').mkdir(parents=True)
    (root / 'src/leangraph_ai/__init__.py').write_bytes(b'__version__ = "0.1.0"\n')
    (root / 'README.md').write_bytes(b'# Fixture\n')
    (root / 'pyproject.toml').write_text('''[project]
name = "leangraph-ai"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = ["numpy==2.5.5"]
[project.scripts]
leangraph-ai = "leangraph_ai:main"
''', encoding='utf-8')
    return root


META = b'Name: leangraph-ai\nVersion: 0.1.0\nRequires-Python: >=3.12, <3.13\nRequires-Dist: numpy==2.5.5\nDescription-Content-Type: text/markdown\n\n# Fixture\n'
PREFIX = 'leangraph_ai-0.1.0.dist-info/'


def wheel_files(repo):
    return {'leangraph_ai/__init__.py': (repo/'src/leangraph_ai/__init__.py').read_bytes(),
            PREFIX+'METADATA': META,
            PREFIX+'WHEEL': b'Root-Is-Purelib: true\nTag: py3-none-any\n',
            PREFIX+'entry_points.txt': b'[console_scripts]\nleangraph-ai = leangraph_ai:main\n'}


def write_wheel(root, files, *, corrupt_record=False):
    record = io.StringIO()
    writer = csv.writer(record, lineterminator='\n')
    for name, raw in files.items():
        checksum = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip('=')
        writer.writerow([name, 'sha256='+checksum, len(raw)])
    writer.writerow([PREFIX+'RECORD', '', ''])
    path = root/'leangraph_ai-0.1.0-py3-none-any.whl'
    with zipfile.ZipFile(path, 'w') as z:
        for name, raw in files.items():
            z.writestr(name, raw + b'bad' if corrupt_record and name.endswith('__init__.py') else raw)
        z.writestr(PREFIX+'RECORD', record.getvalue())
    return path


def test_valid_wheel(tmp_path):
    repo = fixture_repo(tmp_path/'repo')
    path = write_wheel(tmp_path, wheel_files(repo))
    result = dist.verify_artifact(path, repo)
    assert result['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(result['files']) == 5
    assert len(result['package_hashes']) == 1


@pytest.mark.parametrize('extra', ['apps/backend/main.py', 'private.pdf', 'model.safetensors', '.env', 'data/app.sqlite3', '../escaped.py'])
def test_wheel_rejects_unapproved_members(tmp_path, extra):
    repo = fixture_repo(tmp_path/'repo')
    files = wheel_files(repo) | {extra: b'private'}
    with pytest.raises(RuntimeError):
        dist.verify_artifact(write_wheel(tmp_path, files), repo)


@pytest.mark.parametrize('part,value', [(PREFIX+'METADATA', META.replace(b'0.1.0', b'0.2.0')),
                                        (PREFIX+'METADATA', META.replace(b'numpy==2.5.5', b'numpy>=2')),
                                        (PREFIX+'WHEEL', b'Root-Is-Purelib: true\nTag: cp312-win_amd64\n'),
                                        (PREFIX+'entry_points.txt', b'[console_scripts]\nwrong = wrong:main\n'),
                                        ('leangraph_ai/__init__.py', b'changed')])
def test_wheel_rejects_metadata_or_source_mismatch(tmp_path, part, value):
    repo = fixture_repo(tmp_path/'repo')
    with pytest.raises(RuntimeError):
        dist.verify_artifact(write_wheel(tmp_path, wheel_files(repo) | {part: value}), repo)


def test_wheel_rejects_corrupted_record(tmp_path):
    repo = fixture_repo(tmp_path/'repo')
    with pytest.raises(RuntimeError, match='RECORD mismatch'):
        dist.verify_artifact(write_wheel(tmp_path, wheel_files(repo), corrupt_record=True), repo)


def write_sdist(root, repo, extra=None, symlink=False):
    prefix = 'leangraph_ai-0.1.0/'
    files = {prefix+'PKG-INFO': META}
    for file in ('README.md','pyproject.toml','src/leangraph_ai/__init__.py'):
        files[prefix+file] = (repo/file).read_bytes()
    if extra:
        files[prefix+extra] = b'private'
    path = root/'leangraph_ai-0.1.0.tar.gz'
    with tarfile.open(path, 'w:gz') as t:
        for name, raw in files.items():
            info = tarfile.TarInfo(name); info.size = len(raw)
            t.addfile(info, io.BytesIO(raw))
        if symlink:
            info = tarfile.TarInfo(prefix+'escape'); info.type = tarfile.SYMTYPE; info.linkname = '../other'
            t.addfile(info)
    return path


def test_valid_sdist(tmp_path):
    repo = fixture_repo(tmp_path/'repo')
    assert len(dist.verify_artifact(write_sdist(tmp_path, repo), repo)['files']) == 4


@pytest.mark.parametrize('extra,symlink', [('private.pdf', False), ('../escape', False), (None, True)])
def test_sdist_rejects_extra_or_unsafe_members(tmp_path, extra, symlink):
    repo = fixture_repo(tmp_path/'repo')
    with pytest.raises(RuntimeError):
        dist.verify_artifact(write_sdist(tmp_path, repo, extra, symlink), repo)


def test_duplicate_wheel_member_rejected(tmp_path):
    path = tmp_path/'duplicate.whl'
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('a.py',b'a')
        with pytest.warns(UserWarning):
            z.writestr('a.py',b'b')
    with pytest.raises(RuntimeError, match='Duplicate'):
        dist.archive_files(path)


def test_runner_records_failure(tmp_path):
    import sys
    runner = dist.Runner(tmp_path)
    with pytest.raises(RuntimeError, match='Unexpected exit'):
        runner.run([sys.executable,'-I','-c','import sys; print("diagnostic", file=sys.stderr); sys.exit(9)'])
    import json
    report = json.loads((tmp_path/'verification.json').read_text())
    assert report['commands'][0]['exit_code'] == 9
    assert (tmp_path/'001.stderr.txt').read_text().strip() == 'diagnostic'
