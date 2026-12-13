"""Verify Project 13 distributions in separate non-editable installations.

No model provisioning, Git writes or publication. Offline by default; opt in
only to dependency/build downloads. Reports and workspaces stay outside repo.
"""
from __future__ import annotations

import argparse
import base64
import configparser
import csv
from email.parser import BytesParser
from hashlib import sha256
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import socket
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def normalized(raw):
    return raw.replace(b'\r\n', b'\n')


def safe_name(name):
    path = PurePosixPath(name)
    require(name and not path.is_absolute() and path.as_posix() == name
            and '\\' not in name and ':' not in name and '..' not in path.parts
            and all(part and not part.endswith(('.', ' ')) for part in path.parts),
            f'Unsafe archive member: {name!r}')
    return name


def archive_files(path):
    """Read regular files only; never extract untrusted members."""
    files = {}
    seen = set()
    def add(name, raw):
        safe_name(name)
        require(name.casefold() not in seen, f'Duplicate archive member: {name}')
        seen.add(name.casefold())
        files[name] = raw
    if path.suffix == '.whl':
        with zipfile.ZipFile(path) as archive:
            require(archive.testzip() is None, 'Corrupt wheel')
            for member in archive.infolist():
                safe_name(member.filename.rstrip('/'))
                kind = (member.external_attr >> 16) & 0o170000
                require(kind in (0, 0o100000, 0o040000), 'Unexpected ZIP member type')
                if not member.is_dir():
                    add(member.filename, archive.read(member))
    else:
        with tarfile.open(path, 'r:gz') as archive:
            for member in archive:
                safe_name(member.name.rstrip('/'))
                require(member.isdir() or member.isfile(), 'Unexpected tar member type')
                if member.isfile():
                    with archive.extractfile(member) as stream:
                        add(member.name, stream.read())
    return files


def project_contract(repo):
    project = tomllib.loads((repo / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    source = {p.relative_to(repo / 'src').as_posix(): p.read_bytes()
              for p in (repo / 'src' / 'leangraph_ai').rglob('*.py')}
    require(source and 'leangraph_ai/__init__.py' in source, 'Package source missing')
    return project, source


def metadata_check(raw, project):
    m = BytesParser().parsebytes(raw)
    compact = lambda v: re.sub(r'\s+', '', v)
    require(m['Name'] == project['name'] and m['Version'] == project['version'], 'Name/version mismatch')
    require(compact(m['Requires-Python']) == compact(project['requires-python']), 'Python requirement mismatch')
    require(sorted(map(compact, m.get_all('Requires-Dist', []))) ==
            sorted(map(compact, project['dependencies'])), 'Runtime dependency mismatch')
    require(m['Description-Content-Type'] == 'text/markdown', 'README content type mismatch')
    if 'license' in project:
        require(m['License-Expression'] == project['license'], 'License expression mismatch')
        require(sorted(m.get_all('License-File', [])) == sorted(project['license-files']), 'License file metadata mismatch')
        require(sorted(m.get_all('Classifier', [])) == sorted(project.get('classifiers', [])), 'Classifier mismatch')
        require(m['Summary'] == project['description'], 'Description mismatch')
        require(m['Author'] == project['authors'][0]['name'], 'Author mismatch')
        require(set(m.get_all('Project-URL', [])) == {f'{k}, {v}' for k,v in project['urls'].items()}, 'Project URL mismatch')


def verify_record(files, record):
    rows = list(csv.reader(io.StringIO(files[record].decode('utf-8'))))
    require(all(len(row) == 3 for row in rows), 'Malformed RECORD')
    require(len(rows) == len(files) and {row[0] for row in rows} == set(files), 'RECORD inventory mismatch')
    for name, checksum, size in rows:
        if name == record:
            require(not checksum and not size, 'RECORD self entry must be empty')
        else:
            expected = 'sha256=' + base64.urlsafe_b64encode(sha256(files[name]).digest()).decode().rstrip('=')
            require(checksum == expected and size == str(len(files[name])), f'RECORD mismatch: {name}')


def verify_artifact(path, repo=ROOT):
    project, source = project_contract(repo)
    stem = project['name'].replace('-', '_') + '-' + project['version']
    files = archive_files(path)
    licenses = {safe_name(n): (repo / n).read_bytes() for n in project.get('license-files', [])}
    if path.suffix == '.whl':
        require(path.name == stem + '-py3-none-any.whl', 'Unexpected wheel filename/tag')
        prefix = stem + '.dist-info/'
        allowed = set(source) | {prefix + p for p in ('METADATA', 'WHEEL', 'RECORD', 'entry_points.txt')}
        allowed |= {prefix + 'licenses/' + n for n in licenses}
        require(set(files) == allowed, f'Wheel inventory mismatch: {sorted(set(files) ^ allowed)}')
        metadata_check(files[prefix + 'METADATA'], project)
        wheel = BytesParser().parsebytes(files[prefix + 'WHEEL'])
        require(wheel['Root-Is-Purelib'] == 'true' and wheel.get_all('Tag') == ['py3-none-any'], 'Unexpected wheel tag')
        parser = configparser.ConfigParser()
        parser.read_string(files[prefix + 'entry_points.txt'].decode())
        require(dict(parser['console_scripts']) == project['scripts'], 'Entry point mismatch')
        verify_record(files, prefix + 'RECORD')
        for n, raw in licenses.items():
            require(normalized(files[prefix + 'licenses/' + n]) == normalized(raw), 'Wheel license content mismatch')
        actual = {p: files[p] for p in source}
    else:
        require(path.name == stem + '.tar.gz', 'Unexpected sdist filename')
        prefix = stem + '/'
        allowed = {prefix + 'src/' + p for p in source} | {prefix + p for p in ('PKG-INFO', 'pyproject.toml', 'pyproject.toml.orig', 'README.md')}
        allowed |= {prefix + n for n in licenses}
        # uv_build may omit its optional original-pyproject copy in a future build.
        required = allowed - {prefix + 'pyproject.toml.orig'}
        require(required <= set(files) <= allowed, f'Sdist inventory mismatch: {sorted(set(files) ^ required)}')
        metadata_check(files[prefix + 'PKG-INFO'], project)
        for n, raw in licenses.items():
            require(normalized(files[prefix + n]) == normalized(raw), 'Sdist license content mismatch')
        require(tomllib.loads(files[prefix + 'pyproject.toml'].decode())['project'] == project, 'Sdist project metadata mismatch')
        require(normalized(files[prefix + 'README.md']) == normalized((repo / 'README.md').read_bytes()), 'Sdist README mismatch')
        if prefix + 'pyproject.toml.orig' in files:
            require(normalized(files[prefix + 'pyproject.toml.orig']) == normalized((repo / 'pyproject.toml').read_bytes()), 'Original pyproject mismatch')
        actual = {p: files[prefix + 'src/' + p] for p in source}
    for name, raw in source.items():
        require(normalized(actual[name]) == normalized(raw), f'Package source mismatch: {name}')
    return {'name': path.name, 'size': path.stat().st_size, 'sha256': digest(path.read_bytes()),
            'files': sorted(files), 'package_hashes': {p: digest(normalized(v)) for p, v in actual.items()}}


class Runner:
    def __init__(self, root):
        self.root = root
        self.report = {'status': 'running', 'commands': [], 'artifacts': [], 'installations': {}}
        self.env = os.environ.copy()
        for key in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'UV_PROJECT_ENVIRONMENT'):
            self.env.pop(key, None)
        self.env['PYTHONUTF8'] = '1'
        self.env['UV_PYTHON_DOWNLOADS'] = 'never'
        self.env['HF_HUB_OFFLINE'] = '1'
        self.env['TRANSFORMERS_OFFLINE'] = '1'

    def save(self):
        (self.root / 'verification.json').write_text(json.dumps(self.report, indent=2), encoding='utf-8')

    def run(self, args, *, cwd=None, env=None, code=0, timeout=1800):
        args = [str(arg) for arg in args]
        index = len(self.report['commands']) + 1
        stem = f'{index:03d}'
        print('Running:', subprocess.list2cmdline(args), flush=True)
        record = {'argv': args, 'cwd': str(cwd or self.root), 'stdout': stem + '.stdout.txt', 'stderr': stem + '.stderr.txt'}
        self.report['commands'].append(record)
        self.save()
        with (self.root / record['stdout']).open('wb') as out, (self.root / record['stderr']).open('wb') as err:
            try:
                p = subprocess.run(args, cwd=cwd or self.root, env=env or self.env, stdout=out, stderr=err, timeout=timeout)
            except subprocess.TimeoutExpired:
                record['timeout'] = True
                self.save()
                raise
        record['exit_code'] = p.returncode
        self.save()
        stdout = (self.root / record['stdout']).read_text(encoding='utf-8', errors='replace')
        require(p.returncode == code, f'Unexpected exit {p.returncode} (expected {code}); see {record["stderr"]} and {record["stdout"]}')
        return stdout


def cli_json(runner, exe, *args, code=0, env=None):
    text = runner.run([exe, *args, '--json'], code=code, env=env)
    require(len(text.splitlines()) == 1, 'CLI JSON stdout is not a single line')
    data = json.loads(text)
    require(data['ok'] is (code == 0), 'CLI envelope mismatch')
    return data['result']


def check_summary(data, real):
    require(data['smoke_test_passed'] is True and data['llm_calls'] == data['tokens'] == 0
            and data['saved_history_count'] == 0, 'SDK smoke or privacy failed')
    if real:
        require(data['documents'] == 3 and data['workspace_revision'] == 1 and data['answer'] == 'Nora Hale'
                and data['cited_sources_verified'] is True and data['retrieval_evidence_count'] == 2, 'Iris SDK contract mismatch')
        require(data['graph'] == {'workspace_revision': 1, 'node_count': 8, 'edge_count': 4, 'evidence_count': 27, 'chunk_count': 6}, 'Iris graph mismatch')
    else:
        require(data['documents'] == 0 and data['answer_status'] == 'unresolved', 'Empty workspace mismatch')


# Executed in the installed interpreter in isolated mode; no source path injected.
PROBE = '''import hashlib, importlib.metadata as md, json, pathlib, sys, sysconfig
from urllib.parse import urlsplit
from urllib.request import url2pathname
import leangraph_ai as package
assert 'leangraph_ai.sdk' not in sys.modules
from leangraph_ai import LeanGraphAI
assert not any(k in sys.modules for k in ('torch','sentence_transformers','fastapi'))
assert not any(k.startswith('apps.backend') for k in sys.modules)
root = pathlib.Path(package.__file__).resolve().parent
site = pathlib.Path(sysconfig.get_path('purelib')).resolve()
assert root.is_relative_to(site) and not root.is_relative_to(pathlib.Path(sys.argv[1]).resolve())
dist = md.distribution('leangraph-ai')
assert dist.version == sys.argv[2] == package.__version__
direct = json.loads(dist.read_text('direct_url.json'))
assert not direct.get('dir_info', {}).get('editable', False) and 'archive_info' in direct
url = urlsplit(direct['url'])
assert url.scheme == 'file' and url.netloc in ('', 'localhost') and not url.query and not url.fragment
assert pathlib.Path(url2pathname(url.path)).resolve() == pathlib.Path(sys.argv[3]).resolve()
actual = {'leangraph_ai/'+p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes().replace(b'\\r\\n',b'\\n')).hexdigest() for p in root.rglob('*.py')}
print(json.dumps({'file':str(package.__file__), 'version':dist.version, 'direct_url':direct, 'package_hashes':actual}))
'''


def verify_install(runner, artifact, info, name, network, real, demo, pdfs, constraints, build_constraints):
    root = runner.root / name
    root.mkdir()
    venv = root / 'venv'
    offline = [] if network else ['--offline']
    runner.run(['uv', 'venv', '--python', sys.executable, '--no-python-downloads', *offline, venv])
    bin_dir = venv / ('Scripts' if os.name == 'nt' else 'bin')
    python = bin_dir / ('python.exe' if os.name == 'nt' else 'python')
    cli = bin_dir / ('leangraph-ai.exe' if os.name == 'nt' else 'leangraph-ai')
    runner.run([python, '-I', '-c', "import importlib.util; assert importlib.util.find_spec('leangraph_ai') is None"])
    runner.run(['uv', 'pip', 'install', '--python', python, '--no-python-downloads', '--link-mode', 'copy',
                '--constraint', constraints, '--build-constraints', build_constraints, *offline, artifact])
    runner.run(['uv', 'pip', 'check', '--python', python])
    runner.run(['uv', 'pip', 'freeze', '--python', python])
    project_version = project_contract(ROOT)[0]['version']
    installed = json.loads(runner.run([python, '-I', '-c', PROBE, ROOT, project_version, artifact], cwd=root))
    require(installed.pop('package_hashes') == info['package_hashes'], 'Installed package bytes mismatch')
    version = runner.run([cli, '--version'], cwd=root).strip()
    require(version == f'LeanGraphAI v{project_version}', 'CLI version mismatch')
    require(runner.run([cli], cwd=root).splitlines() == [version, 'Less compute. Connected knowledge.'], 'CLI banner mismatch')
    require('ingest' in runner.run([cli, '--help'], cwd=root), 'CLI help missing')
    require('ingest' in runner.run([python, '-I', '-m', 'leangraph_ai.cli', '--help'], cwd=root), 'Module help missing')
    doctor = cli_json(runner, cli, 'doctor')
    require(doctor['supported_python'] and all(doctor['import_discoverable'].values())
            and not doctor['workspace_opened'] and not doctor['models_loaded'], 'Doctor mismatch')
    workspace = root / 'cli_empty'
    opts = ['--workspace', workspace]
    status = cli_json(runner, cli, 'init', *opts)
    require(status['document_count'] == status['workspace_revision'] == 0 and status['local_only']
            and not status['generation_default'] and not status['history_default'], 'CLI defaults mismatch')
    answer = cli_json(runner, cli, 'ask', 'Who is the project owner?', *opts)
    require(answer['status'] == 'unresolved' and answer['llm_calls'] == answer['tokens'] == 0 and not answer['citations'], 'CLI empty abstention failed')
    require(cli_json(runner, cli, 'tools', 'calculate', 'multiply', '6', '7', *opts)['output'] == {'value': 42}, 'CLI calculator mismatch')
    require(cli_json(runner, cli, 'agents', 'run', 'Multiply 6 by 7 then multiply previous result by 2', *opts)['outputs']['step_2'] == {'value': 84}, 'CLI agent mismatch')
    require(cli_json(runner, cli, 'history', 'list', *opts) == [], 'CLI saved history not empty')
    require(not cli_json(runner, cli, 'status', *opts)['worker_running'], 'CLI reopen mismatch')
    require(not list((workspace / 'scratch').glob('worker-*')), 'CLI scratch worker remained')
    summary = json.loads(runner.run([python, '-I', demo, '--workspace', root / 'sdk_empty'], cwd=root))
    check_summary(summary, False)
    if real:
        summary = json.loads(runner.run([python, '-I', demo, '--workspace', root / 'sdk_iris', '--pdf', *pdfs,
                                         '--question', 'Who is the project owner?', '--expect-answer', 'Nora Hale'], cwd=root))
        check_summary(summary, True)
    # A separate empty cache is intentional; never rename or remove the user's real cache.
    if name == 'wheel' and real:
        empty_cache = root / 'missing_model_cache'
        empty_cache.mkdir()
        env = runner.env | {k: str(empty_cache / k) for k in ('HF_HOME','HF_HUB_CACHE','HUGGINGFACE_HUB_CACHE','TRANSFORMERS_CACHE','SENTENCE_TRANSFORMERS_HOME','XDG_CACHE_HOME')}
        missing = root / 'missing_model_workspace'
        cli_json(runner, cli, 'init', '--workspace', missing, env=env)
        # SDK failure uses a standalone script and the Windows spawn guard.
        probe = root / 'missing_cache_probe.py'
        probe.write_text('''from multiprocessing import freeze_support
from pathlib import Path
import sys
from leangraph_ai import LeanGraphAI, SDKError
if __name__ == '__main__':
    freeze_support()
    with LeanGraphAI(Path(sys.argv[1])) as sdk:
        try:
            sdk.ingest(Path(sys.argv[2]))
        except SDKError as exc:
            assert exc.code == 'model_unavailable', exc.code
            assert sdk.status().workspace_revision == sdk.status().document_count == 0
            print('MISSING_CACHE_REJECTED')
        else:
            raise AssertionError('Unexpected ingestion without local model cache')
''', encoding='utf-8')
        require(runner.run([python, '-I', probe, missing, pdfs[0]], cwd=root, env=env).strip() == 'MISSING_CACHE_REJECTED', 'Missing-cache rejection failed')
        require(not list((missing / 'scratch').glob('worker-*')), 'Missing-cache worker remained')
    runner.report['installations'][name] = {'status': 'passed', 'provenance': installed, 'empty_smoke': True,
                                           'real_iris': real, 'missing_cache': name == 'wheel' and real}
    runner.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transfer-root', type=Path, default=ROOT.parent / 'LeanGraphAI_CONTEXT_TRANSFER')
    parser.add_argument('--allow-network', action='store_true', help='Permit dependency/build downloads only')
    parser.add_argument('--real', action='store_true', help='Use existing MiniLM cache and run missing-cache rejection')
    args = parser.parse_args()
    require(sys.version_info[:2] == (3, 12), 'Use the existing Python 3.12 environment')
    for port in (8000, 8001):
        try:
            connection = socket.create_connection(('127.0.0.1', port), timeout=0.5)
        except OSError:
            continue
        with connection:
            raise RuntimeError(f'Port {port} is listening; stop the development application first.')
    transfer = args.transfer_root.resolve()
    require(not transfer.is_relative_to(ROOT), 'Report root must be outside repository')
    transfer.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='Project13_Distribution_', dir=transfer))
    print('Verification directory:', root, flush=True)
    runner = Runner(root)
    runner.report.update({'python': sys.version, 'allow_network': args.allow_network, 'real_requested': args.real})
    try:
        head = runner.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT).strip()
        before = runner.run(['git', 'status', '--porcelain=v1', '--untracked-files=all'], cwd=ROOT)
        runner.report.update({'head': head, 'git_status_before': before, 'uv': runner.run(['uv', '--version']).strip()})
        # Record the exact package/metadata inputs, including any README edits.
        inputs = [ROOT / 'README.md', ROOT / 'pyproject.toml', ROOT / 'uv.lock', *(ROOT / n for n in project_contract(ROOT)[0].get('license-files', [])), *(ROOT / 'src' / 'leangraph_ai').rglob('*.py')]
        hashes = {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in inputs}
        runner.report['input_hashes'] = hashes
        constraints = root / 'locked-runtime.txt'
        build_constraints = root / 'build-constraints.txt'
        build_constraints.write_text('uv_build==0.13.13\n', encoding='utf-8')
        offline = [] if args.allow_network else ['--offline']
        runner.run(['uv', 'export', '--project', ROOT, '--locked', '--offline', '--no-dev', '--no-emit-project', '--no-hashes', '--format', 'requirements-txt', '--output-file', constraints], cwd=ROOT)
        runner.report['constraints_sha256'] = digest(constraints.read_bytes())
        out = root / 'dist'
        out.mkdir()
        runner.run(['uv', 'build', '--python', sys.executable, '--no-python-downloads', '--build-constraints', build_constraints, *offline, '--out-dir', out], cwd=ROOT)
        wheel = list(out.glob('*.whl')); sdist = list(out.glob('*.tar.gz'))
        require(len(wheel) == len(sdist) == 1, 'Expected one wheel and one sdist')
        artifacts = [(wheel[0], 'wheel'), (sdist[0], 'sdist')]
        for artifact, _ in artifacts:
            runner.report['artifacts'].append(verify_artifact(artifact))
        (root / 'SHA256SUMS.txt').write_text(''.join(f'{a["sha256"]}  dist/{a["name"]}\n' for a in runner.report['artifacts']), encoding='utf-8')
        import shutil
        demo = root / 'sdk_demo.py'
        shutil.copyfile(ROOT / 'examples' / '36_sdk.py', demo)
        pdf_dir = root / 'sample_pdfs'; pdf_dir.mkdir()
        pdfs = [Path(shutil.copyfile(p, pdf_dir / p.name)) for p in sorted((ROOT / 'datasets/project11/transfer_pdfs').glob('*.pdf'))]
        require(len(pdfs) == 3, 'Missing Iris fixtures')
        runner.report['fixture_hashes'] = {p.name: digest(p.read_bytes()) for p in pdfs}
        for (artifact, name), info in zip(artifacts, runner.report['artifacts']):
            verify_install(runner, artifact, info, name, args.allow_network, args.real, demo, pdfs, constraints, build_constraints)
        require(all(digest((out / a['name']).read_bytes()) == a['sha256'] for a in runner.report['artifacts']), 'Distribution artifact changed during verification')
        require(all(digest((ROOT / p).read_bytes()) == h for p, h in hashes.items()), 'Build inputs changed during verification')
        require(runner.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT).strip() == head, 'Git HEAD changed')
        after = runner.run(['git', 'status', '--porcelain=v1', '--untracked-files=all'], cwd=ROOT)
        runner.report['git_status_after'] = after
        require(after == before, 'Git status changed')
        runner.report['status'] = 'passed' if args.real else 'package_only_passed'
        print('Distribution verification:', runner.report['status'], flush=True)
    except BaseException as exc:
        runner.report['status'] = 'failed'
        runner.report['error'] = str(exc)
        raise
    finally:
        runner.save()
        print('Report:', root / 'verification.json', flush=True)


if __name__ == '__main__':
    main()
