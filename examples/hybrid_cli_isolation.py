"""Isolate CLI Chroma handles in a child process; no private Chroma APIs."""
import os
import subprocess
import sys
from tempfile import TemporaryDirectory


def isolate_cli():
    if os.environ.get('LEANGRAPH_HYBRID_CHILD') == '1':
        return
    with TemporaryDirectory(prefix='leangraph-hybrid-cli-') as root:
        env = dict(os.environ, LEANGRAPH_HYBRID_CHILD='1', TEMP=root, TMP=root, TMPDIR=root)
        result = subprocess.run([sys.executable, *sys.argv], env=env, check=False)
    print('CLI-owned temporary directory removed after worker exit.', flush=True)
    raise SystemExit(result.returncode)
