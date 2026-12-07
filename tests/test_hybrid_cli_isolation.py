"""Verify subprocess ownership and exit propagation without Chroma."""
import os
from pathlib import Path
import subprocess
import sys


def test_cleanup_and_exit(tmp_path):
    helper=Path(__file__).resolve().parents[1]/'examples/hybrid_cli_isolation.py'
    script=tmp_path/'probe.py'
    script.write_text(f'''from runpy import run_path
run_path({str(helper)!r})['isolate_cli']()
import os
from pathlib import Path
root=Path(os.environ['TEMP'])
(root/'probe.txt').write_text('test')
print('ROOT='+str(root), flush=True)
raise SystemExit(7)
''',encoding='utf-8')
    env=dict(os.environ)
    env.pop('LEANGRAPH_HYBRID_CHILD',None)
    r=subprocess.run([sys.executable,str(script)],env=env,capture_output=True,text=True,timeout=30)
    assert r.returncode==7,r.stderr
    root=Path(next(line[5:] for line in r.stdout.splitlines() if line.startswith('ROOT=')))
    assert not root.exists()
    assert 'removed after worker exit' in r.stdout
