"""Local, bounded SQLite run history and comparable regression reports."""
from contextlib import closing
from pathlib import Path
from hashlib import sha256
import sqlite3
from math import isfinite
from .dataset import canonical, strict_json, integer, sha
from .engine import PASS_OUTCOMES, ROUTES

MAX_RUN_BYTES=32*1024*1024


def _key(report):
    return tuple(report[k] for k in ('schema_version','dataset_fingerprint','corpus_fingerprint','rounds','k','profile'))


def _rows(report):
    return {(r['route'],r['case_id'],r['round']):r for r in report['rows']}


def compare_runs(baseline,current,*,max_pass_rate_drop=0.0,max_median_ratio=None):
    """Same dataset, corpus, rounds, k and row identities only.

    A newly failed previously passing case is a regression even when another
    case improves. Optional latency threshold; timing varies by hardware.
    """
    if _key(baseline)!=_key(current): raise ValueError('Incomparable evaluation identities.')
    if type(max_pass_rate_drop) not in (int,float) or not 0<=max_pass_rate_drop<=1:
        raise ValueError('Invalid pass rate tolerance.')
    if max_median_ratio is not None and (type(max_median_ratio) not in (int,float) or not isfinite(max_median_ratio) or max_median_ratio<1):
        raise ValueError('Invalid latency threshold.')
    a,b=_rows(baseline),_rows(current)
    if len(a)!=len(baseline['rows']) or len(b)!=len(current['rows']) or set(a)!=set(b):
        raise ValueError('Incomparable evaluation coverage.')
    lost=sorted([list(key) for key in a if a[key]['outcome'] in PASS_OUTCOMES and b[key]['outcome'] not in PASS_OUTCOMES])
    gained=sorted([list(key) for key in a if a[key]['outcome'] not in PASS_OUTCOMES and b[key]['outcome'] in PASS_OUTCOMES])
    routes={}; failed=bool(lost)
    for route,old in baseline['summary'].items():
        new=current['summary'][route]
        delta=new['pass_rate']-old['pass_rate']
        ratio=new['median_ms']/old['median_ms'] if old['median_ms']>0 else None
        regression=delta < -max_pass_rate_drop or (max_median_ratio is not None and ratio is not None and ratio>max_median_ratio)
        failed |= regression
        routes[route]={'pass_rate_delta':delta,'median_latency_ratio':ratio,'regression':regression}
    return {'baseline_run_id':baseline['run_id'],'current_run_id':current['run_id'],
            'regression':failed,'newly_failed':lost,'newly_passed':gained,'routes':routes}


class EvaluationHistory:
    """Trusted local report storage. Limits count and logical JSON bytes.

    The SQLite database/WAL may occupy more disk than retained logical bytes.
    No raw question/answer payload is produced by the Evaluator. Callers must
    not add private data to reports. No telemetry export or network.
    """
    def __init__(self,path,*,max_runs=50,max_bytes=64*1024*1024):
        self.path=Path(path); integer(max_runs,1,1000); integer(max_bytes,1024,512*1024*1024)
        self.max_runs=max_runs; self.max_bytes=max_bytes
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS evaluation_runs_v1 (seq INTEGER PRIMARY KEY, run_id TEXT UNIQUE NOT NULL, dataset TEXT NOT NULL, payload TEXT NOT NULL, size INTEGER NOT NULL, checksum TEXT NOT NULL)')

    def _connect(self):
        db=sqlite3.connect(self.path,timeout=15)
        db.execute('PRAGMA busy_timeout=15000')
        return db

    def save(self,report):
        if type(report) is not dict or set(report)!={'schema_version','run_id','created_at','profile','dataset_id','dataset_fingerprint','split','corpus_fingerprint','rounds','k','rows','summary','trace','sampled_rss_bytes'}:
            raise ValueError('Expected evaluator report.')
        if report['schema_version']!=1 or not isinstance(report['run_id'],str) or len(report['run_id'])!=32 or any(c not in '0123456789abcdef' for c in report['run_id']):
            raise ValueError('Invalid report identity.')
        sha(report['dataset_fingerprint']); sha(report['corpus_fingerprint'])
        payload=canonical(report); raw=payload.encode('utf-8'); size=len(raw)
        if size>min(MAX_RUN_BYTES,self.max_bytes): raise ValueError('Report size limit exceeded.')
        checksum=sha256(raw).hexdigest()
        with closing(self._connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            existing=db.execute('SELECT checksum FROM evaluation_runs_v1 WHERE run_id=?',(report['run_id'],)).fetchone()
            if existing:
                if existing[0]!=checksum: raise ValueError('Run ID collision.')
            else:
                db.execute('INSERT INTO evaluation_runs_v1(run_id,dataset,payload,size,checksum) VALUES(?,?,?,?,?)',
                           (report['run_id'],report['dataset_fingerprint'],payload,size,checksum))
            while True:
                count,total=db.execute('SELECT COUNT(*),COALESCE(SUM(size),0) FROM evaluation_runs_v1').fetchone()
                if count<=self.max_runs and total<=self.max_bytes: break
                db.execute('DELETE FROM evaluation_runs_v1 WHERE seq=(SELECT MIN(seq) FROM evaluation_runs_v1)')
        return report['run_id']

    def get(self,run_id):
        with closing(self._connect()) as db:
            row=db.execute('SELECT payload,size,checksum FROM evaluation_runs_v1 WHERE run_id=?',(run_id,)).fetchone()
        if row is None: return None
        payload,size,checksum=row; raw=payload.encode('utf-8')
        if len(raw)!=size or size>MAX_RUN_BYTES or sha256(raw).hexdigest()!=checksum:
            raise ValueError('Stored report integrity failure.')
        return strict_json(payload)

    def list(self,*,limit=50,dataset_fingerprint=None):
        integer(limit,1,1000)
        with closing(self._connect()) as db:
            if dataset_fingerprint is None:
                rows=db.execute('SELECT run_id FROM evaluation_runs_v1 ORDER BY seq DESC LIMIT ?',(limit,)).fetchall()
            else:
                sha(dataset_fingerprint)
                rows=db.execute('SELECT run_id FROM evaluation_runs_v1 WHERE dataset=? ORDER BY seq DESC LIMIT ?', (dataset_fingerprint,limit)).fetchall()
        return tuple(r[0] for r in rows)
