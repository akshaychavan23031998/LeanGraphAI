"""Single-writer local application workspace and spawned-worker supervisor."""
from contextlib import closing
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from time import time
from uuid import uuid4

from .worker import worker_main
from .errors import AppError, WorkspaceBusyError

MAX_FILE = 25 * 1024**2
MAX_TOTAL = 250 * 1024**2
MAX_DOCS = 20
MAX_MODELS = 16
MAX_EVENTS = 500
SAFE_ID = re.compile(r'[a-f0-9]{32}\Z')
SAFE_HASH = re.compile(r'[a-f0-9]{64}\Z')
SAFE_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_. -]{0,119}\.pdf\Z', re.I)


def validate_workspace_path(root):
    """Reject symlink/junction redirection in the original workspace path.

    This protects the trusted local workspace boundary, but cannot eliminate
    filesystem races or establish ownership/integrity of existing contents.
    """
    path = Path(root)
    if not path.is_absolute():
        path = Path.cwd() / path
    path = Path(os.path.abspath(path))
    current = path
    while current != current.parent:
        if current.is_symlink() or getattr(current, 'is_junction', lambda: False)():
            raise AppError('Workspace path may not be a symbolic link or junction.')
        current = current.parent
    return path.resolve()


def validate_filename(name):
    if (not isinstance(name, str) or not SAFE_NAME.fullmatch(name) or '..' in name
            or name.split('.')[0].rstrip(' ').upper() in {'CON','PRN','AUX','NUL', *[f'COM{i}' for i in range(1,10)], *[f'LPT{i}' for i in range(1,10)]}):
        raise AppError('Use a plain PDF filename (ASCII letters, digits, spaces, underscores, hyphens).')
    return name


class WorkspaceLock:
    """OS-owned advisory lock: prevents two application servers sharing a workspace."""
    def __init__(self, path):
        self.file = path.open('a+b')
        try:
            self.file.seek(0, 2)
            if self.file.tell() == 0:
                self.file.write(b'0'); self.file.flush()
            self.file.seek(0)
            import os
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.file.close()
            raise WorkspaceBusyError('Workspace already in use; run only one server.') from exc

    def close(self):
        self.file.close()


class Worker:
    def __init__(self, scratch, entries, *, evaluation=None, timeout=300):
        self.scratch = Path(tempfile.mkdtemp(prefix='worker-', dir=scratch))
        self.process = None
        self.connection = None
        self.timeout = timeout
        try:
            context = mp.get_context('spawn')
            self.connection, child = context.Pipe()
            try:
                self.process = context.Process(target=worker_main, args=(child, str(self.scratch), entries, evaluation), daemon=True)
                self.process.start()
            finally:
                child.close()
            self.initial = self.receive(timeout)
        except BaseException:
            self.close()
            raise

    @property
    def alive(self):
        return self.process is not None and self.process.pid is not None and self.process.is_alive()

    def receive(self, timeout):
        try:
            if not self.connection.poll(timeout):
                raise AppError('AI operation timed out. Worker will be reset; retry if needed.', 504)
            status, result = self.connection.recv()
        except (EOFError, OSError) as exc:
            raise AppError('AI worker exited unexpectedly. Check local model cache and available RAM.', 503) from exc
        if status != 'ok':
            # Only exception class crosses boundary; no local paths, document text or secrets.
            hints = {'DocumentProcessingError': 'PDF could not be processed (encrypted, scanned, invalid or too large).',
                     'ResourceLimitError': 'Insufficient free memory. Close other applications and retry.',
                     'EmbeddingError': 'Local MiniLM embedding model unavailable or invalid.',
                     'ModelNotFoundError': 'No enabled or installed model matches the requested role.',
                     'ModelProviderError': 'Local Ollama unavailable or generation failed.',
                     'ToolError': 'Tool request rejected by the engine.',
                     'AgentError': 'Agent task rejected by the engine.',
                     'ValueError': 'Input or corpus integrity validation failed.',
                     'EvaluationResourcesError': 'Repository evaluation resources are unavailable in this installation.',
                     'ModuleNotFoundError': 'A required Python dependency is missing.'}
            raise AppError(hints.get(result, 'AI engine operation failed.') + f' ({result})', 422)
        return result

    def call(self, op, data):
        try:
            if not self.alive:
                raise AppError('AI worker unavailable.', 503)
            self.connection.send((op, data))
            return self.receive(self.timeout)
        except (BrokenPipeError, EOFError, OSError) as exc:
            raise AppError('AI worker connection lost.', 503) from exc

    def close(self):
        if self.alive:
            try:
                self.connection.send(('stop', {}))
            except (OSError, EOFError):
                pass
            self.process.join(2)
            if self.process.is_alive():
                self.process.terminate(); self.process.join(5)
            if self.process.is_alive():
                self.process.kill(); self.process.join(5)
        if self.alive:
            raise RuntimeError('Cannot safely stop worker; restart server.')
        if self.connection is not None:
            self.connection.close(); self.connection = None
        if self.process is not None:
            self.process.close(); self.process = None
        # Chroma must be closed in the child before deletion. Cleanup can still fail due to OS locks.
        shutil.rmtree(self.scratch, ignore_errors=True)


class Workspace:
    """The SQLite manifest is authoritative; derived indexes are disposable.

    Mutations stop the old worker, build a candidate, then commit one manifest
    transaction. Failed builds leave old manifest/files unchanged. Queries are
    admitted one at a time by the HTTP layer or RuntimeSession.
    Raw Workspace calls are internal. Restart rebuilds from the manifest.
    """
    def __init__(self, root, *, worker_factory=Worker):
        self.root = validate_workspace_path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = WorkspaceLock(self.root/'app.lock')
        self.worker = None
        self._evaluation_worker = None
        self._closed = False
        self.worker_factory = worker_factory
        try:
            self.blobs = self.root/'uploads'; self.blobs.mkdir(exist_ok=True)
            self.scratch = self.root/'scratch'; self.scratch.mkdir(exist_ok=True)
            self.evaluation = self.root/'evaluation'; self.evaluation.mkdir(exist_ok=True)
            self.database = self.root/'app.sqlite3'
            with closing(self.connect()) as db, db:
                db.execute('CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL, documents TEXT NOT NULL, models TEXT NOT NULL)')
                db.execute('INSERT OR IGNORE INTO manifest VALUES(1,0,?,?)', ('[]','[]'))
                db.execute('CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, created REAL NOT NULL, operation TEXT NOT NULL, status TEXT NOT NULL, elapsed_ms REAL NOT NULL, metrics TEXT NOT NULL)')
                db.execute('CREATE TABLE IF NOT EXISTS chat_history (seq INTEGER PRIMARY KEY AUTOINCREMENT, created REAL NOT NULL, payload TEXT NOT NULL)')
            # Clean only our own abandoned worker dirs and unreferenced upload dirs.
            for path in self.scratch.glob('worker-*'):
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path, ignore_errors=True)
            self.cleanup_blobs()
        except BaseException:
            self.lock.close()
            raise

    def connect(self):
        db = sqlite3.connect(self.database, timeout=10)
        db.execute('PRAGMA synchronous=FULL')
        return db

    def state(self):
        with closing(self.connect()) as db:
            revision, documents, models = db.execute('SELECT revision, documents, models FROM manifest WHERE id=1').fetchone()
        return revision, json.loads(documents), json.loads(models)

    def legacy_vector_storage(self):
        """Return legacy Chroma markers without opening or interpreting them."""
        vector_root = self.root / 'vectors'
        markers = tuple(path for path in (
            vector_root / 'chroma.sqlite3',
            vector_root / 'chroma-collections.parquet',
        ) if path.exists())
        return markers

    def entries(self, docs):
        entries = []
        for d in docs:
            path = self.blob_path(d)
            if not path.is_file() or path.stat().st_size != d['size'] or sha256(path.read_bytes()).hexdigest() != d['sha256']:
                raise AppError('Stored PDF failed integrity verification. Restore the original file before continuing.', 409)
            entries.append(d | {'path': str(path)})
        return entries

    def blob_path(self, doc):
        name = validate_filename(doc['filename'])
        if not SAFE_HASH.fullmatch(doc['sha256']):
            raise AppError('Invalid source hash.', 409)
        return self.blobs/doc['sha256']/name

    def cleanup_blobs(self):
        _, docs, _ = self.state()
        live = {d['sha256']: d['filename'] for d in docs}
        for path in self.blobs.iterdir():
            if path.is_dir() and not path.is_symlink() and SAFE_HASH.fullmatch(path.name):
                if path.name not in live:
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    for child in path.iterdir():
                        if child.name != live[path.name] and child.is_file() and not child.is_symlink():
                            try:
                                child.unlink()
                            except OSError:
                                pass

    def stop_worker(self):
        # A dedicated evaluator is not a dispatchable corpus worker. Retain
        # its handle on close failure so no other worker or owner can proceed.
        if self._evaluation_worker is not None:
            self._evaluation_worker.close()
            self._evaluation_worker = None
        if self.worker is not None:
            self.worker.close(); self.worker = None

    def start_worker(self, docs):
        # Guard bounded disk use if Windows/antivirus prevented cleanup.
        if len(list(self.scratch.glob('worker-*'))) >= 4:
            raise AppError('Scratch cleanup blocked. Stop application and remove abandoned workspace scratch directories.', 503)
        self.worker = self.worker_factory(self.scratch, self.entries(docs))
        return self.worker.initial

    def ensure(self):
        if self.legacy_vector_storage() and not self.state()[1]:
            raise AppError(
                'Legacy Chroma storage detected. It was not opened or overwritten. '
                'Verified original source documents are required for safe reindexing.',
                409,
            )
        if self._evaluation_worker is not None:
            self.stop_worker()
        if self.worker is None or not self.worker.alive:
            self.stop_worker()
            docs = self.state()[1]
            overview = self.start_worker(docs)
            metadata = {d['id']: d for d in overview['documents']}
            if any(metadata.get(d['id'], {}).get('engine_document_id') != d['engine_document_id'] or metadata.get(d['id'], {}).get('chunks') != d['chunks'] or metadata.get(d['id'], {}).get('pages') != d['pages'] for d in docs):
                self.stop_worker()
                raise AppError('Derived corpus identity changed. Use Rebuild indexes to publish a new revision.', 409)
        return self.worker

    def call(self, op, data=None):
        worker = self.ensure()
        try:
            return worker.call(op, data or {})
        except AppError as exc:
            if exc.status >= 500 or not worker.alive:
                self.stop_worker()
            raise

    def publish(self, docs):
        revision, _, _ = self.state()
        self.stop_worker()
        try:
            overview = self.start_worker(docs) if docs else {'documents': []}
            metadata = {d['id']: d for d in overview['documents']}
            if set(metadata) != {d['id'] for d in docs}:
                raise AppError('Worker did not index all documents.', 409)
            for doc in docs:
                m = metadata[doc['id']]
                if m['sha256'] != doc['sha256'] or m['filename'] != doc['filename']:
                    raise AppError('Worker source mismatch.', 409)
                doc.update({k: m[k] for k in ('pages','chunks','engine_document_id')})
            with closing(self.connect()) as db, db:
                cursor = db.execute('UPDATE manifest SET revision=?, documents=? WHERE id=1 AND revision=?',
                                    (revision+1, json.dumps(docs), revision))
                if cursor.rowcount != 1:
                    raise AppError('Workspace revision changed.', 409)
        except BaseException:
            self.stop_worker()
            # No stale graph/vector response; next query lazily rebuilds the old published snapshot.
            self.cleanup_blobs()
            raise
        self.cleanup_blobs()
        return {'revision': revision+1, 'documents': docs}

    def upload(self, name, content, replace_id=None):
        name = validate_filename(name)
        if not content or len(content)>MAX_FILE or not content.startswith(b'%PDF-'):
            raise AppError('Expected a PDF no larger than 25 MiB.', 413 if len(content)>MAX_FILE else 422)
        digest = sha256(content).hexdigest()
        _, docs, _ = self.state()
        target = next((d for d in docs if d['id']==replace_id), None)
        if replace_id and target is None:
            raise AppError('Document not found.', 404)
        others = [d for d in docs if d['id'] != replace_id]
        if target and target['sha256']==digest and target['filename']==name:
            return {'revision': self.state()[0], 'documents': docs}
        if any(d['sha256']==digest or d['filename'].casefold()==name.casefold() for d in others):
            raise AppError('Duplicate PDF content or filename. Use replace for an existing document.', 409)
        if len(others)+1 > MAX_DOCS or sum(d['size'] for d in others)+len(content)>MAX_TOTAL:
            raise AppError('Workspace capacity exceeded (20 PDFs or 250 MiB).', 413)
        doc = {'id': replace_id or uuid4().hex, 'filename': name, 'sha256': digest, 'size': len(content),
               'version': target['version']+1 if target else 1, 'updated_at': time()}
        path = self.blob_path(doc)
        try:
            path.parent.mkdir(exist_ok=True)
            if path.exists():
                if path.read_bytes() != content:
                    raise AppError('Stored source collision.', 409)
            else:
                # Content-addressed path not referenced until publication. No overwrite of active file.
                with path.open('xb') as f:
                    f.write(content); f.flush()
                    import os
                    os.fsync(f.fileno())
            return self.publish(others+[doc])
        except BaseException:
            self.cleanup_blobs()
            raise

    def upload_many(self, files):
        if not 1 <= len(files) <= MAX_DOCS or sum(len(raw) for _, raw in files)>MAX_FILE:
            raise AppError('Batch limit is 20 files and 25 MiB combined.', 413)
        _, docs, _ = self.state()
        prepared = []
        hashes = {d['sha256'] for d in docs}
        names = {d['filename'].casefold() for d in docs}
        for name, content in files:
            name = validate_filename(name)
            if not content.startswith(b'%PDF-'):
                raise AppError('All batch entries must be PDF files.', 422)
            digest = sha256(content).hexdigest()
            if digest in hashes or name.casefold() in names:
                raise AppError('Duplicate PDF content or filename. Batch was not published.', 409)
            hashes.add(digest); names.add(name.casefold())
            doc = {'id': uuid4().hex, 'filename': name, 'sha256': digest, 'size': len(content), 'version': 1, 'updated_at': time()}
            prepared.append((doc, content))
        if len(docs)+len(prepared)>MAX_DOCS or sum(d['size'] for d in docs)+sum(len(c) for _,c in prepared)>MAX_TOTAL:
            raise AppError('Workspace capacity exceeded.', 413)
        try:
            for doc, content in prepared:
                path = self.blob_path(doc); path.parent.mkdir(exist_ok=True)
                if path.exists():
                    if path.read_bytes()!=content:
                        raise AppError('Stored source collision.',409)
                else:
                    import os
                    with path.open('xb') as f:
                        f.write(content); f.flush(); os.fsync(f.fileno())
            return self.publish(docs+[d for d,_ in prepared])
        except BaseException:
            self.cleanup_blobs()
            raise

    def remove(self, doc_id):
        _, docs, _ = self.state()
        remaining = [d for d in docs if d['id']!=doc_id]
        if len(remaining)==len(docs):
            raise AppError('Document not found.', 404)
        return self.publish(remaining)

    def source(self, doc_id, digest):
        # Content hash prevents an old citation from opening a newly replaced document.
        doc = next((d for d in self.state()[1] if d['engine_document_id']==doc_id and d['sha256']==digest), None)
        if doc is None:
            raise AppError('Source is not part of the current corpus.', 404)
        self.entries([doc])
        return self.blob_path(doc), doc

    def models(self, row=None, remove=None):
        _, _, models = self.state()
        if row is None and remove is None:
            return models
        if remove is not None:
            models = [m for m in models if m['name']!=remove]
        else:
            models = [m for m in models if m['name']!=row['name']]+[row]
        if len(models)>MAX_MODELS:
            raise AppError('Model registry capacity exceeded.')
        with closing(self.connect()) as db, db:
            db.execute('UPDATE manifest SET models=? WHERE id=1', (json.dumps(models),))
        return models

    def run_evaluation(self, suite):
        _, docs, _ = self.state()
        self.stop_worker()  # do not keep two heavyweight engine processes alive
        entries = self.entries(docs) if suite != 'transfer' else []
        self._evaluation_worker = self.worker_factory(self.scratch, [], evaluation={'suite': suite, 'source_root': str(self.blobs), 'entries': entries, 'output': str(self.evaluation)}, timeout=300)
        try:
            result = self._evaluation_worker.initial
        finally:
            self.stop_worker()
        live = set(self.reports())
        for path in (self.evaluation/'reports').glob('*'):
            run_id = path.stem.removesuffix('_comparison')
            if SAFE_ID.fullmatch(run_id) and run_id not in live and path.suffix in ('.json','.md'):
                try:
                    path.unlink()
                except OSError:
                    pass
        return result

    def reports(self):
        # Reports are produced only by our local evaluator. Bound files/read sizes.
        database = self.evaluation/'history.sqlite3'
        if not database.is_file():
            return []
        with closing(sqlite3.connect(database)) as db:
            return [r[0] for r in db.execute('SELECT run_id FROM evaluation_runs_v1 ORDER BY seq DESC LIMIT 50')]

    def report(self, run_id):
        if not SAFE_ID.fullmatch(run_id):
            raise AppError('Invalid report ID.', 404)
        path = self.evaluation/'reports'/f'{run_id}.json'
        if not path.is_file() or path.stat().st_size > 16*1024**2:
            raise AppError('Report not found or exceeds response limit.', 404)
        if run_id not in self.reports():
            raise AppError('Report no longer retained.',404)
        with closing(sqlite3.connect(self.evaluation/'history.sqlite3')) as db:
            row = db.execute('SELECT payload,size,checksum FROM evaluation_runs_v1 WHERE run_id=?',(run_id,)).fetchone()
        if row is None or len(row[0].encode('utf-8'))!=row[1] or sha256(row[0].encode('utf-8')).hexdigest()!=row[2]:
            raise AppError('Evaluation history integrity failure.',409)
        data = json.loads(row[0])
        comparison = path.with_name(f'{run_id}_comparison.json')
        if comparison.is_file() and comparison.stat().st_size <= 2*1024**2:
            data['comparison'] = json.loads(comparison.read_text(encoding='utf-8'))
        return data

    def log(self, operation, status, elapsed, metrics):
        allowed = ('embedding_calls','vector_queries','graph_searches','literal_scan_chunks','llm_calls','tokens','tool_calls','replans','worker_rss_bytes')
        safe = {k: metrics[k] for k in allowed if type(metrics.get(k)) is int and 0<=metrics[k]<=10**12}
        with closing(self.connect()) as db, db:
            db.execute('INSERT INTO events(created,operation,status,elapsed_ms,metrics) VALUES(?,?,?,?,?)',
                       (time(), operation, status, elapsed, json.dumps(safe)))
            db.execute('DELETE FROM events WHERE seq NOT IN (SELECT seq FROM events ORDER BY seq DESC LIMIT ?)', (MAX_EVENTS,))

    def events(self):
        with closing(self.connect()) as db:
            return [{'id': r[0], 'created': r[1], 'operation': r[2], 'status': r[3], 'elapsed_ms': r[4], 'metrics': json.loads(r[5])}
                    for r in db.execute('SELECT seq,created,operation,status,elapsed_ms,metrics FROM events ORDER BY seq DESC LIMIT ?', (MAX_EVENTS,))]

    def save_chat(self, result):
        # Explicit opt-in only. Keep source provenance but omit telemetry traces.
        payload = json.dumps({k:v for k,v in result.items() if k not in ('trace', 'inference_events', 'inference_events_dropped')}, ensure_ascii=True, allow_nan=False)
        if len(payload)>1024*1024:
            return False
        with closing(self.connect()) as db, db:
            db.execute('INSERT INTO chat_history(created,payload) VALUES(?,?)', (time(),payload))
            db.execute('DELETE FROM chat_history WHERE seq NOT IN (SELECT seq FROM chat_history ORDER BY seq DESC LIMIT 30)')
        return True

    def chat_history(self):
        with closing(self.connect()) as db:
            return [json.loads(r[0]) for r in db.execute('SELECT payload FROM chat_history ORDER BY seq')]

    def clear_chat(self):
        with closing(self.connect()) as db, db:
            db.execute('DELETE FROM chat_history')
        return {'cleared':True}

    def close(self):
        if self._closed:
            return
        # Fail closed: do not release ownership if the child cannot be stopped.
        self.stop_worker()
        self.lock.close()
        self._closed = True
