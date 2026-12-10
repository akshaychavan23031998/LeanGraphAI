"""Local synchronous Python SDK over the package-owned RuntimeSession.

No server, alternate indexing engine, raw IPC, user-supplied handlers or model
provider is exposed here. One instance owns one workspace; all operations use
its single admission lock. Use a main guard in scripts on Windows.
"""
from collections.abc import Callable
from functools import wraps
from hashlib import sha256
import json
from inspect import signature
from math import isfinite
import os
from pathlib import Path
from stat import S_ISREG
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from leangraph_ai.runtime import contracts, resources
from leangraph_ai.runtime.session import RuntimeSession
from leangraph_ai.runtime.workspace import MAX_DOCS, MAX_FILE, SAFE_HASH, SAFE_ID, validate_filename, validate_workspace_path

from . import schemas as s
from .errors import (
    SDKError, SDKValidationError, SDKResourceLimitError, SDKNotFoundError,
    SDKRevisionConflictError, SDKConflictError, SDKOperationError, translate_error,
)

T = TypeVar('T', bound=s.ResultModel)
MAX_TOOL_INPUT = 8192  # existing ToolSession default


def _boundary(func):
    """Sanitize errors at every public operation (including initialization)."""
    sig = signature(func)

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            sig.bind(*args, **kwargs)
        except TypeError:
            raise SDKValidationError() from None
        try:
            return func(*args, **kwargs)
        except SDKError:
            raise
        except Exception as exc:
            error = translate_error(exc)
        # Raise outside except: no raw chained exceptions or paths in public tracebacks.
        raise error from None
    return wrapper


def _validate(contract: type[BaseModel], data: dict) -> dict:
    try:
        return contract.model_validate(data).model_dump()
    except (ValidationError, TypeError, ValueError):
        pass
    raise SDKValidationError()


def _result(model: type[T], raw) -> T:
    # Worker payloads may contain tuples. Normalize exactly as the HTTP JSON
    # response does, retaining additive diagnostics, not inventing evidence.
    try:
        return model.model_validate_json(json.dumps(raw, ensure_ascii=True, allow_nan=False))
    except (ValidationError, TypeError, ValueError, OverflowError, RecursionError):
        pass
    raise SDKOperationError()


def _many(model: type[T], rows) -> list[T]:
    if not isinstance(rows, list):
        raise SDKOperationError()
    return [_result(model, row) for row in rows]


def _integer(value, minimum, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise SDKValidationError()
    return value


def _identifier(value, pattern=None):
    if type(value) is not str or not 1 <= len(value) <= 128 or not value.strip():
        raise SDKValidationError()
    if pattern is not None and pattern.fullmatch(value) is None:
        raise SDKValidationError()
    return value


def _workspace_path(root):
    if not isinstance(root, (str, Path)) or (isinstance(root, str) and not root.strip()):
        raise SDKValidationError()
    try:
        path = validate_workspace_path(root)
    except Exception:
        raise SDKValidationError() from None
    if path.exists():
        if not path.is_dir():
            raise SDKValidationError()
        # Never accidentally adopt a repository, home directory, or arbitrary
        # nonempty directory as a workspace. Explicitly reuse known workspaces.
        if next(path.iterdir(), None) is not None:
            if not (path / 'app.sqlite3').is_file() or not (path / 'app.lock').is_file():
                raise SDKValidationError()
            if not all((path / name).is_dir() for name in ('uploads', 'scratch', 'evaluation')):
                raise SDKValidationError()
        # Prevent accidental traversal of a redirected managed directory.
        for name in ('app.sqlite3', 'app.lock', 'uploads', 'scratch', 'evaluation'):
            child = path / name
            if child.is_symlink() or child.resolve() != child:
                raise SDKValidationError()
    return path


def _document(source, filename=None, *, limit=MAX_FILE):
    """Read at most the allowed bytes; do not accept file-like streams or URLs."""
    if isinstance(source, s.DocumentInput):
        if filename is not None:
            raise SDKValidationError()
        filename, source = source.filename, source.source
    if type(source) is bytes:
        name = validate_filename(filename)
        if len(source) > limit:
            raise SDKResourceLimitError()
        raw = source
    elif isinstance(source, (str, Path)) and (not isinstance(source, str) or source.strip()):
        path = Path(source)
        name = validate_filename(path.name if filename is None else filename)
        if not path.is_file():
            raise SDKNotFoundError()
        if path.stat().st_size > limit:
            raise SDKResourceLimitError()
        with path.open('rb') as file:
            info = os.fstat(file.fileno())
            if not S_ISREG(info.st_mode):
                raise SDKValidationError()
            if info.st_size > limit:
                raise SDKResourceLimitError()
            raw = file.read(limit + 1)
        if len(raw) > limit:
            raise SDKResourceLimitError()
    else:
        raise SDKValidationError()
    if not raw.startswith(b'%PDF-'):
        raise SDKValidationError()
    return name, raw


def _tool_payload(name, arguments):
    # The existing built-in tool registry accepts only scalar parameters.
    # Reject Python objects, non-string keys, cycles, and non-finite values
    # before serialization/IPC. Worker validation still enforces each schema.
    if type(arguments) is not dict or len(arguments) > 16:
        raise SDKValidationError()
    for key, value in arguments.items():
        if type(key) is not str or len(key) > 64 or type(value) not in (str, int, float, bool):
            raise SDKValidationError()
        if type(value) is str and len(value) > MAX_TOOL_INPUT:
            raise SDKResourceLimitError()
        if type(value) is int and abs(value) > 10**15:
            raise SDKValidationError()
        if type(value) is float and not isfinite(value):
            raise SDKValidationError()
    payload = _validate(contracts.ToolInput, {'name': name, 'arguments': arguments})
    if len(json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(',', ':')).encode('utf-8')) > MAX_TOOL_INPUT:
        raise SDKResourceLimitError()
    return payload


class LeanGraphAI:
    """Own a local document workspace with typed, synchronous SDK operations.

    Construction acquires ownership and initializes the manifest, but does not
    load models or start an AI worker. Only explicit operations start a worker.
    An open workspace cannot be independently opened by a web app or other SDK.
    Use ``with`` or ``close()``; use a main guard when spawning from a script.
    """

    @_boundary
    def __init__(self, workspace: str | Path, *, config: s.SDKConfig | None = None):
        if config is not None and not isinstance(config, s.SDKConfig):
            raise SDKValidationError()
        try:
            self._config = s.SDKConfig.model_validate(config.model_dump(warnings=False) if config is not None else {})
        except (ValidationError, TypeError, ValueError):
            raise SDKValidationError() from None
        self._session = RuntimeSession(_workspace_path(workspace))

    @property
    def config(self) -> s.SDKConfig:
        return self._config

    @_boundary
    def __enter__(self) -> 'LeanGraphAI':
        self._session.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @_boundary
    def close(self) -> None:
        """Idempotent; if shutdown fails, ownership is retained and close may be retried."""
        self._session.close()

    def _run(self, operation: Callable):
        with self._session.operation() as workspace:
            return operation(workspace)

    @staticmethod
    def _revision(workspace, expected):
        current = workspace.state()[0]
        if expected is not None and _integer(expected, 0) != current:
            raise SDKRevisionConflictError()
        return current

    def _snapshot(self, workspace, op, data, revision=None):
        current = self._revision(workspace, revision)
        result = workspace.call(op, data)
        if workspace.state()[0] != current:
            raise SDKRevisionConflictError()
        if result is None:
            raise SDKNotFoundError()
        if not isinstance(result, dict):
            raise SDKOperationError()
        return result | {'workspace_revision': current}

    @_boundary
    def status(self) -> s.StatusResult:
        """Manifest-only status; does not start the worker."""
        def read(w):
            revision, docs, models = w.state()
            return _result(s.StatusResult, {
                'workspace_revision': revision, 'document_count': len(docs),
                'model_count': len(models), 'worker_running': bool(w.worker and w.worker.alive),
                'local_only': True, 'generation_default': False, 'history_default': False,
            })
        return self._run(read)

    @_boundary
    def list_documents(self) -> list[s.DocumentInfo]:
        return self._run(lambda w: _many(s.DocumentInfo, w.state()[1]))

    @_boundary
    def document_snapshot(self) -> s.DocumentResult:
        def read(w):
            revision, docs, _ = w.state()
            return _result(s.DocumentResult, {'revision': revision, 'documents': docs})
        return self._run(read)

    @_boundary
    def add_document(self, source: str | Path | bytes | s.DocumentInput, *, filename: str | None = None) -> s.DocumentResult:
        def ingest(w):
            name, raw = _document(source, filename)
            return _result(s.DocumentResult, w.upload(name, raw))
        return self._run(ingest)

    ingest = add_document

    @_boundary
    def add_documents(self, documents: list[str | Path | s.DocumentInput] | tuple[str | Path | s.DocumentInput, ...]) -> s.DocumentResult:
        """Atomic batch, at most 20 PDFs and 25 MiB combined."""
        if type(documents) not in (list, tuple):
            raise SDKValidationError()
        if not 1 <= len(documents) <= MAX_DOCS:
            raise SDKResourceLimitError()
        def ingest(w):
            entries = []
            remaining = MAX_FILE
            for source in documents:
                name, raw = _document(source, limit=remaining)
                remaining -= len(raw)
                entries.append((name, raw))
            return _result(s.DocumentResult, w.upload_many(entries))
        return self._run(ingest)

    ingest_many = add_documents

    @_boundary
    def replace_document(self, document_id: str, source: str | Path | bytes | s.DocumentInput, *, filename: str | None = None) -> s.DocumentResult:
        doc_id = _identifier(document_id, SAFE_ID)
        def replace(w):
            name, raw = _document(source, filename)
            return _result(s.DocumentResult, w.upload(name, raw, replace_id=doc_id))
        return self._run(replace)

    @_boundary
    def remove_document(self, document_id: str) -> s.DocumentResult:
        doc_id = _identifier(document_id, SAFE_ID)
        return self._run(lambda w: _result(s.DocumentResult, w.remove(doc_id)))

    @_boundary
    def rebuild(self) -> s.DocumentResult:
        return self._run(lambda w: _result(s.DocumentResult, w.publish(w.state()[1])))

    @_boundary
    def read_source(self, document_id: str, content_hash: str) -> bytes:
        """Return bounded, verified original PDF bytes for an active citation.

        document_id is the engine document ID from Citation, not manifest id.
        A stale citation after replacement/removal fails instead of opening a
        different file. This is an explicit source read, not a storage path.
        """
        doc_id = _identifier(document_id, SAFE_HASH)
        digest = _identifier(content_hash, SAFE_HASH)
        def read(w):
            path, doc = w.source(doc_id, digest)
            _, raw = _document(path)
            if len(raw) != doc['size'] or sha256(raw).hexdigest() != digest:
                raise SDKConflictError()
            return raw
        return self._run(read)

    @_boundary
    def ask(self, question: str, *, mode: s.Mode | None = None, allow_generation: bool = False, save_history: bool = False) -> s.AnswerResult:
        """Use the exact shared HTTP ask contract; unresolved is a normal result."""
        payload = _validate(contracts.Question, {
            'question': question, 'mode': self.config.default_mode if mode is None else mode,
            'allow_generation': allow_generation, 'save_history': save_history,
        })
        return _result(s.AnswerResult, self._session.ask(payload))

    @_boundary
    def chat_history(self) -> list[s.AnswerResult]:
        """Explicit read of opt-in saved answers; may contain private source text."""
        return self._run(lambda w: _many(s.AnswerResult, w.chat_history()))

    @_boundary
    def clear_history(self) -> bool:
        """Explicitly delete saved chat in this workspace (not source documents)."""
        return self._run(lambda w: w.clear_chat()['cleared'])

    @_boundary
    def search(self, query: str, *, mode: s.Mode | None = None, revision: int | None = None,
               top_k: int | None = None, min_similarity: float | None = None) -> s.SearchResult:
        """Reuse Inspector's deterministic answer and separate vector diagnostics.

        This is not a new retrieval algorithm or generation call. The nested
        retrieval is None for an empty corpus. top_k is diagnostic search only.
        """
        def retrieve(w):
            current = self._revision(w, revision)
            payload = _validate(contracts.InspectQuery, {
                'question': query, 'mode': self.config.default_mode if mode is None else mode,
                'revision': current, 'top_k': self.config.search_top_k if top_k is None else top_k,
                'min_similarity': self.config.search_min_similarity if min_similarity is None else min_similarity,
            })
            payload.pop('revision')
            return _result(s.SearchResult, self._snapshot(w, 'inspector_retrieve', payload, current))
        return self._run(retrieve)

    @_boundary
    def graph(self, *, revision: int | None = None) -> s.GraphResult:
        return self._run(lambda w: _result(s.GraphResult, self._snapshot(w, 'graph', {}, revision)))

    @_boundary
    def graph_stats(self) -> s.GraphStats:
        def read(w):
            current, docs, _ = w.state()
            data = w.call('overview') if docs else {k: 0 for k in ('node_count', 'edge_count', 'evidence_count', 'chunk_count')}
            if w.state()[0] != current:
                raise SDKRevisionConflictError()
            return _result(s.GraphStats, {k: data[k] for k in ('node_count', 'edge_count', 'evidence_count', 'chunk_count')} | {'workspace_revision': current})
        return self._run(read)

    @_boundary
    def graph_item(self, kind: str, entity_id: str, *, revision: int | None = None) -> s.GraphNode | s.GraphEdge:
        if kind not in ('node', 'edge'):
            raise SDKValidationError()
        payload = {'kind': kind, 'id': _identifier(entity_id)}
        model = s.GraphNode if kind == 'node' else s.GraphEdge
        return self._run(lambda w: _result(model, self._snapshot(w, 'graph_item', payload, revision)))

    @_boundary
    def traverse(self, start_id: str, target_id: str, *, direction: str = 'outgoing', max_hops: int = 4,
                 revision: int | None = None) -> s.TraverseResult:
        payload = _validate(contracts.Traverse, dict(start_id=start_id, target_id=target_id, direction=direction, max_hops=max_hops))
        return self._run(lambda w: _result(s.TraverseResult, self._snapshot(w, 'traverse', payload, revision)))

    @_boundary
    def inspect_overview(self, *, revision: int | None = None) -> s.InspectorOverview:
        def read(w):
            data = self._snapshot(w, 'inspector_overview', {}, revision)
            manifest = {d['id']: d for d in w.state()[1]}
            data['documents'] = [manifest[d['id']] | d for d in data['documents']]
            return _result(s.InspectorOverview, data)
        return self._run(read)

    @_boundary
    def inspect_page(self, document_id: str, page: int, *, revision: int | None = None, offset: int = 0, limit: int = 16000) -> s.SourcePage:
        data = {'id': _identifier(document_id, SAFE_ID), 'page': _integer(page, 1),
                'offset': _integer(offset, 0, 2000000), 'limit': _integer(limit, 1, 32000)}
        return self._run(lambda w: _result(s.SourcePage, self._snapshot(w, 'inspector_pages', data, revision)))

    @_boundary
    def inspect_chunks(self, document_id: str, *, revision: int | None = None, offset: int = 0, limit: int = 10) -> s.InspectorPage:
        data = {'id': _identifier(document_id, SAFE_ID), 'offset': _integer(offset, 0, 10000), 'limit': _integer(limit, 1, 20)}
        return self._run(lambda w: _result(s.InspectorPage, self._snapshot(w, 'inspector_chunks', data, revision)))

    @_boundary
    def inspect_chunk(self, chunk_id: str, *, revision: int | None = None) -> s.ChunkResult:
        data = {'id': _identifier(chunk_id)}
        return self._run(lambda w: _result(s.ChunkResult, self._snapshot(w, 'inspector_chunk', data, revision)))

    @_boundary
    def inspect_embedding(self, chunk_id: str, *, revision: int | None = None) -> s.EmbeddingResult:
        data = {'id': _identifier(chunk_id)}
        return self._run(lambda w: _result(s.EmbeddingResult, self._snapshot(w, 'inspector_embedding', data, revision)))

    @_boundary
    def inspect_vectors(self, *, revision: int | None = None, offset: int = 0, limit: int = 10) -> s.InspectorPage:
        data = {'offset': _integer(offset, 0, 10000), 'limit': _integer(limit, 1, 20)}
        return self._run(lambda w: _result(s.InspectorPage, self._snapshot(w, 'inspector_vectors', data, revision)))

    @_boundary
    def models(self) -> list[s.ModelRegistration]:
        """Persisted registrations, not a model download or availability check."""
        return self._run(lambda w: _many(s.ModelRegistration, w.models()))

    list_models = models

    @_boundary
    def installed_models(self) -> list[s.ModelInfo]:
        """Query existing loopback Ollama inventory; never pull models."""
        return self._run(lambda w: _many(s.ModelInfo, w.call('models_installed')))

    @_boundary
    def register_model(self, model: str | s.ModelSpec, **options) -> s.ModelRegistration:
        if isinstance(model, s.ModelSpec):
            if options:
                raise SDKValidationError()
            payload = _validate(contracts.ModelInput, model.model_dump(warnings=False))
        elif type(model) is str and 'name' not in options:
            payload = _validate(contracts.ModelInput, {'name': model, **options})
        else:
            raise SDKValidationError()
        def register(w):
            rows = w.models(row=payload)
            return _result(s.ModelRegistration, next(r for r in rows if r['name'] == payload['name']))
        return self._run(register)

    @_boundary
    def remove_model(self, name: str) -> list[s.ModelRegistration]:
        clean = _validate(contracts.ModelInput, {'name': name})['name']
        return self._run(lambda w: _many(s.ModelRegistration, w.models(remove=clean)))

    @_boundary
    def tools(self) -> list[s.ToolInfo]:
        return self._run(lambda w: _many(s.ToolInfo, w.call('tools')))

    @_boundary
    def execute_tool(self, name: str, arguments: dict | None = None) -> s.ToolResult:
        payload = _tool_payload(name, {} if arguments is None else arguments)
        return self._run(lambda w: _result(s.ToolResult, w.call('tool', payload)))

    @_boundary
    def execute_tool_json(self, call: str) -> s.ToolResult:
        payload = _validate(contracts.RawToolInput, {'call': call})
        raw = payload['call']
        if len(raw.encode('utf-8', errors='surrogatepass')) > MAX_TOOL_INPUT:
            raise SDKResourceLimitError()
        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise SDKValidationError()
                result[key] = value
            return result
        try:
            parsed = json.loads(raw, object_pairs_hook=unique)
        except (ValueError, RecursionError):
            raise SDKValidationError() from None
        if type(parsed) is not dict or set(parsed) != {'name', 'arguments'}:
            raise SDKValidationError()
        checked = _tool_payload(parsed['name'], parsed['arguments'])
        # Use the existing raw tool dispatcher (do not silently rewrite a name).
        if checked['name'] != parsed['name']:
            raise SDKValidationError()
        return self._run(lambda w: _result(s.ToolResult, w.call('tool_json', payload)))

    @_boundary
    def run_agent(self, task: str) -> s.AgentResult:
        """Run the existing bounded built-in agent; no generation/planner opt-in."""
        data = _validate(contracts.AgentInput, {'task': task})
        return self._run(lambda w: _result(s.AgentResult, w.call('agent', data)))

    agents = run_agent

    @_boundary
    def evaluate(self, suite: str = 'transfer') -> s.EvaluationResult:
        """Existing repository-backed evaluation suites only; no arbitrary datasets/code."""
        data = _validate(contracts.EvalInput, {'suite': suite})
        def run(w):
            resources.require_evaluation_root(resources.PROJECT)
            return _result(s.EvaluationResult, w.run_evaluation(data['suite']))
        return self._run(run)

    @_boundary
    def evaluation_runs(self) -> list[str]:
        return self._run(lambda w: w.reports())

    @_boundary
    def evaluation_report(self, run_id: str) -> s.EvaluationResult:
        safe_id = _identifier(run_id, SAFE_ID)
        return self._run(lambda w: _result(s.EvaluationResult, w.report(safe_id)))
