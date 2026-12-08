"""Functional local CLI. All intelligence operations delegate to the SDK."""
import argparse
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import platform
import shutil
from stat import S_ISREG
import os
import sys

from leangraph_ai import __version__
from .output import diagnostics, human, json_line, plain

MODES = ('auto', 'vector', 'graph', 'hybrid')
SUITES = ('transfer', 'development', 'new_questions', 'tools')
TOOLS = ('calculate', 'list_documents', 'ask_documents')
MAX_JSON_BYTES = 8192
EXIT_CODES = {
    'invalid_input': 2, 'workspace_in_use': 3, 'session_closed': 3,
    'conflict': 3, 'revision_conflict': 3, 'not_found': 4,
    'resource_limit': 5, 'model_unavailable': 5, 'operation_timeout': 5,
    'worker_unavailable': 5, 'evaluation_unavailable': 5,
    'operation_failed': 6,
}


class CLIError(Exception):
    def __init__(self, code, message, exit_code):
        super().__init__(message)
        self.code = code
        self.exit_code = exit_code


class Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's raw message may include private question or JSON input.
        raise CLIError('invalid_input', 'Invalid command or arguments. Use --help for syntax.', 2)


def common(parser):
    # SUPPRESS prevents subparsers from overwriting options supplied at the
    # root/group level. Explicit later options override earlier ones.
    parser.add_argument('--workspace', metavar='PATH', default=argparse.SUPPRESS,
                        help='Explicit local workspace directory')
    parser.add_argument('--json', action='store_true', default=argparse.SUPPRESS,
                        help='One JSON result on stdout (may contain source text)')
    return parser


def leaf(sub, name, help_text, action, *, aliases=(), confirm=False):
    p = common(sub.add_parser(name, help=help_text, description=help_text, aliases=list(aliases), allow_abbrev=False))
    p.set_defaults(action=action, confirm=confirm)
    if confirm:
        p.add_argument('--yes', action='store_true', help='Confirm this explicit mutation')
    return p


def group(sub, name, help_text, *, aliases=(), default=None):
    p = common(sub.add_parser(name, help=help_text, description=help_text, aliases=list(aliases), allow_abbrev=False))
    if default:
        p.set_defaults(action=default, confirm=False)
    return p.add_subparsers(dest=name+'_command', required=default is None)


def revision(p):
    p.add_argument('--revision', type=int, help='Expected active workspace revision')
    return p


def pagination(p, default_limit):
    revision(p)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--limit', type=int, default=default_limit)
    return p


def json_input(p, *, required=False):
    options = p.add_mutually_exclusive_group(required=required)
    options.add_argument('--arguments-json', metavar='JSON', help='Inline JSON object')
    options.add_argument('--arguments-file', type=Path, metavar='FILE', help='Local UTF-8 JSON file (8 KiB max)')


def number(value):
    try:
        if len(value) > 128:
            raise ValueError
        result = json.loads(value)
        if type(result) not in (int, float) or not math.isfinite(result):
            raise ValueError
        return result
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise argparse.ArgumentTypeError('Expected a finite number.') from None


def build_parser():
    parser = common(Parser(prog='leangraph-ai', description='Local document intelligence through the LeanGraphAI SDK.', allow_abbrev=False))
    parser.add_argument('--version', action='version', version=f'LeanGraphAI v{__version__}')
    commands = parser.add_subparsers(dest='command', required=True)
    leaf(commands, 'init', 'Initialize or reopen a local workspace', 'init')
    leaf(commands, 'status', 'Inspect existing workspace without starting a worker', 'status')
    p = leaf(commands, 'ingest', 'Atomically index one or more local PDFs', 'ingest', aliases=('add',))
    p.add_argument('pdfs', nargs='+', type=Path)
    leaf(commands, 'rebuild', 'Rebuild derived indexes for the active documents', 'rebuild', confirm=True)
    docs = group(commands, 'documents', 'Document manifest and source operations')
    leaf(docs, 'list', 'List active documents and manifest IDs', 'documents list')
    leaf(docs, 'snapshot', 'List documents with revision', 'documents snapshot')
    p = leaf(docs, 'replace', 'Replace one document', 'documents replace', confirm=True)
    p.add_argument('document_id'); p.add_argument('pdf', type=Path)
    p = leaf(docs, 'remove', 'Remove one document from this workspace', 'documents remove', confirm=True)
    p.add_argument('document_id')
    p = leaf(docs, 'verify-source', 'Verify cited original PDF without exporting bytes', 'documents verify-source')
    p.add_argument('document_id', help='Engine document ID from citation, not manifest ID')
    p.add_argument('content_hash')
    p = leaf(commands, 'ask', 'Answer an indexed-corpus question', 'ask')
    p.add_argument('question'); p.add_argument('--mode', choices=MODES, default='auto')
    p.add_argument('--allow-generation', action='store_true', help='Explicit local model authorization')
    p.add_argument('--save-history', action='store_true', help='Explicitly persist answer and source text')
    p.add_argument('--show-evidence', action='store_true', help='Include evidence text in human output')
    p = revision(leaf(commands, 'search', 'Deterministic answer plus diagnostic retrieval', 'search'))
    p.add_argument('query'); p.add_argument('--mode', choices=MODES, default='auto')
    p.add_argument('--top-k', type=int); p.add_argument('--min-similarity', type=float)
    p.add_argument('--show-evidence', action='store_true', help='Include evidence text in human output')
    graph = group(commands, 'graph', 'Knowledge graph operations', default='graph show')
    revision(leaf(graph, 'show', 'Bounded graph projection', 'graph show'))
    leaf(graph, 'stats', 'Graph and chunk counts', 'graph stats')
    p = revision(leaf(graph, 'item', 'Inspect a node or edge', 'graph item'))
    p.add_argument('kind', choices=('node','edge')); p.add_argument('entity_id')
    p = revision(leaf(graph, 'traverse', 'Bounded graph traversal', 'graph traverse'))
    p.add_argument('start_id'); p.add_argument('target_id'); p.add_argument('--direction', choices=('both','outgoing','incoming'), default='outgoing'); p.add_argument('--max-hops', type=int, default=4)
    inspector = group(commands, 'inspector', 'Indexing and retrieval diagnostics', default='inspector overview')
    revision(leaf(inspector, 'overview', 'Indexing and collection overview', 'inspector overview'))
    p = pagination(leaf(inspector, 'page', 'Read extracted source page text', 'inspector page'), 16000)
    p.add_argument('document_id'); p.add_argument('page', type=int)
    p = pagination(leaf(inspector, 'chunks', 'List document chunks', 'inspector chunks'), 10)
    p.add_argument('document_id')
    p = revision(leaf(inspector, 'chunk', 'Read an individual chunk', 'inspector chunk')); p.add_argument('chunk_id')
    p = revision(leaf(inspector, 'embedding', 'Inspect one stored embedding', 'inspector embedding')); p.add_argument('chunk_id')
    pagination(leaf(inspector, 'vectors', 'List vector record metadata', 'inspector vectors'), 10)
    models = group(commands, 'models', 'Local model registrations and inventory', default='models list')
    leaf(models, 'list', 'List saved registrations', 'models list')
    leaf(models, 'installed', 'Query loopback Ollama inventory (no downloads)', 'models installed')
    p = leaf(models, 'register', 'Register or update a local model', 'models register')
    p.add_argument('name'); p.add_argument('--role', choices=('fast','balanced','reasoning'), default='fast'); p.add_argument('--priority', type=int, default=100)
    enabled = p.add_mutually_exclusive_group(); enabled.add_argument('--enabled', dest='enabled', action='store_true'); enabled.add_argument('--disabled', dest='enabled', action='store_false'); p.set_defaults(enabled=True)
    p = leaf(models, 'remove', 'Remove a registration, not the installed model', 'models remove', confirm=True); p.add_argument('name')
    tools = group(commands, 'tools', 'Validated built-in tools', default='tools list')
    leaf(tools, 'list', 'List built-in tools', 'tools list')
    p = leaf(tools, 'execute', 'Execute a built-in tool with JSON arguments', 'tools execute'); p.add_argument('name', choices=TOOLS); json_input(p)
    p = leaf(tools, 'execute-json', 'Execute a complete JSON tool request', 'tools execute-json'); json_input(p, required=True)
    p = leaf(tools, 'calculate', 'Run the built-in calculator (no JSON quoting needed)', 'tools calculate')
    p.add_argument('operation', choices=('add','subtract','multiply','divide')); p.add_argument('left', type=number); p.add_argument('right', type=number)
    agents = group(commands, 'agents', 'Bounded deterministic agent', aliases=('agent',))
    p = leaf(agents, 'run', 'Run a supported agent task', 'agents run'); p.add_argument('task')
    p = leaf(commands, 'evaluate', 'Run a supported repository evaluation suite', 'evaluate'); p.add_argument('--suite', choices=SUITES, default='transfer')
    evaluation = group(commands, 'evaluation', 'Saved evaluation reports')
    leaf(evaluation, 'runs', 'List saved evaluation run IDs', 'evaluation runs')
    p = leaf(evaluation, 'report', 'Read a saved evaluation report', 'evaluation report'); p.add_argument('run_id')
    history = group(commands, 'history', 'Opt-in persisted chat history')
    leaf(history, 'list', 'Read explicitly saved answers', 'history list')
    leaf(history, 'clear', 'Clear saved answers, not documents', 'history clear', confirm=True)
    leaf(commands, 'doctor', 'Non-invasive environment diagnostics; no workspace or model loading', 'doctor')
    return parser


def _raw_json(args, default='{}'):
    """Bound input before parsing and accept Windows PowerShell UTF-8 BOM."""
    if args.arguments_file is not None:
        try:
            path = args.arguments_file
            if not path.is_file():
                raise CLIError('not_found', 'JSON input file not found.', 4)
            with path.open('rb') as file:
                info = os.fstat(file.fileno())
                if not S_ISREG(info.st_mode):
                    raise CLIError('invalid_input', 'JSON input must be a regular file.', 2)
                if info.st_size > MAX_JSON_BYTES:
                    raise CLIError('resource_limit', 'JSON input exceeds 8 KiB.', 5)
                raw = file.read(MAX_JSON_BYTES + 1)
        except OSError:
            raise CLIError('not_found', 'JSON input file could not be read.', 4) from None
    else:
        try:
            raw = (args.arguments_json if args.arguments_json is not None else default).encode('utf-8')
        except UnicodeError:
            raise CLIError('invalid_input', 'JSON input must be UTF-8.', 2) from None
    if len(raw) > MAX_JSON_BYTES:
        raise CLIError('resource_limit', 'JSON input exceeds 8 KiB.', 5)
    try:
        return raw.decode('utf-8-sig')
    except UnicodeError:
        raise CLIError('invalid_input', 'JSON input must be UTF-8.', 2) from None


def _arguments(args):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate key')
            result[key] = value
        return result
    try:
        result = json.loads(_raw_json(args), object_pairs_hook=unique)
        if type(result) is not dict:
            raise ValueError
        return result
    except (ValueError, RecursionError):
        raise CLIError('invalid_input', 'Tool arguments must be a JSON object with unique keys.', 2) from None


def doctor():
    """Discovery, not dependency-version validation or a health probe."""
    names = ('pydantic','numpy','chromadb','networkx','psutil','pypdf','sentence_transformers','torch','transformers','fastapi','uvicorn')
    return {'version': __version__, 'python': platform.python_version(), 'platform': platform.system(),
            'supported_python': sys.version_info[:2] == (3, 12),
            'import_discoverable': {name: importlib.util.find_spec(name) is not None for name in names},
            'ollama_command_discoverable': shutil.which('ollama') is not None,
            'local_only': True, 'workspace_opened': False, 'models_loaded': False,
            'note': 'Discovery only: model cache, provider health and pinned dependency versions are not checked.'}


def workspace_path(args):
    raw = getattr(args, 'workspace', None)
    if raw is None or not raw.strip():
        raise CLIError('invalid_input', 'An explicit --workspace PATH is required.', 2)
    root = Path(raw)
    if args.action != 'init':
        # A typo must not create a fresh workspace while doing a query or mutation.
        # SDK still checks directory ownership, redirects and exact workspace shape.
        if not root.is_dir() or not (root/'app.sqlite3').is_file() or not (root/'app.lock').is_file():
            raise CLIError('not_found', 'Workspace not initialized. Use init with an explicit directory.', 4)
    return root


def dispatch(sdk, args):
    action = args.action
    rev = {'revision': getattr(args, 'revision', None)}
    if action in ('init','status'): return sdk.status()
    if action == 'ingest': return sdk.ingest_many(args.pdfs)
    if action == 'rebuild': return sdk.rebuild()
    if action == 'documents list': return sdk.list_documents()
    if action == 'documents snapshot': return sdk.document_snapshot()
    if action == 'documents replace': return sdk.replace_document(args.document_id,args.pdf)
    if action == 'documents remove': return sdk.remove_document(args.document_id)
    if action == 'documents verify-source':
        data = sdk.read_source(args.document_id,args.content_hash)
        digest = sha256(data).hexdigest()
        if digest != args.content_hash:
            raise CLIError('verification_failed', 'Source digest did not match the citation.', 7)
        return {'verified': True, 'content_hash':digest, 'size':len(data)}
    if action == 'ask': return sdk.ask(args.question,mode=args.mode,allow_generation=args.allow_generation,save_history=args.save_history)
    if action == 'search': return sdk.search(args.query,mode=args.mode,top_k=args.top_k,min_similarity=args.min_similarity,**rev)
    if action == 'graph show': return sdk.graph(**rev)
    if action == 'graph stats': return sdk.graph_stats()
    if action == 'graph item': return sdk.graph_item(args.kind,args.entity_id,**rev)
    if action == 'graph traverse': return sdk.traverse(args.start_id,args.target_id,direction=args.direction,max_hops=args.max_hops,**rev)
    if action == 'inspector overview': return sdk.inspect_overview(**rev)
    if action == 'inspector page': return sdk.inspect_page(args.document_id,args.page,offset=args.offset,limit=args.limit,**rev)
    if action == 'inspector chunks': return sdk.inspect_chunks(args.document_id,offset=args.offset,limit=args.limit,**rev)
    if action == 'inspector chunk': return sdk.inspect_chunk(args.chunk_id,**rev)
    if action == 'inspector embedding': return sdk.inspect_embedding(args.chunk_id,**rev)
    if action == 'inspector vectors': return sdk.inspect_vectors(offset=args.offset,limit=args.limit,**rev)
    if action == 'models list': return sdk.models()
    if action == 'models installed': return sdk.installed_models()
    if action == 'models register': return sdk.register_model(args.name,role=args.role,priority=args.priority,enabled=args.enabled)
    if action == 'models remove': return sdk.remove_model(args.name)
    if action == 'tools list': return sdk.tools()
    if action == 'tools execute': return sdk.execute_tool(args.name,_arguments(args))
    if action == 'tools execute-json': return sdk.execute_tool_json(_raw_json(args))
    if action == 'tools calculate': return sdk.execute_tool('calculate',{'operation':args.operation,'left':args.left,'right':args.right})
    if action == 'agents run': return sdk.run_agent(args.task)
    if action == 'evaluate': return sdk.evaluate(args.suite)
    if action == 'evaluation runs': return sdk.evaluation_runs()
    if action == 'evaluation report': return sdk.evaluation_report(args.run_id)
    if action == 'history list': return sdk.chat_history()
    if action == 'history clear': return sdk.clear_history()
    raise CLIError('invalid_input','Unsupported command.',2)


def run(args):
    if args.action == 'doctor':
        return doctor()
    if args.confirm and not args.yes:
        raise CLIError('invalid_input','This command requires explicit --yes confirmation.',2)
    root = workspace_path(args)
    # Lazy import: help, version, parser failures and doctor need no runtime.
    # SDK exceptions have fixed public messages. Do not expose arbitrary errors.
    from leangraph_ai import LeanGraphAI, SDKError
    try:
        with LeanGraphAI(root) as sdk:
            result = plain(dispatch(sdk,args))
        # Return only after context-manager close succeeded.
        return result
    except SDKError as exc:
        raise CLIError(exc.code, str(exc), EXIT_CODES.get(exc.code,6)) from None


def _write_error(error, use_json):
    if use_json:
        print(json_line({'ok':False,'error':{'code':error.code,'message':str(error)}}),file=sys.stderr)
    else:
        print(f'Error ({error.code}): {error}',file=sys.stderr)
    return error.exit_code


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(f'LeanGraphAI v{__version__}')
        print('Less compute. Connected knowledge.')
        return 0
    use_json = '--json' in (argv[:argv.index('--')] if '--' in argv else argv)
    try:
        args = build_parser().parse_args(argv)
        use_json = getattr(args,'json',False)
        # All operational diagnostics go to stderr, including native/worker logs.
        with diagnostics():
            result = run(args)
            rejected = ((args.action.startswith('tools ') and args.action != 'tools list' and result['status'] != 'ok')
                        or (args.action == 'agents run' and result['status'] != 'completed'))
            ok = not rejected
            output = (json_line({'ok':ok,'command':args.action,'result':result}) if use_json
                      else human(args.action,result,getattr(args,'show_evidence',False)))
        print(output,flush=True)
        return 0 if ok else 6
    except CLIError as exc:
        return _write_error(exc,use_json)
    except KeyboardInterrupt:
        return _write_error(CLIError('interrupted','Operation interrupted. Inspect workspace state before retrying.',130),use_json)
    except BrokenPipeError:
        # No traceback or second partial result when the downstream reader exits.
        return 6
    except Exception:
        return _write_error(CLIError('operation_failed','Local CLI operation failed. Inspect workspace state before retrying.',6),use_json)
