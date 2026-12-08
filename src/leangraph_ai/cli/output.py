"""CLI-only stdout isolation and safe terminal rendering.

The process is single-command, single-threaded. Do not use the stdio context
from concurrent application/library code. Redirect native fd 1 as well as the
Python stream before importing/starting the SDK so spawned workers inherit
its diagnostic stream. On Windows also redirect the Win32 standard handle.
"""
from contextlib import contextmanager, redirect_stdout
import json
import os
import sys


def _windows_stdout(fd):
    if os.name != 'nt':
        return
    import ctypes
    from ctypes import wintypes
    import msvcrt

    set_handle = ctypes.WinDLL('kernel32', use_last_error=True).SetStdHandle
    set_handle.argtypes = (wintypes.DWORD, wintypes.HANDLE)
    set_handle.restype = wintypes.BOOL
    if not set_handle(-11 & 0xffffffff, msvcrt.get_osfhandle(fd)):
        raise OSError('Cannot redirect Windows diagnostic stream.')


@contextmanager
def diagnostics():
    """Reserve original stdout for the final result, including native prints."""
    sys.stdout.flush()
    sys.stderr.flush()
    # CPython's Windows console stream can retain a console HANDLE. Do not
    # close/replace that underlying handle when writing to an interactive
    # console. Redirect the Python stream and Win32 inherited stdout instead.
    # In a pipe/file (machine-readable mode), redirect fd 1 too.
    if os.name == 'nt' and os.isatty(1):
        _windows_stdout(2)
        try:
            with redirect_stdout(sys.stderr):
                yield
        finally:
            _windows_stdout(1)
        return
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        _windows_stdout(1)
        with redirect_stdout(sys.stderr):
            yield
    finally:
        try:
            sys.stderr.flush()
        finally:
            try:
                os.dup2(saved, 1)
                _windows_stdout(1)
            finally:
                os.close(saved)


def plain(value):
    """Serialize public SDK results without accessing private internals."""
    if hasattr(value, 'to_dict'):
        return value.to_dict()
    if isinstance(value, list):
        return [plain(item) for item in value]
    if value is None or type(value) in (dict, str, bool, int, float):
        return value
    raise ValueError('Unexpected public result type.')


def json_line(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(',', ':'))


def safe(value):
    """Escape control characters and unencodable text in terminal output."""
    text = str(value)
    encoding = getattr(sys.stdout, 'encoding', None) or 'utf-8'
    text = ''.join(ch if ch.isprintable() else ascii(ch)[1:-1] for ch in text)
    return text.encode(encoding, errors='backslashreplace').decode(encoding)


def citations(rows):
    lines = []
    for row in rows:
        lines.append(f"  {safe(row.get('citation_id', ''))}: {safe(row['filename'])}, page {row['page_number']} (characters {row['start_char']}-{row['end_char']})")
    return lines or ['  (none)']


def answer_lines(data, show_evidence=False):
    lines = [f"Status: {safe(data['status'])}", f"Answer: {safe(data['answer'])}",
             f"Reason: {safe(data['reason'])}",
             f"Route: {safe(data.get('selected_route', ''))}; LLM calls: {data['llm_calls']}; tokens: {data['tokens']}",
             f"Workspace revision: {data.get('workspace_revision')}", 'Citations:', *citations(data['citations'])]
    if show_evidence:
        lines.extend(['Retrieved/supporting evidence:', *[f"  {safe(item['text'])}" for item in data['evidence']]])
    return lines


# Human mode does not dump raw PDF evidence, embeddings, or traces unless the
# command explicitly requests page/chunk/embedding details. JSON is opt-in full
# structured output and can contain private source text.
_PRIVATE_KEYS = frozenset({'evidence', 'text', 'embedding', 'trace', 'output_json',
                           'answer_retrieval', 'pipeline_events', 'diagnostic_pipeline_events', 'proposal'})


def summary(value):
    if isinstance(value, dict):
        return {k: summary(v) for k, v in value.items() if k not in _PRIVATE_KEYS}
    if isinstance(value, list):
        return [summary(item) for item in value]
    return value


def human(command, result, show_evidence=False):
    if command == 'ask':
        return '\n'.join(answer_lines(result, show_evidence))
    if command == 'search':
        lines = answer_lines(result['answer'], show_evidence)
        retrieved = (result['retrieval'] or {}).get('evidence', [])
        lines.append(f'Diagnostic retrieval items: {len(retrieved)}')
        for item in retrieved:
            lines.extend(citations([item['citation']]))
            lines.append(f"    Similarity: {item['similarity']:.4f}")
            if show_evidence:
                lines.append('    ' + safe(item['text']))
        return '\n'.join(lines)
    if command == 'history list':
        return '\n\n'.join(answer_lines(item) for item in result) or 'No saved answers.'
    if command in ('documents list', 'ingest', 'documents replace', 'documents remove', 'rebuild'):
        rows = result if isinstance(result, list) else result['documents']
        lines = [] if isinstance(result, list) else [f"Workspace revision: {result['revision']}"]
        lines.append(f'Documents: {len(rows)}')
        lines.extend(f"  {safe(d['id'])}  {safe(d['filename'])}  v{d['version']}  ({d['pages']} pages, {d['chunks']} chunks)" for d in rows)
        return '\n'.join(lines)
    if command == 'graph show':
        lines = [f"Workspace revision: {result['workspace_revision']}",
                 f"Nodes: {len(result['nodes'])}; edges: {len(result['edges'])}; truncated: {result['truncated']}"]
        lines.extend(f"  {safe(n['entity_id'])}  {safe(n['name'])} ({safe(n['entity_type'])})" for n in result['nodes'])
        lines.extend(f"  {safe(e['edge_id'])}  {safe(e['source_id'])} --{safe(e['predicate'])}--> {safe(e['target_id'])}" for e in result['edges'])
        return '\n'.join(lines)
    if command in ('inspector page', 'inspector chunk', 'inspector embedding'):
        # Explicit requests for private data; JSON escaping is terminal-safe.
        return json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False)
    # Readable structured output for the rest; preserve scalar and typed metadata.
    return json.dumps(summary(result), ensure_ascii=True, indent=2, allow_nan=False)
