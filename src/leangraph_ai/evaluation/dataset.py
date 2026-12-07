"""Strict bounded, versioned evaluation dataset and PDF content manifest."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

MAX_DATASET_BYTES = 2 * 1024 * 1024
TARGETS = {'rag', 'tool', 'agent', 'proposal', 'generation'}
SPLITS = {'development', 'new_questions', 'synthetic_transfer', 'held_out'}
ABSTENTIONS = {'unresolved', 'unsupported', 'conflict', 'ambiguous', 'incomplete'}
STATUSES = ABSTENTIONS | {'answered', 'completed', 'ok', 'rejected', 'tool_error', 'proposed',
                         'no_tool', 'invalid', 'approval_required', 'loop', 'budget'}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(',', ':'))


def digest(value):
    return sha256(canonical(value).encode('utf-8')).hexdigest()


def _pairs(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError('Duplicate JSON key.')
        result[k] = v
    return result


def strict_json(raw):
    def reject(_):
        raise ValueError('Non-finite JSON number.')
    try:
        return json.loads(raw, object_pairs_hook=_pairs, parse_constant=reject)
    except (ValueError, RecursionError, UnicodeError) as exc:
        raise ValueError('Invalid evaluation JSON.') from exc


def identifier(value):
    if not isinstance(value,str) or not re.fullmatch(r'[a-z][a-z0-9_-]{0,63}', value):
        raise ValueError('Invalid identifier.')
    return value


def text(value, cap=8192):
    if not isinstance(value,str) or not value.strip() or len(value)>cap:
        raise ValueError('Invalid bounded text.')
    return value


def integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('Invalid integer limit.')
    return value


def filename(value, *, pdf_only=False):
    if (not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_. -]{0,120}\.[A-Za-z0-9]{1,8}',value)
            or '..' in value or (pdf_only and not value.lower().endswith('.pdf'))):
        raise ValueError('Expected plain filename.')
    return value


def sha(value):
    if not isinstance(value,str) or not re.fullmatch(r'[0-9a-f]{64}',value):
        raise ValueError('Invalid SHA256.')
    return value


def scalar(value):
    if type(value) is str:
        return text(value,2048)
    if type(value) is bool:
        return value
    if type(value) in (int,float) and abs(value)<=10**15 and isfinite(value):
        return value
    raise ValueError('Invalid expected scalar.')


@dataclass(frozen=True, slots=True)
class Page:
    filename: str
    page: int

    def __post_init__(self):
        filename(self.filename); integer(self.page,1,10000)


@dataclass(frozen=True, slots=True)
class CorpusFile:
    filename: str
    sha256: str
    pages: int

    def __post_init__(self):
        filename(self.filename,pdf_only=True); sha(self.sha256); integer(self.pages,1,10000)


@dataclass(frozen=True, slots=True)
class Case:
    case_id: str
    target: str
    kind: str
    task: str
    expected: tuple = ()
    pages: tuple[Page,...] = ()
    statuses: tuple[str,...] = ()
    expected_tool: str | None = None
    max_tool_calls: int | None = None
    require_citations: bool = False

    def __post_init__(self):
        identifier(self.case_id); text(self.task)
        if self.target not in TARGETS or self.kind not in {'answer','retrieval','status'}:
            raise ValueError('Invalid target or case kind.')
        for seq in (self.expected,self.pages,self.statuses):
            if type(seq) is not tuple or len(seq)>64:
                raise ValueError('Expected bounded immutable annotations.')
        if any(not isinstance(p,Page) for p in self.pages) or len(set(self.pages))!=len(self.pages):
            raise ValueError('Invalid or duplicate page annotation.')
        if any(s not in STATUSES for s in self.statuses) or len(set(self.statuses))!=len(self.statuses):
            raise ValueError('Invalid expected status.')
        for v in self.expected: scalar(v)
        if self.kind=='answer' and not self.expected:
            raise ValueError('Answer case requires expected values.')
        if self.kind!='answer' and self.expected:
            raise ValueError('Only answer cases contain expected values.')
        if self.kind=='retrieval' and (not self.pages or self.target!='rag'):
            raise ValueError('Retrieval cases require RAG and source pages.')
        if self.kind=='status' and not self.statuses:
            raise ValueError('Status case requires explicit acceptable statuses.')
        if type(self.require_citations) is not bool or (self.require_citations and self.kind!='answer'):
            raise ValueError('Invalid citation requirement.')
        if self.expected_tool is not None: identifier(self.expected_tool)
        if self.max_tool_calls is not None: integer(self.max_tool_calls,0,32)


@dataclass(frozen=True, slots=True)
class Dataset:
    dataset_id: str
    split: str
    corpus: tuple[CorpusFile,...]
    cases: tuple[Case,...]
    schema_version: int = 1

    def __post_init__(self):
        identifier(self.dataset_id)
        if self.split not in SPLITS or type(self.schema_version) is not int or self.schema_version!=1:
            raise ValueError('Unsupported dataset split or schema.')
        if type(self.corpus) is not tuple or len(self.corpus)>100 or any(not isinstance(c,CorpusFile) for c in self.corpus):
            raise ValueError('Invalid corpus manifest.')
        if type(self.cases) is not tuple or not 1<=len(self.cases)<=1000 or any(not isinstance(c,Case) for c in self.cases):
            raise ValueError('Invalid cases.')
        manifest={f.filename:f.pages for f in self.corpus}
        if len(manifest)!=len(self.corpus) or len({c.case_id for c in self.cases})!=len(self.cases):
            raise ValueError('Duplicate manifest filename or case ID.')
        if any(p.filename not in manifest or p.page>manifest[p.filename] for c in self.cases for p in c.pages):
            raise ValueError('Page annotation outside corpus manifest.')

    @property
    def fingerprint(self): return digest(asdict(self))

    @property
    def corpus_fingerprint(self): return digest([asdict(f) for f in sorted(self.corpus,key=lambda f:f.filename)])

    def verify_files(self, root):
        """Check exact bytes and page counts before indexing, not just filenames."""
        from pypdf import PdfReader
        root=Path(root).resolve()
        for f in self.corpus:
            path=root/f.filename
            if path.is_symlink() or not path.is_file() or path.stat().st_size>25*1024*1024:
                raise ValueError('Missing or unsafe corpus file.')
            raw=path.read_bytes()
            if sha256(raw).hexdigest()!=f.sha256:
                raise ValueError('Corpus content hash mismatch.')
            from io import BytesIO
            reader=PdfReader(BytesIO(raw))
            if reader.is_encrypted or len(reader.pages)!=f.pages:
                raise ValueError('Corpus PDF page count mismatch.')


def load_dataset(path):
    with Path(path).open('rb') as handle:
        raw=handle.read(MAX_DATASET_BYTES+1)
    if len(raw)>MAX_DATASET_BYTES: raise ValueError('Dataset byte limit exceeded.')
    obj=strict_json(raw)
    if type(obj) is not dict or set(obj)!={'schema_version','dataset_id','split','corpus','cases'}:
        raise ValueError('Invalid dataset schema.')
    try:
        if type(obj['corpus']) is not list or type(obj['cases']) is not list or not all(type(f) is dict for f in obj['corpus']) or not all(type(c) is dict for c in obj['cases']):
            raise ValueError('Expected JSON record arrays.')
        if len(obj['corpus'])>100 or not 1<=len(obj['cases'])<=1000: raise ValueError('Dataset record limit exceeded.')
        corpus=tuple(CorpusFile(**f) for f in obj['corpus'])
        cases=[]
        for entry in obj['cases']:
            row=dict(entry)
            for k in ('expected','statuses','pages'):
                if k in row:
                    if type(row[k]) is not list or len(row[k])>64: raise ValueError('Expected bounded JSON array.')
                    row[k]=tuple(Page(**p) for p in row[k]) if k=='pages' else tuple(row[k])
            cases.append(Case(**row))
        return Dataset(obj['dataset_id'],obj['split'],corpus,tuple(cases),obj['schema_version'])
    except (TypeError,KeyError,OverflowError) as exc:
        raise ValueError('Invalid dataset record.') from exc
