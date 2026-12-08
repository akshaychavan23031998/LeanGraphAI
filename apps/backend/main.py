"""FastAPI application for a trusted, single-user, loopback-only workstation."""
from contextlib import asynccontextmanager
import asyncio
import json
from math import isfinite
from pathlib import Path
import os
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictBool
import psutil

from .workspace import AppError, Workspace, MAX_FILE, MAX_DOCS, MAX_TOTAL, SAFE_ID

PROJECT = Path(__file__).resolve().parents[2]
API = '/api/v1'
HOSTS = frozenset(f'{h}{p}' for h in ('127.0.0.1','localhost','[::1]') for p in ('',':8000',':5173',':4173'))
ORIGINS = frozenset(f'http://{h}' for h in HOSTS)


class LocalGuard:
    """Reject rebinding, cross-origin requests, oversized bodies and concurrent work.

    No CORS is enabled. Vite proxies API calls on the same origin. This is NOT
    Internet-ready authentication; all local clients are trusted.
    """
    def __init__(self, app, *, hosts=HOSTS):
        self.app = app
        self.hosts = hosts
        self.lock = asyncio.Lock()

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        async def reject(status, detail):
            await JSONResponse({'detail': detail}, status_code=status)(scope, receive, send)
        headers = {k.lower(): v for k,v in scope.get('headers', [])}
        host = headers.get(b'host', b'').decode('latin1').lower()
        origin = headers.get(b'origin', b'').decode('latin1')
        if host not in self.hosts:
            await reject(403, 'Only local hosts are allowed.'); return
        if (origin and origin != f'http://{host}' and origin not in ORIGINS) or headers.get(b'sec-fetch-site') == b'cross-site':
            await reject(403, 'Cross-site request rejected.'); return
        # Use exact configured local origin; no arbitrary reflected access-control headers.
        path = scope['path']
        if not path.startswith('/api/'):
            await self.app(scope, receive, send); return
        method = scope['method']
        if method not in ('GET','HEAD','POST','PUT','DELETE'):
            await reject(405, 'Method not allowed.'); return
        if method not in ('GET','HEAD') and headers.get(b'x-leangraphai') != b'local':
            await reject(403, 'Local application request header required.'); return
        if self.lock.locked():
            await reject(409, 'Application busy. Finish the active operation and retry.'); return
        async def private_send(message):
            if message['type']=='http.response.start':
                headers_out=[(k,v) for k,v in message.get('headers',[]) if k.lower() not in (b'cache-control',b'x-content-type-options')]
                message={**message,'headers':headers_out+[(b'cache-control',b'no-store'),(b'x-content-type-options',b'nosniff')]}
            await send(message)
        async with self.lock:
            if method in ('POST','PUT','DELETE'):
                content_type = headers.get(b'content-type', b'').lower()
                limit = MAX_FILE + 1024**2 if content_type.startswith(b'multipart/form-data') else 32768
                try:
                    if int(headers.get(b'content-length', b'0')) > limit:
                        await reject(413, 'Request size limit exceeded.'); return
                except ValueError:
                    await reject(400, 'Invalid Content-Length.'); return
                body = bytearray()
                deadline = perf_counter()+30
                while True:
                    # A local client cannot hold the global lock indefinitely while uploading.
                    try:
                        message = await asyncio.wait_for(receive(), timeout=max(0.001,deadline-perf_counter()))
                    except TimeoutError:
                        await reject(408, 'Request upload timed out.'); return
                    if message['type']=='http.disconnect':
                        return
                    chunk = message.get('body', b'')
                    if len(body)+len(chunk)>limit:
                        await reject(413, 'Request size limit exceeded.'); return
                    body.extend(chunk)
                    if not message.get('more_body', False):
                        break
                if content_type.startswith(b'application/json') and body:
                    def unique(pairs):
                        result={}
                        for key,value in pairs:
                            if key in result: raise ValueError('Duplicate JSON key')
                            result[key]=value
                        return result
                    def finite(value):
                        number=float(value)
                        if not isfinite(number): raise ValueError('Non-finite number')
                        return number
                    def reject_constant(_value):
                        raise ValueError('Non-finite constant')
                    try:
                        json.loads(body,object_pairs_hook=unique,parse_float=finite,parse_constant=reject_constant)
                    except (ValueError,RecursionError,UnicodeError):
                        await reject(422,'Invalid or ambiguous JSON request.'); return
                sent = False
                async def replay():
                    nonlocal sent
                    if not sent:
                        sent = True
                        return {'type': 'http.request', 'body': bytes(body), 'more_body': False}
                    return await receive()
                await self.app(scope, replay, private_send)
            else:
                await self.app(scope, receive, private_send)


class Input(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)


class Question(Input):
    question: str = Field(min_length=1, max_length=1024)
    mode: Literal['auto','vector','graph','hybrid'] = 'auto'
    allow_generation: StrictBool = False
    save_history: StrictBool = False


class Compare(Input):
    question: str = Field(min_length=1, max_length=1024)


class InspectQuery(Compare):
    mode: Literal['auto','vector','graph','hybrid'] = 'auto'
    top_k: int = Field(default=8, ge=1, le=20, strict=True)
    min_similarity: float = Field(default=0.25, ge=-1, le=1, allow_inf_nan=False)
    revision: int = Field(ge=0, strict=True)


class ToolInput(Input):
    name: Literal['calculate','list_documents','ask_documents']
    arguments: dict = Field(default_factory=dict)


class RawToolInput(Input):
    call: str = Field(min_length=1,max_length=8192)


class AgentInput(Input):
    task: str = Field(min_length=1, max_length=1024)


class ModelInput(Input):
    name: str = Field(min_length=1, max_length=128, pattern=r'^[A-Za-z0-9][A-Za-z0-9._:/-]*$')
    provider: Literal['ollama'] = 'ollama'
    role: Literal['fast','balanced','reasoning'] = 'fast'
    enabled: StrictBool = True
    priority: int = Field(default=100, ge=0, le=10000, strict=True)


class Traverse(Input):
    start_id: str = Field(min_length=1,max_length=128)
    target_id: str = Field(min_length=1,max_length=128)
    direction: Literal['both','outgoing','incoming'] = 'outgoing'
    max_hops: int = Field(default=4,ge=1,le=6,strict=True)


class EvalInput(Input):
    suite: Literal['transfer','development','new_questions','tools'] = 'transfer'


def create_app(root=None, *, workspace_factory=Workspace, hosts=HOSTS, serve_frontend=True):
    root = Path(root or os.environ.get('LEANGRAPH_APP_DIR') or PROJECT/'data'/'app')
    @asynccontextmanager
    async def lifespan(app):
        workspace = workspace_factory(root)
        app.state.workspace = workspace
        try:
            yield
        finally:
            await asyncio.to_thread(workspace.close)

    app = FastAPI(title='LeanGraphAI Local API', version='0.1.0', lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(LocalGuard, hosts=hosts)

    @app.exception_handler(AppError)
    async def app_error(_request, exc):
        return JSONResponse({'detail': str(exc)}, status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request, exc):
        # Pydantic's raw errors can include user input. Return location/type only.
        return JSONResponse({'detail':'Invalid request.', 'errors':[{'loc':e['loc'],'type':e['type']} for e in exc.errors()[:12]]}, status_code=422)

    @app.exception_handler(Exception)
    async def unknown_error(_request, _exc):
        return JSONResponse({'detail':'Local application operation failed. Check server diagnostics.'}, status_code=500)

    def ws(request):
        return request.app.state.workspace

    def tracked(request, operation, func):
        workspace = ws(request)
        start = perf_counter()
        try:
            result = func()
        except Exception:
            try:
                workspace.log(operation,'error',(perf_counter()-start)*1000,{})
            except Exception:
                pass
            raise
        metrics = result if isinstance(result,dict) else {}
        trace = metrics.get('trace',{}).get('events',[])
        if trace:
            metrics = metrics | {'worker_rss_bytes': trace[-1].get('rss_end')}
        if isinstance(metrics.get('document_metrics'),dict):
            metrics = metrics | metrics['document_metrics']
        # Telemetry failure must not turn a committed document change into an apparent failure.
        try:
            workspace.log(operation,'ok',(perf_counter()-start)*1000,metrics)
        except Exception:
            pass
        return result

    @app.get(API+'/health')
    def health():
        return {'status':'ok','local_only':True,'generation_default':False}

    @app.get(API+'/settings')
    def settings():
        return {'max_documents':MAX_DOCS,'max_file_bytes':MAX_FILE,'max_workspace_bytes':MAX_TOTAL,
                'generation_default':False,'embedding_model':'sentence-transformers/all-MiniLM-L6-v2',
                'embedding_device':'cpu','embedding_threads':2,'semantic_cache':False,'exact_cache':True,
                'ollama_endpoint':'http://127.0.0.1:11434','max_concurrent_operations':1,
                'storage':'Local SQLite + content-addressed PDFs + disposable Chroma/graph snapshots',
                'deployment':'Single trusted local user. No public-network deployment.'}

    @app.get(API+'/documents')
    def documents(request: Request):
        revision, docs, _ = ws(request).state()
        return {'revision':revision,'documents':docs}

    @app.get(API+'/overview')
    def overview(request: Request):
        workspace = ws(request)
        revision, docs, models = workspace.state()
        memory = psutil.virtual_memory()
        stats = workspace.call('overview') if docs else {'node_count':0,'edge_count':0,'evidence_count':0,'chunk_count':0,'warnings':[]}
        return stats | {'revision':revision,'documents':docs,'models':len(models),'memory':{'available_bytes':memory.available,'total_bytes':memory.total,'percent':memory.percent},'worker_running': bool(workspace.worker and workspace.worker.alive)}

    @app.post(API+'/documents',status_code=201)
    def upload(request: Request, file: UploadFile=File(...)):
        try:
            content = file.file.read(MAX_FILE+1)
            return tracked(request,'upload',lambda:ws(request).upload(file.filename,content))
        finally:
            file.file.close()

    @app.post(API+'/documents/batch',status_code=201)
    def upload_batch(request: Request, files: list[UploadFile]=File(...)):
        try:
            if not 1<=len(files)<=MAX_DOCS:
                raise AppError('Batch file count limit exceeded.',413)
            entries=[]; remaining=MAX_FILE
            for file in files:
                raw=file.file.read(remaining+1)
                remaining-=len(raw)
                if remaining<0:
                    raise AppError('Batch byte limit exceeded.',413)
                entries.append((file.filename,raw))
            return tracked(request,'upload',lambda:ws(request).upload_many(entries))
        finally:
            for file in files:
                file.file.close()

    @app.post(API+'/documents/rebuild')
    def rebuild(request:Request):
        workspace=ws(request)
        return tracked(request,'rebuild',lambda:workspace.publish(workspace.state()[1]))

    @app.put(API+'/documents/{doc_id}')
    def replace_doc(doc_id: str, request: Request, file: UploadFile=File(...)):
        try:
            if not SAFE_ID.fullmatch(doc_id):
                raise AppError('Document not found.',404)
            content = file.file.read(MAX_FILE+1)
            return tracked(request,'replace',lambda:ws(request).upload(file.filename,content,doc_id))
        finally:
            file.file.close()

    @app.delete(API+'/documents/{doc_id}')
    def remove_doc(doc_id: str, request: Request):
        return tracked(request,'delete',lambda:ws(request).remove(doc_id))

    @app.get(API+'/sources/{doc_id}/{digest}')
    def source(doc_id: str, digest: str, request: Request):
        path, doc = ws(request).source(doc_id,digest)
        return FileResponse(path,media_type='application/pdf',filename=doc['filename'],content_disposition_type='inline',
                            headers={'Cache-Control':'no-store','X-Content-Type-Options':'nosniff','Content-Security-Policy':"sandbox"})

    @app.post(API+'/ask')
    def ask(body: Question, request: Request):
        workspace = ws(request)
        data = body.model_dump(exclude={'save_history'}) | {'models':workspace.models()}
        result = tracked(request,'ask',lambda:workspace.call('ask',data)) | {'workspace_revision':workspace.state()[0]}
        if body.save_history:
            try:
                result['history_saved'] = workspace.save_chat(result)
            except Exception:
                result['history_saved'] = False
        return result

    @app.get(API+'/history')
    def history(request:Request):
        return {'messages':ws(request).chat_history()}

    @app.delete(API+'/history')
    def clear_history(request:Request):
        return ws(request).clear_chat()

    @app.post(API+'/compare')
    def compare(body: Compare, request: Request):
        workspace = ws(request)
        results=[]
        for mode in ('vector','graph','hybrid','auto'):
            data={'question':body.question,'mode':mode,'allow_generation':False,'models':[]}
            results.append(tracked(request,'compare',lambda:workspace.call('ask',data)))
        return {'results':results,'workspace_revision':workspace.state()[0]}

    @app.get(API+'/graph')
    def graph(request: Request):
        return ws(request).call('graph')

    @app.get(API+'/graph/{kind}/{entity_id}')
    def graph_item(kind: Literal['node','edge'],entity_id: str,request: Request):
        result=ws(request).call('graph_item',{'kind':kind,'id':entity_id})
        if result is None:
            raise AppError('Graph element not found.',404)
        return result

    @app.post(API+'/traverse')
    def traverse(body: Traverse, request: Request):
        return tracked(request,'traverse',lambda:ws(request).call('traverse',body.model_dump()))

    def inspect(request, op, revision, data=None):
        workspace = ws(request)
        current = workspace.state()[0]
        if revision is not None and revision != current:
            raise AppError('Workspace revision changed. Refresh Inspector.', 409)
        result = workspace.call('inspector_'+op, data or {})
        if workspace.state()[0] != current:
            raise AppError('Workspace revision changed. Refresh Inspector.', 409)
        if result is None:
            raise AppError('Inspector record not found.', 404)
        return result | {'workspace_revision': current}

    @app.get(API+'/inspector/overview')
    def inspect_overview(request: Request):
        result = inspect(request, 'overview', None)
        manifest = {d['id']: d for d in ws(request).state()[1]}
        result['documents'] = [manifest[d['id']] | d for d in result['documents']]
        return result

    @app.get(API+'/inspector/graph')
    def inspect_graph(request: Request, revision: int = Query(ge=0)):
        return inspect(request,'graph',revision)

    @app.get(API+'/inspector/documents/{doc_id}/pages/{page}')
    def inspect_page(doc_id: str, page: int, request: Request,
                     revision: int = Query(ge=0), offset: int = Query(0, ge=0, le=2000000),
                     limit: int = Query(16000, ge=1, le=32000)):
        return inspect(request, 'pages', revision, {'id':doc_id,'page':page,'offset':offset,'limit':limit})

    @app.get(API+'/inspector/documents/{doc_id}/chunks')
    def inspect_chunks(doc_id: str, request: Request, revision: int = Query(ge=0),
                       offset: int = Query(0,ge=0,le=10000), limit: int = Query(10,ge=1,le=20)):
        return inspect(request,'chunks',revision,{'id':doc_id,'offset':offset,'limit':limit})

    @app.get(API+'/inspector/chunks/{chunk_id}')
    def inspect_chunk(chunk_id: str, request: Request, revision: int = Query(ge=0)):
        return inspect(request,'chunk',revision,{'id':chunk_id})

    @app.get(API+'/inspector/chunks/{chunk_id}/embedding')
    def inspect_embedding(chunk_id: str, request: Request, revision: int = Query(ge=0)):
        return inspect(request,'embedding',revision,{'id':chunk_id})

    @app.get(API+'/inspector/vectors')
    def inspect_vectors(request: Request, revision: int = Query(ge=0),
                        offset: int = Query(0,ge=0,le=10000), limit: int = Query(10,ge=1,le=20)):
        return inspect(request,'vectors',revision,{'offset':offset,'limit':limit})

    @app.post(API+'/inspector/retrieve')
    def inspect_retrieval(body: InspectQuery, request: Request):
        return inspect(request,'retrieve',body.revision,body.model_dump(exclude={'revision'}))

    @app.get(API+'/tools')
    def tools(request: Request):
        return ws(request).call('tools')

    @app.post(API+'/tools/execute')
    def tool(body: ToolInput, request: Request):
        return tracked(request,'tool',lambda:ws(request).call('tool',body.model_dump()))

    @app.post(API+'/tools/execute-json')
    def raw_tool(body: RawToolInput,request:Request):
        return tracked(request,'tool',lambda:ws(request).call('tool_json',body.model_dump()))

    @app.post(API+'/agents/run')
    def agent(body: AgentInput,request: Request):
        return tracked(request,'agent',lambda:ws(request).call('agent',body.model_dump()))

    @app.get(API+'/models')
    def models(request: Request):
        return ws(request).models()

    @app.get(API+'/models/installed')
    def installed(request: Request):
        return ws(request).call('models_installed')

    @app.put(API+'/models')
    def register(body: ModelInput,request: Request):
        return ws(request).models(row=body.model_dump())

    @app.delete(API+'/models')
    def remove_model(name: str,request: Request):
        return ws(request).models(remove=name)

    @app.get(API+'/evaluation')
    def evaluations(request: Request):
        return {'run_ids':ws(request).reports()}

    @app.get(API+'/evaluation/{run_id}')
    def report(run_id:str,request:Request):
        return ws(request).report(run_id)

    @app.post(API+'/evaluation/run')
    def evaluate(body:EvalInput,request:Request):
        return tracked(request,'evaluation',lambda:ws(request).run_evaluation(body.suite))

    @app.get(API+'/observability')
    def observability(request:Request):
        workspace=ws(request)
        return {'events':workspace.events(),'retention':500,'privacy':'No raw question, answer or document text persisted in telemetry.'}

    frontend = PROJECT/'apps'/'frontend'/'dist'
    if serve_frontend and (frontend/'index.html').is_file():
        if (frontend/'assets').is_dir():
            app.mount('/assets',StaticFiles(directory=frontend/'assets'),name='assets')
        @app.get('/',include_in_schema=False)
        def home():
            return FileResponse(frontend/'index.html',headers={'Cache-Control':'no-cache','X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer','Content-Security-Policy':"default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data: blob:; worker-src 'self' blob:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'"})
        @app.get('/favicon.svg',include_in_schema=False)
        def favicon():
            return FileResponse(frontend/'favicon.svg',media_type='image/svg+xml')
    else:
        @app.get('/',include_in_schema=False)
        def home():
            return {'message':'LeanGraphAI API running. Build the frontend or use Vite development server on port 5173.'}
    return app


app = create_app()
