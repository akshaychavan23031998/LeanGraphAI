import { useRef } from 'react'
import { FileText, CloudUpload, RefreshCw, Trash2, Replace, Eye } from 'lucide-react'
import { useResource, useAction } from '../lib/hooks'
import { api, bytes, post } from '../lib/api'
import { useUI } from '../lib/store'
import type { Document, Documents } from '../lib/types'
import { Button, Empty, Loading, Page, Panel, QueryError, Status } from '../components/ui'
const invalidations = ['documents','overview','graph','tools','observability','inspector']
export default function DocumentsPage() {
  const q = useResource<Documents>('documents','/documents')
  const run = useAction()
  const input = useRef<HTMLInputElement>(null)
  const busy = useUI(s => s.busy)
  const notice = useUI(s => s.setNotice)
  const setCitation = useUI(s => s.setCitation)
  async function upload(files: FileList | null) {
    if (!files?.length) return
    const selected = Array.from(files)
    // One atomic batch; respect the server's bounded in-memory upload budget.
    if (selected.length>20 || selected.some(f=>f.size>25*1024**2) || selected.reduce((n,f)=>n+f.size,0)>25*1024**2) { useUI.getState().setError('Select at most 20 PDFs, 25 MiB combined per batch.'); return }
    const form = new FormData(); selected.forEach(file=>form.append('files',file))
    const result=await run(`Indexing ${selected.length} PDF(s)`,()=>api<Documents>('/documents/batch',{method:'POST',body:form}),invalidations)
    if(result) notice(`Published workspace revision ${result.revision}. All documents and both derived stores are synchronized.`)
  }
  async function replace(doc: Document, file: File | undefined) {
    if (!file) return
    const form=new FormData(); form.append('file',file)
    const result=await run(`Replacing ${doc.filename}`,()=>api<Documents>(`/documents/${doc.id}`,{method:'PUT',body:form}),invalidations)
    if(result) notice(`Published revision ${result.revision}.`)
  }
  async function remove(doc: Document) {
    if(!window.confirm(`Delete ${doc.filename} from this application workspace? This does not delete your original local file.`)) return
    const result=await run(`Removing ${doc.filename}`,()=>api<Documents>(`/documents/${doc.id}`,{method:'DELETE'}),invalidations)
    if(result) notice(`Document removed. Revision ${result.revision}.`)
  }
  return <Page eyebrow="Workspace / Documents" title="Document library" subtitle="Manage the source PDFs behind your vector index and knowledge graph." action={<Button className="secondary" onClick={async()=>{const result=await run('Rebuilding indexes',()=>post<Documents>('/documents/rebuild',{}),invalidations); if(result)notice(`Rebuilt revision ${result.revision}.`)}}><RefreshCw size={16}/> Rebuild indexes</Button>}>
    <Panel><div className="upload-zone" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();if(!busy)void upload(e.dataTransfer.files)}}><CloudUpload size={40}/><h2>Upload PDF documents</h2><p>Drag and drop or browse. Up to 20 text-based PDFs and 25 MiB per batch.</p><Button onClick={()=>input.current?.click()}>Choose PDFs</Button><input ref={input} type="file" multiple accept="application/pdf,.pdf" hidden onChange={e=>{void upload(e.target.files);e.target.value=''}}/><small>Private files stay in the application workspace. Encrypted or scanned-only documents may be rejected.</small></div></Panel>
    <Panel title="Indexed documents" subtitle={q.data?`${q.data.documents.length} / 20 documents · revision ${q.data.revision} · ${bytes(q.data.documents.reduce((n,d)=>n+d.size,0))} stored`:undefined} action={<Button className="secondary" onClick={()=>void q.refetch()}>Refresh</Button>}>
      {q.isPending?<Loading/>:q.isError?<QueryError error={q.error} retry={()=>void q.refetch()}/>:!q.data?.documents.length?<Empty title="Your library is empty" detail="Upload a PDF to initialize the vector and graph indexes."/>:<div className="table-scroll"><table><thead><tr><th>Document</th><th>Pages</th><th>Chunks</th><th>Version</th><th>Size</th><th>Status</th><th>Actions</th></tr></thead><tbody>{q.data.documents.map(doc=><tr key={doc.id}><td><span className="inline"><FileText size={17}/><b>{doc.filename}</b></span></td><td>{doc.pages}</td><td>{doc.chunks}</td><td>{doc.version}</td><td>{bytes(doc.size)}</td><td><Status status="ready"/></td><td><div className="inline"><button className="icon-button" title="View PDF" aria-label={`View ${doc.filename}`} onClick={()=>setCitation({citation_id:'PDF',document_id:doc.engine_document_id,filename:doc.filename,page_number:1,document_version:doc.version,content_hash:doc.sha256,chunk_id:'',start_char:0,end_char:0})}><Eye size={17}/></button><label className={`icon-button file-label ${busy?'disabled':''}`} title="Replace PDF"><Replace size={17}/><input type="file" accept="application/pdf,.pdf" disabled={!!busy} aria-label={`Replace ${doc.filename}`} onChange={e=>{void replace(doc,e.target.files?.[0]);e.target.value=''}}/></label><button disabled={!!busy} className="icon-button danger-text" aria-label={`Delete ${doc.filename}`} onClick={()=>void remove(doc)}><Trash2 size={17}/></button></div></td></tr>)}</tbody></table></div>}
    </Panel><p className="muted">A document mutation builds a new complete snapshot before publishing it. A failed build preserves the previous published manifest. Large collections may take longer to rebuild.</p>
  </Page>
}
