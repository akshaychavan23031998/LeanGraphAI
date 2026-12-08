import { useEffect, useRef, useState } from 'react'
import type { PDFDocumentProxy } from 'pdfjs-dist'
import { X, ChevronLeft, ChevronRight, ExternalLink } from 'lucide-react'
import { sourceBytes, sourcePath, errorMessage } from '../lib/api'
import type { Citation } from '../lib/types'

export default function PdfViewer({ citation, close }: { citation: Citation; close: () => void }) {
  const [document, setDocument] = useState<PDFDocumentProxy | null>(null)
  const [page, setPage] = useState(citation.page_number)
  const [error, setError] = useState<string | null>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => { const d=dialog.current; d?.showModal(); return () => d?.close() }, [])
  useEffect(() => {
    let disposed = false
    let task: ReturnType<typeof import('pdfjs-dist')['getDocument']> | undefined
    async function load() {
      try {
        const [pdfjs, worker, buffer] = await Promise.all([import('pdfjs-dist'), import('pdfjs-dist/build/pdf.worker.min.mjs?url'), sourceBytes(citation)])
        if (disposed) return
        pdfjs.GlobalWorkerOptions.workerSrc = worker.default
        task = pdfjs.getDocument({ data: new Uint8Array(buffer) })
        const result = await task.promise
        if (disposed) return
        setDocument(result); setPage(Math.min(citation.page_number, result.numPages))
      } catch (e) { if (!disposed) setError(errorMessage(e)) }
    }
    void load()
    return () => { disposed = true; if (task) void task.destroy().catch(() => undefined) }
  }, [citation])
  useEffect(() => {
    if (!document || !canvas.current) return
    let disposed = false
    let render: ReturnType<Awaited<ReturnType<PDFDocumentProxy['getPage']>>['render']> | undefined
    async function draw() {
      try {
        const pdfPage = await document!.getPage(page)
        const target = canvas.current
        if (disposed || !target) return
        const base = pdfPage.getViewport({ scale: 1 })
        const viewport = pdfPage.getViewport({ scale: Math.min(1.7, 950 / base.width, 1800 / base.height) })
        target.width = Math.ceil(viewport.width); target.height = Math.ceil(viewport.height)
        const context = target.getContext('2d')
        if (!context) throw new Error('Canvas unavailable')
        render = pdfPage.render({ canvas: target, canvasContext: context, viewport } as Parameters<typeof pdfPage.render>[0])
        await render.promise
      } catch (e) { if (!disposed) setError(errorMessage(e)) }
    }
    void draw()
    return () => { disposed = true; render?.cancel() }
  }, [document, page])
  return <dialog ref={dialog} className="pdf-dialog" onCancel={e => { e.preventDefault(); close() }}><div className="pdf-toolbar"><div><strong>{citation.filename}</strong><p className="muted">Source citation · exact content hash</p></div><div className="inline"><a href={`/api/v1${sourcePath(citation)}#page=${page}`} target="_blank" rel="noreferrer" className="button secondary"><ExternalLink size={15}/> Open PDF</a><button className="icon-button" onClick={close} aria-label="Close PDF"><X size={20}/></button></div></div><div className="pdf-nav"><button className="icon-button" disabled={page<=1 || !document} onClick={()=>setPage(p=>p-1)} aria-label="Previous page"><ChevronLeft size={20}/></button><span>Page {page} / {document?.numPages ?? '—'}</span><button className="icon-button" disabled={!document || page>=document.numPages} onClick={()=>setPage(p=>p+1)} aria-label="Next page"><ChevronRight size={20}/></button></div>{error?<div role="alert" className="error-box">{error}. Use Open PDF if the original source is still available.</div>:!document?<p className="loading muted">Opening original source…</p>:null}<div className="pdf-canvas"><canvas ref={canvas} aria-label={`PDF page ${page}`}/></div></dialog>
}
