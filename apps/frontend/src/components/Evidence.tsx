import { BookOpen, ChevronDown, GitBranch } from 'lucide-react'
import { bytes, ms } from '../lib/api'
import { useUI } from '../lib/store'
import type { Answer, Citation, GraphPath } from '../lib/types'
import { Status } from './ui'

export function SourceButton({ citation }: { citation: Citation }) {
  const open = useUI(s => s.setCitation)
  return <button className="source" onClick={() => open(citation)} title={`${citation.filename} · page ${citation.page_number}`}><BookOpen size={14}/><span>[{citation.citation_id}] {citation.filename} · p. {citation.page_number}</span></button>
}
export function Paths({ paths }: { paths: GraphPath[] }) {
  if (!paths.length) return null
  return <div className="paths"><h3><GitBranch size={16}/> Graph paths</h3>{paths.map((path,i) => <div className="path" key={i}>{path.nodes.map((n,j) => <span key={`${n.entity_id}-${j}`} className="path-segment">{j>0 && <span className="edge-label">{path.edges[j-1]?.direction==='incoming'?'←':'→'} {path.edges[j-1]?.predicate.replaceAll('_',' ')}</span>}<span className="node-pill">{n.name}</span></span>)}</div>)}</div>
}
export function AnswerCard({ answer: a, compact = false }: { answer: Answer; compact?: boolean }) {
  const support = new Set(a.citations.map(c => `${c.chunk_id}:${c.start_char}:${c.end_char}`))
  return <article className="answer-card"><div className="answer-meta"><Status status={a.status}/><span className="tag">{a.mode.toUpperCase()}</span><span className="muted">{ms(a.elapsed_ms)}</span>{a.workspace_revision!=null && <span className="muted">Revision {a.workspace_revision}</span>}</div>
    {a.selected_route && <div className="metrics-inline"><span>Selected route <b>{a.selected_route}</b></span><span>Fallback <b>{a.fallback_attempted?'attempted':'not attempted'}</b></span></div>}{a.fallback_reason && <p className="muted">Fallback reason: {a.fallback_reason}</p>}
    <p className="answer-text">{a.answer}</p><p className="muted">{a.reason}</p>
    <div className="source-list">{a.citations.map((c,i) => <SourceButton key={`${c.chunk_id}-${i}`} citation={c}/>)}</div>
    <Paths paths={a.paths}/>
    <div className="metrics-inline"><span>Embeddings <b>{a.embedding_calls}</b></span><span>Vector <b>{a.vector_queries}</b></span><span>Graph <b>{a.graph_searches}</b></span><span>LLM <b>{a.llm_calls}</b></span><span>Tokens <b>{a.tokens}</b></span>{a.vector_source && <span>Retrieval <b>{a.vector_source}</b></span>}</div>
    {!compact && a.evidence.length>0 && <details><summary><ChevronDown size={14}/> Retrieved evidence ({a.evidence.length})</summary><div className="evidence-list">{a.evidence.map((e,i) => <div key={`${e.citation.chunk_id}-${i}`} className="evidence"><div className="row-between"><SourceButton citation={e.citation}/><span className="tag">{support.has(`${e.citation.chunk_id}:${e.citation.start_char}:${e.citation.end_char}`)?'Answer support':'Context only'} · {e.channels.join(' + ')}{e.similarity!=null?` · similarity ${e.similarity.toFixed(4)}`:''}</span></div><p>{e.text}</p></div>)}</div></details>}
    {!compact && !!a.inference_events?.length && <details><summary>Inference decisions</summary>{a.inference_events.map((event,i) => <div className="trace-line" key={`${event}-${i}`}>{event.replaceAll('_',' ')}</div>)}{!!a.inference_events_dropped && <p className="muted">{a.inference_events_dropped} decisions omitted by the capture limit.</p>}</details>}
    {!compact && a.trace && <details><summary>Execution trace</summary>{a.trace.events.map(e => <div key={e.span_id} className="trace-line">{e.operation} · {e.status} · {ms(e.elapsed_ms)} wall · {ms(e.cpu_ms)} CPU · {bytes(e.rss_end)} sampled RSS</div>)}</details>}
    {a.history_saved === false && <p className="muted">History was not saved (storage or size limit).</p>}
  </article>
}
