import { useState } from 'react'
import { Send, MessageSquare, Trash2, History, ShieldCheck } from 'lucide-react'
import { useAction, useResource } from '../lib/hooks'
import { api, post } from '../lib/api'
import { useUI } from '../lib/store'
import type { Answer, Documents, Mode, Model } from '../lib/types'
import { AnswerCard } from '../components/Evidence'
import { Button, Empty, Page, Panel } from '../components/ui'
const modes: Mode[]=['auto','vector','graph','hybrid']
export default function AssistantPage() {
  const [question,setQuestion]=useState('')
  const [mode,setMode]=useState<Mode>('auto')
  const [generation,setGeneration]=useState(false)
  const [save,setSave]=useState(false)
  const messages=useUI(s=>s.messages)
  const add=useUI(s=>s.addMessage)
  const setMessages=useUI(s=>s.setMessages)
  const models=useResource<Model[]>('models','/models')
  const docs=useResource<Documents>('documents','/documents')
  const run=useAction()
  const enabledFast=models.data?.some(m=>m.enabled && m.role==='fast') ?? false
  async function ask() {
    if(!question.trim())return
    const value=question.trim()
    const result=await run('Answering from current corpus',()=>post<Answer>('/ask',{question:value,mode,allow_generation:generation&&enabledFast,save_history:save}),['observability'])
    if(result){add(result);setQuestion('')}
  }
  async function history() {
    const result=await run('Loading saved chat',()=>api<{messages:Answer[]}>('/history'))
    if(result)setMessages(result.messages)
  }
  return <Page eyebrow="Intelligence / Assistant" title="Document AI assistant" subtitle="Answers are grounded in your active document snapshot. Unsupported claims should be abstained from rather than guessed." action={<div className="inline"><Button className="secondary" onClick={()=>void history()}><History size={16}/> Load saved chat</Button><Button className="secondary" onClick={async()=>{if(window.confirm('Clear this session and saved chat history?')){const result=await run('Clearing chat',()=>api<{cleared:boolean}>('/history',{method:'DELETE'}));if(result)setMessages([])}}}><Trash2 size={16}/> Clear</Button></div>}>
    <Panel className="chat-panel"><div className="chat-toolbar"><div className="segmented" aria-label="Retrieval mode">{modes.map(m=><button type="button" key={m} onClick={()=>setMode(m)} className={mode===m?'selected':''} aria-pressed={mode===m}>{m}</button>)}</div><span className="tag"><ShieldCheck size={14}/> {generation&&enabledFast?'Local LLM opt-in':'No generation'}</span></div><div className="chat-feed">{!messages.length?<Empty title="Ask your first question" detail="Upload your documents first, then ask about a fact or relationship in them. Each question is independent; prior messages are not sent as model context."/>:messages.map((answer,i)=><div key={i} className="chat-turn"><div className="user-question"><MessageSquare size={16}/><p>{answer.question}</p></div>{answer.workspace_revision!==undefined && docs.data && answer.workspace_revision!==docs.data.revision && <p className="warning-text">Historical answer from revision {answer.workspace_revision}. A removed or replaced source may no longer be viewable.</p>}<AnswerCard answer={answer}/></div>)}</div><form className="composer" onSubmit={e=>{e.preventDefault();void ask()}}><label className="sr-only" htmlFor="question">Question</label><textarea id="question" value={question} onChange={e=>setQuestion(e.target.value)} placeholder="Ask a question about your indexed documents…" maxLength={1024} rows={3}/><div className="row-between wrap"><div className="inline wrap"><label className="check"><input type="checkbox" checked={generation&&enabledFast} disabled={!enabledFast} onChange={e=>setGeneration(e.target.checked)}/> Allow registered local LLM</label><label className="check"><input type="checkbox" checked={save} onChange={e=>setSave(e.target.checked)}/> Save chat on disk</label></div><Button type="submit" disabled={!question.trim()}><Send size={16}/> Ask</Button></div><p className="muted">{enabledFast?'Generation is opt-in and only used on routes that require it.':'To opt in to generation, register an enabled fast-role model in Models.'} Saved chat contains source text; off by default.</p></form></Panel>
  </Page>
}
