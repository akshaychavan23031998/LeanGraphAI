import { useState } from 'react'
import { Layers } from 'lucide-react'
import { useAction } from '../lib/hooks'
import { post } from '../lib/api'
import type { Answer } from '../lib/types'
import { AnswerCard } from '../components/Evidence'
import { Button, Page, Panel } from '../components/ui'
export default function ComparePage(){const[question,setQuestion]=useState('');const[results,setResults]=useState<Answer[]>([]);const run=useAction();return <Page eyebrow="Intelligence / Retrieval" title="Retrieval playground" subtitle="Run the same question through Vector, Graph, Hybrid and Auto. Compare actual engine results, evidence and work counters."><Panel title="Compare routes" subtitle="Generation disabled. Shared exact cache may warm later routes; use the evaluation suite for controlled benchmarking."><form onSubmit={async e=>{e.preventDefault();const result=await run('Comparing four retrieval routes',()=>post<{results:Answer[]}>('/compare',{question:question.trim()}),['observability']);if(result)setResults(result.results)}}><label htmlFor="compare-question">Question</label><textarea id="compare-question" rows={3} maxLength={1024} value={question} onChange={e=>setQuestion(e.target.value)}/><Button type="submit" disabled={!question.trim()}><Layers size={17}/> Compare all four</Button></form></Panel><div className="two-col">{results.map(a=><AnswerCard key={a.mode} answer={a}/>)}</div></Page>}
