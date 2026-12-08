import { afterEach, describe, expect, it } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import '@testing-library/jest-dom/vitest'
import { AnswerCard } from './Evidence'
import { useUI } from '../lib/store'
import type { Answer, Citation } from '../lib/types'
const citation:Citation={citation_id:'S1',document_id:'doc',filename:'source.pdf',page_number:2,document_version:1,content_hash:'hash',chunk_id:'chunk',start_char:0,end_char:8}
const answer:Answer={question:'Who?',mode:'auto',status:'answered',answer:'Example',reason:'Fixture only',citations:[citation],evidence:[{citation,text:'Evidence',channels:['literal'],similarity:null,supports_answer:true}],paths:[],elapsed_ms:5,embedding_calls:0,vector_queries:0,graph_searches:0,llm_calls:0,tokens:0,literal_scan_chunks:1}
afterEach(()=>{cleanup();useUI.getState().setCitation(null)})
describe('source-grounded result display',()=>{
  it('renders exact source page and opens the selected citation',()=>{
    render(<AnswerCard answer={answer} compact/>);expect(screen.getByText('Example')).toBeInTheDocument();fireEvent.click(screen.getByRole('button',{name:/source.pdf/}));expect(useUI.getState().citation).toEqual(citation)
  })
  it('shows abstention without manufacturing answer citations',()=>{
    render(<AnswerCard answer={{...answer,status:'unresolved',answer:'Insufficient evidence',citations:[],evidence:[]}}/>);expect(screen.getByText('Insufficient evidence')).toBeInTheDocument();expect(screen.queryByRole('button',{name:/source.pdf/})).not.toBeInTheDocument()
  })
})
