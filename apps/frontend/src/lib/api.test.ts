import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, bytes, ms, pct, post, sourcePath } from './api'

afterEach(()=>vi.unstubAllGlobals())
describe('local API boundary',()=>{
  it('formats unknown metrics as unknown, not zero',()=>{
    expect(bytes(null)).toBe('—');expect(bytes(1024)).toBe('1.0 KiB');expect(ms(0)).toBe('0.0 ms');expect(pct(null)).toBe('—');expect(pct(.5)).toBe('50.0%')
  })
  it('binds a source link to document identity and content hash',()=>{
    expect(sourcePath({document_id:'abc',content_hash:'xyz'})).toBe('/sources/abc/xyz')
  })
  it('uses local API and required mutation header',async()=>{
    const fetcher=vi.fn(async()=>new Response(JSON.stringify({status:'ok'}),{status:200,headers:{'Content-Type':'application/json'}}))
    vi.stubGlobal('fetch',fetcher)
    await expect(post('/ask',{question:'test'})).resolves.toEqual({status:'ok'})
    expect(fetcher).toHaveBeenCalledTimes(1)
    const [path,options]=fetcher.mock.calls[0] as unknown as [string,RequestInit]
    expect(path).toBe('/api/v1/ask');expect(new Headers(options.headers).get('X-LeanGraphAI')).toBe('local')
  })
  it('propagates API error and continues after rejection',async()=>{
    vi.stubGlobal('fetch',vi.fn().mockResolvedValueOnce(new Response('{"detail":"Application busy"}',{status:409})).mockResolvedValueOnce(new Response('{"status":"ok"}',{status:200})))
    await expect(api('/documents')).rejects.toThrow('Application busy');await expect(api('/health')).resolves.toEqual({status:'ok'})
  })
  it('serializes concurrent browser requests',async()=>{
    let active=0,peak=0
    vi.stubGlobal('fetch',vi.fn(async()=>{active++;peak=Math.max(peak,active);await new Promise(r=>setTimeout(r,5));active--;return new Response('{}',{status:200})}))
    await Promise.all([api('/health'),api('/documents'),api('/overview')]);expect(peak).toBe(1)
  })
})
