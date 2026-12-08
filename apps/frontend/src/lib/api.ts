import type { Citation } from './types'

// The server deliberately admits a single operation. Serialize this client's
// requests too, including reads from multiple mounted React Query observers.
let tail: Promise<unknown> = Promise.resolve()
function queued<T>(operation: () => Promise<T>): Promise<T> {
  const next = tail.then(operation, operation)
  tail = next.catch(() => undefined)
  return next
}

async function checked(path: string, options: RequestInit = {}) {
  const headers = new Headers(options.headers)
  headers.set('X-LeanGraphAI', 'local')
  if (typeof options.body === 'string') headers.set('Content-Type', 'application/json')
  const response = await fetch(`/api/v1${path}`, { ...options, headers, credentials: 'same-origin', cache: 'no-store' })
  if (!response.ok) {
    const detail: unknown = await response.json().catch(() => null)
    const message = detail && typeof detail === 'object' && 'detail' in detail && typeof detail.detail === 'string' ? detail.detail : `Request failed (${response.status})`
    throw new Error(message)
  }
  return response
}
export function api<T>(path: string, options: RequestInit = {}): Promise<T> {
  return queued(async () => (await checked(path, options)).json() as Promise<T>)
}
export function post<T>(path: string, body: unknown) {
  return api<T>(path, { method: 'POST', body: JSON.stringify(body) })
}
export function put<T>(path: string, body: unknown) {
  return api<T>(path, { method: 'PUT', body: JSON.stringify(body) })
}
export function sourcePath(c: Pick<Citation, 'document_id' | 'content_hash'>) {
  return `/sources/${encodeURIComponent(c.document_id)}/${encodeURIComponent(c.content_hash)}`
}
export function sourceBytes(c: Pick<Citation, 'document_id' | 'content_hash'>) {
  return queued(async () => (await checked(sourcePath(c))).arrayBuffer())
}
export function bytes(n: number | null | undefined) {
  if (n == null) return '—'
  if (n < 1024) return `${n} B`
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KiB`
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MiB`
  return `${(n / 1024 ** 3).toFixed(2)} GiB`
}
export function ms(n: number | undefined) { return n == null ? '—' : `${n.toFixed(1)} ms` }
export function pct(n: number | null | undefined) { return n == null ? '—' : `${(n * 100).toFixed(1)}%` }
export function errorMessage(e: unknown) { return e instanceof Error ? e.message : 'Unexpected application error.' }
