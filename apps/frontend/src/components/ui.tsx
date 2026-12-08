import type { ReactNode, ButtonHTMLAttributes } from 'react'
import { clsx } from 'clsx'
import { twMerge } from 'tailwind-merge'
import { useUI } from '../lib/store'
import { errorMessage } from '../lib/api'

export function Button({ className, children, disabled, ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { children: ReactNode }) {
  const busy = useUI(s => s.busy)
  return <button className={twMerge(clsx('button', className))} disabled={disabled || !!busy} {...props}>{children}</button>
}
export function Panel({ title, subtitle, children, action, className }: { title?: string; subtitle?: string; children: ReactNode; action?: ReactNode; className?: string }) {
  return <section className={clsx('panel',className)}>{(title || action) && <div className="panel-header"><div><h2>{title}</h2>{subtitle && <p className="muted">{subtitle}</p>}</div>{action}</div>}{children}</section>
}
export function Page({ eyebrow, title, subtitle, children, action }: { eyebrow: string; title: string; subtitle: string; children: ReactNode; action?: ReactNode }) {
  return <div className="page"><header className="page-heading"><div><span className="eyebrow">{eyebrow}</span><h1>{title}</h1><p>{subtitle}</p></div>{action}</header>{children}</div>
}
export function Status({ status }: { status: string }) {
  const good = ['ok','answered','completed','enabled','ready','pass'].includes(status.toLowerCase())
  const bad = ['error','failed','conflict','rejected','tool_error','regression'].includes(status.toLowerCase())
  return <span className={clsx('status', good && 'good', bad && 'bad')}><span className="status-dot"/>{status.replaceAll('_',' ')}</span>
}
export function Loading({ children = 'Loading local data…' }: { children?: ReactNode }) { return <p className="muted loading"><span className="spinner"/>{children}</p> }
export function Empty({ title, detail }: { title: string; detail: string }) { return <div className="empty"><h3>{title}</h3><p>{detail}</p></div> }
export function QueryError({ error, retry }: { error: unknown; retry?: () => void }) { return <div role="alert" className="error-box"><strong>{errorMessage(error)}</strong>{retry && <Button className="secondary" onClick={retry}>Retry</Button>}</div> }
export function Stat({ label, value, detail }: { label: string; value: ReactNode; detail?: string }) { return <div className="stat"><span>{label}</span><strong>{value}</strong>{detail && <small>{detail}</small>}</div> }
export function JsonView({ value }: { value: unknown }) { return <pre className="json">{JSON.stringify(value, null, 2)}</pre> }
