import { useQuery, useQueryClient } from '@tanstack/react-query'
import { api, errorMessage } from './api'
import { useUI } from './store'

export function useResource<T>(name: string, path: string, enabled = true) {
  return useQuery({ queryKey: [name, path], queryFn: () => api<T>(path), enabled, retry: false, staleTime: 15000, refetchOnWindowFocus: false })
}
export function useAction() {
  const client = useQueryClient()
  return async function run<T>(label: string, fn: () => Promise<T>, invalidate: string[] = []): Promise<T | undefined> {
    if (useUI.getState().busy) return undefined
    const ui = useUI.getState()
    ui.setBusy(label); ui.setError(null); ui.setNotice(null)
    try {
      const value = await fn()
      for (const key of invalidate) void client.invalidateQueries({ queryKey: [key] })
      return value
    } catch (e) {
      ui.setError(errorMessage(e)); return undefined
    } finally { ui.setBusy(null) }
  }
}
