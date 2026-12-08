import { create } from 'zustand'
import type { Answer, Citation } from './types'

type UI = { busy: string | null; error: string | null; notice: string | null; citation: Citation | null; messages: Answer[]; setBusy: (s: string | null) => void; setError: (s: string | null) => void; setNotice: (s: string | null) => void; setCitation: (c: Citation | null) => void; addMessage: (a: Answer) => void; setMessages: (a: Answer[]) => void }
export const useUI = create<UI>(set => ({ busy: null, error: null, notice: null, citation: null, messages: [],
  setBusy: busy => set({ busy }), setError: error => set({ error }), setNotice: notice => set({ notice }),
  setCitation: citation => set({ citation }), addMessage: message => set(s => ({ messages: [...s.messages, message].slice(-30) })), setMessages: messages => set({ messages: messages.slice(-30) }),
}))
