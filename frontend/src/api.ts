export type Session = { thread: string; token: string }
export type Trace = {
  source: string
  tool: string
  total_ms: number
  outcome: string
  ms?: number
  tokens?: number
  retrieval?: { method: string; ms: number; hits?: number }[]
}
export type Snapshot = {
  messages: [string, string][]
  environment: string
  resolved: string[]
  draft: string | null
  events: Trace[]
}

export class ApiError extends Error {
  constructor(readonly status: number, message: string) { super(message) }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, { ...init, cache: 'no-store' })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const message = typeof body?.detail === 'string' ? body.detail : '客服服务暂时不可用'
    throw new ApiError(response.status, message)
  }
  return response.json() as Promise<T>
}

export const createSession = () => request<Session>('/sessions', { method: 'POST' })

export const getHistory = (session: Session) =>
  request<Snapshot>('/sessions/' + encodeURIComponent(session.thread), {
    headers: { Authorization: 'Bearer ' + session.token },
  })

export const sendTurn = (session: Session, message: string, draft: Snapshot['draft']) =>
  request<{ content: string; draft: Snapshot['draft']; trace: Trace }>(
    '/sessions/' + encodeURIComponent(session.thread) + '/chat',
    {
      method: 'POST',
      headers: { Authorization: 'Bearer ' + session.token, 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, draft }),
    },
  )
