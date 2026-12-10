import { useState } from 'react'
import { apiClient } from './api'
import './App.css'

type HealthState =
  | { kind: 'idle' }
  | { kind: 'loading' }
  | { kind: 'ok'; message: string }
  | { kind: 'error'; message: string }

function App() {
  const [health, setHealth] = useState<HealthState>({ kind: 'idle' })

  async function checkHealth() {
    setHealth({ kind: 'loading' })
    try {
      const response = await apiClient.health()
      setHealth({
        kind: 'ok',
        message: `${response.status} - ${response.app} v${response.version}`,
      })
    } catch (error) {
      setHealth({
        kind: 'error',
        message: error instanceof Error ? error.message : String(error),
      })
    }
  }

  return (
    <main className="app">
      <h1>AIRAG</h1>
      <p>Retrieval-Augmented Generation frontend (Stage E scaffold).</p>
      <p className="api-url">
        API base URL: <code>{apiClient.baseUrl}</code>
      </p>
      <button type="button" onClick={checkHealth} disabled={health.kind === 'loading'}>
        {health.kind === 'loading' ? 'Checking...' : 'Check API health'}
      </button>
      {health.kind === 'ok' && <p className="status ok">API: {health.message}</p>}
      {health.kind === 'error' && <p className="status error">Error: {health.message}</p>}
    </main>
  )
}

export default App
