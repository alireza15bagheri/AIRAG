/**
 * Grounded Q&A state for the chat panel (step 9.3).
 *
 * Owns the last ``POST /query`` response, the loading flag and the error
 * message. Requests are guarded against unmount and ignored while another
 * question is already in flight, so rapid submits cannot interleave answers.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { apiClient } from '../api'
import type { ApiClient, QueryResponse } from '../api'

export interface UseChatOptions {
  client?: ApiClient
}

export interface UseChatResult {
  /** Last grounded answer, or ``null`` before the first question. */
  response: QueryResponse | null
  loading: boolean
  error: string | null
  ask: (question: string) => Promise<void>
  reset: () => void
  clearError: () => void
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function useChat(options: UseChatOptions = {}): UseChatResult {
  const client = options.client ?? apiClient
  const [response, setResponse] = useState<QueryResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const mounted = useRef(true)
  const inFlight = useRef(false)

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])

  const ask = useCallback(
    async (question: string) => {
      const cleaned = question.trim()
      if (!cleaned || inFlight.current) {
        return
      }
      inFlight.current = true
      setLoading(true)
      setError(null)
      setResponse(null)
      try {
        const answer = await client.query({ question: cleaned })
        if (mounted.current) {
          setResponse(answer)
        }
      } catch (err) {
        if (mounted.current) {
          setError(messageOf(err))
        }
      } finally {
        inFlight.current = false
        if (mounted.current) {
          setLoading(false)
        }
      }
    },
    [client],
  )

  const reset = useCallback(() => {
    setResponse(null)
    setError(null)
  }, [])

  const clearError = useCallback(() => setError(null), [])

  return { response, loading, error, ask, reset, clearError }
}
