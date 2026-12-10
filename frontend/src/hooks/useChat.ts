/**
 * Grounded Q&A state for the chat panel (steps 9.3-9.4).
 *
 * Owns the last ``POST /query`` response, the loading/error state and the
 * browser-persisted conversation history. Requests are guarded against unmount
 * and ignored while another question is already in flight, so rapid submits
 * cannot interleave answers. Every successful answer is prepended to history
 * and written to ``localStorage``; restoring an entry replays its stored
 * response without another API call.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { apiClient } from '../api'
import type { ApiClient, QueryResponse } from '../api'
import {
  MAX_CHAT_HISTORY_ENTRIES,
  createConversationEntry,
  getDefaultHistoryStorage,
  prependConversationEntry,
  readConversationHistory,
  writeConversationHistory,
} from '../lib/chatHistory'
import type { ConversationEntry, HistoryStorage } from '../lib/chatHistory'

export interface UseChatOptions {
  client?: ApiClient
  /**
   * Override browser storage; pass ``null`` to disable persistence. Tests
   * inject a fake ``Storage`` so no real browser state is touched.
   */
  storage?: HistoryStorage | null
  maxHistoryEntries?: number
  /** Deterministic entry ID/time hooks for tests. */
  idFactory?: () => string
  now?: () => string
}

export interface UseChatResult {
  /** Last grounded answer, or ``null`` before the first question. */
  response: QueryResponse | null
  loading: boolean
  error: string | null
  /** Persisted history, newest first. */
  history: ConversationEntry[]
  activeHistoryId: string | null
  ask: (question: string) => Promise<void>
  restore: (entry: ConversationEntry) => void
  removeHistory: (id: string) => void
  clearHistory: () => void
  reset: () => void
  clearError: () => void
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function useChat(options: UseChatOptions = {}): UseChatResult {
  const client = options.client ?? apiClient
  const storage =
    options.storage === undefined ? getDefaultHistoryStorage() : options.storage
  const maxHistoryEntries = options.maxHistoryEntries ?? MAX_CHAT_HISTORY_ENTRIES
  const idFactory = options.idFactory
  const now = options.now
  const [response, setResponse] = useState<QueryResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [history, setHistory] = useState<ConversationEntry[]>(() =>
    readConversationHistory(storage, maxHistoryEntries),
  )
  const [activeHistoryId, setActiveHistoryId] = useState<string | null>(null)
  const mounted = useRef(true)
  const inFlight = useRef(false)

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])

  // Persist every history change (including normalization on first mount).
  useEffect(() => {
    writeConversationHistory(storage, history)
  }, [history, storage])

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
      setActiveHistoryId(null)
      try {
        const answer = await client.query({ question: cleaned })
        if (mounted.current) {
          const entry = createConversationEntry(answer, {
            id: idFactory ? idFactory() : undefined,
            createdAt: now ? now() : undefined,
          })
          setResponse(answer)
          setHistory((current) =>
            prependConversationEntry(current, entry, maxHistoryEntries),
          )
          setActiveHistoryId(entry.id)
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
    [client, idFactory, maxHistoryEntries, now],
  )

  const restore = useCallback((entry: ConversationEntry) => {
    if (inFlight.current) {
      return
    }
    setResponse(entry.response)
    setError(null)
    setActiveHistoryId(entry.id)
  }, [])

  const removeHistory = useCallback(
    (id: string) => {
      setHistory((current) => current.filter((entry) => entry.id !== id))
      if (activeHistoryId === id) {
        setActiveHistoryId(null)
        setResponse(null)
      }
    },
    [activeHistoryId],
  )

  const clearHistory = useCallback(() => {
    setHistory([])
    setActiveHistoryId(null)
    setResponse(null)
  }, [])

  const reset = useCallback(() => {
    setResponse(null)
    setError(null)
    setActiveHistoryId(null)
  }, [])

  const clearError = useCallback(() => setError(null), [])

  return {
    response,
    loading,
    error,
    history,
    activeHistoryId,
    ask,
    restore,
    removeHistory,
    clearHistory,
    reset,
    clearError,
  }
}
