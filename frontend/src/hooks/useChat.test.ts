// @vitest-environment jsdom
/**
 * Unit tests for the chat hook (steps 9.3-9.4): ask/answer state, error
 * surfacing, blank/concurrent submissions, persisted history, restore,
 * removal, clearing and storage-failure fallbacks.
 */

import { act, renderHook, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import type { ApiClient, QueryResponse } from '../api'
import {
  CHAT_HISTORY_STORAGE_KEY,
  readConversationHistory,
  writeConversationHistory,
} from '../lib/chatHistory'
import type { ConversationEntry, HistoryStorage } from '../lib/chatHistory'
import { useChat } from './useChat'
import type { UseChatOptions } from './useChat'

class MemoryStorage implements HistoryStorage {
  private readonly values = new Map<string, string>()

  getItem(key: string): string | null {
    return this.values.get(key) ?? null
  }

  setItem(key: string, value: string): void {
    this.values.set(key, value)
  }

  removeItem(key: string): void {
    this.values.delete(key)
  }
}

function makeResponse(overrides: Partial<QueryResponse> = {}): QueryResponse {
  return {
    question: 'What is RAG?',
    answer: 'RAG retrieves chunks first [guide.md, 2].',
    citations: [{ source: 'guide.md', page: 2 }],
    refused: false,
    reason: 'grounded',
    best_score: 0.9,
    results: [
      {
        chunk_id: 'c1',
        source: 'guide.md',
        page: 2,
        score: 0.9,
        text: 'A RAG pipeline retrieves chunks before generation.',
      },
    ],
    model: 'fake-model',
    ...overrides,
  }
}

function makeEntry(id = 'h1', overrides: Partial<QueryResponse> = {}): ConversationEntry {
  return {
    id,
    createdAt: '2026-12-10T08:15:00Z',
    response: makeResponse(overrides),
  }
}

function makeClient(query = vi.fn().mockResolvedValue(makeResponse())): ApiClient {
  return { query } as unknown as ApiClient
}

function renderChat(
  client: ApiClient,
  options: Omit<UseChatOptions, 'client'> = {},
) {
  return renderHook(() => useChat({ client, storage: null, ...options }))
}

describe('useChat', () => {
  it('starts empty and idle', () => {
    const { result } = renderChat(makeClient())

    expect(result.current.response).toBeNull()
    expect(result.current.loading).toBe(false)
    expect(result.current.error).toBeNull()
    expect(result.current.history).toEqual([])
    expect(result.current.activeHistoryId).toBeNull()
  })

  it('asks the API and stores the grounded answer', async () => {
    const query = vi.fn().mockResolvedValue(makeResponse())
    const { result } = renderChat(makeClient(query))

    await act(async () => {
      await result.current.ask('  What is RAG?  ')
    })

    expect(query).toHaveBeenCalledWith({ question: 'What is RAG?' })
    expect(result.current.response?.answer).toBe('RAG retrieves chunks first [guide.md, 2].')
    expect(result.current.loading).toBe(false)
    expect(result.current.error).toBeNull()
    expect(result.current.history).toHaveLength(1)
  })

  it('ignores blank questions', async () => {
    const query = vi.fn().mockResolvedValue(makeResponse())
    const { result } = renderChat(makeClient(query))

    await act(async () => {
      await result.current.ask('   ')
    })

    expect(query).not.toHaveBeenCalled()
    expect(result.current.loading).toBe(false)
    expect(result.current.history).toEqual([])
  })

  it('surfaces request errors without keeping an answer or history', async () => {
    const query = vi.fn().mockRejectedValue(new Error('backend down'))
    const { result } = renderChat(makeClient(query))

    await act(async () => {
      await result.current.ask('What is RAG?')
    })

    expect(result.current.error).toBe('backend down')
    expect(result.current.response).toBeNull()
    expect(result.current.loading).toBe(false)
    expect(result.current.history).toEqual([])
  })

  it('ignores a second question while one is in flight', async () => {
    let resolveQuery!: (value: QueryResponse) => void
    const query = vi.fn(
      () =>
        new Promise<QueryResponse>((resolve) => {
          resolveQuery = resolve
        }),
    )
    const { result } = renderChat(makeClient(query))

    let first!: Promise<void>
    act(() => {
      first = result.current.ask('first')
    })
    await waitFor(() => expect(result.current.loading).toBe(true))

    act(() => {
      void result.current.ask('second')
    })

    expect(query).toHaveBeenCalledTimes(1)
    expect(query).toHaveBeenCalledWith({ question: 'first' })

    await act(async () => {
      resolveQuery(makeResponse())
      await first
    })

    expect(result.current.response?.question).toBe('What is RAG?')
    expect(result.current.loading).toBe(false)
    expect(result.current.history).toHaveLength(1)
  })

  it('clears the answer and error on reset but keeps history', async () => {
    const query = vi.fn().mockResolvedValue(makeResponse())
    const { result } = renderChat(makeClient(query))

    await act(async () => {
      await result.current.ask('What is RAG?')
    })
    expect(result.current.response).not.toBeNull()

    act(() => result.current.reset())

    expect(result.current.response).toBeNull()
    expect(result.current.error).toBeNull()
    expect(result.current.activeHistoryId).toBeNull()
    expect(result.current.history).toHaveLength(1)
  })

  it('clears a surfaced error', async () => {
    const query = vi.fn().mockRejectedValue(new Error('boom'))
    const { result } = renderChat(makeClient(query))

    await act(async () => {
      await result.current.ask('What is RAG?')
    })
    expect(result.current.error).toBe('boom')

    act(() => result.current.clearError())

    expect(result.current.error).toBeNull()
  })

  it('records answers newest first and persists them to storage', async () => {
    const storage = new MemoryStorage()
    const idFactory = vi.fn().mockReturnValueOnce('h1').mockReturnValueOnce('h2')
    const now = vi.fn(() => '2026-12-10T08:15:00Z')
    const query = vi
      .fn()
      .mockResolvedValueOnce(makeResponse())
      .mockResolvedValueOnce(makeResponse({ question: 'Second?', answer: 'Second.' }))
    const { result } = renderChat(makeClient(query), { storage, idFactory, now })

    await act(async () => {
      await result.current.ask('What is RAG?')
    })
    await act(async () => {
      await result.current.ask('Second?')
    })

    expect(result.current.history.map((entry) => entry.id)).toEqual(['h2', 'h1'])
    expect(result.current.history[0].response.question).toBe('Second?')
    expect(result.current.activeHistoryId).toBe('h2')
    expect(now).toHaveBeenCalledTimes(2)

    await waitFor(() => {
      expect(readConversationHistory(storage).map((entry) => entry.id)).toEqual(['h2', 'h1'])
    })
    expect(storage.getItem(CHAT_HISTORY_STORAGE_KEY)).not.toBeNull()
  })

  it('respects the configured history cap', async () => {
    const storage = new MemoryStorage()
    const query = vi
      .fn()
      .mockResolvedValueOnce(makeResponse())
      .mockResolvedValueOnce(makeResponse({ question: 'Second?' }))
    const { result } = renderChat(makeClient(query), {
      storage,
      maxHistoryEntries: 1,
    })

    await act(async () => {
      await result.current.ask('What is RAG?')
    })
    await act(async () => {
      await result.current.ask('Second?')
    })

    expect(result.current.history).toHaveLength(1)
    expect(result.current.history[0].response.question).toBe('Second?')
    await waitFor(() => expect(readConversationHistory(storage)).toHaveLength(1))
  })

  it('rehydrates persisted history on mount', () => {
    const storage = new MemoryStorage()
    const entry = makeEntry()
    writeConversationHistory(storage, [entry])

    const { result } = renderChat(makeClient(), { storage })

    expect(result.current.history).toEqual([entry])
    expect(result.current.response).toBeNull()
  })

  it('persists history across remounts', async () => {
    const storage = new MemoryStorage()
    const first = renderChat(makeClient(), { storage })

    await act(async () => {
      await first.result.current.ask('What is RAG?')
    })
    await waitFor(() => expect(readConversationHistory(storage)).toHaveLength(1))

    first.unmount()

    const second = renderChat(makeClient(), { storage })

    expect(second.result.current.history).toHaveLength(1)
    expect(second.result.current.history[0].response.question).toBe('What is RAG?')
  })

  it('restores a stored answer without calling the API', () => {
    const storage = new MemoryStorage()
    const entry = makeEntry()
    writeConversationHistory(storage, [entry])
    const query = vi.fn()
    const { result } = renderChat(makeClient(query), { storage })

    act(() => result.current.restore(entry))

    expect(query).not.toHaveBeenCalled()
    expect(result.current.response).toEqual(entry.response)
    expect(result.current.activeHistoryId).toBe('h1')
    expect(result.current.loading).toBe(false)
  })

  it('removes an active entry, clears its response and updates storage', async () => {
    const storage = new MemoryStorage()
    const first = makeEntry('h1')
    const second = makeEntry('h2', { question: 'Second?' })
    writeConversationHistory(storage, [first, second])
    const { result } = renderChat(makeClient(), { storage })

    act(() => result.current.restore(first))
    act(() => result.current.removeHistory('h1'))

    expect(result.current.history).toEqual([second])
    expect(result.current.response).toBeNull()
    expect(result.current.activeHistoryId).toBeNull()
    await waitFor(() =>
      expect(readConversationHistory(storage).map((entry) => entry.id)).toEqual(['h2']),
    )
  })

  it('removes a non-active entry without clearing the response', async () => {
    const storage = new MemoryStorage()
    const first = makeEntry('h1')
    const second = makeEntry('h2', { question: 'Second?' })
    writeConversationHistory(storage, [first, second])
    const { result } = renderChat(makeClient(), { storage })

    act(() => result.current.restore(first))
    act(() => result.current.removeHistory('h2'))

    expect(result.current.history).toEqual([first])
    expect(result.current.response).toEqual(first.response)
    expect(result.current.activeHistoryId).toBe('h1')
    await waitFor(() => expect(readConversationHistory(storage)).toEqual([first]))
  })

  it('clears all history and the displayed response', async () => {
    const storage = new MemoryStorage()
    writeConversationHistory(storage, [makeEntry('h1'), makeEntry('h2')])
    const { result } = renderChat(makeClient(), { storage })

    act(() => result.current.restore(result.current.history[0]))
    act(() => result.current.clearHistory())

    expect(result.current.history).toEqual([])
    expect(result.current.response).toBeNull()
    expect(result.current.activeHistoryId).toBeNull()
    await waitFor(() => expect(readConversationHistory(storage)).toEqual([]))
  })

  it('keeps an in-memory history when storage rejects writes', async () => {
    const broken: HistoryStorage = {
      getItem: () => null,
      setItem: () => {
        throw new Error('quota exceeded')
      },
      removeItem: () => undefined,
    }
    const { result } = renderChat(makeClient(), { storage: broken })

    await act(async () => {
      await result.current.ask('What is RAG?')
    })

    expect(result.current.history).toHaveLength(1)
    expect(result.current.error).toBeNull()
    expect(result.current.loading).toBe(false)
  })
})
