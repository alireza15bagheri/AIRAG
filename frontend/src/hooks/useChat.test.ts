// @vitest-environment jsdom
/**
 * Unit tests for the chat hook (step 9.3): ask/answer state, error surfacing,
 * blank and concurrent submissions, reset and error clearing.
 */

import { act, renderHook, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import type { ApiClient, QueryResponse } from '../api'
import { useChat } from './useChat'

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

function makeClient(query = vi.fn().mockResolvedValue(makeResponse())): ApiClient {
  return { query } as unknown as ApiClient
}

describe('useChat', () => {
  it('starts empty and idle', () => {
    const { result } = renderHook(() => useChat({ client: makeClient() }))

    expect(result.current.response).toBeNull()
    expect(result.current.loading).toBe(false)
    expect(result.current.error).toBeNull()
  })

  it('asks the API and stores the grounded answer', async () => {
    const query = vi.fn().mockResolvedValue(makeResponse())
    const { result } = renderHook(() => useChat({ client: makeClient(query) }))

    await act(async () => {
      await result.current.ask('  What is RAG?  ')
    })

    expect(query).toHaveBeenCalledWith({ question: 'What is RAG?' })
    expect(result.current.response?.answer).toBe('RAG retrieves chunks first [guide.md, 2].')
    expect(result.current.loading).toBe(false)
    expect(result.current.error).toBeNull()
  })

  it('ignores blank questions', async () => {
    const query = vi.fn().mockResolvedValue(makeResponse())
    const { result } = renderHook(() => useChat({ client: makeClient(query) }))

    await act(async () => {
      await result.current.ask('   ')
    })

    expect(query).not.toHaveBeenCalled()
    expect(result.current.loading).toBe(false)
  })

  it('surfaces request errors without keeping an answer', async () => {
    const query = vi.fn().mockRejectedValue(new Error('backend down'))
    const { result } = renderHook(() => useChat({ client: makeClient(query) }))

    await act(async () => {
      await result.current.ask('What is RAG?')
    })

    expect(result.current.error).toBe('backend down')
    expect(result.current.response).toBeNull()
    expect(result.current.loading).toBe(false)
  })

  it('ignores a second question while one is in flight', async () => {
    let resolveQuery!: (value: QueryResponse) => void
    const query = vi.fn(
      () =>
        new Promise<QueryResponse>((resolve) => {
          resolveQuery = resolve
        }),
    )
    const { result } = renderHook(() => useChat({ client: makeClient(query) }))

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
  })

  it('clears the answer and error on reset', async () => {
    const query = vi.fn().mockResolvedValue(makeResponse())
    const { result } = renderHook(() => useChat({ client: makeClient(query) }))

    await act(async () => {
      await result.current.ask('What is RAG?')
    })
    expect(result.current.response).not.toBeNull()

    act(() => result.current.reset())

    expect(result.current.response).toBeNull()
    expect(result.current.error).toBeNull()
  })

  it('clears a surfaced error', async () => {
    const query = vi.fn().mockRejectedValue(new Error('boom'))
    const { result } = renderHook(() => useChat({ client: makeClient(query) }))

    await act(async () => {
      await result.current.ask('What is RAG?')
    })
    expect(result.current.error).toBe('boom')

    act(() => result.current.clearError())

    expect(result.current.error).toBeNull()
  })
})
