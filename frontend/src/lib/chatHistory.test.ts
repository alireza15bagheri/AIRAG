/**
 * Unit tests for conversation-history storage (step 9.4): normalization,
 * duplicate/cap handling, persistence and graceful storage failures.
 */

import { afterEach, describe, expect, it, vi } from 'vitest'
import type { QueryResponse } from '../api'
import {
  CHAT_HISTORY_STORAGE_KEY,
  createConversationEntry,
  getDefaultHistoryStorage,
  parseConversationHistory,
  prependConversationEntry,
  readConversationHistory,
  writeConversationHistory,
} from './chatHistory'
import type { ConversationEntry, HistoryStorage } from './chatHistory'

afterEach(() => {
  vi.unstubAllGlobals()
})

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

describe('parseConversationHistory', () => {
  it('rejects empty, malformed and non-array payloads', () => {
    expect(parseConversationHistory(null)).toEqual([])
    expect(parseConversationHistory('')).toEqual([])
    expect(parseConversationHistory('{not json')).toEqual([])
    expect(parseConversationHistory('{"id":"h1"}')).toEqual([])
  })

  it('normalizes valid entries and drops invalid or duplicate records', () => {
    const raw = JSON.stringify([
      {
        id: 'h1',
        createdAt: '2026-12-10T08:15:00Z',
        response: {
          question: 'What is RAG?',
          answer: 'Grounded answer.',
          citations: [
            { source: 'guide.md', page: 2 },
            { source: 'bad.md', page: -1 },
            { source: '', page: 1 },
          ],
          refused: false,
          reason: 'grounded',
          best_score: 0.9,
          results: [
            { chunk_id: 'c1', source: 'guide.md', page: 2, score: 0.9, text: 'passage' },
            { chunk_id: '', source: 'bad.md', score: 0.1 },
            { chunk_id: 'c2', score: 'high' },
            { chunk_id: 'c3', score: 0.25 },
          ],
          model: 'fake-model',
        },
      },
      { id: 'h1', createdAt: '2026-12-10T09:00:00Z', response: makeResponse() },
      {
        id: 'h2',
        createdAt: '2026-12-10T10:00:00Z',
        response: { question: 'Second?', answer: 'Second answer.' },
      },
      { id: 3, createdAt: 'nope', response: makeResponse() },
      { id: 'h4', createdAt: '2026-12-10T11:00:00Z', response: { question: ' ' } },
    ])

    const entries = parseConversationHistory(raw)

    expect(entries).toHaveLength(2)
    expect(entries[0].id).toBe('h1')
    expect(entries[0].response.citations).toEqual([
      { source: 'guide.md', page: 2 },
      { source: 'bad.md', page: null },
    ])
    expect(entries[0].response.results).toEqual([
      {
        chunk_id: 'c1',
        source: 'guide.md',
        page: 2,
        score: 0.9,
        text: 'passage',
      },
      {
        chunk_id: 'c3',
        source: '',
        page: null,
        score: 0.25,
        text: null,
      },
    ])
    expect(entries[1]).toEqual({
      id: 'h2',
      createdAt: '2026-12-10T10:00:00Z',
      response: {
        question: 'Second?',
        answer: 'Second answer.',
        citations: [],
        refused: false,
        reason: '',
        best_score: null,
        results: [],
        model: null,
      },
    })
  })

  it('enforces the maximum entry count while parsing', () => {
    const raw = JSON.stringify([makeEntry('h1'), makeEntry('h2'), makeEntry('h3')])

    expect(parseConversationHistory(raw, 2).map((entry) => entry.id)).toEqual(['h1', 'h2'])
    expect(parseConversationHistory(raw, 0)).toEqual([])
    expect(parseConversationHistory(raw, Number.NaN)).toHaveLength(3)
  })
})

describe('default storage', () => {
  it('returns null without a browser window', () => {
    expect(getDefaultHistoryStorage()).toBeNull()
  })

  it('returns the browser localStorage when available', () => {
    const storage = new MemoryStorage()
    vi.stubGlobal('window', { localStorage: storage })

    expect(getDefaultHistoryStorage()).toBe(storage)
  })

  it('returns null when localStorage is missing or throws', () => {
    vi.stubGlobal('window', {})
    expect(getDefaultHistoryStorage()).toBeNull()

    vi.stubGlobal('window', {
      get localStorage(): HistoryStorage {
        throw new Error('blocked')
      },
    })
    expect(getDefaultHistoryStorage()).toBeNull()
  })
})

describe('history storage', () => {
  it('writes and reads entries under the versioned key', () => {
    const storage = new MemoryStorage()
    const entries = [makeEntry()]

    expect(writeConversationHistory(storage, entries)).toBe(true)
    expect(storage.getItem(CHAT_HISTORY_STORAGE_KEY)).not.toBeNull()
    expect(readConversationHistory(storage)).toEqual(entries)
  })

  it('degrades gracefully when storage is unavailable', () => {
    expect(readConversationHistory(null)).toEqual([])
    expect(writeConversationHistory(undefined, [makeEntry()])).toBe(false)

    const broken: HistoryStorage = {
      getItem: () => {
        throw new Error('blocked')
      },
      setItem: () => {
        throw new Error('quota')
      },
      removeItem: () => undefined,
    }

    expect(readConversationHistory(broken)).toEqual([])
    expect(writeConversationHistory(broken, [makeEntry()])).toBe(false)
  })
})

describe('history entries', () => {
  it('creates entries with explicit or generated metadata', () => {
    const response = makeResponse()

    const explicit = createConversationEntry(response, {
      id: 'h1',
      createdAt: '2026-12-10T08:15:00Z',
    })
    const generated = createConversationEntry(response)

    expect(explicit).toEqual({
      id: 'h1',
      createdAt: '2026-12-10T08:15:00Z',
      response,
    })
    expect(generated.id).not.toBe('')
    expect(Number.isNaN(new Date(generated.createdAt).getTime())).toBe(false)
  })

  it('falls back to a local ID when crypto.randomUUID is unavailable', () => {
    vi.stubGlobal('crypto', {})

    const entry = createConversationEntry(makeResponse())

    expect(entry.id).toMatch(/^chat-\d+-[a-z0-9]+$/)
  })

  it('prepends newest first, replaces duplicate IDs and enforces the cap', () => {
    const first = makeEntry('h1')
    const second = makeEntry('h2')
    const replacement = makeEntry('h1', { answer: 'Replacement.' })

    expect(prependConversationEntry([first], second).map((entry) => entry.id)).toEqual([
      'h2',
      'h1',
    ])
    expect(prependConversationEntry([first], replacement)).toEqual([replacement])
    expect(prependConversationEntry([first, second], makeEntry('h3'), 2)).toHaveLength(2)
    expect(prependConversationEntry([first], second, 0)).toEqual([])
  })
})
