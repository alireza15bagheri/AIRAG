/**
 * Conversation history persistence (step 9.4).
 *
 * History is stored in ``localStorage`` under a versioned key so it survives
 * reloads without a backend. Stored JSON is treated as untrusted: entries are
 * normalized field by field and malformed records are dropped. Storage errors
 * (private mode, quota, disabled storage) degrade to an in-memory session.
 */

import type {
  CitationResponse,
  QueryResponse,
  RetrievalScoreResponse,
} from '../api'

export const CHAT_HISTORY_STORAGE_KEY = 'airag.chat.history.v1'
export const MAX_CHAT_HISTORY_ENTRIES = 20

/** One persisted question/answer pair. */
export interface ConversationEntry {
  id: string
  createdAt: string
  response: QueryResponse
}

/** Minimal ``Storage`` surface used by the history; injectable for tests. */
export type HistoryStorage = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function finiteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function pageOf(value: unknown): number | null {
  const page = finiteNumber(value)
  return page !== null && Number.isInteger(page) && page > 0 ? page : null
}

function normalizeCitation(value: unknown): CitationResponse | null {
  if (!isRecord(value) || typeof value.source !== 'string' || !value.source.trim()) {
    return null
  }
  return { source: value.source, page: pageOf(value.page) }
}

function normalizeResult(value: unknown): RetrievalScoreResponse | null {
  if (!isRecord(value) || typeof value.chunk_id !== 'string' || !value.chunk_id) {
    return null
  }
  const score = finiteNumber(value.score)
  if (score === null) {
    return null
  }
  return {
    chunk_id: value.chunk_id,
    source: typeof value.source === 'string' ? value.source : '',
    page: pageOf(value.page),
    score,
    text: typeof value.text === 'string' ? value.text : null,
  }
}

function normalizeResponse(value: unknown): QueryResponse | null {
  if (
    !isRecord(value) ||
    typeof value.question !== 'string' ||
    !value.question.trim() ||
    typeof value.answer !== 'string'
  ) {
    return null
  }
  const citations = Array.isArray(value.citations)
    ? value.citations
        .map(normalizeCitation)
        .filter((citation): citation is CitationResponse => citation !== null)
    : []
  const results = Array.isArray(value.results)
    ? value.results
        .map(normalizeResult)
        .filter((result): result is RetrievalScoreResponse => result !== null)
    : []
  return {
    question: value.question,
    answer: value.answer,
    citations,
    refused: value.refused === true,
    reason: typeof value.reason === 'string' ? value.reason : '',
    best_score: finiteNumber(value.best_score),
    results,
    model: typeof value.model === 'string' ? value.model : null,
  }
}

function normalizeEntry(value: unknown): ConversationEntry | null {
  if (
    !isRecord(value) ||
    typeof value.id !== 'string' ||
    !value.id ||
    typeof value.createdAt !== 'string' ||
    !value.createdAt
  ) {
    return null
  }
  const response = normalizeResponse(value.response)
  if (response === null) {
    return null
  }
  return { id: value.id, createdAt: value.createdAt, response }
}

function clampMax(max: number): number {
  if (!Number.isFinite(max)) {
    return MAX_CHAT_HISTORY_ENTRIES
  }
  return Math.max(0, Math.trunc(max))
}

/** Parse and normalize a raw JSON payload, dropping invalid/duplicate entries. */
export function parseConversationHistory(
  raw: string | null,
  max: number = MAX_CHAT_HISTORY_ENTRIES,
): ConversationEntry[] {
  if (!raw) {
    return []
  }
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return []
  }
  if (!Array.isArray(parsed)) {
    return []
  }
  const limit = clampMax(max)
  const seen = new Set<string>()
  const entries: ConversationEntry[] = []
  for (const item of parsed) {
    if (entries.length >= limit) {
      break
    }
    const entry = normalizeEntry(item)
    if (entry === null || seen.has(entry.id)) {
      continue
    }
    seen.add(entry.id)
    entries.push(entry)
  }
  return entries
}

/** Read history from storage; unavailable or malformed storage yields ``[]``. */
export function readConversationHistory(
  storage: HistoryStorage | null | undefined,
  max: number = MAX_CHAT_HISTORY_ENTRIES,
): ConversationEntry[] {
  if (!storage) {
    return []
  }
  try {
    return parseConversationHistory(storage.getItem(CHAT_HISTORY_STORAGE_KEY), max)
  } catch {
    return []
  }
}

/** Persist history; returns ``false`` when storage is missing or rejects writes. */
export function writeConversationHistory(
  storage: HistoryStorage | null | undefined,
  entries: ConversationEntry[],
): boolean {
  if (!storage) {
    return false
  }
  try {
    storage.setItem(CHAT_HISTORY_STORAGE_KEY, JSON.stringify(entries))
    return true
  } catch {
    return false
  }
}

/** Browser ``localStorage`` when available, else ``null`` (SSR/private mode). */
export function getDefaultHistoryStorage(): HistoryStorage | null {
  if (typeof window === 'undefined') {
    return null
  }
  try {
    return window.localStorage ?? null
  } catch {
    return null
  }
}

function newId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    try {
      return crypto.randomUUID()
    } catch {
      // Non-secure contexts expose crypto but reject randomUUID.
    }
  }
  return `chat-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
}

export interface CreateEntryOptions {
  /** Deterministic overrides for tests. */
  id?: string
  createdAt?: string
}

/** Build a history entry for one successful answer. */
export function createConversationEntry(
  response: QueryResponse,
  options: CreateEntryOptions = {},
): ConversationEntry {
  return {
    id: options.id ?? newId(),
    createdAt: options.createdAt ?? new Date().toISOString(),
    response,
  }
}

/** Prepend an entry, replacing a duplicate ID and enforcing the cap. */
export function prependConversationEntry(
  history: ConversationEntry[],
  entry: ConversationEntry,
  max: number = MAX_CHAT_HISTORY_ENTRIES,
): ConversationEntry[] {
  const limit = clampMax(max)
  if (limit === 0) {
    return []
  }
  return [entry, ...history.filter((item) => item.id !== entry.id)].slice(0, limit)
}
