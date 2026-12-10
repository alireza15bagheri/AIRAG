// @vitest-environment jsdom
/**
 * App shell tests (steps 9.2-9.3): the page composes the ingestion dashboard
 * and chat panel over the ``useIngestionJobs`` and ``useChat`` hooks (mocked).
 */

import '@testing-library/jest-dom/vitest'
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { JobResponse } from './api'
import App from './App'
import type { UseChatResult } from './hooks/useChat'
import type { ConversationEntry } from './lib/chatHistory'
import { useChat } from './hooks/useChat'
import type { UseIngestionJobsResult } from './hooks/useIngestionJobs'
import { useIngestionJobs } from './hooks/useIngestionJobs'

vi.mock('./hooks/useIngestionJobs', () => ({ useIngestionJobs: vi.fn() }))
vi.mock('./hooks/useChat', () => ({ useChat: vi.fn() }))

const hookMock = vi.mocked(useIngestionJobs)
const chatMock = vi.mocked(useChat)

function mockHook(overrides: Partial<UseIngestionJobsResult> = {}): UseIngestionJobsResult {
  const value: UseIngestionJobsResult = {
    jobs: [],
    loading: false,
    uploading: false,
    uploadProgress: null,
    error: null,
    refresh: vi.fn(),
    upload: vi.fn(),
    remove: vi.fn(),
    clearError: vi.fn(),
    ...overrides,
  }
  hookMock.mockReturnValue(value)
  return value
}

function mockChat(overrides: Partial<UseChatResult> = {}): UseChatResult {
  const value: UseChatResult = {
    response: null,
    loading: false,
    error: null,
    history: [],
    activeHistoryId: null,
    ask: vi.fn(),
    restore: vi.fn(),
    removeHistory: vi.fn(),
    clearHistory: vi.fn(),
    reset: vi.fn(),
    clearError: vi.fn(),
    ...overrides,
  }
  chatMock.mockReturnValue(value)
  return value
}

function makeEntry(): ConversationEntry {
  return {
    id: 'h1',
    createdAt: '2026-12-10T08:15:00Z',
    response: {
      question: 'What is RAG?',
      answer: 'RAG retrieves chunks first.',
      citations: [],
      refused: false,
      reason: 'grounded',
      results: [],
    },
  }
}

function makeJob(overrides: Partial<JobResponse> = {}): JobResponse {
  return {
    job_id: 'job-1',
    status: 'succeeded',
    filename: 'notes.txt',
    size_bytes: 11,
    created_at: '2026-12-10T08:15:00Z',
    ...overrides,
  }
}

// vitest globals are disabled, so Testing Library cannot auto-register cleanup.
afterEach(cleanup)

describe('App', () => {
  beforeEach(() => {
    hookMock.mockReset()
    chatMock.mockReset()
  })

  it('renders the dashboard and chat shell', () => {
    mockHook()
    mockChat()

    render(<App />)

    expect(screen.getByRole('heading', { name: 'AIRAG' })).toBeInTheDocument()
    expect(screen.getByText(/no documents yet/i)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Ask your documents' })).toBeInTheDocument()
    expect(
      screen.getByText('No conversation history yet. Answers you ask will appear here.'),
    ).toBeInTheDocument()
  })

  it('provides a skip link to the main content', () => {
    mockHook()
    mockChat()
    render(<App />)

    expect(screen.getByRole('link', { name: 'Skip to main content' })).toHaveAttribute(
      'href',
      '#main-content',
    )
    expect(screen.getByRole('main')).toHaveAttribute('id', 'main-content')
  })

  it('shows a loading state for the first document load', () => {
    mockHook({ loading: true })
    mockChat()
    render(<App />)

    expect(screen.getByRole('status')).toHaveTextContent('Loading documents...')
    expect(screen.queryByText(/no documents yet/i)).not.toBeInTheDocument()
  })

  it('uploads the selected file', async () => {
    const value = mockHook()
    mockChat()
    render(<App />)
    const file = new File(['hello'], 'notes.txt', { type: 'text/plain' })

    await userEvent.upload(screen.getByLabelText(/upload a document/i), file)
    await userEvent.click(screen.getByRole('button', { name: 'Upload' }))

    expect(value.upload).toHaveBeenCalledWith(file)
  })

  it('shows and dismisses an ingestion error', async () => {
    const value = mockHook({ error: 'backend down' })
    mockChat()
    render(<App />)

    expect(screen.getByRole('alert')).toHaveTextContent('backend down')
    expect(
      screen.getByText('Documents could not be loaded. Use Refresh to try again.'),
    ).toBeInTheDocument()
    expect(screen.queryByText(/no documents yet/i)).not.toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: 'Dismiss' }))

    expect(value.clearError).toHaveBeenCalledTimes(1)
  })

  it('deletes a terminal document', async () => {
    const value = mockHook({ jobs: [makeJob()] })
    mockChat()
    render(<App />)

    await userEvent.click(screen.getByRole('button', { name: 'Delete notes.txt' }))

    expect(value.remove).toHaveBeenCalledWith('job-1')
  })

  it('asks a grounded question through the chat panel', async () => {
    mockHook()
    const chat = mockChat()
    render(<App />)

    await userEvent.type(screen.getByLabelText('Question'), 'What is RAG?')
    await userEvent.click(screen.getByRole('button', { name: 'Ask' }))

    expect(chat.ask).toHaveBeenCalledWith('What is RAG?')
  })

  it('shows and dismisses a chat error', async () => {
    mockHook()
    const chat = mockChat({ error: 'query failed' })
    render(<App />)

    expect(screen.getByRole('alert')).toHaveTextContent('query failed')

    await userEvent.click(screen.getByRole('button', { name: 'Dismiss' }))

    expect(chat.clearError).toHaveBeenCalledTimes(1)
  })

  it('restores, removes and clears persisted history', async () => {
    mockHook()
    const entry = makeEntry()
    const chat = mockChat({ history: [entry], activeHistoryId: entry.id })
    render(<App />)

    await userEvent.click(screen.getByRole('button', { name: /Grounded/ }))
    expect(chat.restore).toHaveBeenCalledWith(entry)

    await userEvent.click(
      screen.getByRole('button', { name: 'Remove history item: What is RAG?' }),
    )
    expect(chat.removeHistory).toHaveBeenCalledWith('h1')

    await userEvent.click(
      screen.getByRole('button', { name: 'Clear conversation history' }),
    )
    expect(chat.clearHistory).toHaveBeenCalledTimes(1)
  })
})
