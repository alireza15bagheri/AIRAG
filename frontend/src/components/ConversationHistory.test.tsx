// @vitest-environment jsdom
/** Component tests for the persisted conversation history panel (step 9.4). */

import '@testing-library/jest-dom/vitest'
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { QueryResponse } from '../api'
import type { ConversationEntry } from '../lib/chatHistory'
import { ConversationHistory } from './ConversationHistory'

afterEach(cleanup)

function makeResponse(overrides: Partial<QueryResponse> = {}): QueryResponse {
  return {
    question: 'What is RAG?',
    answer: 'RAG retrieves chunks first [guide.md, 2].',
    citations: [{ source: 'guide.md', page: 2 }],
    refused: false,
    reason: 'grounded',
    best_score: 0.9,
    results: [],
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

describe('ConversationHistory', () => {
  it('shows an empty state without controls', () => {
    render(
      <ConversationHistory entries={[]} onSelect={vi.fn()} onClear={vi.fn()} />,
    )

    expect(
      screen.getByRole('heading', { name: 'History' }),
    ).toBeInTheDocument()
    expect(
      screen.getByText('No conversation history yet. Answers you ask will appear here.'),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole('button', { name: 'Clear conversation history' }),
    ).not.toBeInTheDocument()
  })

  it('lists entries newest first with timestamps and active state', () => {
    const entries = [
      makeEntry('h2', { question: 'Second?' }),
      makeEntry('h1'),
    ]

    render(
      <ConversationHistory entries={entries} activeId="h1" onSelect={vi.fn()} />,
    )

    expect(screen.getByText('Second?')).toBeInTheDocument()
    expect(screen.getByText('What is RAG?')).toBeInTheDocument()
    expect(screen.getAllByText(/2026-12-10 08:15:00 UTC/)).toHaveLength(2)
    expect(screen.getByRole('button', { name: /Second\?/ })).toHaveAttribute(
      'aria-pressed',
      'false',
    )
    expect(screen.getByRole('button', { name: /What is RAG\?/ })).toHaveAttribute(
      'aria-pressed',
      'true',
    )
  })

  it('marks refusals in the entry metadata', () => {
    render(
      <ConversationHistory
        entries={[makeEntry('h1', { refused: true, reason: 'no_results' })]}
        onSelect={vi.fn()}
      />,
    )

    expect(screen.getByText(/Refused/)).toBeInTheDocument()
  })

  it('selects an entry', async () => {
    const entry = makeEntry()
    const onSelect = vi.fn()
    render(<ConversationHistory entries={[entry]} onSelect={onSelect} />)

    await userEvent.click(screen.getByRole('button', { name: /What is RAG\?/ }))

    expect(onSelect).toHaveBeenCalledWith(entry)
  })

  it('removes an entry without selecting it', async () => {
    const onSelect = vi.fn()
    const onRemove = vi.fn()
    render(
      <ConversationHistory
        entries={[makeEntry()]}
        onSelect={onSelect}
        onRemove={onRemove}
      />,
    )

    await userEvent.click(
      screen.getByRole('button', { name: 'Remove history item: What is RAG?' }),
    )

    expect(onRemove).toHaveBeenCalledWith('h1')
    expect(onSelect).not.toHaveBeenCalled()
  })

  it('clears the whole history when asked', async () => {
    const onClear = vi.fn()
    render(
      <ConversationHistory
        entries={[makeEntry()]}
        onSelect={vi.fn()}
        onClear={onClear}
      />,
    )

    await userEvent.click(screen.getByRole('button', { name: 'Clear conversation history' }))

    expect(onClear).toHaveBeenCalledTimes(1)
  })
})
