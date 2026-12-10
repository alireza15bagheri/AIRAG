// @vitest-environment jsdom
/** Component tests for the grounded chat panel (steps 9.3 and 9.5). */

import '@testing-library/jest-dom/vitest'
import { cleanup, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { QueryResponse } from '../api'
import { ChatPanel } from './ChatPanel'

afterEach(cleanup)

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

describe('ChatPanel', () => {
  it('renders the question form with an empty state and Ask disabled', () => {
    render(<ChatPanel onAsk={vi.fn()} />)

    expect(screen.getByRole('heading', { name: 'Ask your documents' })).toBeInTheDocument()
    expect(screen.getByRole('form', { name: 'Ask a question' })).toBeInTheDocument()
    const question = screen.getByLabelText('Question')
    const help = screen.getByText(
      'Answers are grounded in ingested documents and cite their sources.',
    )
    expect(question).toHaveAttribute('aria-describedby', help.id)
    expect(
      screen.getByText('Ask a question above to see a grounded answer with citations.'),
    ).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Ask' })).toBeDisabled()
  })

  it('submits a trimmed question', async () => {
    const onAsk = vi.fn()
    render(<ChatPanel onAsk={onAsk} />)

    await userEvent.type(screen.getByLabelText('Question'), '  What is RAG?  ')
    await userEvent.click(screen.getByRole('button', { name: 'Ask' }))

    expect(onAsk).toHaveBeenCalledWith('What is RAG?')
  })

  it('disables the form and shows progress while asking', () => {
    render(<ChatPanel onAsk={vi.fn()} loading />)

    expect(
      screen.getByRole('region', { name: 'Ask your documents' }),
    ).toHaveAttribute('aria-busy', 'true')
    expect(screen.getByRole('button', { name: 'Asking...' })).toBeDisabled()
    expect(screen.getByLabelText('Question')).toBeDisabled()
    expect(screen.getByRole('status')).toHaveTextContent(
      'Searching documents and generating an answer...',
    )
    expect(
      screen.queryByText('Ask a question above to see a grounded answer with citations.'),
    ).not.toBeInTheDocument()
  })

  it('renders the grounded answer and opens a citation source preview', async () => {
    render(<ChatPanel response={makeResponse()} onAsk={vi.fn()} />)

    expect(screen.getByRole('heading', { name: 'Answer' })).toBeInTheDocument()
    expect(screen.getByText('RAG retrieves chunks first [guide.md, 2].')).toBeInTheDocument()
    expect(screen.getByText(/best score 0.900/i)).toBeInTheDocument()
    expect(screen.getByText('Grounded answer ready for: What is RAG?')).toBeInTheDocument()

    const citation = screen.getByRole('button', { name: '[guide.md, 2]' })
    await userEvent.click(citation)

    const preview = screen.getByRole('complementary', { name: 'Source preview' })
    expect(preview).toHaveFocus()
    expect(within(preview).getByText('guide.md · page 2')).toBeInTheDocument()
    expect(
      within(preview).getByText('A RAG pipeline retrieves chunks before generation.'),
    ).toBeInTheDocument()
    expect(within(preview).getByText(/chunk c1 · score 0.900/i)).toBeInTheDocument()
    expect(citation).toHaveAttribute('aria-pressed', 'true')

    await userEvent.click(
      within(preview).getByRole('button', { name: 'Close source preview' }),
    )

    expect(
      screen.queryByRole('complementary', { name: 'Source preview' }),
    ).not.toBeInTheDocument()
    expect(citation).toHaveAttribute('aria-pressed', 'false')
    expect(citation).toHaveFocus()
  })

  it('closes the source preview with Escape and restores focus', async () => {
    render(<ChatPanel response={makeResponse()} onAsk={vi.fn()} />)

    const citation = screen.getByRole('button', { name: '[guide.md, 2]' })
    await userEvent.click(citation)
    expect(screen.getByRole('complementary', { name: 'Source preview' })).toHaveFocus()

    await userEvent.keyboard('{Escape}')

    expect(
      screen.queryByRole('complementary', { name: 'Source preview' }),
    ).not.toBeInTheDocument()
    expect(citation).toHaveFocus()
  })

  it('reports citations without a retrieved passage', async () => {
    render(
      <ChatPanel
        response={makeResponse({ citations: [{ source: 'missing.md' }], results: [] })}
        onAsk={vi.fn()}
      />,
    )

    await userEvent.click(screen.getByRole('button', { name: '[missing.md]' }))

    const preview = screen.getByRole('complementary', { name: 'Source preview' })
    expect(within(preview).getByText('missing.md')).toBeInTheDocument()
    expect(
      within(preview).getByText('No retrieved passage matches this citation.'),
    ).toBeInTheDocument()
    expect(within(preview).queryByText(/passage text is not available/i)).not.toBeInTheDocument()
  })

  it('shows a refusal without citation buttons', () => {
    render(
      <ChatPanel
        response={makeResponse({
          answer: 'I could not find enough grounded context to answer that.',
          citations: [],
          refused: true,
          reason: 'no_results',
          best_score: null,
          results: [],
          model: null,
        })}
        onAsk={vi.fn()}
      />,
    )

    expect(screen.getByRole('heading', { name: 'No grounded answer' })).toBeInTheDocument()
    expect(
      screen.getByText('I could not find enough grounded context to answer that.'),
    ).toBeInTheDocument()
    expect(screen.getByText(/reason: no_results/i)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /\[guide\.md/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Answer' })).not.toBeInTheDocument()
  })

  it('lets the user inspect retrieved passages when no citations were returned', async () => {
    render(
      <ChatPanel
        response={makeResponse({ citations: [] })}
        onAsk={vi.fn()}
      />,
    )

    expect(screen.getByText('No citations were returned for this answer.')).toBeInTheDocument()

    await userEvent.click(screen.getByText('Retrieved passages (1)'))
    await userEvent.click(screen.getByRole('button', { name: /guide\.md, page 2/i }))

    expect(
      screen.getByText('A RAG pipeline retrieves chunks before generation.'),
    ).toBeInTheDocument()
  })

  it('shows an error with a working dismiss action', async () => {
    const onDismissError = vi.fn()
    render(
      <ChatPanel onAsk={vi.fn()} error="backend down" onDismissError={onDismissError} />,
    )

    expect(screen.getByRole('alert')).toHaveTextContent('backend down')
    expect(
      screen.queryByText('Ask a question above to see a grounded answer with citations.'),
    ).not.toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: 'Dismiss' }))

    expect(onDismissError).toHaveBeenCalledTimes(1)
  })

  it('closes the source preview when a new question is asked', async () => {
    render(<ChatPanel response={makeResponse()} onAsk={vi.fn()} />)

    await userEvent.click(screen.getByRole('button', { name: '[guide.md, 2]' }))
    expect(screen.getByRole('complementary', { name: 'Source preview' })).toBeInTheDocument()

    await userEvent.type(screen.getByLabelText('Question'), 'Next question')
    await userEvent.click(screen.getByRole('button', { name: 'Ask' }))

    expect(
      screen.queryByRole('complementary', { name: 'Source preview' }),
    ).not.toBeInTheDocument()
  })

  it('closes the source preview when the answer is replaced', async () => {
    const { rerender } = render(<ChatPanel response={makeResponse()} onAsk={vi.fn()} />)

    await userEvent.click(screen.getByRole('button', { name: '[guide.md, 2]' }))
    expect(screen.getByRole('complementary', { name: 'Source preview' })).toBeInTheDocument()

    rerender(
      <ChatPanel
        response={makeResponse({ question: 'Next?', answer: 'Next answer.' })}
        onAsk={vi.fn()}
      />,
    )

    expect(
      screen.queryByRole('complementary', { name: 'Source preview' }),
    ).not.toBeInTheDocument()
  })
})
