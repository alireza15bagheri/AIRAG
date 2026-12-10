// @vitest-environment jsdom
/** Component tests for the document list (steps 9.2 and 9.5). */

import '@testing-library/jest-dom/vitest'
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { JobResponse } from '../api'
import { DocumentList } from './DocumentList'

afterEach(cleanup)

function makeJob(overrides: Partial<JobResponse> = {}): JobResponse {
  return {
    job_id: 'job-1',
    status: 'succeeded',
    filename: 'notes.txt',
    size_bytes: 1536,
    created_at: '2026-12-10T08:15:00Z',
    ...overrides,
  }
}

describe('DocumentList', () => {
  it('shows a loading state before the first load finishes', () => {
    render(<DocumentList jobs={[]} loading />)

    expect(
      screen.getByRole('region', { name: 'Ingested documents' }),
    ).toHaveAttribute('aria-busy', 'true')
    expect(screen.getByRole('status')).toHaveTextContent('Loading documents...')
    expect(screen.queryByText(/no documents yet/i)).not.toBeInTheDocument()
  })

  it('shows an actionable empty state', () => {
    render(<DocumentList jobs={[]} />)

    expect(screen.getByText(/no documents yet/i)).toBeInTheDocument()
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it('distinguishes a load failure from a genuinely empty list', () => {
    render(<DocumentList jobs={[]} error="backend down" />)

    expect(
      screen.getByText('Documents could not be loaded. Use Refresh to try again.'),
    ).toBeInTheDocument()
    expect(screen.queryByText(/no documents yet/i)).not.toBeInTheDocument()
  })

  it('renders one row per job with formatted values', () => {
    render(
      <DocumentList
        jobs={[
          makeJob(),
          makeJob({ job_id: 'job-2', filename: 'guide.md', status: 'running' }),
        ]}
      />,
    )

    expect(
      screen.getByRole('table', { name: 'Uploaded documents and ingestion status' }),
    ).toBeInTheDocument()
    expect(screen.getByText('notes.txt')).toBeInTheDocument()
    expect(screen.getByText('guide.md')).toBeInTheDocument()
    expect(screen.getAllByText('1.5 KB')).toHaveLength(2)
    expect(screen.getByText('succeeded')).toBeInTheDocument()
    expect(screen.getByText('running')).toBeInTheDocument()
    expect(screen.getAllByText('2026-12-10 08:15:00 UTC')).toHaveLength(2)
    expect(screen.getByText('2 documents, 1 processing.')).toBeInTheDocument()
  })

  it('shows the failure message', () => {
    render(
      <DocumentList jobs={[makeJob({ status: 'failed', error: 'LoadError: broken pdf' })]} />,
    )

    expect(screen.getByText('LoadError: broken pdf')).toBeInTheDocument()
  })

  it('offers uniquely named delete actions only for terminal jobs', async () => {
    const onDelete = vi.fn()
    render(
      <DocumentList
        jobs={[
          makeJob(),
          makeJob({ job_id: 'job-2', filename: 'guide.md', status: 'running' }),
        ]}
        onDelete={onDelete}
      />,
    )

    expect(screen.queryByRole('button', { name: 'Delete guide.md' })).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Delete notes.txt' }))

    expect(onDelete).toHaveBeenCalledWith('job-1')
  })

  it('refreshes when asked', async () => {
    const onRefresh = vi.fn()
    render(<DocumentList jobs={[]} onRefresh={onRefresh} />)

    await userEvent.click(screen.getByRole('button', { name: 'Refresh' }))

    expect(onRefresh).toHaveBeenCalledTimes(1)
  })

  it('disables refresh while loading', () => {
    render(<DocumentList jobs={[]} loading onRefresh={vi.fn()} />)

    expect(screen.getByRole('button', { name: 'Refreshing...' })).toBeDisabled()
  })
})
