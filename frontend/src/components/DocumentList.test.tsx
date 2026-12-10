// @vitest-environment jsdom
/** Component tests for the document list (step 9.2). */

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
  it('shows an empty state', () => {
    render(<DocumentList jobs={[]} />)

    expect(screen.getByText(/no documents yet/i)).toBeInTheDocument()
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

    expect(screen.getByText('notes.txt')).toBeInTheDocument()
    expect(screen.getByText('guide.md')).toBeInTheDocument()
    expect(screen.getAllByText('1.5 KB')).toHaveLength(2)
    expect(screen.getByText('succeeded')).toBeInTheDocument()
    expect(screen.getByText('running')).toBeInTheDocument()
    expect(screen.getAllByText('2026-12-10 08:15:00 UTC')).toHaveLength(2)
  })

  it('shows the failure message', () => {
    render(
      <DocumentList jobs={[makeJob({ status: 'failed', error: 'LoadError: broken pdf' })]} />,
    )

    expect(screen.getByText('LoadError: broken pdf')).toBeInTheDocument()
  })

  it('offers delete only for terminal jobs', async () => {
    const onDelete = vi.fn()
    render(
      <DocumentList
        jobs={[makeJob(), makeJob({ job_id: 'job-2', status: 'running' })]}
        onDelete={onDelete}
      />,
    )

    const buttons = screen.getAllByRole('button', { name: 'Delete' })
    expect(buttons).toHaveLength(1)

    await userEvent.click(buttons[0])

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
