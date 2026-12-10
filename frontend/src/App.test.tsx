// @vitest-environment jsdom
/**
 * App shell tests (step 9.2): the ingestion dashboard composes the upload
 * form and document list over the ``useIngestionJobs`` hook (mocked here).
 */

import '@testing-library/jest-dom/vitest'
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { JobResponse } from './api'
import App from './App'
import type { UseIngestionJobsResult } from './hooks/useIngestionJobs'
import { useIngestionJobs } from './hooks/useIngestionJobs'

vi.mock('./hooks/useIngestionJobs', () => ({ useIngestionJobs: vi.fn() }))

const hookMock = vi.mocked(useIngestionJobs)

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
  })

  it('renders the dashboard shell', () => {
    mockHook()

    render(<App />)

    expect(screen.getByRole('heading', { name: 'AIRAG' })).toBeInTheDocument()
    expect(screen.getByText(/no documents yet/i)).toBeInTheDocument()
  })

  it('uploads the selected file', async () => {
    const value = mockHook()
    render(<App />)
    const file = new File(['hello'], 'notes.txt', { type: 'text/plain' })

    await userEvent.upload(screen.getByLabelText(/upload a document/i), file)
    await userEvent.click(screen.getByRole('button', { name: 'Upload' }))

    expect(value.upload).toHaveBeenCalledWith(file)
  })

  it('shows and dismisses an error', async () => {
    const value = mockHook({ error: 'backend down' })
    render(<App />)

    expect(screen.getByRole('alert')).toHaveTextContent('backend down')

    await userEvent.click(screen.getByRole('button', { name: 'Dismiss' }))

    expect(value.clearError).toHaveBeenCalledTimes(1)
  })

  it('deletes a terminal document', async () => {
    const value = mockHook({ jobs: [makeJob()] })
    render(<App />)

    await userEvent.click(screen.getByRole('button', { name: 'Delete' }))

    expect(value.remove).toHaveBeenCalledWith('job-1')
  })
})
