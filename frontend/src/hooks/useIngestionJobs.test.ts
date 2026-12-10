// @vitest-environment jsdom
/**
 * Unit tests for the ingestion-jobs hook (step 9.2): initial load, error
 * surfacing, upload progress, polling lifecycle and delete/refresh.
 */

import { act, renderHook, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import type { ApiClient, JobResponse, UploadOptions } from '../api'
import { isActiveJob, useIngestionJobs } from './useIngestionJobs'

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

interface ClientOverrides {
  listDocuments?: ReturnType<typeof vi.fn>
  uploadDocument?: ReturnType<typeof vi.fn>
  deleteDocument?: ReturnType<typeof vi.fn>
}

function makeClient(overrides: ClientOverrides = {}): ApiClient {
  return {
    listDocuments: vi.fn().mockResolvedValue({ documents: [], total: 0 }),
    uploadDocument: vi.fn().mockResolvedValue(makeJob()),
    deleteDocument: vi.fn().mockResolvedValue({}),
    ...overrides,
  } as unknown as ApiClient
}

describe('isActiveJob', () => {
  it('is true only for queued/running', () => {
    expect(isActiveJob(makeJob({ status: 'queued' }))).toBe(true)
    expect(isActiveJob(makeJob({ status: 'running' }))).toBe(true)
    expect(isActiveJob(makeJob({ status: 'succeeded' }))).toBe(false)
    expect(isActiveJob(makeJob({ status: 'failed' }))).toBe(false)
  })
})

describe('useIngestionJobs', () => {
  it('loads documents on mount', async () => {
    const client = makeClient({
      listDocuments: vi.fn().mockResolvedValue({ documents: [makeJob()], total: 1 }),
    })

    const { result } = renderHook(() => useIngestionJobs({ client }))

    await waitFor(() => expect(result.current.jobs).toHaveLength(1))
    expect(result.current.loading).toBe(false)
    expect(result.current.error).toBeNull()
  })

  it('surfaces list errors', async () => {
    const client = makeClient({
      listDocuments: vi.fn().mockRejectedValue(new Error('backend down')),
    })

    const { result } = renderHook(() => useIngestionJobs({ client }))

    await waitFor(() => expect(result.current.error).toBe('backend down'))
  })

  it('reports upload progress and refreshes afterwards', async () => {
    let resolveUpload!: (job: JobResponse) => void
    const uploadMock = vi.fn((_file: Blob, _name?: string, options?: UploadOptions) => {
      options?.onProgress?.(50, 100)
      return new Promise<JobResponse>((resolve) => {
        resolveUpload = resolve
      })
    })
    const listMock = vi.fn().mockResolvedValue({ documents: [], total: 0 })
    const client = makeClient({ uploadDocument: uploadMock, listDocuments: listMock })

    const { result } = renderHook(() => useIngestionJobs({ client }))
    await waitFor(() => expect(result.current.loading).toBe(false))

    act(() => {
      void result.current.upload(new Blob(['x']), 'x.txt')
    })
    await waitFor(() => expect(result.current.uploadProgress).toBe(50))
    expect(result.current.uploading).toBe(true)

    await act(async () => {
      resolveUpload(makeJob())
    })

    await waitFor(() => expect(result.current.uploading).toBe(false))
    expect(result.current.uploadProgress).toBeNull()
    expect(uploadMock).toHaveBeenCalledTimes(1)
    expect(uploadMock.mock.calls[0][1]).toBe('x.txt')
    expect(listMock).toHaveBeenCalledTimes(2)
  })

  it('polls while jobs are active and stops at a terminal state', async () => {
    const listMock = vi
      .fn()
      .mockResolvedValueOnce({ documents: [makeJob({ status: 'running' })], total: 1 })
      .mockResolvedValueOnce({ documents: [makeJob({ status: 'succeeded' })], total: 1 })
    const client = makeClient({ listDocuments: listMock })

    const { result } = renderHook(() =>
      useIngestionJobs({ client, pollIntervalMs: 5 }),
    )

    await waitFor(() => expect(result.current.jobs[0]?.status).toBe('succeeded'))
    expect(listMock).toHaveBeenCalledTimes(2)

    await new Promise((resolve) => setTimeout(resolve, 25))
    expect(listMock).toHaveBeenCalledTimes(2)
  })

  it('deletes a document and refreshes', async () => {
    const deleteMock = vi.fn().mockResolvedValue({})
    const listMock = vi.fn().mockResolvedValue({ documents: [], total: 0 })
    const client = makeClient({ deleteDocument: deleteMock, listDocuments: listMock })

    const { result } = renderHook(() => useIngestionJobs({ client }))
    await waitFor(() => expect(listMock).toHaveBeenCalledTimes(1))

    await act(async () => {
      await result.current.remove('job-1')
    })

    expect(deleteMock).toHaveBeenCalledWith('job-1')
    expect(listMock).toHaveBeenCalledTimes(2)
  })

  it('clears a surfaced error', async () => {
    const client = makeClient({
      listDocuments: vi.fn().mockRejectedValue(new Error('boom')),
    })

    const { result } = renderHook(() => useIngestionJobs({ client }))
    await waitFor(() => expect(result.current.error).toBe('boom'))

    act(() => result.current.clearError())

    expect(result.current.error).toBeNull()
  })
})
