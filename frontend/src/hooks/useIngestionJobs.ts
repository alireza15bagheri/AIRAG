/**
 * Document/job state for the ingestion dashboard (step 9.2).
 *
 * Owns the list of uploads, the upload itself (with byte progress when the
 * browser can report it) and the polling loop that refreshes the list while
 * any job is still ``queued``/``running``. All effects are cleaned up on
 * unmount and every state update is guarded against it.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { apiClient } from '../api'
import type { ApiClient } from '../api'
import type { JobResponse } from '../api'

export const DEFAULT_POLL_INTERVAL_MS = 1500

/** Whether the job is still being processed by the API. */
export function isActiveJob(job: JobResponse): boolean {
  return job.status === 'queued' || job.status === 'running'
}

export interface UseIngestionJobsOptions {
  client?: ApiClient
  pollIntervalMs?: number
}

export interface UseIngestionJobsResult {
  jobs: JobResponse[]
  loading: boolean
  uploading: boolean
  /** Upload progress percentage (0-100), or ``null`` when not uploading. */
  uploadProgress: number | null
  error: string | null
  refresh: () => Promise<void>
  upload: (file: Blob, filename?: string) => Promise<void>
  remove: (jobId: string) => Promise<void>
  clearError: () => void
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function useIngestionJobs(
  options: UseIngestionJobsOptions = {},
): UseIngestionJobsResult {
  const client = options.client ?? apiClient
  const pollIntervalMs = options.pollIntervalMs ?? DEFAULT_POLL_INTERVAL_MS
  const [jobs, setJobs] = useState<JobResponse[]>([])
  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const mounted = useRef(true)

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])

  const load = useCallback(
    async (silent: boolean) => {
      if (!silent) {
        setLoading(true)
      }
      try {
        const response = await client.listDocuments()
        if (mounted.current) {
          setJobs(response.documents)
          setError(null)
        }
      } catch (err) {
        if (mounted.current) {
          setError(messageOf(err))
        }
      } finally {
        if (mounted.current) {
          setLoading(false)
        }
      }
    },
    [client],
  )

  const refresh = useCallback(() => load(false), [load])

  const upload = useCallback(
    async (file: Blob, filename?: string) => {
      setUploading(true)
      setUploadProgress(0)
      setError(null)
      try {
        await client.uploadDocument(file, filename, {
          onProgress: (loaded, total) => {
            if (mounted.current) {
              setUploadProgress(total > 0 ? Math.round((loaded / total) * 100) : null)
            }
          },
        })
        await refresh()
      } catch (err) {
        if (mounted.current) {
          setError(messageOf(err))
        }
      } finally {
        if (mounted.current) {
          setUploading(false)
          setUploadProgress(null)
        }
      }
    },
    [client, refresh],
  )

  const remove = useCallback(
    async (jobId: string) => {
      setError(null)
      try {
        await client.deleteDocument(jobId)
        await refresh()
      } catch (err) {
        if (mounted.current) {
          setError(messageOf(err))
        }
      }
    },
    [client, refresh],
  )

  const clearError = useCallback(() => setError(null), [])

  // Initial load (state starts as loading, so no synchronous setState here).
  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- mount fetch syncs with the API
    void load(true)
  }, [load])

  // Poll while any job is still queued/running; each update reschedules.
  const hasActiveJobs = jobs.some(isActiveJob)
  useEffect(() => {
    if (!hasActiveJobs) {
      return
    }
    const timer = setTimeout(() => {
      void load(true)
    }, pollIntervalMs)
    return () => clearTimeout(timer)
  }, [hasActiveJobs, jobs, pollIntervalMs, load])

  return {
    jobs,
    loading,
    uploading,
    uploadProgress,
    error,
    refresh,
    upload,
    remove,
    clearError,
  }
}
