import type { JobResponse } from '../api'
import { formatBytes, formatTimestamp } from '../lib/format'

const TERMINAL_STATUSES = new Set(['succeeded', 'failed'])

interface DocumentListProps {
  jobs: JobResponse[]
  loading?: boolean
  error?: string | null
  onRefresh?: () => void
  onDelete?: (jobId: string) => void
}

/** Table of uploaded documents and their ingestion job status. */
export function DocumentList({
  jobs,
  loading = false,
  error = null,
  onRefresh,
  onDelete,
}: DocumentListProps) {
  const activeCount = jobs.filter(
    (job) => job.status === 'queued' || job.status === 'running',
  ).length
  const summary =
    jobs.length === 0
      ? ''
      : `${jobs.length} ${jobs.length === 1 ? 'document' : 'documents'}${
          activeCount > 0 ? `, ${activeCount} processing` : ''
        }.`

  return (
    <section className="document-list" aria-label="Ingested documents" aria-busy={loading || undefined}>
      <header className="document-list-header">
        <h2>Documents</h2>
        {onRefresh && (
          <button type="button" onClick={onRefresh} disabled={loading}>
            {loading ? 'Refreshing...' : 'Refresh'}
          </button>
        )}
      </header>

      <p className="visually-hidden" aria-live="polite">
        {summary}
      </p>

      {loading && jobs.length === 0 ? (
        <p role="status" className="status">
          Loading documents...
        </p>
      ) : jobs.length === 0 ? (
        <p className="empty">
          {error
            ? 'Documents could not be loaded. Use Refresh to try again.'
            : 'No documents yet. Upload one to get started.'}
        </p>
      ) : (
        <div className="table-scroll">
          <table>
            <caption className="visually-hidden">
              Uploaded documents and ingestion status
            </caption>
            <thead>
              <tr>
                <th scope="col">File</th>
                <th scope="col">Status</th>
                <th scope="col">Size</th>
                <th scope="col">Created</th>
                <th scope="col">Actions</th>
              </tr>
            </thead>
            <tbody>
              {jobs.map((job) => (
                <tr key={job.job_id}>
                  <td title={job.job_id}>{job.filename}</td>
                  <td>
                    <span className={`badge ${job.status}`}>{job.status}</span>
                    {job.error && <span className="error-text">{job.error}</span>}
                  </td>
                  <td>{formatBytes(job.size_bytes)}</td>
                  <td>{formatTimestamp(job.created_at)}</td>
                  <td>
                    {onDelete && TERMINAL_STATUSES.has(job.status) && (
                      <button
                        type="button"
                        aria-label={`Delete ${job.filename}`}
                        onClick={() => onDelete(job.job_id)}
                      >
                        Delete
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
