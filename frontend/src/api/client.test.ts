/**
 * Unit tests for the typed API client (step 9.1).
 *
 * Every test injects a fake ``fetch`` and a fixed base URL, so no network,
 * browser or backend is required.
 */

import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiClient, ApiError, DEFAULT_API_BASE_URL } from './client'

function jsonResponse(body: unknown, init: ResponseInit = {}): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
    ...init,
  })
}

function makeClient(
  response: Response | (() => Promise<Response>),
  baseUrl = 'http://api.test',
) {
  const fetchImpl = vi.fn<(input: RequestInfo | URL, init?: RequestInit) => Promise<Response>>(
    () => (typeof response === 'function' ? response() : Promise.resolve(response)),
  )
  const client = new ApiClient({ baseUrl, fetchImpl })
  return { client, fetchImpl }
}

afterEach(() => {
  vi.unstubAllEnvs()
})

describe('ApiClient configuration', () => {
  it('falls back to the default base URL', () => {
    const client = new ApiClient({ fetchImpl: vi.fn() })

    expect(client.baseUrl).toBe(DEFAULT_API_BASE_URL)
  })

  it('reads VITE_API_BASE_URL from the environment', () => {
    vi.stubEnv('VITE_API_BASE_URL', 'http://env.test/')

    const client = new ApiClient({ fetchImpl: vi.fn() })

    expect(client.baseUrl).toBe('http://env.test')
  })

  it('prefers an explicit base URL and trims trailing slashes', () => {
    vi.stubEnv('VITE_API_BASE_URL', 'http://env.test')

    const client = new ApiClient({ baseUrl: 'http://explicit.test///', fetchImpl: vi.fn() })

    expect(client.baseUrl).toBe('http://explicit.test')
  })

  it('reads and trims VITE_API_KEY from the environment', () => {
    vi.stubEnv('VITE_API_KEY', '  env-key  ')

    const client = new ApiClient({ fetchImpl: vi.fn() })

    expect(client.apiKey).toBe('env-key')
  })

  it('prefers an explicit API key and lets a blank override disable it', () => {
    vi.stubEnv('VITE_API_KEY', 'env-key')

    const explicit = new ApiClient({ apiKey: 'explicit-key', fetchImpl: vi.fn() })
    const blank = new ApiClient({ apiKey: '   ', fetchImpl: vi.fn() })

    expect(explicit.apiKey).toBe('explicit-key')
    expect(blank.apiKey).toBeUndefined()
  })
})

describe('ApiClient requests', () => {
  it('GETs /healthz and parses the response', async () => {
    const { client, fetchImpl } = makeClient(
      jsonResponse({ status: 'ok', app: 'AIRAG', version: '0.1.0' }),
    )

    const health = await client.health()

    expect(health).toEqual({ status: 'ok', app: 'AIRAG', version: '0.1.0' })
    expect(fetchImpl).toHaveBeenCalledWith('http://api.test/healthz', undefined)
  })

  it('sends the API key as an X-API-Key header', async () => {
    const fetchImpl = vi.fn<(input: RequestInfo | URL, init?: RequestInit) =>
      Promise<Response>>(() =>
      Promise.resolve(jsonResponse({ status: 'ok', app: 'AIRAG', version: '0.1.0' })),
    )
    const client = new ApiClient({
      baseUrl: 'http://api.test',
      apiKey: 'secret-key',
      fetchImpl,
    })

    await client.health()

    const init = fetchImpl.mock.calls[0][1]
    expect(new Headers(init?.headers).get('x-api-key')).toBe('secret-key')
  })

  it('GETs /readyz', async () => {
    const { client, fetchImpl } = makeClient(
      jsonResponse({ status: 'ready', checks: [{ name: 'settings', ok: true }] }),
    )

    const ready = await client.readiness()

    expect(ready.checks).toHaveLength(1)
    expect(fetchImpl.mock.calls[0][0]).toBe('http://api.test/readyz')
  })

  it('lists documents with optional filters', async () => {
    const { client, fetchImpl } = makeClient(jsonResponse({ documents: [], total: 0 }))

    await client.listDocuments({ status: 'failed', limit: 10 })

    expect(fetchImpl.mock.calls[0][0]).toBe(
      'http://api.test/documents?status=failed&limit=10',
    )
  })

  it('lists documents without a query string by default', async () => {
    const { client, fetchImpl } = makeClient(jsonResponse({ documents: [], total: 0 }))

    await client.listDocuments()

    expect(fetchImpl.mock.calls[0][0]).toBe('http://api.test/documents')
  })

  it('encodes job IDs in the path', async () => {
    const { client, fetchImpl } = makeClient(
      jsonResponse({ job_id: 'a b/c', status: 'succeeded' }),
    )

    await client.getJob('a b/c')

    expect(fetchImpl.mock.calls[0][0]).toBe('http://api.test/jobs/a%20b%2Fc')
  })

  it('uploads a document as multipart form data', async () => {
    const { client, fetchImpl } = makeClient(
      jsonResponse({ job_id: 'j1', status: 'queued', filename: 'notes.txt' }),
    )

    await client.uploadDocument(new Blob(['hello'], { type: 'text/plain' }), 'notes.txt')

    const [url, init] = fetchImpl.mock.calls[0]
    expect(url).toBe('http://api.test/documents')
    expect(init?.method).toBe('POST')
    const body = init?.body
    expect(body).toBeInstanceOf(FormData)
    expect((body as FormData).get('file')).toBeInstanceOf(Blob)
    expect((body as FormData).get('file')).not.toBeNull()
  })

  it('GETs the dead letter queue', async () => {
    const { client, fetchImpl } = makeClient(
      jsonResponse({ configured: false, entries: [], total: 0, pending_sources: [] }),
    )

    await client.listDlq()

    expect(fetchImpl.mock.calls[0][0]).toBe('http://api.test/documents/dlq')
  })

  it('DELETEs a document by job ID', async () => {
    const { client, fetchImpl } = makeClient(
      jsonResponse({ job_id: 'j1', deleted: true, file_removed: true }),
    )

    await client.deleteDocument('j1')

    const [url, init] = fetchImpl.mock.calls[0]
    expect(url).toBe('http://api.test/documents/j1')
    expect(init?.method).toBe('DELETE')
  })

  it('POSTs /query as JSON', async () => {
    const { client, fetchImpl } = makeClient(
      jsonResponse({ question: 'What is RAG?', answer: '...', refused: false }),
    )

    await client.query({ question: 'What is RAG?', top_k: 3 })

    const [url, init] = fetchImpl.mock.calls[0]
    expect(url).toBe('http://api.test/query')
    expect(init?.method).toBe('POST')
    expect(init?.headers).toEqual({ 'Content-Type': 'application/json' })
    expect(JSON.parse(String(init?.body))).toEqual({ question: 'What is RAG?', top_k: 3 })
  })
})

describe('ApiError', () => {
  it('parses the API error envelope', async () => {
    const { client } = makeClient(
      jsonResponse(
        {
          error: {
            type: 'ValidationError',
            message: 'question must not be blank',
            status_code: 422,
            correlation_id: 'cid-1',
          },
        },
        { status: 422 },
      ),
    )

    const error = await client.query({ question: ' ' }).catch((err: unknown) => err)

    expect(error).toBeInstanceOf(ApiError)
    const apiError = error as ApiError
    expect(apiError.message).toBe('question must not be blank')
    expect(apiError.status).toBe(422)
    expect(apiError.type).toBe('ValidationError')
    expect(apiError.correlationId).toBe('cid-1')
  })

  it('falls back to the HTTP status for non-JSON errors', async () => {
    const { client } = makeClient(
      new Response('boom', { status: 503, headers: { 'x-correlation-id': 'h-1' } }),
    )

    const error = (await client.health().catch((err: unknown) => err)) as ApiError

    expect(error).toBeInstanceOf(ApiError)
    expect(error.message).toBe('Request failed with status 503')
    expect(error.status).toBe(503)
    expect(error.type).toBe('APIError')
    expect(error.correlationId).toBe('h-1')
  })
})
