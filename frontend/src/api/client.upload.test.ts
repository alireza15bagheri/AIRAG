// @vitest-environment jsdom
/**
 * Tests for XHR-based upload progress (step 9.2).
 *
 * ``XMLHttpRequest`` is replaced with a controllable fake so progress events,
 * success, error-envelope and network-failure paths are deterministic.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiClient, ApiError } from './client'

class FakeXMLHttpRequest {
  static instances: FakeXMLHttpRequest[] = []

  upload = new EventTarget()
  status = 0
  responseText = ''
  method = ''
  url = ''
  body: FormData | null = null
  onload: (() => void) | null = null
  onerror: (() => void) | null = null
  requestHeaders: Record<string, string> = {}
  private headers: Record<string, string> = {}

  open(method: string, url: string): void {
    this.method = method
    this.url = url
  }

  send(body: FormData): void {
    this.body = body
    FakeXMLHttpRequest.instances.push(this)
  }

  setRequestHeader(name: string, value: string): void {
    this.requestHeaders[name] = value
  }

  getResponseHeader(name: string): string | null {
    return this.headers[name.toLowerCase()] ?? null
  }

  setResponseHeader(name: string, value: string): void {
    this.headers[name.toLowerCase()] = value
  }

  emitProgress(loaded: number, total: number): void {
    this.upload.dispatchEvent(
      new ProgressEvent('progress', { lengthComputable: true, loaded, total }),
    )
  }
}

beforeEach(() => {
  FakeXMLHttpRequest.instances = []
  vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest)
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('ApiClient.uploadDocument with progress', () => {
  it('reports upload progress and resolves the job', async () => {
    const client = new ApiClient({ baseUrl: 'http://api.test' })
    const onProgress = vi.fn()

    const promise = client.uploadDocument(new Blob(['hello']), 'notes.txt', { onProgress })
    const xhr = FakeXMLHttpRequest.instances[0]

    expect(xhr.method).toBe('POST')
    expect(xhr.url).toBe('http://api.test/documents')
    expect(xhr.body).toBeInstanceOf(FormData)

    xhr.emitProgress(25, 100)
    xhr.emitProgress(100, 100)
    xhr.status = 202
    xhr.responseText = JSON.stringify({ job_id: 'job-1', status: 'queued' })
    xhr.onload?.()

    await expect(promise).resolves.toMatchObject({ job_id: 'job-1', status: 'queued' })
    expect(onProgress).toHaveBeenNthCalledWith(1, 25, 100)
    expect(onProgress).toHaveBeenNthCalledWith(2, 100, 100)
  })

  it('sends the API key on progress uploads', async () => {
    const client = new ApiClient({ baseUrl: 'http://api.test', apiKey: 'secret-key' })

    const promise = client.uploadDocument(new Blob(['hello']), 'notes.txt', {
      onProgress: vi.fn(),
    })
    const xhr = FakeXMLHttpRequest.instances[0]

    expect(xhr.requestHeaders['X-API-Key']).toBe('secret-key')

    xhr.status = 202
    xhr.responseText = JSON.stringify({ job_id: 'job-1', status: 'queued' })
    xhr.onload?.()

    await expect(promise).resolves.toMatchObject({ job_id: 'job-1' })
  })

  it('rejects with the parsed error envelope', async () => {
    const client = new ApiClient({ baseUrl: 'http://api.test' })

    const promise = client.uploadDocument(new Blob(['x']), undefined, { onProgress: vi.fn() })
    const xhr = FakeXMLHttpRequest.instances[0]

    xhr.status = 422
    xhr.responseText = JSON.stringify({
      error: {
        type: 'UnsupportedFormatError',
        message: 'nope',
        status_code: 422,
        correlation_id: 'cid-9',
      },
    })
    xhr.onload?.()

    const error = (await promise.catch((err: unknown) => err)) as ApiError
    expect(error).toBeInstanceOf(ApiError)
    expect(error.status).toBe(422)
    expect(error.type).toBe('UnsupportedFormatError')
    expect(error.message).toBe('nope')
    expect(error.correlationId).toBe('cid-9')
  })

  it('rejects on network failure', async () => {
    const client = new ApiClient({ baseUrl: 'http://api.test' })

    const promise = client.uploadDocument(new Blob(['x']), undefined, { onProgress: vi.fn() })
    FakeXMLHttpRequest.instances[0].onerror?.()

    const error = (await promise.catch((err: unknown) => err)) as ApiError
    expect(error).toBeInstanceOf(ApiError)
    expect(error.status).toBe(0)
  })
})
