/**
 * Typed client for the AIRAG FastAPI backend (step 9.1).
 *
 * The base URL comes from ``VITE_API_BASE_URL`` and the optional API key from
 * ``VITE_API_KEY`` (see ``.env.example``); both can be overridden per instance
 * for tests or alternate deployments. Every method mirrors one Stage D
 * endpoint and returns its typed response; non-2xx responses raise ``ApiError``
 * carrying the API's error envelope.
 */

import type {
  DeleteDocumentResponse,
  DLQListResponse,
  DocumentListResponse,
  ErrorResponse,
  HealthResponse,
  JobResponse,
  JobStatus,
  QueryRequest,
  QueryResponse,
  ReadyResponse,
} from "./types";

export const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000";

export interface ApiErrorOptions {
  status: number;
  type?: string;
  correlationId?: string;
  details?: unknown;
}

/** Error raised for any non-2xx API response, parsed from the error envelope. */
export class ApiError extends Error {
  readonly status: number;
  readonly type: string;
  readonly correlationId?: string;
  readonly details?: unknown;

  constructor(message: string, options: ApiErrorOptions) {
    super(message);
    this.name = "ApiError";
    this.status = options.status;
    this.type = options.type ?? "APIError";
    this.correlationId = options.correlationId;
    this.details = options.details;
  }

  static async fromResponse(response: Response): Promise<ApiError> {
    let body: ErrorResponse | undefined;
    try {
      body = (await response.json()) as ErrorResponse;
    } catch {
      body = undefined;
    }
    const error = body?.error;
    return new ApiError(error?.message ?? `Request failed with status ${response.status}`, {
      status: error?.status_code ?? response.status,
      type: error?.type,
      correlationId:
        error?.correlation_id ?? response.headers.get("x-correlation-id") ?? undefined,
      details: error?.details,
    });
  }
}

export interface ApiClientOptions {
  /** Overrides ``VITE_API_BASE_URL``; trailing slashes are trimmed. */
  baseUrl?: string;
  /** Overrides ``VITE_API_KEY``; sent as the ``X-API-Key`` header. */
  apiKey?: string;
  /** Injectable fetch for tests; defaults to the global implementation. */
  fetchImpl?: typeof fetch;
}

export interface UploadOptions {
  /**
   * Byte-level upload progress (0..1 fractions of ``total``). Requires
   * ``XMLHttpRequest``; without it (or without this callback) the upload uses
   * plain ``fetch`` and only the resulting job status is observable.
   */
  onProgress?: (loaded: number, total: number) => void;
}

function resolveBaseUrl(explicit?: string): string {
  const configured = explicit ?? import.meta.env?.VITE_API_BASE_URL;
  const baseUrl = configured?.trim() ? configured : DEFAULT_API_BASE_URL;
  return baseUrl.replace(/\/+$/, "");
}

function resolveApiKey(explicit?: string): string | undefined {
  const configured = explicit ?? import.meta.env?.VITE_API_KEY;
  const apiKey = configured?.trim();
  return apiKey ? apiKey : undefined;
}

/** Thin typed wrapper over the Stage D HTTP API. */
export class ApiClient {
  readonly baseUrl: string;
  readonly apiKey: string | undefined;
  private readonly fetchImpl: typeof fetch;

  constructor(options: ApiClientOptions = {}) {
    this.baseUrl = resolveBaseUrl(options.baseUrl);
    this.apiKey = resolveApiKey(options.apiKey);
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
  }

  private withAuth(init?: RequestInit): RequestInit | undefined {
    if (!this.apiKey) {
      return init;
    }
    const headers = new Headers(init?.headers);
    headers.set("X-API-Key", this.apiKey);
    return { ...init, headers };
  }

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    const response = await this.fetchImpl(`${this.baseUrl}${path}`, this.withAuth(init));
    if (!response.ok) {
      throw await ApiError.fromResponse(response);
    }
    if (response.status === 204) {
      return undefined as T;
    }
    return (await response.json()) as T;
  }

  /** GET /healthz - liveness. */
  health(): Promise<HealthResponse> {
    return this.request<HealthResponse>("/healthz");
  }

  /** GET /readyz - readiness. */
  readiness(): Promise<ReadyResponse> {
    return this.request<ReadyResponse>("/readyz");
  }

  /** GET /documents - list uploads/jobs, newest first. */
  listDocuments(params: { status?: JobStatus; limit?: number } = {}): Promise<DocumentListResponse> {
    const search = new URLSearchParams();
    if (params.status) {
      search.set("status", params.status);
    }
    if (params.limit !== undefined) {
      search.set("limit", String(params.limit));
    }
    const query = search.toString();
    return this.request<DocumentListResponse>(`/documents${query ? `?${query}` : ""}`);
  }

  /** GET /jobs/{job_id} - one ingestion job. */
  getJob(jobId: string): Promise<JobResponse> {
    return this.request<JobResponse>(`/jobs/${encodeURIComponent(jobId)}`);
  }

  /** POST /documents - upload a file for background ingestion. */
  uploadDocument(file: Blob, filename?: string, options: UploadOptions = {}): Promise<JobResponse> {
    if (options.onProgress && typeof XMLHttpRequest !== "undefined") {
      return this.uploadWithProgress(file, filename, options.onProgress);
    }
    const form = new FormData();
    if (filename === undefined) {
      form.append("file", file);
    } else {
      form.append("file", file, filename);
    }
    return this.request<JobResponse>("/documents", { method: "POST", body: form });
  }

  /** Upload via XHR so the browser can report byte-level progress. */
  private uploadWithProgress(
    file: Blob,
    filename: string | undefined,
    onProgress: (loaded: number, total: number) => void,
  ): Promise<JobResponse> {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${this.baseUrl}/documents`);
      if (this.apiKey) {
        xhr.setRequestHeader("X-API-Key", this.apiKey);
      }
      xhr.upload.addEventListener("progress", (event) => {
        if (event.lengthComputable) {
          onProgress(event.loaded, event.total);
        }
      });
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText) as JobResponse);
          } catch {
            reject(new ApiError("Invalid JSON response", { status: xhr.status }));
          }
          return;
        }
        let body: ErrorResponse | undefined;
        try {
          body = JSON.parse(xhr.responseText) as ErrorResponse;
        } catch {
          body = undefined;
        }
        const error = body?.error;
        reject(
          new ApiError(error?.message ?? `Request failed with status ${xhr.status}`, {
            status: error?.status_code ?? xhr.status,
            type: error?.type,
            correlationId:
              error?.correlation_id ??
              xhr.getResponseHeader("x-correlation-id") ??
              undefined,
            details: error?.details,
          }),
        );
      };
      xhr.onerror = () => reject(new ApiError("Network error during upload", { status: 0 }));
      const form = new FormData();
      if (filename === undefined) {
        form.append("file", file);
      } else {
        form.append("file", file, filename);
      }
      xhr.send(form);
    });
  }

  /** GET /documents/dlq - shared dead letter queue. */
  listDlq(): Promise<DLQListResponse> {
    return this.request<DLQListResponse>("/documents/dlq");
  }

  /** DELETE /documents/{job_id} - remove upload, vectors and DLQ entries. */
  deleteDocument(jobId: string): Promise<DeleteDocumentResponse> {
    return this.request<DeleteDocumentResponse>(`/documents/${encodeURIComponent(jobId)}`, {
      method: "DELETE",
    });
  }

  /** POST /query - grounded Q&A. */
  query(request: QueryRequest): Promise<QueryResponse> {
    return this.request<QueryResponse>("/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
  }
}

/** Default client configured from ``VITE_API_BASE_URL``. */
export const apiClient = new ApiClient();
