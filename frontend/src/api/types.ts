/**
 * TypeScript mirrors of the Stage D Pydantic schemas
 * (`src/airag/api/schemas.py`). Keep both sides in sync when a contract changes.
 */

export type JobStatus = "queued" | "running" | "succeeded" | "failed";

export interface HealthResponse {
  status: string;
  app: string;
  version: string;
}

export interface ReadinessCheck {
  name: string;
  ok: boolean;
  detail?: string | null;
}

export interface ReadyResponse {
  status: string;
  checks: ReadinessCheck[];
}

/** Summary statistics for one latency histogram, in seconds (GET /metrics). */
export interface HistogramStatsResponse {
  count: number;
  total: number;
  min: number;
  max: number;
  avg: number;
  p50: number;
  p95: number;
}

/** In-process counters and latency histograms (GET /metrics, step 11.5). */
export interface MetricsResponse {
  counters: Record<string, number>;
  histograms: Record<string, HistogramStatsResponse>;
}

/** One upload/ingestion job (GET /documents, GET /jobs/{id}, POST /documents). */
export interface JobResponse {
  job_id: string;
  status: JobStatus;
  filename: string;
  content_type?: string | null;
  size_bytes: number;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  error?: string | null;
  result?: Record<string, unknown> | null;
}

export interface DocumentListResponse {
  documents: JobResponse[];
  total: number;
}

/** One failed file from the shared dead letter queue (GET /documents/dlq). */
export interface DLQEntryResponse {
  source: string;
  error: string;
  error_type: string;
  timestamp: string;
  content_hash: string;
  chunks: number;
}

export interface DLQListResponse {
  configured: boolean;
  entries: DLQEntryResponse[];
  total: number;
  pending_sources: string[];
}

/** Outcome of DELETE /documents/{job_id}. */
export interface DeleteDocumentResponse {
  job_id: string;
  deleted: boolean;
  file_removed: boolean;
  vectors_deleted: number;
  dlq_entries_removed: number;
}

export interface CitationResponse {
  source: string;
  page?: number | null;
}

/** Retrieval hit with its similarity score and passage text (POST /query). */
export interface RetrievalScoreResponse {
  chunk_id: string;
  source: string;
  page?: number | null;
  score: number;
  /** Cited passage text; absent only for pre-9.3 API payloads. */
  text?: string | null;
}

export interface QueryRequest {
  question: string;
  top_k?: number | null;
  score_threshold?: number | null;
  where?: Record<string, unknown> | null;
  options?: Record<string, unknown> | null;
}

export interface QueryResponse {
  question: string;
  answer: string;
  citations: CitationResponse[];
  refused: boolean;
  reason: string;
  best_score?: number | null;
  results: RetrievalScoreResponse[];
  model?: string | null;
}

/** Stable error envelope returned by the API for every failure. */
export interface ErrorBody {
  type: string;
  message: string;
  status_code: number;
  correlation_id?: string;
  details?: unknown;
}

export interface ErrorResponse {
  error: ErrorBody;
}
