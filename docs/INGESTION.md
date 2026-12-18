# Ingestion Guide

> End-to-end guide to AIRAG document ingestion (Stage A / Phase 2, extended in
> Phases 10-11): loading, chunking, embedding, vector storage, checkpoints,
> dead-letter replay, configuration and troubleshooting. Everything here is
> model-free until you run a real pipeline; tests inject fake encoders/writers.

---

## 1. What ingestion does

```
discover files -> load/extract -> normalize -> chunk -> embed -> upsert to ChromaDB
```

| Stage | Component | Output |
|-------|-----------|--------|
| Discovery | `DocumentIngestionService` | Supported files, optional recursion and content deduplication |
| Loading | `LoaderFactory` + `DocumentLoader` implementations | `ExtractedDocument` with text, pages, metadata, SHA-256 content hash |
| Chunking | `FixedSizeChunker`, `SentenceAwareChunker`, `SemanticChunker`, `ParentChildChunker` | `Chunk` objects with source/page/offset metadata |
| Embedding | `EmbeddingService` | Batched, LRU-cached vectors with bounded retries |
| Storage | `VectorStoreWriter` | Idempotent ChromaDB upserts keyed by document hash + chunk index |

### Supported formats

| Extension | Loader | Notes |
|-----------|--------|-------|
| `.pdf` | `PDFLoader` (PyMuPDF) | Page-aware; encrypted PDFs require `loader_options` (for example a password); scanned PDFs without a text layer fail cleanly |
| `.docx` | `DocxLoader` (python-docx) | Paragraph and table text plus core properties |
| `.md`, `.markdown` | `MarkdownLoader` | Frontmatter and heading hierarchy are preserved in metadata |
| `.txt`, `.text` | `TextLoader` | Encoding detection, BOM handling and binary sniffing |

The API upload allowlist is narrower by default (`.pdf`, `.docx`, `.md`, `.txt`)
and is controlled by `ALLOWED_EXTENSIONS`; the CLI registry additionally
accepts `.markdown` and `.text`.

### Idempotency and metadata

- `ExtractedDocument.content_hash` is the SHA-256 of the extracted text.
- `VectorStoreWriter.document_id()` uses that hash (or a text hash when absent).
- Chunk IDs are `"<document_id>:<chunk_index>"`.
- Re-ingesting unchanged text skips the upsert (`skipped`); changed text at the
  same chunk index is updated (`updated`); new chunks are written (`written`).
- Chunk metadata inherits loader metadata (`source`, format-specific keys such
  as `section`) and adds `page`, `chunk_index`, `start_char`, `end_char`,
  `hash` and `ingested_at`; the writer adds `chunk_hash`.
- Duplicate content inside one run is skipped when deduplication is enabled.

---

## 2. Quick start

```bash
# List the extensions registered by the loader factory
PYTHONPATH=src python -m src.airag.ingestion.cli extensions

# Full pipeline over a directory, with checkpoint/resume, progress and a DLQ
PYTHONPATH=src python -m src.airag.ingestion.cli ingest path/to/docs \
  --config config/ingestion.yaml \
  --checkpoint .airag-checkpoint.json \
  --dlq .airag-dlq.jsonl \
  --progress \
  -o ingestion-results.json
```

`--progress` writes the tqdm bar to stderr, so stdout stays JSON-clean when
`--verbose` is used. The command exits `0` only when no file failed and at
least one file succeeded or resumed; otherwise it exits `1`.

---

## 3. CLI reference

Global option: `--log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}` (default
`INFO`). Structured JSON logs go to stderr.

| Command | Purpose |
|---------|---------|
| `directory PATH` | Load and inspect a directory without chunking/embedding |
| `files PATH...` | Load and inspect specific files |
| `ingest PATH` | Full load -> chunk -> embed -> store pipeline |
| `extensions` | Print registered extensions |

### `ingest` options

| Option | Meaning |
|--------|---------|
| `path` | File or directory to ingest (not needed with `--retry-dlq`) |
| `--config PATH` | YAML or JSON configuration file |
| `--chunker {fixed,sentence,semantic,parent_child}` | Override `chunker` from config |
| `--chunk-size N` | Override `chunk_size` from config |
| `--overlap N` | Override `overlap` from config |
| `--no-recursive` | Only process the top level of a directory |
| `--checkpoint PATH` | JSON checkpoint enabling resume of completed documents |
| `--progress` | Show a tqdm progress bar on stderr |
| `--dlq PATH` | JSONL dead-letter queue path (overrides config) |
| `--retry-dlq` | Re-ingest pending DLQ sources instead of a new path |
| `-o, --output PATH` | Write the JSON result payload to a file |
| `-v, --verbose` | Print the full JSON payload to stdout |

### `directory` and `files` options

Both commands support `--no-deduplicate`, `--fail-fast`, `-o/--output` and
`-v/--verbose`. `directory` additionally supports `-r/--recursive` (default
on), `--no-recursive` and `-e/--extensions EXT...`.

### Examples

```bash
# Inspect a folder without embedding anything
PYTHONPATH=src python -m src.airag.ingestion.cli directory docs --verbose

# Replay only the files recorded in the DLQ
PYTHONPATH=src python -m src.airag.ingestion.cli ingest --retry-dlq \
  --config config/ingestion.yaml --dlq .airag-dlq.jsonl

# Use token-aware fixed chunks
PYTHONPATH=src python -m src.airag.ingestion.cli ingest docs \
  --chunker fixed --chunk-size 256 --overlap 32
```

`length_unit` is set in the config file (`char` or `token`); the CLI does not
expose a separate flag for it.

---

## 4. Configuration layers

Configuration precedence, highest first:

1. CLI flags (`--chunker`, `--chunk-size`, `--overlap`, `--no-recursive`, `--dlq`).
2. YAML/JSON file passed with `--config`.
3. Environment `Settings` through `IngestionConfig.from_settings()`.
4. `IngestionConfig` dataclass defaults.

`load_config(path, base=...)` merges the file over the base and rejects unknown
keys, so a typo fails at startup rather than being ignored. The committed
sample is [`config/ingestion.yaml`](../config/ingestion.yaml).

```yaml
# Abridged from config/ingestion.yaml; the committed file is authoritative.
chunker: fixed              # fixed | sentence | semantic | parent_child
chunk_size: 500
overlap: 50
length_unit: char           # char | token
parent_chunk_size: 2000
parent_candidate_multiplier: 2

embedding_model: all-MiniLM-L6-v2
embedding_batch_size: 32
embedding_max_retries: 3
embedding_retry_backoff: 0.5
embedding_max_retry_backoff: 8.0
cache_size: 1024

collection_name: airag_chunks
persist_directory: null
recursive: true

retrieval_top_k: 5
score_threshold: null
max_query_tokens: null
expansion_map: {}
retrieval_strategy: dense
hybrid_dense_weight: 0.7
hybrid_sparse_weight: 0.3
hybrid_candidate_multiplier: 3

enable_reranking: false
reranker_model: cross-encoder/ms-marco-MiniLM-L-6-v2
reranker_candidate_multiplier: 3
reranker_batch_size: 32

enable_multi_query: false
multi_query_max_variants: 3
multi_query_candidate_multiplier: 2
multi_query_cache_size: 256
query_rewrites: {}

dlq_path: .airag_dlq.jsonl
loader_options: {}
generation:
  model: llama3.2:3b
  base_url: http://localhost:11434
```

### Configuration reference

Every `IngestionConfig` field is listed below. Environment names come from the
`Settings` bridge; fields marked "file/CLI only" have no environment variable.

| Field | Default | Environment | Purpose |
|-------|---------|-------------|---------|
| `chunker` | `fixed` | `CHUNK_STRATEGY` (`sentence_aware` maps to `sentence`) | Chunking strategy |
| `chunk_size` | `500` | `CHUNK_SIZE` | Maximum child chunk length |
| `overlap` | `50` | `CHUNK_OVERLAP` | Overlap between adjacent child chunks |
| `length_unit` | `char` | file only | `char` or `token` measurement |
| `parent_chunk_size` | `2000` | `PARENT_CHUNK_SIZE` | Parent size for `parent_child`; must exceed `chunk_size` |
| `parent_candidate_multiplier` | `2` | `PARENT_CANDIDATE_MULTIPLIER` | Child candidates per expanded parent result |
| `embedding_model` | `all-MiniLM-L6-v2` | `EMBEDDING_MODEL` | SentenceTransformer model |
| `embedding_batch_size` | `32` | `EMBEDDING_BATCH_SIZE` | Texts per encoder call |
| `embedding_max_retries` | `3` | `EMBEDDING_MAX_RETRIES` | Retries after the first failed encoder call |
| `embedding_retry_backoff` | `0.5` | `EMBEDDING_RETRY_BACKOFF` | Base backoff in seconds, doubled per retry |
| `embedding_max_retry_backoff` | `8.0` | `EMBEDDING_MAX_RETRY_BACKOFF` | Cap for one backoff sleep |
| `cache_size` | `1024` | `EMBEDDING_CACHE_SIZE` | LRU vectors; `0` disables caching |
| `collection_name` | `airag_chunks` | `CHROMA_COLLECTION_NAME` | ChromaDB collection |
| `persist_directory` | `null` | `CHROMA_PERSIST_DIR` | Persistent Chroma directory; `null` uses an ephemeral store |
| `recursive` | `true` | file/CLI only (`--no-recursive`) | Directory traversal |
| `dlq_path` | `null` | `DLQ_PATH` | JSONL dead-letter queue; `null` disables it |
| `loader_options` | `{}` | file only | Extra loader keyword arguments (for example a PDF password) |
| `retrieval_top_k` | `5` | `TOP_K` | Default retrieval depth for the evaluation/retrieval bridge |
| `score_threshold` | `null` | `SIMILARITY_THRESHOLD` | Minimum similarity; `null` keeps all results |
| `max_query_tokens` | `null` | `MAX_QUERY_TOKENS` | Query token cap before embedding |
| `expansion_map` | `{}` | `QUERY_EXPANSION` | Term/phrase expansions applied to queries |
| `retrieval_strategy` | `dense` | `RETRIEVAL_STRATEGY` | `dense` or `hybrid` |
| `hybrid_dense_weight` | `0.7` | `HYBRID_DENSE_WEIGHT` | Normalized dense score weight |
| `hybrid_sparse_weight` | `0.3` | `HYBRID_SPARSE_WEIGHT` | Normalized BM25 score weight |
| `hybrid_candidate_multiplier` | `3` | `HYBRID_CANDIDATE_MULTIPLIER` | Candidate depth relative to `top_k` |
| `enable_reranking` | `false` | `ENABLE_RERANKING` | Cross-encoder reranking |
| `reranker_model` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `RERANKER_MODEL` | Cross-encoder model |
| `reranker_candidate_multiplier` | `3` | `RERANKER_CANDIDATE_MULTIPLIER` | Rerank depth relative to `top_k` |
| `reranker_batch_size` | `32` | `RERANKER_BATCH_SIZE` | Query/chunk pairs per batch |
| `enable_multi_query` | `false` | `ENABLE_MULTI_QUERY` | Multi-query retrieval |
| `multi_query_max_variants` | `3` | `MULTI_QUERY_MAX_VARIANTS` | Variants including the original |
| `multi_query_candidate_multiplier` | `2` | `MULTI_QUERY_CANDIDATE_MULTIPLIER` | Per-variant depth relative to `top_k` |
| `multi_query_cache_size` | `256` | `MULTI_QUERY_CACHE_SIZE` | Rewrite LRU entries; `0` disables caching |
| `query_rewrites` | `{}` | `QUERY_REWRITES` | Phrase alternatives for the rule-based rewriter |
| `generation` | `{}` | `OLLAMA_*` via `OllamaConfig.from_settings()` | Nested LLM settings validated by `OllamaConfig` |

> `config/ingestion.yaml` sets `score_threshold: null`, which overrides the
> environment default. Remove that key if you want `SIMILARITY_THRESHOLD` to
> apply to retrieval built from the file.

Complex environment values use JSON syntax, for example
`QUERY_EXPANSION={"faq": "frequently asked questions"}` and
`QUERY_REWRITES={"faq": ["frequently asked questions"]}`.

---

## 5. Chunking strategies

| Strategy | How it splits | Best for | Trade-off |
|----------|---------------|----------|-----------|
| `fixed` | Fixed windows with overlap, page-preserving | Predictable sizes and fast tests | Can cut sentences |
| `sentence` | Packs whole sentences up to the size limit | Prose and documentation | Ignores topical shifts |
| `semantic` | Places boundaries where adjacent sentence embeddings are dissimilar | Long, multi-topic documents | Extra embedding calls and cost |
| `parent_child` | Small child chunks indexed for retrieval; larger parent chunks stored in child metadata | Questions that need surrounding context | Larger metadata and parent expansion at query time |

The application `Settings` default is `CHUNK_STRATEGY=sentence_aware` (which
maps to `sentence`), while the committed sample config starts from `fixed`.
Choose explicitly rather than relying on the difference.

`parent_child` requires `parent_chunk_size > chunk_size`; the validator rejects
the inverse at startup and in `IngestionConfig.validate()`. Parent text is
duplicated in each child's metadata, parents are sentence-aligned and
non-overlapping, and a single sentence longer than a limit is kept intact.

---

## 6. Embeddings

`EmbeddingService` provides:

- **Batching:** unique uncached texts are sent in `embedding_batch_size` groups.
- **Caching:** an LRU cache of `cache_size` vectors; duplicate texts in one call
  are encoded once and repeated queries reuse vectors.
- **Retries:** `embedding_max_retries` retries after the first failure with
  capped exponential backoff (`embedding_retry_backoff` doubled per attempt,
  capped by `embedding_max_retry_backoff`).
- **Lazy model loading:** `sentence_transformers` is imported and the model is
  loaded on first use, never at module import.
- **Thread safety:** cache, dimension check and lazy initialization are guarded
  by a lock because query preparation runs in worker threads.

The first real ingestion downloads the model unless it is already cached. Set
`HF_HOME` (the Compose stack uses `/home/airag/.cache/huggingface`) to control
where weights live. Tests inject a deterministic encoder and never download
weights.

---

## 7. Vector storage

`VectorStoreWriter` opens the configured ChromaDB collection and upserts in
batches of 64 chunks. `persist_directory` selects a `PersistentClient`; leaving
it `null` uses an ephemeral client (useful for tests and experiments).

- Stable IDs make re-ingestion idempotent.
- `chunk_hash` metadata distinguishes unchanged from changed text.
- `delete_by_source(source)` removes every chunk whose `source` metadata
  matches, which is the primitive behind `DELETE /documents/{job_id}`.
- `CHROMA_DISTANCE_FUNCTION` is validated at startup, but the ingestion writer
  opens the collection with ChromaDB defaults; keep the collection consistent
  when you switch distance functions.

---

## 8. Checkpoints and resume

Pass `--checkpoint PATH` to persist completed document hashes:

```json
{
  "version": 1,
  "completed": {
    "<sha256>": {
      "source": "docs/handbook.pdf",
      "completed_at": "2026-12-18T09:00:00+00:00"
    }
  }
}
```

- Saves are atomic: a temporary file is written and then replaced.
- A missing or corrupt checkpoint starts empty instead of aborting the run.
- Completed documents are skipped on the next run, and the result reports
  `resumed`.
- The checkpoint is keyed by content hash, so moving an unchanged file does not
  force re-embedding, while editing it does.

---

## 9. Dead-letter queue

Failed files are appended to a JSONL queue when `dlq_path`/`DLQ_PATH` or
`--dlq` is configured. Entries contain `source`, `error`, `error_type`,
`timestamp`, `content_hash` and `chunks`. Writes are deduplicated by source,
error type, content hash and message, so repeated identical failures do not
grow the file indefinitely.

```bash
# Inspect the queue
cat .airag-dlq.jsonl

# Replay every pending source from the CLI
PYTHONPATH=src python -m src.airag.ingestion.cli ingest --retry-dlq \
  --dlq .airag-dlq.jsonl --config config/ingestion.yaml

# Or replay through the API (requires DLQ_PATH)
curl -X POST -H "X-API-Key: $API_KEY" \
  http://127.0.0.1:8000/documents/dlq/retry
```

Failed retries remain queued. The API replays only paths already recorded in
the queue; it never accepts caller-supplied paths. `--retry-dlq` requires
`--dlq` or `dlq_path` in the config.

---

## 10. Logging and metrics

- Structured JSON logs go to stderr; `--log-level` controls verbosity.
- A correlation ID is attached to CLI runs and propagated by the API.
- Counters: `files_processed_total`, `files_succeeded_total`,
  `files_failed_total`, `files_skipped_total`, `chunks_created_total`,
  `chunks_written_total`, `chunks_updated_total`, `chunks_skipped_total`.
- Histograms: `load_latency_seconds`, `chunk_latency_seconds`,
  `embed_latency_seconds`, `store_latency_seconds`, `query_latency_seconds`.
- The API exposes the same registry at `GET /metrics`; the CLI prints a summary
  and includes the full snapshot in `--verbose`/`--output` payloads.

See [PERFORMANCE.md](PERFORMANCE.md) for budgets and the model-free baseline.

---

## 11. Programmatic usage

```python
from src.airag.ingestion.config import IngestionConfig, create_components, load_config
from src.airag.ingestion.dlq import DeadLetterQueue
from src.airag.ingestion.pipeline import CheckpointManager, IngestionPipeline
from src.airag.ingestion.service import DocumentIngestionService

config = load_config(
    "config/ingestion.yaml",
    base=IngestionConfig.from_settings(),
)
chunker, embedding_pipeline = create_components(config)
pipeline = IngestionPipeline(
    chunker,
    embedding_pipeline,
    DocumentIngestionService(
        recursive=config.recursive,
        loader_options=config.loader_options,
    ),
    checkpoint=CheckpointManager(".airag-checkpoint.json"),
    dlq=DeadLetterQueue(config.dlq_path) if config.dlq_path else None,
)
result = pipeline.ingest("docs")
print(result.files, result.succeeded, result.failed, result.chunks)
```

`create_components(config, embedder=..., writer=...)` accepts fakes, which is
how the deterministic performance and pipeline tests avoid model downloads and
persistent ChromaDB.

---

## 12. Tuning guidance

| Goal | Change |
|------|--------|
| Faster re-ingestion | Keep a checkpoint and leave `EMBEDDING_CACHE_SIZE` above zero |
| Higher embedding throughput | Raise `EMBEDDING_BATCH_SIZE` until memory pressure appears |
| Lower memory | Lower `EMBEDDING_BATCH_SIZE`/`EMBEDDING_CACHE_SIZE`, use `char` chunks |
| Better prose boundaries | Use `chunker: sentence` |
| Better topical boundaries | Use `chunker: semantic` and budget extra embedding calls |
| More context per answer | Use `chunker: parent_child` with a larger `parent_chunk_size` |
| Persistent local data | Set `persist_directory`/`CHROMA_PERSIST_DIR` |

The performance targets are ingestion >= 10 chunks/s on local CPU with warm
models; measure with the real encoder before changing production settings.

---

## 13. Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `UnsupportedFormatError` | Extension not registered or API allowlist missing it; check `ALLOWED_EXTENSIONS` and `extensions` |
| PDF loads with empty text | Scanned PDF without a text layer; OCR is not implemented |
| `EmbeddingError` after retries | Model download/network failure or invalid model name; pre-cache weights or lower retry settings |
| `VectorStoreError: Could not open vector collection` | Chroma directory is locked by another process, unwritable or corrupted |
| `ValidationError: overlap must be ...` | `overlap` must be non-negative and smaller than `chunk_size` |
| `--retry-dlq requires --dlq or config.dlq_path` | Configure a DLQ path before replaying |
| Checkpoint does not resume | The file content changed (new hash) or the checkpoint path differs |
| Ingestion is slow | First run downloads the model; later runs use the cache and persistent Chroma |
| Disk full during ingestion | Chroma and uploads need free space; prune old collections/uploads or move `persist_directory` |

---

## 14. Tests and determinism

Ingestion tests are model-free: loaders use generated fixtures, chunkers use
character tokenizers, embedding tests inject fake encoders, and vector-store
tests use ephemeral Chroma collections or fakes. Run the focused suites with:

```bash
PYTHONPATH=src python -m pytest tests/unit/ingestion -q
PYTHONPATH=src python -m pytest tests/unit/test_embedding.py tests/unit/test_vector_store.py -q
```

The documentation itself is covered by static contract tests in
`tests/unit/test_docs_contracts.py` (CLI options, configuration fields and
cross-links).
