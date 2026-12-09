# AIRAG - Learning-Driven RAG Application

> **A Retrieval-Augmented Generation application built as a structured learning journey.**  
> This project serves both as a portfolio-quality RAG system and a comprehensive educational resource for understanding the architecture, concepts, and implementation of modern RAG pipelines.

---

## Project Overview

AIRAG (AI Retrieval-Augmented Generation) is a personal knowledge base and document question-answering system. It enables users to upload documents (PDF, Markdown, TXT, DOCX), process them into searchable chunks, and ask natural-language questions that are answered using only the information contained in the uploaded documents.

**Current Status:** Phase 1 - Understanding RAG Concepts ? **Complete** | Phase 2 - Document Ingestion ? **Complete** (all steps 2.1-2.6 implemented and tested; Stage B / Phase 6 retrieval ? **Complete** - 6.1-6.5 done; Stage C / Phase 7 ? **Complete** - 7.1-7.5 done; Stage D / Phase 8 ?? **In progress** - 8.1 FastAPI app factory/health/readiness/error-handler wiring, 8.2 document upload with background ingestion jobs and 8.3 document/job/DLQ listing plus DELETE with vector cleanup done, 8.4 grounded query endpoint and 8.5 finalized error-status mapping with correlation IDs done, next 8.6 expanded API integration tests). See **Complete Development Roadmap** below for the path to production readiness.

---

## Project Goals and Learning Objectives

### Software Engineering Goals
- Build a functional, maintainable, and portfolio-quality RAG application
- Follow professional software engineering practices (clean code, testing, documentation, Git workflows)
- Design for extensibility: modular architecture supporting future enhancements

### Learning Objectives
- **Understand** the theoretical foundations: LLMs, Transformers, tokens, embeddings, vector search
- **Implement** each RAG component from first principles before adopting libraries
- **Evaluate** trade-offs between chunking strategies, embedding models, retrieval parameters
- **Debug** and **optimize** the pipeline through experimentation
- **Document** decisions and learnings for future reference

---

## Key Features
 
| Feature | Status | Description |
|---------|--------|-------------|
| Document upload (PDF, MD, TXT, DOCX) | ðŸ”„ Partial | Loaders + factory + upload/list/delete endpoints (8.2-8.3); query endpoint planned |
| Text extraction & normalization | âœ… Implemented | Metadata preserved, encoding/whitespace normalized, errors wrapped |
| Recursive directory ingestion & CLI | âœ… Implemented | Discovery, hash deduplication, full pipeline `ingest`, JSON/human output |
| Configurable text chunking | âœ… Implemented | Fixed-size, sentence-aware and semantic strategies; strategy comparison partly documented |
| Embedding generation | ðŸ”„ Partial | `EmbeddingService` with batch/cache/retry; model comparison not yet implemented |
| Vector database (ChromaDB) | ðŸ”„ Partial | Idempotent writer + retrieval service + source-level delete cleanup implemented; query endpoints pending |
| Semantic retrieval | âœ… Implemented | `ChromaRetriever` with top-k/thresholds/filters, query preprocessing, config factory and recall/precision/MRR evaluation |
| LLM integration (Ollama) | ðŸ“‹ Planned | Local LLM, prompt construction, source attribution |
| FastAPI REST API | ðŸ”„ Partial | App factory, health/readiness, error envelopes, document upload with background jobs, job/DLQ status, document deletion and grounded query endpoint (8.4) and finalized error envelopes (8.5); streaming pending |
| Conversation history | ðŸ“‹ Planned | Multi-turn dialogue support |
| React frontend | ðŸ“‹ Planned | Document UI, chat interface, citations |
| Advanced RAG (reranking, hybrid search, etc.) | ðŸ“‹ Planned | Phase 10+ enhancements |
| Production readiness (Docker, monitoring, security) | ðŸ“‹ Planned | Phase 11+ |

**Legend:** âœ… Implemented | ðŸ”„ In Progress | ðŸ“‹ Planned | ðŸš« Not Started

---

## Technology Stack

### Backend
| Component | Technology | Version | Purpose |
|-----------|------------|---------|---------|
| API Framework | **FastAPI** | 0.162.2 | High-performance async REST API with automatic OpenAPI docs |
| Data Validation | **Pydantic** | 2.14.3 | Type-safe request/response models |
| Settings Management | **Pydantic-Settings** | 2.16.2 | Environment-based configuration |
| ASGI Server | **Uvicorn** | 0.54.0 | Production-grade async server |

### Document Processing
| Format | Library | Version |
|--------|---------|---------|
| PDF | **PyMuPDF (fitz)** | 1.28.2 |
| DOCX | **python-docx** | 1.2.0 |
| Markdown/TXT | **markdown** | 3.11.3 |

### RAG & AI
| Component | Technology | Version | Notes |
|-----------|------------|---------|-------|
| Embeddings | **Sentence Transformers** | 6.2.0 | `all-MiniLM-L6-v2` (384-dim, CPU-friendly) |
| ML Backend | **PyTorch** | 2.15.0 | CPU build (no CUDA required) |
| Transformers | **HuggingFace Transformers** | 5.22.2 | Model utilities, tokenizers |
| Acceleration | **Accelerate** | 1.15.0 | Optimized inference |
| Vector DB | **ChromaDB** | 1.5.9 | Local, persistent, no separate server needed |
| Local LLM | **Ollama** | 0.6.3 | `llama3.2:3b` or `phi3:mini` for 8GB VRAM |
| HTTP Client | **HTTPX** | 0.28.1 | Async requests for LLM APIs |
| LLM Abstraction | Custom interface | â€” | Swappable: Ollama, OpenAI, Anthropic, etc. |

### Development & Infrastructure
| Tool | Purpose |
|------|---------|
| **pytest** | Unit & integration testing (dev dependency) |
| **Docker / Docker Compose** | Containerization (planned) |
| **python-dotenv** | Environment variable management |
| **Git / GitHub** | Version control, CI/CD ready |
| **Ruff** | Linting & formatting (dev dependency) |
| **MyPy** | Type checking (dev dependency) |

### Frontend (Future)
- **React** (TypeScript) â€“ Phase 9+

---

## High-Level RAG Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Document Ingestion Pipeline"]
        A[Upload Document] --> B[Text Extraction]
        B --> C[Normalization]
        C --> D[Chunking]
        D --> E[Embedding Generation]
        E --> F[(Vector Database)]
    end

    subgraph Query["Query Pipeline"]
        G[User Question] --> H[Query Embedding]
        H --> I[Similarity Search]
        I --> J[Retrieve Top-K Chunks]
        J --> K[Prompt Construction]
        K --> L[LLM Generation]
        L --> M[Answer + Citations]
    end

    F -.-> I
    style Ingestion fill:#e8f5e9,stroke:#2e7d32
    style Query fill:#e3f2fd,stroke:#1565c0
```

### Component Interaction

```
â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
â”‚                        AIRAG APPLICATION                        â”‚
â”œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¤
â”‚  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”          â”‚
â”‚  â”‚   Ingestion  â”‚  â”‚   Retrieval  â”‚  â”‚  Generation  â”‚          â”‚
â”‚  â”‚   Service    â”‚â”€â”€â–¶â”‚   Service    â”‚â”€â”€â–¶â”‚   Service    â”‚          â”‚
â”‚  â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜  â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜  â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜          â”‚
â”‚         â”‚                â”‚                â”‚                      â”‚
â”‚         â–¼                â–¼                â–¼                      â”‚
â”‚  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”          â”‚
â”‚  â”‚ Document     â”‚  â”‚ Vector Store â”‚  â”‚ LLM Provider â”‚          â”‚
â”‚  â”‚ Loaders      â”‚  â”‚ (ChromaDB)   â”‚  â”‚ (Ollama/API) â”‚          â”‚
â”‚  â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜  â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜  â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜          â”‚
â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
```

---

## How RAG Works: The Pipeline

### 1. Document Ingestion
```
Document â†’ Extract Text â†’ Normalize â†’ Chunk â†’ Embed â†’ Store in Vector DB
```
- **Extraction**: Pull raw text + metadata (page numbers, headers) from files
- **Normalization**: Clean whitespace, fix encoding, standardize formatting
- **Chunking**: Split into overlapping segments (e.g., 500 tokens, 50 overlap)
- **Embedding**: Convert each chunk to a dense vector (semantic representation)
- **Storage**: Persist vectors + chunk text + metadata in ChromaDB

### 2. Query Processing
```
Question â†’ Embed â†’ Vector Search â†’ Retrieve Top-K â†’ Build Prompt â†’ Generate Answer
```
- **Query Embedding**: Same model as document embeddings for semantic alignment
- **Similarity Search**: Cosine similarity in vector space finds relevant chunks
- **Context Assembly**: Combine retrieved chunks into structured prompt
- **Grounded Generation**: LLM answers using ONLY provided context
- **Attribution**: Return answer with source document + chunk references

### Key Principle: Grounding
> The LLM **must not** use parametric knowledge. Answers come exclusively from retrieved documents. When context is insufficient, the system explicitly states this.

---

## Project Roadmap and Development Phases

### Phase 0 â€“ Project Foundation âœ… **Complete**
- [x] Repository initialized with Git remote (`origin` â†’ GitHub)
- [x] Architecture planned and documented
- [x] Technology stack selected and documented
- [x] Python environment setup (Python 3.15.2, `.venv` virtual environment)
- [x] Dependency management (`pyproject.toml` + `requirements.txt` with pinned versions)
- [x] `.gitignore` configured (Python, IDE, OS, ML artifacts, HuggingFace cache)
- [x] `.env.example` created with all configuration options
- [x] Development conventions documented in README
- [x] Source package scaffold: `src/airag/` with `__init__.py`, `config.py`, `core/`
- [x] Tests directory created: `tests/`
- [x] All core dependencies installed and verified (70+ packages via Tsinghua mirror)
- [x] Configuration system: Pydantic Settings loading from `.env` with validation

> **Note on Python 3.15 + onnxruntime:** ChromaDB 1.5.9 requires `onnxruntime` which has no wheel for Python 3.15 yet. **Workaround**: Use `SentenceTransformerEmbeddingFunction` (our intended architecture) instead of ChromaDB's default ONNX embedder. Verified working.

### Phase 1 â€“ Understanding RAG Concepts âœ… **Complete**
*Before coding: interactive learning sessions with code demonstrations*
- What are LLMs, Transformers, tokens?
- What are embeddings and vector space?
- Semantic search vs keyword search
- Vector databases and ANN algorithms
- Complete RAG pipeline walkthrough

### Phase 2 â€“ Document Ingestion âœ… **Complete**
- [x] Multi-format loaders: PDF, DOCX, Markdown, TXT (factory-based extension routing)
- [x] Metadata extraction: source, page count, format, dates, encoding, structure
- [x] Error handling for corrupted, encrypted and unsupported files
- [x] `ExtractedDocument` / `LoadResult` models with SHA-256 content hash and timestamps
- [x] Recursive directory ingestion service with content deduplication
- [x] CLI: `python -m src.airag.ingestion.cli {directory,files,extensions,ingest}`
- [x] Unit tests/integration tests for loaders, factory, models, service, CLI, exceptions, logging, metrics, DLQ, retrieval (base, Chroma, preprocessing, evaluation, config wiring), generation (Ollama client/config/factory + prompt/citation templates + context assembler + grounding gate + generation service) and API app factory/health/errors, document upload/list/delete/jobs/DLQ/query (1208 passing, 1 skipped)
- [x] Chunking contract (step 2.3.1: `Chunker` / `ChunkConfig` / `Chunk`)
- [x] Fixed-size chunking (step 2.3.2: char/token aware, page-preserving)
- [x] Sentence-aware chunking (step 2.3.3: boundaries, abbreviations, overlap)
- [x] Semantic chunking (step 2.3.4: embedding-similarity boundaries)
- [x] Embedding service (step 2.4.1: batched, cached, retry/backoff)
- [x] Vector store writer (step 2.4.2: batched upsert, idempotent by hash)
- [x] Chunk â†’ embedding â†’ document ID pipeline (step 2.4.3)
- [x] Full `IngestionPipeline` orchestrator (step 2.5.1)
- [x] YAML/JSON config + CLI wired to the orchestrator (step 2.5.2)
- [x] Progress reporting and checkpoint resume (step 2.5.4)
- [x] Exception hierarchy finalized (step 2.6.1)
- [x] Structured JSON logging with correlation IDs (step 2.6.2)
- [x] In-process metrics registry and pipeline instrumentation (step 2.6.3)
- [x] Dead letter queue for failed files (step 2.6.4: JSONL review + retry)

> **Roadmap note:** the phase headings below are the original learning-journey
> numbering. Chunking (Phase 3), embeddings (Phase 4) and vector storage
> (Phase 5) are tracked in this project as Phase 2 steps **2.3** and **2.4**.
> The detailed section after Phase 11 is authoritative for step numbers,
> file outputs, coverage targets and acceptance criteria.

### Phase 3 â€“ Text Chunking âœ… *(tracked as Phase 2 step 2.3 â€” implemented)*
- Configurable chunk size / overlap
- Strategies: fixed-size, sentence-aware, semantic
- Metadata propagation to chunks
- Visualization of chunk boundaries

### Phase 4 â€“ Embeddings âœ… *(tracked as Phase 2 step 2.4.1 â€” implemented)*
- Sentence Transformers integration
- Model comparison (MiniLM, MPNet, E5, BGE)
- Batch embedding generation
- Dimension and similarity metric analysis

### Phase 5 â€“ Vector Database âœ… *(tracked as steps 2.4.2â€“2.4.4 plus Phase 6 retrieval; writer + retriever implemented)*
- ChromaDB setup (persistent client)
- Collection management
- Vector upserts and retrieval; full CRUD endpoints remain Phase 8
- Similarity search with filters

### Phase 6 â€“ Retrieval Pipeline âœ… *(Stage B complete; steps 6.1â€“6.5)*
- Query preprocessing
- Top-k retrieval with thresholds
- Retrieval evaluation (precision/recall concepts)
- Metadata filtering
- Config-driven retriever factory and evaluation defaults

### Phase 7 ? LLM Integration & Generation ? *(Stage C complete; 7.1?7.5 done)*
- Ollama client wrapper ?
- Prompt templates (system, user, context) ?
- Source citation formatting ? (`[source, page]`)
- Context assembly ? (deduplicated, token-budgeted, citation-ready)
- Streaming responses ? (`answer()` non-streaming + `answer_stream()`; service in 7.5)
- Grounding gate ? (no results / low score / empty context ? refusal with zero LLM calls)

### Phase 8 ? Complete RAG API ?? *(Stage D in progress; 8.1-8.3 done)*
- [x] FastAPI application structure (app factory + settings validation)
- [x] Health/readiness endpoints (`/healthz`, `/readyz`) and OpenAPI/Swagger docs
- [x] Request validation + `IngestionError` -> HTTP error-handler wiring (correlation IDs)
- [x] Document upload: `POST /documents` multipart, extension/size validation, background ingestion job records (8.2)
- [x] Document/job/DLQ listing and `DELETE /documents/{id}` with vector-store cleanup (8.3)
- [x] Query endpoint (`POST /query` over `GenerationService`) (8.4)
- [x] Final error-status mapping across endpoints (8.5)
- [ ] API integration tests expansion for 8.6+


### Phase 9 â€“ Frontend ðŸ“‹
- React + TypeScript setup
- Document upload & management UI
- Chat interface with citations
- Conversation history panel

### Phase 10 â€“ Advanced RAG ðŸ“‹
- Hybrid search (BM25 + vector)
- Reranking (cross-encoders)
- Query rewriting / multi-query
- Parent-child chunking
- Agentic RAG patterns

### Phase 11 â€“ Production Readiness ðŸ“‹
- Docker multi-stage builds
- Structured logging (structlog)
- Configuration management (pydantic-settings)
- Security (input validation, rate limiting)
- Monitoring (Prometheus/Grafana hooks)
- Deployment documentation

### Phase 2 â€“ Detailed Implementation Plan (authoritative)

Source of truth: `E:\projects\airag_phase2_planning.md` (kept outside the repo).
This section mirrors that plan and adds live status; use **these** step IDs,
output paths and targets when choosing the next development task.

**Strategy:** modular, test-first, configurable, observable â€” loader abstraction
â†’ metadata â†’ chunking â†’ embedding/vector store â†’ orchestration/CLI â†’ errors/logging.

#### 2.1 Loader abstraction & factory

| Step | Description | Output | Status |
|------|-------------|--------|--------|
| 2.1.1 | `DocumentLoader` abstract base class | `loaders/base.py` | âœ… |
| 2.1.2 | `PDFLoader` (PyMuPDF) | `loaders/pdf.py` | âœ… |
| 2.1.3 | `DocxLoader`, `MarkdownLoader`, `TextLoader` | `loaders/*.py` | âœ… |
| 2.1.4 | `LoaderFactory` (extension â†’ loader) | `factory.py` | âœ… |

#### 2.2 Text extraction & metadata

| Step | Description | Output | Status |
|------|-------------|--------|--------|
| 2.2.1 | `ExtractedDocument` dataclass | `models.py` | âœ… |
| 2.2.2 | PDF metadata: page count, title, author, dates | `pdf.py::extract_metadata()` | âœ… |
| 2.2.3 | DOCX metadata: core + custom properties | `docx.py::extract_metadata()` | âœ… |
| 2.2.4 | Markdown metadata: frontmatter, heading hierarchy | `markdown.py::extract_metadata()` | âœ… |
| 2.2.5 | Text metadata: encoding, line/char counts | `text.py::extract_metadata()` | âœ… |

#### 2.3 Chunking strategies

| Step | Description | Output | Status |
|------|-------------|--------|--------|
| 2.3.1 | `Chunker` protocol + `ChunkConfig` dataclass | `chunking/base.py` | âœ… (includes `Chunk` value object) |
| 2.3.2 | `FixedSizeChunker` (size + overlap, char/token aware) | `chunking/fixed.py` | âœ… (100% coverage) |
| 2.3.3 | `SentenceAwareChunker` (sentence boundaries + overlap) | `chunking/sentence.py` | âœ… (100% coverage; see deviation note) |
| 2.3.4 | `SemanticChunker` (embedding-based boundaries) | `chunking/semantic.py` | âœ… (100% coverage) |

#### 2.4 Embedding & vector store integration

| Step | Description | Output | Status |
|------|-------------|--------|--------|
| 2.4.1 | `EmbeddingService` (batched, cached, retry) | `embedding.py` | âœ… (100% coverage) |
| 2.4.2 | `VectorStoreWriter` (upsert by content hash) | `vector_store.py` | âœ… (100% coverage) |
| 2.4.3 | Chunk â†’ embedding â†’ document ID pipeline | `pipeline.py` (`EmbeddingPipeline`) | âœ… (100% coverage) |
| 2.4.4 | Idempotent write: hash â†’ skip if exists | `vector_store.py` | âœ… (skip-if-unchanged implemented in 2.4.2) |

#### 2.5 Orchestration & CLI

| Step | Description | Output | Status |
|------|-------------|--------|--------|
| 2.5.1 | `IngestionPipeline` (load â†’ extract â†’ chunk â†’ embed â†’ store) | `pipeline.py` | âœ… (full orchestrator; 100% coverage) |
| 2.5.2 | CLI: `airag ingest <path> [--recursive] [--config]` | `cli/ingest.py` | âœ… (as `ingestion/cli.py`, full pipeline wired) |
| 2.5.2* | YAML/JSON config for chunking/embedding/loaders | `config/ingestion.yaml` | âœ… (`ingestion/config.py` + sample file) |
| 2.5.4 | Progress reporting (tqdm), resume/checkpoint | `pipeline.py` | âœ… (`CheckpointManager` + `TqdmProgress`, 100% coverage) |

> There is **no step 2.5.5** in the source plan. Directory traversal is a
> 2.5.1 responsibility; the existing service/CLI are documented against 2.5.1/2.5.2.

#### 2.6 Error handling & observability

| Step | Description | Output | Status |
|------|-------------|--------|--------|
| 2.6.1 | Exception hierarchy (`LoadError`, `ChunkError`, `EmbeddingError`) | `exceptions.py` | âœ… (finalized, 100% coverage) |
| 2.6.2 | Structured logging (JSON, correlation IDs) | `logging.py` | âœ… (100% coverage, CLI wired) |
| 2.6.3 | Metrics: files, chunks, latency | `metrics.py` | âœ… (100% coverage, pipelines + CLI wired) |
| 2.6.4 | Dead letter queue: failed files â†’ retry / review | `dlq.py`, `pipeline.py` | âœ… (100% coverage, CLI retry wired) |

#### Testing framework and targets

| Module | Target coverage | Current |
|--------|-----------------|---------|
| `loaders/pdf.py` | 90% | 92% |
| `loaders/docx.py` | 90% | 100% |
| `loaders/markdown.py` | 90% | 95% |
| `chunking/base.py` | â€” (contract; not in plan table) | 100% |
| `chunking/fixed.py` | 95% | 100% |
| `chunking/sentence.py` | 85% | 100% |
| `chunking/semantic.py` | 80% | 100% |
| `embedding.py` | 90% | 100% |
| `exceptions.py` | â€” (not in plan table) | 100% |
| `logging.py` | â€” (not in plan table) | 100% |
| `metrics.py` | â€” (not in plan table) | 100% |
| `dlq.py` | â€” (not in plan table) | 100% |
| `retrieval/base.py` | â€” (6.1; not in Phase 2 plan table) | 100% |
| `retrieval/chroma.py` | â€” (6.2; not in Phase 2 plan table) | 100% |
| `retrieval/preprocessing.py` | â€” (6.3; not in Phase 2 plan table) | 100% |
| `retrieval/evaluation.py` | â€” (6.4; not in Phase 2 plan table) | 100% |
| `retrieval/factory.py` | â€” (6.5; not in Phase 2 plan table) | 100% |
| `generation/client.py` | â€” (7.1; not in Phase 2 plan table) | 100% |
| `generation/config.py` | â€” (7.1; not in Phase 2 plan table) | 100% |
| `generation/factory.py` | â€” (7.1; not in Phase 2 plan table) | 100% |
| `generation/prompts.py` | â€” (7.2; not in Phase 2 plan table) | 100% |
| `generation/context.py` | â€” (7.3; not in Phase 2 plan table) | 100% |
| `generation/grounding.py` | â€” (7.4; not in Phase 2 plan table) | 100% |
| `generation/service.py` | - (7.5; not in Phase 2 plan table) | 100% |
| `vector_store.py` | 95% | 100% |
| `pipeline.py` | â€” (2.4.3/2.5.1/2.5.4; not in plan table) | 100% |
| `config.py` | â€” (2.5.2; not in plan table) | 100% |
| `cli.py` | â€” (2.5.2; not in plan table) | 98% |

Integration scenarios (8): PDFâ†’chunksâ†’embeddingsâ†’ChromaDB; DOCX tables/images;
50-page PDF streaming; corrupted PDF â†’ `LoadError`+DLQ; duplicate file â†’ idempotent
upsert; recursive mixed-format directory; config override (`--chunk-size 500`);
resume after interrupt.
E2E scenarios (3): full ingestâ†’queryâ†’answer with citations; incremental update;
metadata filtering.

Test layout: `tests/unit/` (loader, factory, model, service, CLI, retrieval, generation and API unit tests) plus
`tests/unit/ingestion/chunking/` for the 2.3.x contract and strategies, with
`tests/integration/` now holding the Stage D API tests, `tests/e2e/` still planned, and binary
`tests/fixtures/` avoided â€” generate small fixtures in `tmp_path` instead of committing binaries.

CI/CD gates (from the plan): `pytest tests/unit -x --cov=src/airag/ingestion
--cov-fail-under=85`; `pytest tests/integration -x --timeout=120`; `pytest tests/e2e
-x --timeout=300`; `ruff src/ tests/`; `mypy src/airag/ingestion`. The whole-tree
ruff gate currently has pre-existing debt in `test_pdf.py` and a few loader files.

#### Milestones

| Week | Focus | Deliverable | Status |
|------|-------|-------------|--------|
| 1 | Loaders + factory | All 4 loaders working, factory tested | âœ… |
| 2 | Chunking + metadata | 3 chunkers, full metadata extraction | âœ… (chunkers done; `section` metadata open) |
| 3 | Embedding + vector store | Batched embedding, idempotent ChromaDB writes | âœ… (services done; retrieval in Phase 6) |
| 4 | Pipeline + CLI + tests | End-to-end ingest, full test suite green | âœ… (orchestrator, CLI, config, checkpoint done) |

#### Definition of Done (Phase 2)

- [x] All 4 loaders handle varied test files without crashes
- [x] Chunking strategies produce correct overlap/size (fixed/sentence/semantic unit tests)
- [ ] Metadata includes: source, page, section, hash, timestamps (`section` not yet defined)
- [x] Idempotent: re-ingest same dir â†’ 0 new chunks (orchestration test + live ChromaDB smoke)
- [x] Resume: interrupt between documents â†’ restart completes (per-document checkpoint, two-run smoke)
- [ ] Observability: JSON logs, Prometheus metrics exposed
- [x] Coverage ?85% unit (current: 99% ingestion, 100% API/vector-store/retrieval/generation/config/prompts/context/grounding/service, 1208 tests)
- [ ] Documentation: `docs/INGESTION.md` with config examples

#### Step 2.3.1 decisions (resolved)

1. `Chunk` lives in `chunking/base.py` â€” the only output file named by 2.3.1; `models.py` stays the extracted-document model.
2. `Chunker.chunk(document: ExtractedDocument) -> list[Chunk]` so source/page/hash/timestamps propagate.
3. `ChunkConfig` = frozen/slotted `chunk_size`, `overlap`, `length_unit` (`char`|`token`); invalid values raise `ChunkError`.
4. `Chunk` = frozen/slotted `text`, `metadata`, `chunk_index`, `start_char`, `end_char`; no new dependencies.
5. `Chunker` is a `@runtime_checkable` `typing.Protocol`, not an ABC.

#### Step 2.3.2 decisions (resolved)

1. Both length units implemented now: character windows and token windows via tiktoken (`cl100k_base`).
2. `tiktoken>=0.14.0` declared in `pyproject.toml`; the existing `tiktoken==0.14.0` pin in `requirements.txt` retained (comment updated).
3. Page boundaries respected: each `ExtractedDocument.pages` entry is chunked independently, with a 1-based `page` metadata key and offsets into the full document text.
4. Chunk metadata carries inherited `source`/`format` plus `hash`, `ingested_at`, `chunk_index`, `page`, `start_char`, `end_char`.
5. Token offsets reconstructed from `decode_tokens_bytes`, so `text[start_char:end_char]` always matches the chunk text. Tokenizer is injectable for deterministic tests.

#### Step 2.3.3 decisions (resolved)

1. **Deviation from plan wording:** the plan says "spaCy / NLTK boundaries", but neither library is installed or declared and both require model downloads. The default splitter is a dependency-free regex that handles `.`, `!`, `?`, ellipses and CJK/Arabic end punctuation, with abbreviation and initial merging.
2. An NLTK/spaCy-style `Callable[[str], list[str]]` can be injected via `sentence_splitter`; sentence strings are mapped back to offsets in the source text.
3. `chunk_size`/`overlap` count characters by default, or tokens with `length_unit="token"` (tiktoken, injectable). Overlap re-includes trailing whole sentences, never cutting one in half.
4. Page boundaries, offsets and metadata use the shared helpers added to `chunking/base.py`, so fixed and sentence chunkers produce identical metadata shapes.

#### Step 2.3.4 decisions (resolved)

1. Since 2.4.1's `EmbeddingService` is not implemented, the embedder is injectable; the default lazily loads `SentenceTransformer("all-MiniLM-L6-v2")` on first use (may download weights if not cached). Tests inject deterministic embeddings, so no model download occurs.
2. Boundary policy: cosine similarity between adjacent sentence embeddings below `threshold` (default `0.75`) starts a new chunk; `chunk_size` is a hard cap and can force an earlier boundary.
3. `ChunkConfig.overlap` is deliberately ignored here â€” re-including tail sentences would blur the semantic boundary just detected.
4. Sentence spans and page/metadata helpers are shared with the sentence chunker; all three strategies emit the identical `Chunk` shape.

#### Step 2.4.1 decisions (resolved)

1. `EmbeddingService` owns the lazy `SentenceTransformer` loading; `SemanticChunker` was left unchanged. Its `embedder` parameter accepts the service directly via `EmbeddingService.__call__`, so no duplicate model loading or code churn.
2. Batching deduplicates texts per call (`batch_size` default 32). Caching is an LRU keyed by exact text (`cache_size` default 1024, `0` disables), with `clear_cache()` for lifecycle control.
3. Retry: `max_retries` retries after the first failure (default 3), exponential backoff `retry_backoff * 2**attempt` (base 0.5s), with an injectable sleep function. Validation errors are not retried.
4. All failures use `EmbeddingError`; vector count, numeric validity and consistent dimension are enforced.

#### Step 2.4.2 decisions (resolved)

1. Collection `airag_chunks` by default; ChromaDB client/collection are injectable. Default uses `EphemeralClient()` unless `persist_directory` is given, then `PersistentClient(path=...)` â€” no server required.
2. Upsert ID is `<document hash>:<chunk_index>` (document hash comes from chunk metadata, auto-computed by `models.py` otherwise). A `chunk_hash` (SHA-256 of chunk text) is stored in metadata: unchanged chunks are skipped, changed text is updated. This covers 2.4.4's idempotency primitive.
3. Batch writes with per-batch existence lookup; metadata is sanitized for ChromaDB (drop `None`, JSON-stringify nested values), keeping all chunk fields as payload (no filter schema yet).
4. All store failures use `IngestionError`; `WriteResult` reports `written`/`updated`/`skipped` and the affected IDs.

#### Step 2.4.3 decisions (resolved)

1. `pipeline.py` hosts the narrow `EmbeddingPipeline`; step 2.5.1's broader `IngestionPipeline` will be added alongside it and call it, avoiding a name collision.
2. Chunks are grouped by stable document ID (`VectorStoreWriter.document_id`), embedded once per document via `EmbeddingService.embed`, then stored via `VectorStoreWriter.write` â€” no duplicated batching/caching.
3. `PipelineResult` reports `processed/written/updated/skipped`, `document_ids` and every assigned `chunk_id`; domain errors propagate unchanged.

#### Step 2.5.1 decisions (resolved)

1. `IngestionPipeline` lives in `pipeline.py` beside `EmbeddingPipeline` and owns chunking; it composes `DocumentIngestionService`, a `Chunker`, `EmbeddingPipeline` and `VectorStoreWriter` via constructor injection (no hidden global defaults except an optional service).
2. Directory walking stays in `service.py` as a delegate: file paths route to `ingest_files([path])`, directories to `ingest_directory(path)`.
3. Per-file failure isolation records an error in `FileResult` and continues; a real dead letter queue remains 2.6.4, progress/resume remains 2.5.4.
4. `PipelineRunResult` aggregates files/succeeded/failed/chunks/written/updated/skipped; domain errors from stages are captured per file rather than aborting the run.

#### Step 2.5.2 decisions (resolved)

1. `ingest` was added to the existing `ingestion/cli.py` (not a new `src/airag/cli/ingest.py`) to preserve all existing subcommands; documented deviation from the plan's output path.
2. `IngestionConfig` in `ingestion/config.py` validates chunker/size/overlap/length unit, embedding batch/cache, vector collection/persistence and generic `loader_options`. YAML and JSON are supported, with a ruamel-shim fallback; sample at `config/ingestion.yaml`.
3. CLI flags (`--config`, `--chunker`, `--chunk-size`, `--overlap`, `--no-recursive`) override file values. Exit code is 0 only when at least one file succeeded or was resumed and none failed.
4. `loader_options` are forwarded from the service to `get_loader(path, **options)`; config building is lazy so no model weights load at parse time.

#### Step 2.5.4 decisions (resolved)

1. Checkpoints are a separate JSON file (opt-in via CLI `--checkpoint`), keyed by document `content_hash` so renames do not invalidate them; writes are atomic via a temp file and `replace`.
2. `NullProgress` is the default (keeps JSON output clean); `TqdmProgress` is opt-in via `--progress` and writes to stderr. Both use `start`/`advance`/`finish`, with `finish` in a `finally` block.
3. Resume skips documents already marked complete at the file level; unchanged chunks are still skipped by `chunk_hash` in the vector store, so both layers compose.
4. `PipelineRunResult.resumed` and `FileResult.resumed` report skips; CLI exit code counts resumed as success when no file failed.

#### Step 2.6.1 decisions (resolved)

1. `UnsupportedFormatError` stays under `LoadError` â€” the factory raises it and `DocumentIngestionService` catches it as a load failure; changing that would break existing behaviour.
2. Added `VectorStoreError` and `PipelineError` as siblings under `IngestionError`; vector-store and service raises now use them instead of the generic base.
3. Factory registration errors remain `TypeError`/`ValueError` (programming errors). Chunkers keep raising `ChunkError` for tokenization/embedding failures inside their stage; standalone `EmbeddingService` keeps `EmbeddingError`.
4. HTTP status mapping is deferred to Phase 8, where endpoint semantics can be decided; no speculative status codes were added.

#### Step 2.6.2 decisions (resolved)

1. Used `python-json-logger` (already declared) instead of a custom stdlib formatter; all modules keep `logging.getLogger(__name__)`.
2. Correlation IDs live in a `ContextVar`, generated once per CLI invocation and attached by a handler filter; they are not added to `LoadResult`/`FileResult` output.
3. `--log-level` is a global CLI argument; `Settings.log_level` stays in `src/airag/config.py` for now. The duplicate-settings question remains tracked but is not blocking this step.
4. Logs go to stderr only; sensitive `extra` fields are masked. A live `directory` smoke produced JSON records with a shared correlation ID and clean human-readable stdout.

#### Step 2.6.3 decisions (resolved)

1. Used a dependency-free in-process `MetricsRegistry` rather than `prometheus-client` (no new dependency).
2. Counters: files processed/succeeded/failed/skipped and chunks created/written/updated/skipped; histograms: load/chunk/embed/store latency in seconds.
3. Each pipeline owns a registry; `EmbeddingPipeline` and `IngestionPipeline` share one instance, so CLI runs start clean. `snapshot()` returns a stable JSON shape for the future FastAPI endpoint.
4. No global metrics endpoint yet; the FastAPI stage will expose the registry held by the app.

#### Step 2.6.4 decisions (resolved)

1. DLQ is opt-in via `dlq_path` in config or `--dlq FILE`, so ordinary test runs never create a file; the sample `config/ingestion.yaml` enables `.airag_dlq.jsonl`.
2. Each JSONL record stores source, error message, derived error type, UTC timestamp, content hash and chunk count. Identical failures are deduplicated by source/type/hash/message.
3. `pending_sources()` gives an operator review list; `retry_dlq()` re-ingests those sources and clears successful ones. Failed retries stay queued without duplicates (retry isolation).
4. HTTP-level DLQ endpoints and API-boundary logging/metrics configuration remain deferred to the FastAPI stage.

#### Step 6.1 decisions (resolved)

1. Created `src/airag/retrieval/base.py` as the canonical home; future Chroma/preprocessing/evaluation modules live in the same package.
2. `RetrievalResult` is frozen and carries chunk ID, text, score, source, format, page, section and the full metadata dict; `from_chunk()` deep-copies metadata and tolerates missing/invalid page values.
3. `Retriever` is a `runtime_checkable` Protocol with `retrieve(query, top_k, *, score_threshold, where)`; no results returns an empty list, never an exception.
4. Shared `validate_top_k()` / `validate_score_threshold()` helpers give later implementations consistent input validation. No new dependency.

#### Step 6.2 decisions (resolved)

1. `ChromaRetriever` accepts an injected embedder plus an optional collection/client; without them it lazily creates a persistent or ephemeral Chroma client. `from_config()` reads `collection_name` / `persist_directory` from `IngestionConfig`.
2. Chroma's column-wise `query()` response is mapped into `RetrievalResult` via `from_chunk()`; `where` filters are passed straight to Chroma.
3. Scores are `1 - distance` (cosine similarity when the collection uses cosine distance). With L2 distance the score can be negative, so `score_threshold` means minimum similarity, not a normalized 0â€“1 value.
4. Embedding failures raise `EmbeddingError`; collection failures raise `VectorStoreError`; invalid arguments raise `ValidationError`. Collection/persist settings come from `IngestionConfig`; retrieval defaults were added in 6.5.

#### Step 6.3 decisions (resolved)

1. `QueryPreprocessor` is an injectable object consumed by `ChromaRetriever`, not a rewrite of the `Retriever` protocol. The default normalizer collapses whitespace and is used when none is supplied.
2. Lowercase and term expansion are opt-in; expansion uses word-boundary regexes, longest term first, so it is deterministic and model-free.
3. Token limiting is opt-in via `max_tokens`; when set, it uses an injected tokenizer or lazily loads `tiktoken`'s `cl100k_base`. Short/default queries never load tiktoken.
4. `ChromaRetriever` embeds the preprocessed query; raw query text is not stored in `RetrievalResult` (provenance comes from document metadata). 6.5 wires `max_query_tokens` / `expansion_map` through `create_preprocessor()`.

#### Step 6.4 decisions (resolved)

1. Fixtures are JSONL (`tests/fixtures/queries.jsonl`) with `query`, `relevant_ids` and optional recorded `candidates`; `EvalCase`/`load_cases()` validate every record.
2. Metrics are recall@k, precision@k and MRR; duplicates in a ranking are counted once so they cannot inflate recall/precision. nDCG is deferred.
3. A deterministic `FixtureRetriever` replays recorded rankings, so the CLI and unit tests need no model download or populated ChromaDB. `evaluate()` accepts any `Retriever`, including the real `ChromaRetriever`.
4. The CLI prints a human or JSON report; `--baseline` compares MRR and exits 1 on a configurable regression. Tests assert exact metrics; no suite-wide quality gate.

#### Step 6.5 decisions (resolved)

1. `IngestionConfig` remains the single pipeline configuration shape; retrieval fields were added there instead of a second settings dataclass. `Settings` (environment/`.env`) is the outer default layer and `IngestionConfig.from_settings()` is the only bridge; precedence is env defaults â†’ YAML/JSON config â†’ CLI flags. This resolves the duplicate-settings issue without removing the existing env contract.
2. Added `retrieval_top_k`, `score_threshold`, `max_query_tokens` and `expansion_map`. Collection reuse needs no override: `create_retriever()` reads the existing `collection_name` / `persist_directory` fields used by ingestion.
3. `src/airag/retrieval/factory.py` exposes `create_retriever(config, ...)` and `create_preprocessor(config)`. The factory injects an `EmbeddingService` lazily unless an embedder/collection/client is supplied, so tests and the future API need no model download.
4. `ChromaRetriever` now stores config defaults (`default_top_k`, `default_score_threshold`); `retrieve()` uses them when arguments are omitted and still accepts per-call overrides. `from_config()` reads the same fields.
5. The evaluation CLI accepts `--config`; its default `k` comes from that config (or application settings), and `--k` always wins. Query token limits intentionally stay on `create_retriever()` because the fixture retriever replays exact query keys and does not embed.

#### Step 7.1 decisions (resolved)

1. `OllamaConfig` owns client validation (model, URL, sampling, timeout, retries, mode, `keep_alive`). `Settings` remains the outer environment layer and `OllamaConfig.from_settings()` is the only bridge, so precedence is env/`.env` defaults â†’ YAML/JSON config â†’ explicit arguments. A file may use a nested `generation:` section or flat `ollama_*` keys; unknown nested keys fail loudly.
2. `OllamaClient` wraps `ollama.AsyncClient.chat` behind an injectable callable and sleep function, so tests and later API integration run with no Ollama process, network access or model download. The real HTTP client is created lazily on first use.
3. Requests are retried with bounded exponential backoff (`retry_backoff` doubled, capped by `max_retry_backoff`). Only connection errors, timeouts and HTTP 5xx/408/429 are retried; 4xx and unusable payloads fail immediately. Streaming retries only until the first chunk, so partial answers are never replayed.
4. The client exposes `generate`, `chat`, `chat_stream` and `complete` (mode dispatch), returning `GenerationResult` or incremental `StreamChunk` objects. Token counts, model, stop reason and latency are recorded for the future API layer.
5. Failures map onto `GenerationError` and children (`LLMConnectionError`, `LLMTimeoutError`, `LLMResponseError`) under `IngestionError`; unsupported modes raise `UnsupportedModeError`. `read_config_file()` was extracted so ingestion and generation share the same YAML/JSON reader and error messages.

#### Step 7.2 decisions (resolved)

1. `generation/prompts.py` centralizes the grounding system prompt, user/context template and refusal string in `PromptTemplates`. The system instruction forbids outside knowledge, names the exact refusal, and requires citations; `Settings.system_prompt` now carries the same default so the environment bridge cannot silently fall back to a non-citing prompt.
2. Templates are validated eagerly: the user template must contain named `{context}` and `{question}` placeholders exactly as a set, unknown/missing/positional/malformed placeholders raise `ValidationError`, and empty system/user/refusal templates are rejected.
3. Rendering uses `str.format` only on the template. Retrieved context and questions are inserted afterwards and never re-parsed, so braces and prompt-injection text such as â€œignore previous instructionsâ€ stay literal.
4. Citations use one canonical shape: `[source, page]`, or `[source]` when the page is unknown. `Citation`, `format_citation()` and `parse_citations()` validate sources/pages and give later answer validation and the API a single parser; sources containing commas are supported.
5. `render_user()` rejects empty context so a caller cannot accidentally prompt the model with no grounding. The refusal constant is ready for the 7.4 gate; prompt rendering stays independent of context assembly (7.3) and the client (7.1).

#### Step 7.3 decisions (resolved)

1. `generation/context.py` adds `ContextAssembler.assemble(results)` returning an immutable `AssembledContext`. It consumes ranked `RetrievalResult` objects and knows nothing about prompts or the LLM client; `PromptTemplates.render_user(question, assembled.text)` is the only hand-off point.
2. Deduplication uses both the stable chunk ID and normalized text (whitespace-collapsed, casefolded), keeping the highest-ranked occurrence. Rank order is otherwise preserved, so the model sees the retriever's ranking rather than config order.
3. Each entry is rendered as its canonical citation line, a newline, then the chunk text. The assembler reuses the 7.2 `Citation` type, so headers match prompt instructions and `parse_citations()` exactly: `[source, page]` when paginated, `[source]` otherwise. A missing source becomes `unknown`, brackets are replaced with parentheses and whitespace/newlines are collapsed so a citation can never break the format; invalid page values are omitted.
4. The hard token budget defaults to `Settings.max_context_tokens` (`4000`) through `ContextAssembler.from_settings()`, completing the env/`.env` â†’ YAML/JSON â†’ explicit-argument bridge used by the rest of the project. The tokenizer is injectable and `tiktoken`'s `cl100k_base` is loaded lazily, so empty input and unit tests never download or load an encoder.
5. Assembly is greedy in rank order: entries are added while they fit, and the first entry that overflows is truncated to the remaining budget (using `encode`/`decode`) rather than silently dropping the best-ranked chunk; lower-ranked results after that point are counted as dropped. `token_count`, `duplicate_count`, `dropped_count`, `truncated` and `to_dict()` give the 7.4 gate, 7.5 generation service and Stage D API the statistics they need without re-parsing the block.

#### Step 7.4 decisions (resolved)

1. `generation/grounding.py` adds a pure `GroundingGate.evaluate(results, *, context=None)` that returns an immutable `GroundingDecision`. It has no client dependency, so the â€œzero LLM calls on refusalâ€ requirement is structural rather than a convention. `GroundingReason` names every outcome: `grounded`, `no_results`, `below_threshold`, `empty_context`.
2. The gate refuses on an empty result list or `best_score < threshold` using `max(result.score)` across the ranked results. A score exactly equal to the threshold is grounded; `threshold=None` disables score gating for callers that only want context checks. The default threshold is `0.7`, reusing `Settings.similarity_threshold` through `GroundingGate.from_settings()` so there is no second, divergent knob.
3. The optional `context` argument accepts the 7.3 `AssembledContext`. When supplied, `context.is_empty` also refuses even if raw results exist, covering whitespace-only chunks and budget-dropped entries; reason precedence is `no_results` â†’ `below_threshold` â†’ `empty_context` â†’ `grounded` so the most fundamental cause is reported.
4. Refusals always carry `DEFAULT_REFUSAL_MESSAGE` (overridable via settings `refusal_message` or an explicit argument) and the decision's `to_dict()` exposes `allowed`, `reason`, `refusal`, `best_score`, `result_count` and `threshold` for the future API. The 7.5 service calls `decision.refused` first and returns `decision.refusal` without building a prompt.
5. Threshold, scores, refusal and result counts are validated eagerly (`ValidationError`), including NaN/inf rejection and the invariant that `allowed` is true exactly when `reason` is `grounded`. `evaluate_grounding()` is a thin convenience wrapper; unit tests inject a fake LLM and assert it is never called on refusal.

#### Step 7.5 decisions (resolved)

1. `generation/service.py` adds `GenerationService` as a thin orchestration layer over existing components: `retrieve (6.x) ? assemble (7.3) ? gate (7.4) ? prompt (7.2) ? client (7.1)`. It owns no provider/model resources and accepts injected components for tests and the Stage D API.
2. `answer()` returns a frozen `GenerationAnswer` containing `question`, `text`, parsed `citations`, the `GroundingDecision`, assembled `context`, retrieval `results`, and the raw `GenerationResult` (or `None` on refusal). `to_dict()` exposes the full provenance for the future `/query` endpoint.
3. The grounding gate runs before any prompt rendering or LLM call. On refusal (`no_results` / `below_threshold` / `empty_context`) the service returns `decision.refusal` immediately with zero client calls; citations are parsed from the refusal text (normally empty).
4. `answer_stream()` applies the same gate-first rule: refusals yield exactly one done `StreamChunk` carrying the refusal text and `model=None`, with no prompt/client work. Grounded requests stream `StreamChunk` objects from `OllamaClient.chat_stream()` after building role messages.
5. Provider failures are not remapped in the service; typed `GenerationError`/`LLM*Error` exceptions from the client propagate unchanged (Stage A hierarchy). Retrieval arguments (`top_k`, `score_threshold`, `where`) and LLM `options` are passed through; when `top_k` is omitted the service does not override the retriever's configured default.

#### Step 8.1 decisions (resolved)

1. `api/main.py` exposes `create_app(settings: Settings | None = None, ...) -> FastAPI` and validates runtime settings at app creation (`app_name`/`host`/`port`/paths/`ollama_base_url`), failing fast with `ValidationError` (Stage A exception family) rather than starting with an unusable config.
2. The app stores the resolved `Settings` on `app.state.settings` and registers a lightweight HTTP correlation-id middleware that honors `X-Correlation-ID` or generates one via the existing ingestion logging contextvars; the id is returned on responses and included in mapped error payloads.
3. `api/errors.py` centralizes domain-to-HTTP mapping for `IngestionError` subclasses (422 validation/unsupported format, 400 load/unsupported mode, 503 generation/vector/embedding/timeout/connection, 502 LLM response, 500 pipeline/chunk/generic) and normalizes FastAPI `RequestValidationError` into the same `{error:{type,message,status_code,...}}` envelope.
4. `api/routers/health.py` provides `GET /healthz` (liveness) and `GET /readyz` (cheap config/readiness checks; no model download/network probe). Readiness reports per-check details and returns 503 when not ready.
5. Integration tests use `fastapi.testclient.TestClient` (no model downloads, no real Chroma/Ollama network calls) and cover app wiring, settings validation, health/readiness behavior, correlation IDs, OpenAPI exposure, and error-envelope mapping.

#### Step 8.2 decisions (resolved)

1. `POST /documents` accepts one multipart `file`, validates its extension against `Settings.allowed_extensions` (422 `UnsupportedFormatError`), and streams it to `Settings.upload_dir` in 1 MiB chunks while enforcing `Settings.max_file_size_mb`. Oversized, empty or failed uploads are removed, so no partial file remains.
2. Filenames are reduced to their basename with both separators normalized (`../../evil.txt` and `..\..\evil.txt` -> `evil.txt`), control characters are rejected, and the on-disk name is `<uuid4-hex>_<stem capped with suffix at 200 chars>`, so concurrent uploads of the same name never collide or escape `upload_dir`.
3. Accepted uploads create a thread-safe in-memory `JobStore` record (`api/jobs.py`) and enqueue `IngestionPipeline.ingest(path)` as a Starlette background task; the endpoint returns `202` with `job_id`, `status=queued`, filename, size and timestamps (`JobResponse`). The pipeline is resolved before the file is written, so a configuration failure cannot leave an orphaned upload.
4. The app factory accepts optional `ingestion_pipeline` and `job_store` injections stored on `app.state`; without them the real pipeline is built lazily on first upload (`api/deps.py`) and a fresh `JobStore` is used. Tests inject a fake pipeline, so no embedding model, ChromaDB collection or Ollama call is touched.
5. Background failures never escape after the response: exceptions and per-file pipeline failures mark the job `failed` with the error message and a compact result summary (`files/succeeded/failed/chunks/written/updated/skipped/resumed`); successful runs mark it `succeeded`. Stored uploads are kept on failure for retry/review. Jobs are process-local, and the store is bounded by evicting the oldest terminal jobs.
6. `create_app` now also validates `allowed_extensions` (non-empty strings) and `max_file_size_mb` (positive integer), and the 8.1 request-validation handler was made JSON-safe when FastAPI puts exception objects in `details[].ctx` (found by an empty-filename upload test).

#### Step 8.3 decisions (resolved)

1. `GET /documents` lists the upload/job records (newest first) with optional `status` and `limit` (1-1000) filters, and `GET /jobs/{job_id}` returns one record. Unknown IDs raise `ResourceNotFoundError` -> 404; invalid filters raise `ValidationError` or request validation -> 422, all in the existing `{error:{type,message,status_code,correlation_id}}` envelope. `api/exceptions.py` adds `APIError`/`ResourceNotFoundError`/`ConflictError` under `IngestionError`, and `api/errors.py` owns the 404/409 mapping.
2. `GET /documents/dlq` exposes the shared JSONL dead letter queue when `DLQ_PATH` is configured (`configured: false` with empty lists otherwise), returning entries plus pending sources. `Settings.dlq_path` is the new environment bridge, and the lazily built ingestion pipeline now receives a `DeadLetterQueue` so API ingestion failures are recorded there too.
3. `DELETE /documents/{job_id}` treats the job ID as the document handle for this stage. It returns 404 for unknown IDs and 409 `ConflictError` while a job is queued/running, so a background task can never re-create vectors after cleanup.
4. Vector-store cleanup decision: **implemented, not deferred**. `VectorStoreWriter.delete_by_source()` looks up chunk IDs by the `source` metadata (the stored upload path) and deletes them by ID, returning the count. `DELETE` removes vectors first, then the stored file (refusing paths outside `upload_dir`), then matching DLQ entries, then the job record; a vector failure returns 503 and leaves job/file retryable. The response is `{job_id, deleted, file_removed, vectors_deleted, dlq_entries_removed}`.
5. `create_app(..., vector_store=None)` accepts the same injection pattern as the pipeline/job store; the real `VectorStoreWriter` is built lazily from settings on first delete (`api/deps.py`). Tests use a fake vector store, so no ChromaDB collection is opened and no model is loaded.

#### Step 8.4 decisions (resolved)

1. `POST /query` accepts `question` plus optional retrieval/LLM overrides (`top_k` >= 1, `score_threshold`, `where` metadata filter, `options` sampling overrides) and returns the grounded `answer`, parsed `citations`, the gate `reason`/`best_score`, compact `results` (chunk_id/source/page/score) and the provider `model`. The question is stripped; blank questions are rejected as request validation errors (422).
2. `QueryResponse` is a projection of `GenerationAnswer`, not raw LLM output: refusals are a normal `200` with `refused: true`, the gate `reason` (`no_results`/`below_threshold`/`empty_context`), empty citations/results and `model: null`, preserving the 7.5 zero-LLM-call behavior.
3. `api/deps.py` adds `build_generation_service()` (`IngestionConfig` -> `create_retriever()`, `OllamaConfig` -> `create_ollama_client()`, `GenerationService.from_settings()`) and `get_generation_service()` caches it on `app.state`. Construction is offline: no embedding model, Chroma client or Ollama HTTP client is created until first use.
4. `create_app(..., generation_service=None)` follows the 8.2/8.3 injection pattern: an injected service must expose async `answer()`, so tests run with a fake and never touch models, ChromaDB or Ollama. Domain errors keep the 8.1 mapping: `LLMConnectionError`/`LLMTimeoutError`/`GenerationError` -> 503, `LLMResponseError` -> 502, `ValidationError` -> 422.
5. `tests/integration/test_api_query.py` covers grounded payload mapping, override forwarding, question stripping, refusals, request validation (missing/blank question, bad `top_k`, bad `where`) and error envelopes; `tests/unit/test_api_deps.py` covers the lazy builder/cache. Full suite at the time: 1188 passing, 1 skipped; ruff clean; mypy clean on `airag/api` (12 files).

#### Step 8.5 decisions (resolved)

1. `_STATUS_BY_TYPE` in `api/errors.py` is the single ordered source of truth and now includes an explicit `APIError -> 500` fallback. The first `isinstance()` match wins, so specific subclasses sit above their parents: `UnsupportedFormatError` 422 before `LoadError` 400, `LLMResponseError` 502 before `GenerationError` 503, and `ResourceNotFoundError` 404 / `ConflictError` 409 before `APIError` 500.
2. Framework `HTTPException`s (unknown route 404, method not allowed 405, ...) are normalized into the same `{error: {type, message, status_code, correlation_id}}` envelope instead of FastAPI's bare `{detail: ...}`, and their original headers are preserved (e.g. `Allow` on 405).
3. Unexpected non-domain exceptions return a generic 500 envelope (`type` name, `"Internal server error"`, never the exception message) while the traceback is logged. It is registered via `app.add_exception_handler(Exception, ...)`.
4. Correlation IDs stay in the `X-Correlation-ID` response header on every path (middleware for normal responses; handler header merge for error responses) and inside the error envelope whenever one is known.
5. Tests: an exhaustive hierarchy-to-status matrix (every exception class), explicit precedence assertions, and 404/405/500 envelope integration tests alongside the existing 400/422/502/503 domain mappings. Full suite: 1208 passing, 1 skipped; ruff clean; mypy clean on `airag/api` (12 files).

#### Next step: Stage D ? 8.6 API integration tests

Expand integration coverage with `httpx.ASGITransport` and verify OpenAPI/Swagger (`/docs`, `/openapi.json`) for the full Stage D surface before moving to Stage E (React frontend).
## Complete Development Roadmap (Verified Status â†’ Production Ready)

### Status legend

âœ… Completed Â· ðŸ”„ Partially implemented / in progress Â· ðŸ“‹ Planned Â· ðŸš« Missing / not defined Â· âš ï¸ Needs improvement

### Verified current state (2026-12-09)

- Last committed snapshot: `222c644 feat(api): add grounded query endpoint over GenerationService (step 8.4)`; Stage D step 8.5 (finalized error-status mapping, normalized framework/unexpected error envelopes and correlation headers) is implemented in this working tree and ready to commit.
- Tests: **1208 passing, 1 skipped**; API **100%**, vector store **100%**, generation **100%** and ingestion 99%, retrieval/config **100%** coverage; scoped ruff and mypy clean on touched files.
- Production code exists in `src/airag/config.py`, `src/airag/ingestion/**`, `src/airag/retrieval/**`, `src/airag/generation/**` and `src/airag/api/**`; labelled fixtures live in `tests/fixtures/queries.jsonl`. Retrieval is config-wired via `create_retriever()`, generation via `create_ollama_client()`, and the Stage D API now exposes the app factory, health/readiness probes, error envelopes, multipart document upload with background ingestion job records, job/DLQ listing, document deletion with vector cleanup and a grounded query endpoint; the frontend module does not exist yet.
- `demo/session_1_*.py` are learning scripts with model-free self-tests; they are not production services.
- `docs/ARCHITECTURE.md`, `DECISIONS.md`, `LEARNING_ROADMAP.md`, `RAG_CONCEPTS.md` contain substantial drafts (1,210 lines total), not placeholders. `docs/DEVELOPMENT_LOG.md` and `docs/API.md` do not exist.

### Gap analysis

| Category | Items | Evidence / notes |
|----------|-------|------------------|
| ? Completed | Phases 0-2 (Phase 2 steps 2.1.1-2.6.4), Phase 6 steps 6.1-6.5 and Phase 7 steps 7.1-7.5 | Loaders, factory, models, metadata, 3 chunkers, embedding service, vector writer, pipelines, CLI, config, progress/checkpoint, finalized exceptions, structured JSON logging, in-process metrics, JSONL DLQ with retry, retrieval protocol/result, Chroma retriever, query preprocessing, evaluation harness, config-driven retriever factory, a retrying typed Ollama client with config/env wiring, validated grounded prompt/citation templates, a deduplicated token-budgeted context assembler, a zero-LLM-call grounding gate, and a streaming/non-streaming generation service; all unit-tested |
| ?? Partial | API / frontend | Stage B and Stage C are complete; Stage D 8.1 app factory/health/readiness/error wiring, 8.2 document upload with background ingestion jobs and 8.3 document/job/DLQ listing + delete, 8.4 grounded query endpoint and 8.5 error-status mapping are done, but expanded API integration tests (8.6) and Stage E frontend are not started |
| ?? Planned | FastAPI Q&A endpoints, frontend, advanced RAG, production readiness | Existing README Phases 8-11; the API package exists (8.1-8.4), frontend/advanced RAG/production work is not started |
| ðŸš« Missing | `docs/INGESTION.md`, `docs/API.md`, `docs/DEVELOPMENT_LOG.md`, `LICENSE`, `.github/` CI, `Dockerfile`, `docker-compose.yml`, `scripts/`, E2E tests | Verified by file listing |
| âš ï¸ Needs improvement | Whole-tree ruff debt, stale README statuses, duplicate chunk-size settings, model-download strategy, empty `src/airag/core/`, stray `pyproject.toml.bak` | See â€œKnown issues and technical debtâ€ below |

### Phase sequence overview

| Stage | Phase | Objective | Depends on | Status |
|-------|-------|-----------|------------|--------|
| A | 2.6 | Error handling, observability, failure recovery | Phase 2 ingestion (done) | âœ… Completed |
| B | 6 | Retrieval service over stored chunks | A (errors/metrics), vector store | âœ… Completed (6.1â€“6.5) |
| C | 7 | Grounded answer generation with citations | B, embedding model, Ollama | ? Completed (7.1?7.5) |
| D | 8 | FastAPI REST API exposing ingestion + Q&A | Aâ€“C | ðŸ”„ In progress (8.1-8.3) |
| E | 9 | React frontend | D | ðŸ“‹ |
| F | 10 | Advanced RAG (hybrid, rerank, rewrite, parent-child) | Bâ€“D + evaluation harness | ðŸ“‹ |
| G | 11 | Production readiness (security, deploy, ops, docs) | Aâ€“E | ðŸ“‹ |

Cross-cutting work (documentation, integration/E2E tests, CI) advances with every stage; it is not deferred to the end.

---

### Stage A â€” Phase 2.6: Error handling & observability âœ… **Completed**

**Objective:** make failures typed, visible and recoverable before adding online query/generation paths.

**Scope:** `exceptions.py`, new `logging.py` / `metrics.py`, DLQ in `pipeline.py`, CLI/API error boundaries.

**Implementation tasks**
- [x] 2.6.1 Finalize exception hierarchy: removed `TODO(2.6.1)`; added `VectorStoreError` and `PipelineError` under `IngestionError`; existing error behaviour unchanged. HTTP status mapping deferred to Phase 8.
- [x] 2.6.2 Structured logging: `logging.py` with a JSON formatter (`python-json-logger`) and correlation-ID `ContextVar`; configured once at the CLI boundary via global `--log-level`; stderr only, sensitive `extra` fields redacted; module-level `getLogger(__name__)` calls unchanged.
- [x] 2.6.3 Metrics: dependency-free `metrics.py` with thread-safe counters and latency histograms; `snapshot()` exposes a future HTTP shape; instrumented in `EmbeddingPipeline` (embed/store + chunk counters) and `IngestionPipeline` (files + load/chunk latency); CLI summary/JSON include metrics.
- [x] 2.6.4 Dead letter queue: `dlq.py` JSONL queue (source, error type/message, timestamp, hash, chunk count) with dedup, `pending_sources()` review list, `remove()`/`clear()`, pipeline failure recording and `retry_dlq()`; CLI `--dlq` / `--retry-dlq` flags and `dlq` info in JSON output.

**Technical considerations:** use stdlib `logging` + `python-json-logger` (already declared); no new heavy dependency; correlation IDs must survive CLI and future async API paths.

**Dependencies:** Phase 2 ingestion code (done). Blocks metric endpoints in Phase 8 and retry UX in Phase 9.

**Deliverables:** `exceptions.py` final, `logging.py`, `metrics.py`, DLQ support in `pipeline.py`, `tests/unit/test_logging.py`, `test_metrics.py`, updated exception tests.

**Acceptance criteria:** no `TODO(2.6.1)` remains; one JSON log line per processed file with a correlation ID; metrics counters match `PipelineRunResult`; failed file appears in DLQ and can be retried; all gates green.

**Testing:** unit tests for formatter/context, metric increments, DLQ round-trip; integration test with one corrupt PDF + one good TXT.

---

### Stage B â€” Phase 6: Retrieval service âœ… **Completed**

**Objective:** answer â€œwhich stored chunks are relevant to this question?â€ with measurable quality.

**Scope:** `src/airag/retrieval/` â€” protocol, Chroma implementation, query preprocessing, evaluation and config wiring.

**Implementation tasks**
- [x] 6.1 `Retriever` protocol and `RetrievalResult` (chunk text, score, source/page/section metadata) â€” `src/airag/retrieval/base.py`, 100% coverage.
- [x] 6.2 `ChromaRetriever`: query embedding via `EmbeddingService`, top-k, `score_threshold`, metadata filters (`source`, `format`, `page`), collection/persist path from config â€” `src/airag/retrieval/chroma.py`, 100% coverage.
- [x] 6.3 Query preprocessing: whitespace normalization, optional expansion; length guard against embedding model token limit â€” `src/airag/retrieval/preprocessing.py`, wired into `ChromaRetriever`, 100% coverage.
- [x] 6.4 Retrieval evaluation harness: recall@k / precision@k / MRR on a small labelled query set committed as `tests/fixtures/queries.jsonl`, with a deterministic `FixtureRetriever`, JSON/human report CLI and optional baseline regression â€” `src/airag/retrieval/evaluation.py`, 100% coverage.
- [x] 6.5 Config wiring: `retrieval_top_k`, `score_threshold`, `max_query_tokens` and `expansion_map` on `IngestionConfig`, an envâ†’config bridge (`from_settings`), `create_retriever()` / `create_preprocessor()` factories, configured retriever defaults and evaluation `--config` defaults â€” `src/airag/retrieval/factory.py`, 100% coverage.

**Dependencies:** Stage A metrics/errors; vector store and embedding service (done). Unblocks Stage C and the API query endpoint.

**Deliverables:** `retrieval/base.py`, `chroma.py`, `preprocessing.py`, `evaluation.py`, `factory.py`, `tests/unit/test_retrieval*.py`, `tests/fixtures/queries.jsonl`.

**Acceptance criteria:** given an ingested corpus, a known query returns the expected chunk in top-k; metadata filters reduce results correctly; evaluation command prints recall@k and MRR; no results â†’ empty list, not an exception; config-provided top-k/threshold reach the retriever without call-site duplication.

**Testing:** unit with a fake collection; integration with real ChromaDB ephemeral and injected embeddings; quality regression test on the labelled fixture set; config layering/factory/evaluation-default tests with no model download.

---

### Stage C ? Phase 7: LLM integration & generation ? **Completed**

**Objective:** produce grounded answers with citations, or explicitly refuse when context is insufficient.

**Scope:** `src/airag/generation/` ? Ollama client, prompts, context assembly, grounding gate, streaming service.

**Implementation tasks**
- [x] 7.1 `OllamaClient`: async wrapper over `ollama`/`httpx` with config model/options/timeouts, bounded retries with backoff, generate/chat/stream/complete, typed errors ? `src/airag/generation/{config,client,factory}.py`, 100% coverage.
- [x] 7.2 Prompt templates: validated grounding system prompt, user/context template, refusal string, citation formatting/parsing (`[source, page]`) and prompt-injection-safe rendering ? `src/airag/generation/prompts.py`, 100% coverage.
- [x] 7.3 Context assembler: top-k retrieval results ? deduplicated, token-budgeted, citation-ready context block with injectable/lazy tokenizer and assembly stats ? `src/airag/generation/context.py`, 100% coverage.
- [x] 7.4 Grounding gate: no results, `best_score < threshold` or empty assembled context ? `DEFAULT_REFUSAL_MESSAGE` with zero LLM calls; immutable decision with reason/score/count stats and settings bridge ? `src/airag/generation/grounding.py`, 100% coverage.
- [x] 7.5 Generation service: `retrieve -> assemble -> gate -> prompt -> client` orchestration with `answer()` and `answer_stream()`; refusals return/yield without LLM calls; parsed citations and provenance in `GenerationAnswer`; provider failures propagate as typed `GenerationError` ? `src/airag/generation/service.py`, 100% coverage.

**Dependencies:** Stage B retriever, Ollama installed locally for manual checks; tests use a fake client.

**Deliverables:** `generation/client.py`, `config.py`, `factory.py`, `prompts.py`, `context.py`, `grounding.py`, `service.py`, `tests/unit/test_generation_*.py`.

**Acceptance criteria:** answer text contains at least one valid citation when context is sufficient; insufficient context returns the refusal string and makes zero LLM calls; streaming yields incremental chunks; provider failure raises a typed error.

**Testing:** unit with fake client/retriever; prompt-injection and context dedupe/budget tests; refusal and streaming tests assert zero LLM calls; optional manual smoke with `llama3.2:3b`.
---

### Stage D â€” Phase 8: FastAPI RAG API ðŸ“‹

**Objective:** expose ingestion and Q&A over HTTP with validated contracts and OpenAPI docs.

**Scope:** `src/airag/api/` â€” app factory, routers, schemas, error handlers, background ingest.

**Implementation tasks**
- [x] 8.1 App factory + `Settings` validation; health (`/healthz`) and readiness (`/readyz`) endpoints.
- [x] 8.2 `POST /documents` upload: file size/type validation, stream to `upload_dir`, enqueue `IngestionPipeline.ingest` as a background task, return job ID - `api/routers/documents.py`, `api/jobs.py`, `api/deps.py`.
- [x] 8.3 `GET /documents` and `GET /jobs/{id}` for status/DLQ entries; `DELETE /documents/{id}` with vector-store cleanup decision - `api/routers/documents.py`, `api/routers/jobs.py`, `api/exceptions.py`, `VectorStoreWriter.delete_by_source()`.
- [x] 8.4 `POST /query`: Pydantic request/response models, call retriever + generation service, return answer + citations + scores.
- [x] 8.5 Error handlers mapping `IngestionError` subclasses to HTTP 400/404/409/422/503; correlation IDs from Stage A in response headers.
- [ ] 8.6 Integration tests with `httpx.ASGITransport`; OpenAPI/Swagger at `/docs`.

**Dependencies:** Stages Aâ€“C; Pydantic/FastAPI already installed. Blocks frontend and production deployment.

**Deliverables:** `api/main.py`, `api/routers/`, `api/schemas.py`, `tests/integration/test_api.py`.

**Acceptance criteria:** uploadâ†’queryâ†’answer-with-citations works end-to-end without model download in tests; invalid file returns 422; `/docs` renders; CI runs integration tests.

---

### Stage E â€” Phase 9: Frontend ðŸ“‹

**Objective:** usable browser UI for document management and grounded chat.

**Scope:** `frontend/` React + TypeScript (Vite), API client, three screens.

**Implementation tasks**
- [ ] 9.1 Project scaffold, env-based API base URL, typed API client.
- [ ] 9.2 Document list/upload with progress and job status polling.
- [ ] 9.3 Chat interface rendering answer, clickable citations opening source text/page.
- [ ] 9.4 Conversation history panel persisted in browser storage.
- [ ] 9.5 Error/empty states and basic accessibility.

**Dependencies:** Stage D API contract. Deliverables: `frontend/`, `npm run dev` and build instructions.

**Acceptance criteria:** upload a PDF, ask a question, see answer with working citations; build passes; no secrets in frontend bundle.

---

### Stage F â€” Phase 10: Advanced RAG ðŸ“‹

**Objective:** improve retrieval quality with measurable A/B comparisons, not by default complexity.

**Scope:** hybrid search, reranking, query rewriting, parent-child chunking, optional agentic patterns.

**Implementation tasks**
- [ ] 10.1 BM25 + dense hybrid retriever (`rank-bm25` already installed) with weighted fusion.
- [ ] 10.2 Cross-encoder reranker behind a feature flag; model choice documented.
- [ ] 10.3 Query rewriting / multi-query expansion with cache.
- [ ] 10.4 Parent-child chunking strategy implementing the same `Chunker` protocol.
- [ ] 10.5 Evaluation report comparing baseline vs. each strategy on the Stage B labelled set.

**Dependencies:** Stages Bâ€“D + evaluation harness. Acceptance: each strategy shows a measured gain or is disabled with rationale; no regression in baseline tests.

---

### Stage G â€” Phase 11: Production readiness ðŸ“‹

**Objective:** make the application deployable, observable, secure and recoverable.

**Scope:** containers, configuration/secrets, security, performance, operations, documentation, release.

**Implementation tasks**
- [ ] 11.1 Multi-stage `Dockerfile` (build/test/runtime), `docker-compose.yml` for app + Chroma volume + Ollama, non-root user, healthchecks.
- [ ] 11.2 Secrets/config: `.env.example` complete; `pydantic-settings` validation at startup; no credentials in Git; document rotation.
- [ ] 11.3 Security: upload validation (extension allowlist, magic bytes, size cap), path-traversal checks, API-key/JWT auth, rate limiting.
- [ ] 11.4 Reliability: retries/backoff on external calls, DLQ replay, checkpoint backup/restore, ChromaDB backup procedure and restore drill.
- [ ] 11.5 Performance: verify embedding batch/cache settings, async API paths, p95 targets recorded in `docs/PERFORMANCE.md`.
- [ ] 11.6 CI/CD: `.github/workflows/ci.yml` running pytest + ruff + mypy + coverage gate; tagged releases and CHANGELOG.
- [ ] 11.7 Documentation: `docs/INGESTION.md`, `docs/API.md`, `docs/DEPLOYMENT.md`, `docs/RUNBOOK.md`, `docs/DEVELOPMENT_LOG.md`, updated ADRs, `LICENSE`.

**Acceptance criteria:** all items in the production-readiness checklist below are checked; `docker compose up` yields a healthy app; restore drill succeeds; CI passes; an on-call person can follow the runbook without asking the author.

---

### Production-readiness checklist

- [ ] Application starts from a clean checkout via documented commands; `/healthz` and `/readyz` return 200.
- [ ] No secrets or credentials in the repository; configuration validated at startup.
- [ ] Uploads validated by extension, magic bytes and size; path traversal rejected.
- [ ] Authentication and rate limiting enabled on all non-health endpoints.
- [ ] JSON logs with correlation IDs from Stage A; metrics endpoint exposes files/chunks/latency.
- [ ] Retries/backoff on Ollama and embedding calls; failures land in DLQ with replay path.
- [ ] ChromaDB data and checkpoint files have documented backup + tested restore.
- [ ] Integration, E2E and security tests pass in CI; unit coverage gate â‰¥85%.
- [ ] p95 query latency and ingestion throughput targets measured and documented.
- [ ] Deployment, operations and rollback runbooks exist; `LICENSE` and CHANGELOG present.

### Development sequence and next action

1. **Done â†’ Stage A / 2.6.1:** finalized `exceptions.py` (no `TODO(2.6.1)`), added `VectorStoreError`/`PipelineError`, kept existing error behaviour, with tests and README updated.
2. **Done â†’ 2.6.2 structured logging:** added `logging.py`, CLI `--log-level`, correlation IDs and redaction; 12 new tests.
3. **Done â†’ 2.6.3 metrics:** added `metrics.py`, instrumented both pipelines and CLI output; 13 new tests.
4. **Done â†’ 2.6.4 DLQ:** added `dlq.py`, pipeline failure recording, `retry_dlq()` and CLI flags; 18 new tests.
5. **Done â†’ Stage B / 6.1:** added `src/airag/retrieval/base.py` with `RetrievalResult`, `Retriever` protocol and validation helpers; 35 new tests.
6. **Done â†’ 6.2 `ChromaRetriever`:** added `retrieval/chroma.py` with injected/lazy Chroma, threshold/filters and result mapping; 24 new tests.
7. **Done â†’ 6.3 query preprocessing:** added `retrieval/preprocessing.py` with whitespace/case/expansion/token-limit controls and wired it into `ChromaRetriever`; 25 new tests.
8. **Done â†’ 6.4 evaluation harness:** added `retrieval/evaluation.py`, `tests/fixtures/queries.jsonl`, metrics/CLI/baseline checks; 35 new tests.
9. **Done â†’ 6.5 config wiring:** added retrieval fields to `IngestionConfig`, `from_settings()` layering, `retrieval/factory.py`, configurable `ChromaRetriever` defaults and evaluation `--config`; 34 new tests (599 total).
10. **Done â†’ Stage C / 7.1 Ollama client:** added `generation/config.py`, `client.py` and `factory.py` with env/YAML layering, bounded retry/backoff, generate/chat/stream/mode dispatch, typed errors and lazy provider injection; 160 new tests (759 total).
11. **Done â†’ Stage C / 7.2 prompt templates:** added `generation/prompts.py` with grounded system/user/refusal templates, placeholder validation, citation formatting/parsing and injection-safe rendering; 76 new tests (835 total).
12. **Done â†’ Stage C / 7.3 context assembler:** added `generation/context.py` with chunk/text deduplication, rank preservation, canonical citation headers, token-budgeted greedy packing with truncation, lazy/injectable tokenizer and assembly statistics; 66 new tests (901 total).
13. **Done -> Stage C / 7.4 grounding gate:** added `generation/grounding.py` with a pure, immutable decision (`no_results` / `below_threshold` / `empty_context` / `grounded`), best-score threshold from `Settings.similarity_threshold`, optional 7.3 context check, refusal constant and structural zero-LLM-call guarantee; 79 new tests (980 total).
14. **Done -> Stage C / 7.5 generation service:** added `generation/service.py` with `GenerationAnswer` + `GenerationService` (`retrieve -> assemble -> gate -> prompt -> client`), non-streaming `answer()` and streaming `answer_stream()`, gate-first refusal with zero LLM calls, citation/provenance packaging and typed-error passthrough; 31 new tests (1011 total).
15. **Done -> Stage D / 8.1 FastAPI app factory:** added `src/airag/api/` (`main.py` app factory + settings validation + correlation-id middleware, `errors.py` `IngestionError`/request-validation handlers, `schemas.py`, `routers/health.py` `/healthz`+`/readyz`), plus 35 integration tests (1046 total, 1 skipped).
16. **Done -> Stage D / 8.2 document upload endpoint:** added `api/routers/documents.py` (`POST /documents` multipart upload, extension/size validation, chunked streaming to `upload_dir`, background `IngestionPipeline.ingest`), `api/jobs.py` (thread-safe bounded job registry), `api/deps.py` (request accessors + lazy real pipeline) and `JobResponse`; 83 new tests (1129 total, 1 skipped).
17. **Done -> Stage D / 8.3 document and job endpoints:** added `GET /documents` (status/limit filters), `GET /jobs/{job_id}`, `GET /documents/dlq`, `DELETE /documents/{job_id}` with vector cleanup via `VectorStoreWriter.delete_by_source()`, `api/exceptions.py` (404/409 mapping), `vector_store` injection, `Settings.dlq_path` and DLQ wiring in the lazy pipeline; 40 new tests (1169 total, 1 skipped).
18. **Now -> Stage D / 8.6 API integration tests** (`httpx.ASGITransport`, OpenAPI/Swagger verification), then Stage E frontend.
14. Stage F advanced RAG only after the Stage B evaluation harness exists; Stage G production readiness alongside D/E and before any real deployment.

### Known issues, risks and technical debt

- âš ï¸ Whole-tree `ruff check src/airag/ingestion tests/unit` still reports pre-existing debt (duplicate test names in `test_pdf.py`, trailing-newline warnings, one `B904`); scoped gates pass.
- âš ï¸ `section` metadata is undefined for non-markdown formats â€” DoD item deliberately unchecked.
- âœ… Settings layering is resolved for pipelines and generation: env `Settings` â†’ `IngestionConfig.from_settings()` / `OllamaConfig.from_settings()` / `PromptTemplates.from_settings()` / `ContextAssembler.from_settings()` â†’ YAML/JSON config â†’ explicit arguments/CLI flags. Keep future API settings on the same bridge rather than reading env directly.
- âš ï¸ The default `SentenceTransformer` embedder loads model weights lazily and may download them on first real use; no offline strategy is defined yet.
- âš ï¸ Section 2.3.3 deviates from the plan by using a regex splitter instead of spaCy/NLTK (documented in decisions).
- ðŸš« Missing: `LICENSE`, `.github/` CI, `docs/DEVELOPMENT_LOG.md`, `docs/API.md`, `docs/INGESTION.md`, integration/E2E tests, Docker files.
- âš ï¸ `src/airag/core/` is empty; `pyproject.toml.bak` and `demo/output/**` generated databases should be reviewed for removal/gitignore.
- ðŸ“‹ Open decisions needing clarification: retrieval/generation library choices, frontend stack confirmation, authentication model, deployment target, and whether to keep the learning-journey phase numbering or renumber around the implementation plan.
- ?? The 8.2 job registry (`api/jobs.py`) is process-local: upload/job status is lost on restart and is not shared across workers. Persist it (or back it with the DLQ/vector store) when 8.3 adds job status endpoints.
- ?? Uploads that fail ingestion are intentionally kept on disk for retry/review; there is no cleanup/retention policy yet.
- ?? DELETE cleanup is source-path based: vectors are matched by chunk metadata `source`. Duplicate uploads of identical content share content-hash chunk IDs, so deleting one duplicate may leave vectors attributed to the other upload's source.

---

## Repository Structure

```
airag/
â”œâ”€â”€ .github/                    # GitHub workflows, templates (future)
â”œâ”€â”€ .kilo/                      # Kilo configuration
â”œâ”€â”€ config/                     # Ingestion config sample (ingestion.yaml)
â”œâ”€â”€ docs/                       # Documentation drafts
â”‚   â”œâ”€â”€ ARCHITECTURE.md         # System architecture details (draft)
â”‚   â”œâ”€â”€ LEARNING_ROADMAP.md     # Phase-by-phase learning guide (draft)
â”‚   â”œâ”€â”€ RAG_CONCEPTS.md         # Core RAG theory explanations (draft)
â”‚   â”œâ”€â”€ DECISIONS.md            # Architectural decision records (ADRs)
â”‚   â”œâ”€â”€ DEVELOPMENT_LOG.md      # (planned)
â”‚   â””â”€â”€ API.md                  # (planned, Phase 8)
â”œâ”€â”€ src/                        # Application source code
â”‚   â”œâ”€â”€ airag/
â”‚   â”‚   â”œâ”€â”€ __init__.py         # Package init, exports settings
â”‚   â”‚   â”œâ”€â”€ config.py           # Pydantic Settings (loads .env, validates)
â”‚   â”‚   â”œâ”€â”€ retrieval/          # Phase 6 retrieval
â”‚   â”‚   â”‚   â”œâ”€â”€ __init__.py     # Public retrieval API re-exports
â”‚   â”‚   â”‚   â”œâ”€â”€ base.py         # Retriever protocol + RetrievalResult (6.1)
â”‚   â”‚   â”‚   â”œâ”€â”€ chroma.py       # ChromaDB retriever (6.2)
â”‚   â”‚   â”‚   â”œâ”€â”€ preprocessing.py # Query normalization/expansion/limit (6.3)
â”‚   â”‚   â”‚   â”œâ”€â”€ evaluation.py   # recall/precision/MRR + CLI (6.4)
â”‚   â”‚   â”‚   â””â”€â”€ factory.py      # create_retriever/create_preprocessor (6.5)
?   ?   ??? api/                # Stage D FastAPI API
?   ?   ?   ??? __init__.py     # Public API exports
?   ?   ?   ??? main.py         # App factory + settings validation + middleware (8.1)
?   ?   ?   ??? errors.py       # IngestionError/validation -> HTTP handlers (8.1)
?   ?   ?   ??? schemas.py      # Pydantic response/error schemas (8.1-8.3)
?   ?   ?   ??? exceptions.py   # APIError + 404/409 subclasses (8.3)
?   ?   ?   ??? deps.py         # Request accessors + lazy pipeline/vector store (8.2-8.3)
?   ?   ?   ??? jobs.py         # Thread-safe in-memory ingestion jobs (8.2-8.3)
?   ?   ?   ??? routers/
?   ?   ?       ??? __init__.py
?   ?   ?       ??? health.py   # /healthz + /readyz probes (8.1)
?   ?   ?       ??? documents.py # Upload/list/DLQ/delete documents (8.2-8.3)
?   ?   ?       ??? jobs.py      # GET /jobs/{job_id} status (8.3)
?   ?   ??? generation/         # Phase 7 LLM generation
?   ?   ?   ??? __init__.py     # Public generation API re-exports
?   ?   ?   ??? config.py       # OllamaConfig + env/file layering (7.1)
?   ?   ?   ??? client.py       # Async retrying OllamaClient (7.1)
?   ?   ?   ??? context.py      # Deduped token-budgeted context (7.3)
?   ?   ?   ??? factory.py      # create_ollama_client (7.1)
?   ?   ?   ??? grounding.py    # Zero-LLM-call grounding gate (7.4)
?   ?   ?   ??? prompts.py      # Grounded templates + citations (7.2)
?   ?   ?   ??? service.py      # Grounded answer/stream orchestration (7.5)
â”‚   â”‚   â””â”€â”€ ingestion/          # Phase 2 document ingestion
â”‚   â”‚       â”œâ”€â”€ __init__.py     # Public ingestion API re-exports
â”‚   â”‚       â”œâ”€â”€ cli.py          # CLI: extensions / directory / files / ingest
â”‚   â”‚       â”œâ”€â”€ chunking/       # base.py, fixed.py, sentence.py, semantic.py
â”‚   â”‚       â”œâ”€â”€ config.py       # YAML/JSON IngestionConfig (2.5.2)
â”‚   â”‚       â”œâ”€â”€ embedding.py    # Batch/cache/retry embedding service (2.4.1)
â”‚   â”‚       â”œâ”€â”€ exceptions.py   # LoadError, UnsupportedFormatError, etc.
â”‚   â”‚       â”œâ”€â”€ factory.py      # Extension â†’ loader registry
â”‚   â”‚       â”œâ”€â”€ models.py       # ExtractedDocument, LoadResult, IngestionResult
â”‚   â”‚       â”œâ”€â”€ pipeline.py     # EmbeddingPipeline + IngestionPipeline
â”‚   â”‚       â”œâ”€â”€ service.py      # Directory traversal + deduplication
â”‚   â”‚       â”œâ”€â”€ vector_store.py # Batched idempotent ChromaDB upserts (2.4.2)
â”‚   â”‚       â””â”€â”€ loaders/        # base.py, pdf.py, docx.py, markdown.py, text.py
â”œâ”€â”€ tests/                      # Test suite (repository root, not src/tests)
â”‚   â”œâ”€â”€ unit/                   # 1074 unit tests
â”‚   â”œâ”€â”€ integration/            # 96 API integration tests
â”‚   â””â”€â”€ fixtures/               # queries.jsonl labelled retrieval cases
â”œâ”€â”€ .env.example                # Environment template
â”œâ”€â”€ .gitignore                  # Updated with ML/artifact patterns
â”œâ”€â”€ pyproject.toml              # Project config, dependencies, tooling
â”œâ”€â”€ requirements.txt            # Pinned dependencies (actual installed versions)
â”œâ”€â”€ README.md                   # This file
â””â”€â”€ LICENSE                     # MIT License (to be added)
```

> **Not yet created:** `docker/`, `scripts/`, `docker-compose.yml`, `Dockerfile`, `LICENSE`, `.github/workflows/`, `docs/DEVELOPMENT_LOG.md`, `docs/API.md`. `docs/` now exists with four drafts. `src/airag/core/` exists but is empty.

---

## Getting Started

### Prerequisites
- Python 3.10+ (tested on 3.15.2)
- Git
- (Optional) Docker & Docker Compose â€” for Phase 11+
- (For local LLM) [Ollama](https://ollama.ai) installed

### Quick Start (Verified)
```bash
# Clone repository
git clone https://github.com/alireza15bagheri/AIRAG.git
cd AIRAG

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies (use Tsinghua mirror if PyPI is slow)
pip install -r requirements.txt
# Or: pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your settings

# Verify installation
python -c "
import fastapi, uvicorn, pydantic, chromadb, sentence_transformers
import torch, transformers, ollama, httpx, fitz, docx, markdown
print('âœ… All core packages import successfully')
"
```

### Document Ingestion CLI

The ingestion CLI exposes a load-only mode (`directory`/`files`) and a full
pipeline mode (`ingest`). All commands report per-file results and SHA-256
content hashes.

```bash
# List supported extensions
PYTHONPATH=src ./.venv/Scripts/python.exe -m src.airag.ingestion.cli extensions

# Full pipeline: load â†’ chunk â†’ embed â†’ store, using config/ingestion.yaml
PYTHONPATH=src ./.venv/Scripts/python.exe -m src.airag.ingestion.cli \
  ingest path/to/docs --config config/ingestion.yaml -o results.json

# Override config values from the command line
PYTHONPATH=src ./.venv/Scripts/python.exe -m src.airag.ingestion.cli \
  ingest a.pdf b.md --chunker sentence --chunk-size 300 --overlap 30 -v

# Resume from an explicit checkpoint and show progress on stderr
PYTHONPATH=src ./.venv/Scripts/python.exe -m src.airag.ingestion.cli \
  ingest path/to/docs --checkpoint .airag_checkpoint.json --progress

# Load-only modes (no chunking/embedding)
PYTHONPATH=src ./.venv/Scripts/python.exe -m src.airag.ingestion.cli \
  directory path/to/docs -o load_report.json
PYTHONPATH=src ./.venv/Scripts/python.exe -m src.airag.ingestion.cli \
  files a.pdf b.md -v --fail-fast
```

### Retrieval Evaluation CLI

The evaluation harness uses committed fixtures, so it needs no model download
or populated ChromaDB instance:

```bash
# Human-readable report (k=3)
PYTHONPATH=src ./.venv/Scripts/python.exe -m src.airag.retrieval.evaluation --k 3

# Use retrieval_top_k from the shared ingestion/retrieval config
PYTHONPATH=src ./.venv/Scripts/python.exe -m src.airag.retrieval.evaluation \
  --config config/ingestion.yaml

# JSON report and MRR regression check against a previous report
PYTHONPATH=src ./.venv/Scripts/python.exe -m src.airag.retrieval.evaluation --json
PYTHONPATH=src ./.venv/Scripts/python.exe -m src.airag.retrieval.evaluation \
  --baseline baseline.json --tolerance 0.02
```

Configured retrieval factory (step 6.5):

```python
from src.airag.ingestion.config import IngestionConfig, load_config
from src.airag.retrieval import create_retriever

config = load_config("config/ingestion.yaml",
                     base=IngestionConfig.from_settings())
retriever = create_retriever(config)          # lazily loads the embedder
results = retriever.retrieve("How does chunking work?")
```

`retrieval_top_k` and `score_threshold` become retriever defaults; pass
`top_k=` / `score_threshold=` per call to override them. `max_query_tokens`
and `expansion_map` are applied by `create_preprocessor(config)`.

`ingest` flags: `--config FILE` (YAML/JSON), `--chunker {fixed,sentence,semantic}`,
`--chunk-size N`, `--overlap N`, `--no-recursive`, `--checkpoint FILE` (resume),
`--progress` (tqdm on stderr), `-o FILE` and `-v`. Add `--dlq FILE` to enable a
JSONL dead letter queue, or `--retry-dlq` to re-ingest pending DLQ sources. A global `--log-level
{DEBUG,INFO,WARNING,ERROR,CRITICAL}` (before the subcommand) configures JSON logs
with a correlation ID on stderr; stdout stays machine-readable. Verbose/JSON
`ingest` output also includes a `metrics` object (counters and stage latency
histograms). It exits 0 only when at least one file succeeded or was resumed and none failed. Load-only flags:
`--no-recursive`, `-e .txt .md`, `--no-deduplicate`, `--fail-fast`, `-o FILE`, `-v`.

### Hardware Considerations
| Component | Recommendation | Minimum |
|-----------|----------------|---------|
| RAM | 16 GB+ | 8 GB |
| GPU VRAM | 8 GB (AMD RX 5700 XT) | 4 GB |
| Storage | 10 GB free | 5 GB |
| CPU | Modern multi-core | 4 cores |

**Embedding Model:** `all-MiniLM-L6-v2` (384-dim, ~90 MB, runs on CPU)  
**Local LLM Options:** `llama3.2:3b` (~2 GB), `phi3:mini` (~2.3 GB), `gemma2:2b` (~1.6 GB)

---

## Learning Resources and Documentation

| Document | Purpose | Status |
|----------|---------|--------|
| [LEARNING_ROADMAP.md](docs/LEARNING_ROADMAP.md) | Step-by-step learning path with exercises | Substantial draft; needs status refresh |
| [RAG_CONCEPTS.md](docs/RAG_CONCEPTS.md) | Deep-dive into RAG theory and components | Substantial draft |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | System design, data flows, component diagrams | Substantial draft; needs update for implemented ingestion stack |
| [DECISIONS.md](docs/DECISIONS.md) | Architectural Decision Records (ADRs) | Several ADRs recorded; extend with later decisions |
| DEVELOPMENT_LOG.md | Daily progress, blockers, solutions | ðŸš« Not created |
| API.md | API documentation | ðŸš« Not created (Phase 8) |
| INGESTION.md | Ingestion config and CLI guide | ðŸš« Not created (Phase 11 docs task) |

### Recommended External Resources
- **Books:** *Building LLMs for Production* (Huyen), *Natural Language Processing with Transformers* (Tunstall et al.)
- **Papers:** "Attention Is All You Need" (Vaswani et al.), "Retrieval-Augmented Generation" (Lewis et al., 2020)
- **Courses:** Fast.ai Practical Deep Learning, Hugging Face NLP Course

---

## Testing

### Test Strategy
| Level | Scope | Tools |
|-------|-------|-------|
| Unit | Individual functions/classes | `pytest`, `pytest-mock` |
| Integration | Service interactions, API endpoints | `pytest`, `httpx` |
| E2E | Full pipeline (ingestion â†’ answer) | `pytest`, test fixtures |

### Running Tests (Verified)
From the repository root with the project virtual environment:

```bash
# All unit tests (pytest.ini sets testpaths = tests)
PYTHONPATH=src ./.venv/Scripts/python.exe -m pytest -v

# Quiet run with per-module coverage for the ingestion package
PYTHONPATH=src ./.venv/Scripts/python.exe -m pytest tests/unit -q \
  --cov=src.airag.ingestion --cov-report=term-missing

# Retrieval + retrieval config coverage (step 6.5 targets: 100%)
PYTHONPATH=src ./.venv/Scripts/python.exe -m pytest tests/unit -q \
  --cov=src.airag.retrieval --cov=src.airag.ingestion.config \
  --cov-report=term-missing

# Generation coverage (steps 7.1-7.5 targets: 100%)
PYTHONPATH=src ./.venv/Scripts/python.exe -m pytest tests/unit -q \
  --cov=src.airag.generation --cov=src.airag.ingestion.config \
  --cov=src.airag.ingestion.exceptions --cov-report=term-missing

# Model-free client smoke: tests inject a fake provider, so no Ollama process
# or model download is needed. Set AIRAG_LIVE_OLLAMA=1 for the optional live test.

# Lint and type gates for the ingestion service work
./.venv/Scripts/python.exe -m ruff check src/airag/ingestion/service.py \
  src/airag/ingestion/cli.py src/airag/ingestion/models.py \
  tests/unit/test_service.py tests/unit/test_cli.py tests/unit/test_models.py
MYPYPATH=. ./.venv/Scripts/python.exe -m mypy --explicit-package-bases src/airag/ingestion
```

A whole-tree `ruff check src/airag/ingestion tests/unit` still reports pre-existing
debt (duplicate test names in `test_pdf.py` and trailing-newline warnings in a few
loader files) that is outside the ingestion-service work.

`PYTHONPATH=src` is required; without it the imports fail with
`ModuleNotFoundError: No module named 'airag'`. On PowerShell use
`$env:PYTHONPATH="src"` and `.\.venv\Scripts\python.exe`.

---

## Future Improvements

### Near-term (Post-Phase 8)
- [ ] Hybrid search (BM25 + dense vectors)
- [ ] Cross-encoder reranking
- [ ] Query rewriting / multi-query retrieval
- [ ] Parent-child chunking for better context
- [ ] Metadata-aware filtering (date, tags, source)

### Long-term
- [ ] Agentic RAG (tool use, multi-step reasoning)
- [ ] RAG evaluation framework (RAGAS, TruLens)
- [ ] Multi-knowledge-base support
- [ ] Incremental document updates
- [ ] Distributed vector search (Qdrant, Milvus)
- [ ] Fine-tuned embedding models for domain adaptation

---

## Contributing

This is a personal learning project, but suggestions are welcome via GitHub Issues.

### Development Workflow
1. Create feature branch: `feature/descriptive-name`
2. Implement with tests
3. Update documentation
4. Conventional commit: `feat: add document chunking`
5. Open PR for review

---

## License

MIT License â€“ see [LICENSE](LICENSE) for details.

---

## Acknowledgments

Built as a structured learning journey. Special thanks to the open-source communities behind:
- FastAPI, ChromaDB, Sentence Transformers, Ollama, PyMuPDF, python-docx, HuggingFace Transformers, PyTorch

---

## Phase 0 Completion Summary

| Deliverable | Status |
|-------------|--------|
| Git repository with remote | âœ… |
| Python 3.15 virtual environment | âœ… |
| pyproject.toml (build config, deps, tooling) | âœ… |
| requirements.txt (pinned actual versions) | âœ… |
| .gitignore (comprehensive) | âœ… |
| .env.example (all config options) | âœ… |
| src/airag/ package scaffold | âœ… |
| config.py (Pydantic Settings) | âœ… |
| __init__.py (exports settings) | âœ… |
| core/ directory (empty scaffold; decide remove or use) | âš ï¸ |
| tests/ directory (ready for test suite) | âœ… |
| All 70+ dependencies installed & verified | âœ… |
| README.md updated with actual status | âœ… |

---

## Phase 1 Completion Summary

| Deliverable | Status |
|-------------|--------|
| Session 1.1: Tokens & Tokenizers | âœ… |
| Session 1.2: Embeddings & Vector Space | âœ… |
| Session 1.3: Semantic vs Keyword Search | âœ… |
| Session 1.4: Vector Databases & ANN | âœ… |
| Session 1.5: Complete RAG Pipeline | âœ… |
| All demo scripts (`demo/session_1_*.py`) | âœ… |
| Guides (`demo/SESSION_1_*_GUIDE.md`) | âœ… |

---

## Phase 2 Progress Summary (In Progress)

Status snapshot only â€” see **Phase 2 â€“ Detailed Implementation Plan (authoritative)**
above for step IDs, output files and coverage targets, and **Complete Development
Roadmap** above for the full path to production readiness; Stage B and Stage C are complete (6.1-6.5, 7.1-7.5), Stage D is in progress (8.1-8.5 done), next step is 8.6 - API integration tests.

| Deliverable | Status |
|-------------|--------|
| 2.1.1: DocumentLoader abstract base class | âœ… |
| 2.1.2: PDFLoader (PyMuPDF) | âœ… |
| 2.1.3: DocxLoader / MarkdownLoader / TextLoader | âœ… |
| 2.1.4: LoaderFactory (extension â†’ loader) | âœ… |
| 2.2.1: ExtractedDocument / LoadResult models | âœ… |
| 2.2.2: PDF metadata extraction | âœ… |
| 2.2.3: DOCX metadata extraction | âœ… |
| 2.2.4: Markdown metadata extraction | âœ… |
| 2.2.5: Text metadata extraction | âœ… |
| 2.3.1: Chunking contract (`Chunker` / `ChunkConfig` / `Chunk`) | âœ… |
| 2.3.2: FixedSizeChunker (char/token, page-preserving) | âœ… |
| 2.3.3: SentenceAwareChunker (boundaries, abbreviations, overlap) | âœ… |
| 2.3.4: SemanticChunker (embedding-similarity boundaries) | âœ… |
| 2.4.1: EmbeddingService (batch/cache/retry) | âœ… |
| 2.4.2: VectorStoreWriter (batched idempotent upserts) | âœ… |
| 2.4.4: Idempotent skip-if-unchanged | âœ… |
| 2.4.3: EmbeddingPipeline (chunk â†’ embed â†’ IDs) | âœ… |
| 2.5.1-style: recursive directory ingestion service + deduplication | âœ… |
| 2.5.1: full `IngestionPipeline` orchestrator | âœ… |
| 2.5.2-style: ingestion CLI (`extensions`, `directory`, `files`, `ingest`) | âœ… |
| 2.5.2: YAML/JSON config + `config/ingestion.yaml` | âœ… |
| 2.5.4: progress / resume checkpoint | âœ… |
| 2.6.1: finalized exception hierarchy | âœ… |
| 2.6.2: structured JSON logging | âœ… |
| 2.6.3: in-process metrics registry | âœ… |
| 2.6.4: JSONL dead letter queue | âœ… |
| 6.1: retrieval protocol and result contract | âœ… |
| 6.2: Chroma retriever | âœ… |
| 6.3: query preprocessing | âœ… |
| 6.4: retrieval evaluation harness | âœ… |
| 6.5: retrieval config wiring + `create_retriever()` factory | âœ… |
| 7.1: async retrying Ollama client + config/env wiring + `create_ollama_client()` | âœ… |
| 7.2: grounded prompt/citation templates + injection-safe rendering | âœ… |
| 7.3: deduplicated, token-budgeted context assembler | âœ… |
| 7.4: zero-LLM-call grounding gate (no results / low score / empty context) | âœ… |
| 7.5: grounded generation service (streaming/non-streaming) | ✅ |
| 8.1: FastAPI app factory, health/readiness, error envelopes | ✅ |
| 8.2: document upload + background ingestion jobs | ✅ |
| 8.3: document/job/DLQ listing + delete with vector cleanup | ✅ |
| 8.4: grounded `POST /query` endpoint over `GenerationService` | ✅ |
| 8.5: finalized error-status mapping + correlation headers | ✅ |
| Unit tests (1208 passing, 1 skipped; 99% ingestion and 100% API, vector store, retrieval, generation, prompts, context, grounding, service & config coverage) | âœ… |

> Note: the written plan contains no step "2.5.5". The service and CLI were
> implemented against the closest real plan items (2.5.1 / 2.5.2) and are
> documented here under those names.

---

**Last Updated:** 2026-12-09 | **Phase:** 1 ? Complete | **Phase 2:** ? Complete (2.1?2.6 done) | **Stage B:** ? Complete (6.1?6.5) | **Stage C:** ? Complete (7.1?7.5) | **Stage D:** ?? In progress (8.1-8.5 done), next 8.6 API integration tests. Full remaining roadmap: **Complete Development Roadmap** above.