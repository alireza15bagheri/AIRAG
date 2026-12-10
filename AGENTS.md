# AGENTS.md

> Central instruction manual for AI coding agents, autonomous development bots and
> LLM-powered tools working on the AIRAG codebase. Project-specific facts only -
> every command, path and constraint below was verified against this repository.

---

## 1. Project Overview

**AIRAG** (AI Retrieval-Augmented Generation) is a local-first personal knowledge base
and document question-answering system. Documents (PDF, DOCX, MD, TXT) are loaded,
normalized, chunked, embedded and stored in ChromaDB; questions are embedded, matched
against the stored chunks, assembled into a token-budgeted context, passed through a
grounding gate and answered by a local Ollama model with `[source, page]` citations -
or refused without any LLM call when context is insufficient.

- **Architecture:** layered RAG pipeline behind a FastAPI HTTP API, plus a React dashboard.
- **Backend:** Python (3.10+ supported, tested on 3.15.3), FastAPI, Pydantic v2 +
  pydantic-settings, ChromaDB, sentence-transformers (`all-MiniLM-L6-v2`), Ollama,
  tiktoken, PyMuPDF, python-docx, markdown.
- **Frontend:** React 19 + TypeScript 7 + Vite 8, linted by oxlint, tested with
  Vitest 5 + jsdom + Testing Library.
- **Storage:** embedded ChromaDB only - no relational database. The only external
  service is Ollama (and only for real generation, never in tests).
- **Development stage:** Phases 0-9 complete (Stages A-E; frontend 9.1-9.5 finished),
  Phase 10 (advanced RAG) is next - start with 10.1 hybrid retrieval. `README.md` is the
  home page and `docs/ROADMAP.md` is the authoritative plan/decision log.

---

## 2. Directory Structure

```
src/airag/
├── config.py            # Settings (env/.env) - outer configuration layer
├── ingestion/           # Phase 2: loaders, chunking, embedding, vector store,
│                        #   pipeline, CLI, DLQ, logging, metrics, exceptions
├── retrieval/           # Stage B: ChromaRetriever, query preprocessing,
│                        #   evaluation harness, config-driven factory
├── generation/          # Stage C: Ollama client/config, prompt templates,
│                        #   context assembler, grounding gate, generation service
└── api/                 # Stage D: FastAPI app factory, deps, jobs, error mapping,
                         #   schemas, routers (health, documents, jobs, query)
tests/
├── unit/                # mirrors src modules (tests/unit/ingestion/... for subpackages)
├── integration/         # FastAPI TestClient + httpx.ASGITransport API suites
└── fixtures/            # queries.jsonl labelled retrieval cases (no binary fixtures)
frontend/src/
├── api/                 # ApiClient/ApiError + TypeScript mirrors of API schemas
├── components/          # UploadForm, DocumentList, ChatPanel, ConversationHistory
├── hooks/               # useIngestionJobs (ingestion), useChat (Q&A + history)
└── lib/                 # chatHistory persistence, formatting helpers
config/ingestion.yaml    # sample pipeline + retrieval + generation configuration
docs/                    # ROADMAP.md, ARCHITECTURE.md, DECISIONS.md,
                         #   LEARNING_ROADMAP.md, RAG_CONCEPTS.md
demo/                    # Phase 1 learning scripts (not production code)
```

**Import-path quirk (important):** `src/airag/__init__.py` imports `airag.config`, while
most modules import `src.airag...`. Both resolve only because tests run from the repo
root with `PYTHONPATH=src`. Do not "normalize" one side without migrating the whole tree.

---

## 3. Development Guidelines

- **Python style:** ruff (configured in `pyproject.toml`): line length 100, double
  quotes, `target-version = "py310"`. Keep syntax compatible with Python 3.10.
- **Module shape:** module docstring, `from __future__ import annotations`, sorted
  imports, and `__all__` in public modules. Follow the existing files exactly.
- **Value objects:** frozen/slotted dataclasses with validation in `__post_init__`.
  Raise the project exception family (`ValidationError`, `ChunkError`, ...), not bare
  `ValueError`, for domain input problems.
- **Exceptions:** everything derives from `IngestionError`
  (`src/airag/ingestion/exceptions.py`). HTTP status mapping lives only in
  `src/airag/api/errors.py` (`_STATUS_BY_TYPE`, ordered most-specific first).
- **Dependency injection:** external resources (embedder, LLM client, Chroma
  collection/client, tokenizer, sleep function, fetch/XHR) are constructor arguments
  with safe defaults. This is what keeps tests free of model downloads and network.
- **Lazy heavy imports:** `sentence_transformers`, `chromadb`, `tiktoken` and `ollama`
  are imported inside functions/methods, never at module import time. Preserve this.
- **Type hints everywhere.** mypy must pass on touched files (see command caveat below).
- **Frontend:** strict TypeScript (`verbatimModuleSyntax` - use `import type`; no enums
  or parameter properties under `erasableSyntaxOnly`), function components, oxlint.
  `frontend/src/api/types.ts` mirrors `src/airag/api/schemas.py` - update both sides
  when a contract changes.
- **Naming:** snake_case Python modules; routers named after their resource
  (`documents.py`, `jobs.py`, `query.py`); tests `test_<module>.py` mirroring source;
  PascalCase React components and `useX` hooks.

---

## 4. Architecture Guidelines

Dependencies point downward: **api → generation → retrieval → ingestion primitives.**

- **Ingestion flow:** loader factory (by extension) → `ExtractedDocument` → chunkers
  (`Chunker` protocol: fixed/sentence/semantic) → `EmbeddingService` (batched, cached,
  retried) → `VectorStoreWriter` (idempotent upserts keyed by document hash + chunk
  index) → `IngestionPipeline` orchestrates → CLI is the boundary.
- **Retrieval:** `ChromaRetriever` reads the same collection; `QueryPreprocessor`
  normalizes/expands/limits queries; `retrieval/factory.py` wires `IngestionConfig`.
- **Generation:** retrieve → `ContextAssembler` → `GroundingGate` → `PromptTemplates`
  → `OllamaClient` → `GenerationService`. The gate runs **before any prompt rendering
  or LLM call** - never bypass or reorder it.
- **API:** `create_app()` (`api/main.py`) validates `Settings` and accepts injection
  points (`ingestion_pipeline`, `job_store`, `vector_store`, `generation_service`).
  Routers reach `app.state` through `api/deps.py`; expensive components build lazily
  on first use. To add an endpoint: router in `api/routers/`, register it in
  `create_app`, schema in `api/schemas.py`, accessor in `api/deps.py` if needed.
- **Configuration precedence:** environment `Settings` → `IngestionConfig.from_settings()`
  / `OllamaConfig.from_settings()` / `PromptTemplates.from_settings()` /
  `ContextAssembler.from_settings()` / `GroundingGate.from_settings()` → YAML/JSON file
  → explicit arguments/CLI flags. New settings must follow this bridge; never read
  `os.environ` directly in modules.
- **Frontend:** `App` → `useIngestionJobs` / `useChat` hooks → `ApiClient`. Chat
  history persists in `localStorage` via `lib/chatHistory.ts` (versioned key,
  normalized reads, graceful fallback); components stay presentational. New HTTP
  calls belong in `api/client.ts` with types in `api/types.ts`. Preserve the
  accessibility conventions: skip link, named controls/landmarks, busy/live
  regions and focus return from source previews.

---

## 5. Dependencies

- **Python:** declared in `pyproject.toml` `[project].dependencies` **and** pinned in
  `requirements.txt` - update both together. Dev tools live in
  `[project.optional-dependencies].dev`.
- **Frontend:** `frontend/package.json` with a committed `package-lock.json`; add via
  `npm install` / `npm install -D <pkg>` - never hand-edit the lock file.
- **Rules:** don't add a dependency when the stdlib or an existing one covers it (the
  metrics registry is deliberately dependency-free). Don't upgrade the ML stack
  casually - torch/transformers/chromadb versions are interdependent. Python 3.15 has
  no `onnxruntime` wheel, so ChromaDB's default ONNX embedder cannot be used;
  `SentenceTransformerEmbeddingFunction` is the intended path.

---

## 6. Development Commands

Windows venv paths shown (primary environment); POSIX uses `.venv/bin/python`.
`PYTHONPATH=src` is mandatory when running from the repo root (PowerShell:
`$env:PYTHONPATH="src"`).

```bash
# --- Python: test ---------------------------------------------------------
PYTHONPATH=src .venv/Scripts/python.exe -m pytest          # full suite: 1216 passed, 1 skipped
PYTHONPATH=src .venv/Scripts/python.exe -m pytest tests/unit/test_api_deps.py -q
PYTHONPATH=src .venv/Scripts/python.exe -m pytest tests/integration -q
PYTHONPATH=src .venv/Scripts/python.exe -m pytest tests/unit -q \
  --cov=src.airag.ingestion --cov-report=term-missing

# --- Python: lint / types -------------------------------------------------
# Ruff is scoped to touched files; the whole tree has pre-existing debt.
.venv/Scripts/python.exe -m ruff check src/airag/api tests/integration/test_api_query.py

# mypy MUST run from src/, otherwise the dual import names collide:
# "Source file found twice under different module names"
cd src && ../.venv/Scripts/python.exe -m mypy airag/api

# --- Python: run ----------------------------------------------------------
# API dev server (Swagger UI at /docs)
PYTHONPATH=src .venv/Scripts/python.exe -m uvicorn "src.airag.api.main:app" \
  --host 127.0.0.1 --port 8000 --reload

# Ingestion CLI
PYTHONPATH=src .venv/Scripts/python.exe -m src.airag.ingestion.cli \
  ingest path/to/docs --config config/ingestion.yaml

# Retrieval evaluation (fixtures only - no model download)
PYTHONPATH=src .venv/Scripts/python.exe -m src.airag.retrieval.evaluation --k 3

# --- Frontend ------------------------------------------------------------
cd frontend
npm install
npm test            # vitest: 101 passed
npm run build       # tsc -b && vite build
npm run lint        # oxlint
npm run dev         # http://localhost:5173
```

**Environment notes:** pytest configuration comes from the root `pytest.ini`
(`asyncio_mode = auto`, so async tests need no decorator) - the `[tool.pytest.ini_options]`
section in `pyproject.toml` is ignored with a warning. `frontend/.env` (from
`.env.example`) sets `VITE_API_BASE_URL`.

---

## 7. Testing Guidelines

- **Frameworks:** pytest (+ pytest-asyncio auto mode, pytest-cov) for Python; Vitest 5
  with jsdom and Testing Library (`@testing-library/react`, `user-event`, `jest-dom`)
  for the frontend.
- **Layout:** unit tests mirror source modules (`tests/unit/test_<module>.py`,
  `tests/unit/ingestion/...` for subpackages); API tests live in
  `tests/integration/test_api*.py` and use both `fastapi.testclient.TestClient` and
  explicit `httpx.ASGITransport`.
- **Determinism is mandatory:** inject fakes (`FakePipeline`, `FakeVectorStore`,
  `FakeGenerationService`, fake retriever/LLM client/XHR, `CharTokenizer`, ephemeral
  Chroma collections). Tests must never download model weights, require a running
  Ollama, or touch persistent ChromaDB. Use `tmp_path` for files and generate fixtures
  instead of committing binaries (`tests/fixtures/` holds only `queries.jsonl`).
- **Frontend specifics:** node environment by default; DOM tests opt in with
  `// @vitest-environment jsdom`. Vitest globals are disabled - import `describe`/`it`
  from `vitest`, and call `afterEach(cleanup)` explicitly since Testing Library cannot
  auto-register cleanup. Mock modules with `vi.mock`; the XHR upload path is tested
  with a fake `XMLHttpRequest`.
- **Coverage expectations:** API, generation, retrieval, vector store and config are
  held at 100%; ingestion at 99%. New code must be fully covered.
- **Every behavior change needs tests**, named for the behavior
  (`test_unknown_job_is_404`). Run the full suite before finishing.
- **Current baselines:** Python - 1216 passed, 1 skipped; frontend - 101 passed.

---

## 8. Code Modification Rules

- Make the smallest change that solves the task; never reformat or refactor unrelated
  code.
- Read `docs/ROADMAP.md` Appendix A (decision log) before changing a module's behavior.
  Documented contracts are deliberate: the 404/409/422/502/503 mapping order, the
  zero-LLM-call refusal, prompt-injection-safe rendering, idempotent vector writes.
- Preserve public APIs and package re-exports; prefer deprecation over silent changes.
- Keep both import paths working and keep Windows compatibility in application code
  (`pathlib`, no POSIX-only shell assumptions).
- Do not edit generated or ignored artifacts: `.venv/`, `node_modules/`, `dist/`,
  `my_chroma_db/`, caches, `.coverage`.
- Never commit `.env`, model caches, Chroma data or `frontend/.env`.
- Update tests together with code. When completing a roadmap step, also update
  `README.md` (status) and `docs/ROADMAP.md` (checkbox, decision log, counts) - this is
  an established convention in this repository.
- Repo files use LF line endings even on Windows; avoid mass CRLF conversions.

---

## 9. Security Guidelines

- **Secrets:** `.env` is gitignored (root and frontend); only `.env.example` with
  placeholders is committed. `API_KEY`/`SECRET_KEY` entries there are commented
  placeholders for future work - do not invent auth around them.
- **The API currently has no authentication, CORS policy or rate limiting.** It is a
  localhost development API - do not expose it publicly or add endpoints that assume
  auth exists.
- **Preserve upload defenses** in `api/routers/documents.py`: extension allowlist,
  size cap, filename sanitization, partial-file cleanup; deletion refuses paths outside
  `upload_dir`.
- **Prompt injection:** `generation/prompts.py` formats only the template and inserts
  context/question text afterwards without re-parsing. Never switch to formatting
  user content.
- **Grounding is a hard rule:** when the gate refuses, return the refusal without an
  LLM call.
- Don't log secrets or full document contents; the logging layer masks sensitive
  `extra` fields.
- Validate at boundaries: Pydantic request schemas and the domain `ValidationError`
  hierarchy.

---

## 10. AI Agent Instructions

- **Explore:** start with `README.md`, then `docs/ROADMAP.md`. Use `grep` for symbols,
  and read a module together with its test file. The decision log explains *why*
  existing code looks the way it does.
- **Baseline:** run `PYTHONPATH=src .venv/Scripts/python.exe -m pytest -q` first - it
  should report 1216 passed, 1 skipped. For UI work also run `npm test` in `frontend/`
  (101 passed).
- **Plan:** assign the task to an owning layer by concern - parsing/chunking/embedding
  → `ingestion`, ranking/filters → `retrieval`, prompt/grounding/answer quality →
  `generation`, HTTP contracts → `api`, UI → `frontend`. Check the decision log for
  constraints before designing.
- **Implement:** copy the patterns of sibling modules (docstring, `__all__`, typed
  errors, DI). Add tests beside the existing ones; keep everything model-free.
- **Validate in order:** scoped tests → full Python suite → `ruff check` on touched
  files → mypy from `src/` → for UI changes `npm test && npm run build && npm run lint`.
- **Debug:** reproduce with a failing test first. If an HTTP status looks wrong, check
  `_STATUS_BY_TYPE` in `api/errors.py`. Use
  `TestClient(app, raise_server_exceptions=False)` to see 500 envelopes. Inspect
  `app.state` for injected fakes.
- **Do not:** run `npm install` unnecessarily, start Ollama, trigger model downloads,
  hand-edit `package-lock.json`, modify `.env`, commit ignored files, or blindly run
  `git add -A` (check `git status` first).
- **Git:** conventional messages like `feat(api): add ... (step 8.4)`; commit only when
  the user asks.
- **Windows environment quirks:** git may report "dubious ownership" → run
  `git config --global --add safe.directory E:/projects/airag`; git and Node can be
  installed but absent from a shell's PATH (Node lives in `/c/Program Files/nodejs`
  under Git Bash).
