# AIRAG Frontend

React + TypeScript (Vite) frontend for the AIRAG API - Stage E. The current UI
combines the document ingestion dashboard (upload, progress, job polling) with a
grounded chat panel whose clickable citations open the cited passage text.

## Commands

```bash
npm install
npm run dev        # dev server on http://localhost:5173
npm test           # vitest (unit + component tests)
npm run build      # type-check (tsc -b) + production build
npm run preview    # preview the production build
```

## Configuration

The API base URL comes from the environment (see `.env.example`):

```bash
cp .env.example .env
# VITE_API_BASE_URL=http://127.0.0.1:8000
```

Start the backend first:

```bash
# from the repository root
PYTHONPATH=src python -m uvicorn "src.airag.api.main:app" --reload
```

## Layout

```
src/
├── api/              # typed client + Stage D schema types
│   ├── client.ts     # ApiClient / ApiError / apiClient singleton
│   ├── types.ts      # mirrors src/airag/api/schemas.py
│   └── index.ts
├── components/       # UploadForm, DocumentList, ChatPanel (+ tests)
├── hooks/            # useIngestionJobs (upload/polling), useChat (grounded Q&A)
├── lib/              # formatBytes / formatTimestamp
├── App.tsx           # dashboard + chat shell
├── App.test.tsx
├── main.tsx
└── index.css
```
