# AIRAG Frontend

React + TypeScript (Vite) frontend for the AIRAG API - Stage E complete. The UI
combines the document ingestion dashboard (upload, progress, job polling) with a
grounded chat panel whose clickable citations open the cited passage text, a
conversation history panel persisted in browser storage, and accessible loading,
error and empty states.

## Commands

```bash
npm install
npm run dev        # dev server on http://localhost:5173
npm test           # vitest (105 unit + component tests)
npm run build      # type-check (tsc -b) + production build
npm run lint       # oxlint
npm run preview    # preview the production build
```

## Configuration

The API base URL and optional API key come from the environment (see
`.env.example`):

```bash
cp .env.example .env
# VITE_API_BASE_URL=http://127.0.0.1:8000
# VITE_API_KEY=<key, when the API has API_KEY set>
```

`VITE_API_KEY` is inlined into the browser bundle. Use it only for a trusted
local UI, never for a public deployment.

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
├── components/       # UploadForm, DocumentList, ChatPanel, ConversationHistory
├── hooks/            # useIngestionJobs (upload/polling), useChat (Q&A + history)
├── lib/              # chatHistory (localStorage), formatBytes / formatTimestamp
├── App.tsx           # dashboard + chat + history shell
├── App.test.tsx
├── main.tsx
└── index.css
```

## Conversation history

Successful answers are stored in `localStorage` under `airag.chat.history.v1`
(newest first, capped at 20 entries). Stored JSON is validated and normalized on
read; entries can be restored without another API call, removed individually or
cleared entirely. When storage is unavailable (private mode, quota, disabled
storage) the UI keeps history in memory for the current session.

## States and accessibility

- Uploads validate the extension allowlist before sending, with an inline alert,
  `aria-invalid` and help text for accepted formats.
- The document list distinguishes initial loading, load failure and a genuinely
  empty list, with a captioned table and uniquely named delete actions.
- The chat panel has an idle prompt, error/refusal states, live answer
  announcements and `aria-busy` feedback while a question is running.
- Source previews receive focus on open; Escape or the Close button returns focus
  to the citation or retrieved-passage button that opened them.
- The app provides a skip link, named landmarks, visible focus styles, native
  progress semantics and polite live regions for document/status updates.
