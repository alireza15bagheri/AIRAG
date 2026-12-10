/**
 * Grounded chat panel (step 9.3).
 *
 * Renders the ``POST /query`` answer, refusal or error and turns every parsed
 * citation into a button. Selecting a citation opens the exact retrieved
 * passage(s) behind it (source, page, chunk id, score and text); retrieved
 * passages remain browsable when the model returns no citations.
 */

import { useId, useState } from 'react'
import type { FormEvent } from 'react'
import type {
  CitationResponse,
  QueryResponse,
  RetrievalScoreResponse,
} from '../api'

interface CitationSelection {
  source: string
  page: number | null
}

interface ChatPanelProps {
  response?: QueryResponse | null
  loading?: boolean
  error?: string | null
  onAsk: (question: string) => void
  onDismissError?: () => void
}

function citationLabel(citation: CitationResponse): string {
  return citation.page == null
    ? `[${citation.source}]`
    : `[${citation.source}, ${citation.page}]`
}

function selectionKey(selection: CitationSelection): string {
  return `${selection.source}\u0000${selection.page ?? ''}`
}

function sameSelection(a: CitationSelection, b: CitationSelection): boolean {
  return selectionKey(a) === selectionKey(b)
}

function matchesSelection(
  result: RetrievalScoreResponse,
  selection: CitationSelection,
): boolean {
  if (result.source !== selection.source) {
    return false
  }
  return selection.page === null || result.page === selection.page
}

function sourceLabel(selection: CitationSelection): string {
  return selection.page == null
    ? selection.source
    : `${selection.source} · page ${selection.page}`
}

interface SourcePreviewProps {
  selection: CitationSelection
  results: RetrievalScoreResponse[]
  onClose: () => void
}

function SourcePreview({ selection, results, onClose }: SourcePreviewProps) {
  const matches = results.filter((result) => matchesSelection(result, selection))

  return (
    <aside className="source-preview" aria-label="Source preview">
      <header className="source-preview-header">
        <h3>Source</h3>
        <button type="button" onClick={onClose}>
          Close
        </button>
      </header>
      <p className="source-meta">{sourceLabel(selection)}</p>
      {matches.length === 0 ? (
        <p className="empty">No retrieved passage matches this citation.</p>
      ) : (
        matches.map((result) => (
          <article key={result.chunk_id} className="passage">
            <p className="passage-meta">
              Chunk {result.chunk_id} · score {result.score.toFixed(3)}
            </p>
            <p className="passage-text">
              {result.text?.trim() || 'Passage text is not available.'}
            </p>
          </article>
        ))
      )}
    </aside>
  )
}

/** Question form plus grounded answer, citations and source preview. */
export function ChatPanel({
  response = null,
  loading = false,
  error = null,
  onAsk,
  onDismissError,
}: ChatPanelProps) {
  const [question, setQuestion] = useState('')
  const [selected, setSelected] = useState<CitationSelection | null>(null)
  const inputId = useId()

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const cleaned = question.trim()
    if (!cleaned || loading) {
      return
    }
    setSelected(null)
    onAsk(cleaned)
  }

  function toggleSelection(selection: CitationSelection) {
    setSelected((current) =>
      current !== null && sameSelection(current, selection) ? null : selection,
    )
  }

  function selectResult(result: RetrievalScoreResponse) {
    setSelected({ source: result.source, page: result.page ?? null })
  }

  return (
    <section className="chat-panel" aria-label="Ask your documents">
      <header className="chat-header">
        <h2>Ask your documents</h2>
        <p>Answers are grounded in ingested documents and cite their sources.</p>
      </header>

      <form className="chat-form" onSubmit={handleSubmit}>
        <label htmlFor={inputId}>Question</label>
        <textarea
          id={inputId}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="What do the documents say about..."
          rows={2}
          disabled={loading}
        />
        <div className="chat-actions">
          <button type="submit" disabled={loading || question.trim() === ''}>
            {loading ? 'Asking...' : 'Ask'}
          </button>
        </div>
      </form>

      {error && (
        <p role="alert" className="status error">
          {error}{' '}
          {onDismissError && (
            <button type="button" onClick={onDismissError}>
              Dismiss
            </button>
          )}
        </p>
      )}

      {loading && (
        <p role="status" className="status chat-loading">
          Searching documents and generating an answer...
        </p>
      )}

      {response && (
        <div className="chat-response">
          {response.refused ? (
            <section className="chat-refusal" aria-label="Grounded answer refusal">
              <h3>No grounded answer</h3>
              <p>{response.answer}</p>
              <p className="chat-meta">
                Reason: {response.reason}
                {response.best_score != null && ` · best score ${response.best_score.toFixed(3)}`}
              </p>
            </section>
          ) : (
            <article className="chat-answer" aria-label="Grounded answer">
              <h3>Answer</h3>
              <p className="answer-text">{response.answer}</p>
              {(response.best_score != null || response.model) && (
                <p className="chat-meta">
                  {response.best_score != null && `Best score ${response.best_score.toFixed(3)}`}
                  {response.best_score != null && response.model && ' · '}
                  {response.model && `Model ${response.model}`}
                </p>
              )}

              <h4>Sources</h4>
              {response.citations.length === 0 ? (
                <p className="empty">No citations were returned for this answer.</p>
              ) : (
                <ul className="citation-list">
                  {response.citations.map((citation, index) => {
                    const selection: CitationSelection = {
                      source: citation.source,
                      page: citation.page ?? null,
                    }
                    const active = selected !== null && sameSelection(selected, selection)
                    return (
                      <li key={`${selectionKey(selection)}-${index}`}>
                        <button
                          type="button"
                          className="citation"
                          aria-pressed={active}
                          onClick={() => toggleSelection(selection)}
                        >
                          {citationLabel(citation)}
                        </button>
                      </li>
                    )
                  })}
                </ul>
              )}
            </article>
          )}

          {selected && (
            <SourcePreview
              selection={selected}
              results={response.results}
              onClose={() => setSelected(null)}
            />
          )}

          {response.results.length > 0 && (
            <details className="retrieval-results">
              <summary>Retrieved passages ({response.results.length})</summary>
              <ul>
                {response.results.map((result) => {
                  const selection: CitationSelection = {
                    source: result.source,
                    page: result.page ?? null,
                  }
                  const active = selected !== null && sameSelection(selected, selection)
                  return (
                    <li key={result.chunk_id}>
                      <button
                        type="button"
                        className="result-link"
                        aria-pressed={active}
                        onClick={() => selectResult(result)}
                      >
                        {result.source || 'unknown'}
                        {result.page != null && `, page ${result.page}`} · score{' '}
                        {result.score.toFixed(3)}
                      </button>
                    </li>
                  )
                })}
              </ul>
            </details>
          )}
        </div>
      )}
    </section>
  )
}
