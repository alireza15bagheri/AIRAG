/**
 * Conversation history panel (step 9.4).
 *
 * Lists persisted question/answer pairs newest first. Selecting an entry
 * restores its stored response in the chat panel without another API call;
 * entries can be removed individually or the whole history cleared.
 */

import type { ConversationEntry } from '../lib/chatHistory'
import { formatTimestamp } from '../lib/format'

interface ConversationHistoryProps {
  entries: ConversationEntry[]
  activeId?: string | null
  onSelect: (entry: ConversationEntry) => void
  onRemove?: (id: string) => void
  onClear?: () => void
}

/** Persisted Q&A list rendered beside the chat panel. */
export function ConversationHistory({
  entries,
  activeId = null,
  onSelect,
  onRemove,
  onClear,
}: ConversationHistoryProps) {
  return (
    <section className="conversation-history" aria-label="Conversation history">
      <header className="history-header">
        <h2>History</h2>
        {entries.length > 0 && onClear && (
          <button type="button" onClick={onClear} aria-label="Clear conversation history">
            Clear
          </button>
        )}
      </header>

      {entries.length === 0 ? (
        <p className="empty">
          No conversation history yet. Answers you ask will appear here.
        </p>
      ) : (
        <ol className="history-list">
          {entries.map((entry) => {
            const active = entry.id === activeId
            return (
              <li key={entry.id} className={active ? 'history-item active' : 'history-item'}>
                <button
                  type="button"
                  className="history-entry"
                  aria-pressed={active}
                  onClick={() => onSelect(entry)}
                >
                  <span className="history-question">{entry.response.question}</span>
                  <span className="history-meta">
                    {entry.response.refused ? 'Refused' : 'Grounded'} ·{' '}
                    {formatTimestamp(entry.createdAt)}
                  </span>
                </button>
                {onRemove && (
                  <button
                    type="button"
                    className="history-remove"
                    aria-label={`Remove history item: ${entry.response.question}`}
                    onClick={() => onRemove(entry.id)}
                  >
                    Remove
                  </button>
                )}
              </li>
            )
          })}
        </ol>
      )}
    </section>
  )
}
