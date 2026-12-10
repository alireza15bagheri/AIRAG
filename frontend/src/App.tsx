import { ChatPanel } from './components/ChatPanel'
import { ConversationHistory } from './components/ConversationHistory'
import { DocumentList } from './components/DocumentList'
import { UploadForm } from './components/UploadForm'
import { useChat } from './hooks/useChat'
import { useIngestionJobs } from './hooks/useIngestionJobs'
import './App.css'

function App() {
  const {
    jobs,
    loading,
    uploading,
    uploadProgress,
    error,
    refresh,
    upload,
    remove,
    clearError,
  } = useIngestionJobs()
  const chat = useChat()

  return (
    <>
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>
      <main id="main-content" className="app" tabIndex={-1}>
        <h1>AIRAG</h1>
        <p>Retrieval-Augmented Generation - private document Q&amp;A.</p>

        <UploadForm
          onUpload={(file) => void upload(file)}
          uploading={uploading}
          progress={uploadProgress}
        />

        {error && (
          <p role="alert" className="status error">
            {error}{' '}
            <button type="button" onClick={clearError}>
              Dismiss
            </button>
          </p>
        )}

        <DocumentList
          jobs={jobs}
          loading={loading}
          error={error}
          onRefresh={() => void refresh()}
          onDelete={(jobId) => void remove(jobId)}
        />

        <div className="chat-layout">
          <ChatPanel
            response={chat.response}
            loading={chat.loading}
            error={chat.error}
            onAsk={(question) => void chat.ask(question)}
            onDismissError={chat.clearError}
          />
          <ConversationHistory
            entries={chat.history}
            activeId={chat.activeHistoryId}
            onSelect={chat.restore}
            onRemove={chat.removeHistory}
            onClear={chat.clearHistory}
          />
        </div>
      </main>
    </>
  )
}

export default App
