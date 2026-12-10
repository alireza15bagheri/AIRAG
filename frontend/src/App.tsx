import { DocumentList } from './components/DocumentList'
import { UploadForm } from './components/UploadForm'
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

  return (
    <main className="app">
      <h1>AIRAG</h1>
      <p>Retrieval-Augmented Generation - document ingestion dashboard.</p>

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
        onRefresh={() => void refresh()}
        onDelete={(jobId) => void remove(jobId)}
      />
    </main>
  )
}

export default App
