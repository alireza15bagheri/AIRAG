import { useRef, useState } from 'react'
import type { FormEvent } from 'react'

interface UploadFormProps {
  onUpload: (file: File) => void
  uploading?: boolean
  /** Upload progress percentage (0-100); ``null`` hides the bar. */
  progress?: number | null
}

const ACCEPTED_EXTENSIONS = '.pdf,.docx,.md,.txt'

/** File picker + upload button with an optional progress bar. */
export function UploadForm({ onUpload, uploading = false, progress = null }: UploadFormProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (file === null || uploading) {
      return
    }
    onUpload(file)
    setFile(null)
    if (inputRef.current) {
      inputRef.current.value = ''
    }
  }

  return (
    <form className="upload-form" onSubmit={handleSubmit}>
      <label htmlFor="document-file">Upload a document (PDF, DOCX, MD, TXT)</label>
      <div className="upload-row">
        <input
          id="document-file"
          ref={inputRef}
          type="file"
          accept={ACCEPTED_EXTENSIONS}
          onChange={(event) => setFile(event.target.files?.[0] ?? null)}
        />
        <button type="submit" disabled={file === null || uploading}>
          {uploading ? 'Uploading...' : 'Upload'}
        </button>
      </div>
      {progress !== null && (
        <progress aria-label="Upload progress" max={100} value={progress}>
          {progress}%
        </progress>
      )}
    </form>
  )
}
