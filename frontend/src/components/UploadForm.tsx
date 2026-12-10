import { useId, useRef, useState } from 'react'
import type { ChangeEvent, FormEvent } from 'react'

interface UploadFormProps {
  onUpload: (file: File) => void
  uploading?: boolean
  /** Upload progress percentage (0-100); ``null`` hides the bar. */
  progress?: number | null
}

const ACCEPTED_EXTENSIONS = ['.pdf', '.docx', '.md', '.txt'] as const
const ACCEPTED_ATTRIBUTE = ACCEPTED_EXTENSIONS.join(',')
const FORMAT_HINT = 'Accepted formats: PDF, DOCX, MD, TXT.'
const FORMAT_ERROR = 'Choose a PDF, DOCX, MD or TXT file.'

function isAcceptedDocument(filename: string): boolean {
  const lower = filename.toLowerCase()
  return ACCEPTED_EXTENSIONS.some((extension) => lower.endsWith(extension))
}

/** File picker + upload button with validation and an optional progress bar. */
export function UploadForm({ onUpload, uploading = false, progress = null }: UploadFormProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const hintId = useId()
  const errorId = useId()
  const [file, setFile] = useState<File | null>(null)
  const [validationError, setValidationError] = useState<string | null>(null)

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const next = event.target.files?.[0] ?? null
    if (next !== null && !isAcceptedDocument(next.name)) {
      setFile(null)
      setValidationError(FORMAT_ERROR)
      event.target.value = ''
      return
    }
    setFile(next)
    setValidationError(null)
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (file === null || uploading) {
      return
    }
    onUpload(file)
    setFile(null)
    setValidationError(null)
    if (inputRef.current) {
      inputRef.current.value = ''
    }
  }

  const describedBy = validationError === null ? hintId : `${hintId} ${errorId}`

  return (
    <form
      className="upload-form"
      aria-label="Upload document"
      onSubmit={handleSubmit}
      aria-busy={uploading || undefined}
    >
      <label htmlFor="document-file">Upload a document</label>
      <div className="upload-row">
        <input
          id="document-file"
          ref={inputRef}
          type="file"
          accept={ACCEPTED_ATTRIBUTE}
          aria-describedby={describedBy}
          aria-invalid={validationError === null ? undefined : true}
          onChange={handleFileChange}
        />
        <button type="submit" disabled={file === null || uploading}>
          {uploading ? 'Uploading...' : 'Upload'}
        </button>
      </div>
      <p id={hintId} className="hint">
        {FORMAT_HINT}
      </p>
      {validationError !== null && (
        <p id={errorId} role="alert" className="status error">
          {validationError}
        </p>
      )}
      {progress !== null && (
        <progress aria-label="Upload progress" max={100} value={progress}>
          {progress}%
        </progress>
      )}
    </form>
  )
}
