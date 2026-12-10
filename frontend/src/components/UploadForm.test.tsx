// @vitest-environment jsdom
/** Component tests for the upload form (steps 9.2 and 9.5). */

import '@testing-library/jest-dom/vitest'
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { UploadForm } from './UploadForm'

afterEach(cleanup)

function makeFile(name = 'notes.txt'): File {
  return new File(['hello'], name, { type: 'text/plain' })
}

describe('UploadForm', () => {
  it('keeps upload disabled until a file is chosen', async () => {
    render(<UploadForm onUpload={vi.fn()} />)

    expect(screen.getByRole('button', { name: 'Upload' })).toBeDisabled()

    await userEvent.upload(screen.getByLabelText(/upload a document/i), makeFile())

    expect(screen.getByRole('button', { name: 'Upload' })).toBeEnabled()
  })

  it('describes the accepted formats for the file input', () => {
    render(<UploadForm onUpload={vi.fn()} />)

    const input = screen.getByLabelText(/upload a document/i)
    const hint = screen.getByText(/accepted formats: pdf, docx, md, txt/i)

    expect(input).toHaveAttribute('aria-describedby', hint.id)
    expect(input).toHaveAttribute('accept', '.pdf,.docx,.md,.txt')
  })

  it('rejects unsupported files before uploading', async () => {
    const onUpload = vi.fn()
    const user = userEvent.setup({ applyAccept: false })
    render(<UploadForm onUpload={onUpload} />)
    const input = screen.getByLabelText(/upload a document/i)

    await user.upload(input, makeFile('notes.exe'))

    expect(screen.getByRole('alert')).toHaveTextContent(
      'Choose a PDF, DOCX, MD or TXT file.',
    )
    expect(input).toHaveAttribute('aria-invalid', 'true')
    expect(screen.getByRole('button', { name: 'Upload' })).toBeDisabled()
    expect(onUpload).not.toHaveBeenCalled()

    await user.upload(input, makeFile('notes.md'))

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(input).not.toHaveAttribute('aria-invalid')
    expect(screen.getByRole('button', { name: 'Upload' })).toBeEnabled()
  })

  it('submits the selected file and resets the input', async () => {
    const onUpload = vi.fn()
    render(<UploadForm onUpload={onUpload} />)
    const input = screen.getByLabelText(/upload a document/i) as HTMLInputElement

    await userEvent.upload(input, makeFile('a.md'))
    await userEvent.click(screen.getByRole('button', { name: 'Upload' }))

    expect(onUpload).toHaveBeenCalledTimes(1)
    expect((onUpload.mock.calls[0][0] as File).name).toBe('a.md')
    expect(input.value).toBe('')
  })

  it('shows progress and marks the form busy while uploading', () => {
    render(<UploadForm onUpload={vi.fn()} uploading progress={42} />)

    expect(screen.getByRole('button', { name: 'Uploading...' })).toBeDisabled()
    expect(screen.getByRole('form', { name: 'Upload document' })).toHaveAttribute(
      'aria-busy',
      'true',
    )
    expect(screen.getByRole('progressbar', { name: 'Upload progress' })).toHaveAttribute(
      'value',
      '42',
    )
  })

  it('hides the progress bar when progress is null', () => {
    render(<UploadForm onUpload={vi.fn()} progress={null} />)

    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument()
  })
})
