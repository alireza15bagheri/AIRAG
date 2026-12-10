// @vitest-environment jsdom
/** Component tests for the upload form (step 9.2). */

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

  it('shows progress while uploading', () => {
    render(<UploadForm onUpload={vi.fn()} uploading progress={42} />)

    expect(screen.getByRole('button', { name: 'Uploading...' })).toBeDisabled()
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
