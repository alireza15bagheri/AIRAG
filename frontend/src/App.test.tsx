// @vitest-environment jsdom
/**
 * Smoke tests for the scaffold app (step 9.1): it renders the configured API
 * base URL and surfaces health-check results. The API client is mocked.
 */

import '@testing-library/jest-dom/vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import { apiClient } from './api'

// vitest globals are disabled, so Testing Library cannot auto-register cleanup.
afterEach(cleanup)

vi.mock('./api', () => ({
  apiClient: {
    baseUrl: 'http://api.test',
    health: vi.fn(),
  },
}))

const healthMock = vi.mocked(apiClient.health)

describe('App', () => {
  beforeEach(() => {
    healthMock.mockReset()
  })

  it('renders the title and the configured API base URL', () => {
    render(<App />)

    expect(screen.getByRole('heading', { name: 'AIRAG' })).toBeInTheDocument()
    expect(screen.getByText('http://api.test')).toBeInTheDocument()
  })

  it('shows the API health response', async () => {
    healthMock.mockResolvedValue({ status: 'ok', app: 'AIRAG', version: '0.1.0' })
    render(<App />)

    fireEvent.click(screen.getByRole('button', { name: /check api health/i }))

    await waitFor(() =>
      expect(screen.getByText('API: ok - AIRAG v0.1.0')).toBeInTheDocument(),
    )
  })

  it('shows an error when the API is unreachable', async () => {
    healthMock.mockRejectedValue(new Error('connection refused'))
    render(<App />)

    fireEvent.click(screen.getByRole('button', { name: /check api health/i }))

    await waitFor(() =>
      expect(screen.getByText('Error: connection refused')).toBeInTheDocument(),
    )
  })
})
