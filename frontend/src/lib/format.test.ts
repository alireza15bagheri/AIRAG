import { describe, expect, it } from 'vitest'
import { formatBytes, formatTimestamp } from './format'

describe('formatBytes', () => {
  it.each([
    [0, '0 B'],
    [1023, '1023 B'],
    [1024, '1.0 KB'],
    [1536, '1.5 KB'],
    [1048576, '1.0 MB'],
    [2 * 1024 * 1024 * 1024, '2.0 GB'],
  ])('formats %i as %s', (input, expected) => {
    expect(formatBytes(input)).toBe(expected)
  })

  it('rejects negative and non-finite values', () => {
    expect(formatBytes(-1)).toBe('-')
    expect(formatBytes(Number.NaN)).toBe('-')
  })
})

describe('formatTimestamp', () => {
  it('formats an ISO timestamp in UTC', () => {
    expect(formatTimestamp('2026-12-10T08:15:00Z')).toBe('2026-12-10 08:15:00 UTC')
  })

  it('normalizes timezone offsets to UTC', () => {
    expect(formatTimestamp('2026-12-10T10:15:00+02:00')).toBe('2026-12-10 08:15:00 UTC')
  })

  it('returns invalid input unchanged', () => {
    expect(formatTimestamp('not-a-date')).toBe('not-a-date')
  })
})
