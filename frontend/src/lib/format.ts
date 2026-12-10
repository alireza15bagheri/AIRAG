/** Small display helpers shared by the document UI. */

const BYTE_UNITS = ["KB", "MB", "GB", "TB"] as const;

/** Human-readable byte size, e.g. ``1536`` -> ``"1.5 KB"``. */
export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) {
    return "-";
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  let value = bytes;
  let unit = "B";
  for (const next of BYTE_UNITS) {
    value /= 1024;
    unit = next;
    if (value < 1024) {
      break;
    }
  }
  return `${value.toFixed(1)} ${unit}`;
}

/** Deterministic UTC timestamp, e.g. ``"2026-12-10 08:15:00 UTC"``. */
export function formatTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return `${date.toISOString().replace("T", " ").slice(0, 19)} UTC`;
}
