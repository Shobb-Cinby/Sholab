/**
 * Validate that an external URL strictly uses `http:` or `https:` protocol.
 * Rejects `javascript:`, `data:`, `vbscript:`, `file:`, and malformed URLs.
 */
export function safeHttpUrl(raw?: string | null): string | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:' ? parsed.href : null;
  } catch {
    return null;
  }
}

/**
 * Allow safe same-origin relative paths (`/foo`, excluding protocol-relative `//`)
 * or validated `http:` / `https:` absolute URLs.
 */
export function safeHttpOrRelativeUrl(raw?: string | null): string | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (trimmed.startsWith('/') && !trimmed.startsWith('//')) {
    return trimmed;
  }
  return safeHttpUrl(trimmed);
}
