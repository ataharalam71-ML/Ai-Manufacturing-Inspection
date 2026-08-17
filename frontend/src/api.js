const BASE = '' // vite dev-server proxies /api and /static to the backend (see vite.config.js)
// In production (Docker), nginx performs the same proxying -- see frontend/nginx.conf

export async function inspectImage(file, { componentId, cameraId } = {}) {
  const form = new FormData()
  form.append('file', file)
  if (componentId) form.append('component_id', componentId)
  if (cameraId) form.append('camera_id', cameraId)

  const res = await fetch(`${BASE}/api/inspect`, { method: 'POST', body: form })
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}))
    throw new Error(detail.detail || `Inspection failed (${res.status})`)
  }
  return res.json()
}

export async function fetchHistory(filters = {}) {
  const params = new URLSearchParams()
  Object.entries(filters).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== '') params.set(k, v)
  })
  const res = await fetch(`${BASE}/api/history?${params.toString()}`)
  if (!res.ok) throw new Error('Failed to load history')
  return res.json()
}

export async function fetchAnalyticsSummary(days) {
  const params = days ? `?days=${days}` : ''
  const res = await fetch(`${BASE}/api/analytics/summary${params}`)
  if (!res.ok) throw new Error('Failed to load analytics summary')
  return res.json()
}

export async function fetchAnalyticsTrend(days = 14) {
  const res = await fetch(`${BASE}/api/analytics/trend?days=${days}`)
  if (!res.ok) throw new Error('Failed to load analytics trend')
  return res.json()
}

// image_url / overlay_image_url returned by the API are like "/static/uploads/xyz.png".
// vite.config.js (dev) and nginx.conf (production) both proxy /static straight through
// to the backend, so no prefix rewriting is needed here.
export function staticUrl(path) {
  if (!path) return null
  return `${BASE}${path}`
}
