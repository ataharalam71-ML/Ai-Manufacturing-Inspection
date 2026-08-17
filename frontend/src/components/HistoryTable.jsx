import { useEffect, useState } from 'react'
import { fetchHistory, fetchAnalyticsSummary, staticUrl } from '../api.js'

const SEVERITY_DOT = {
  low: 'bg-signal-low',
  medium: 'bg-signal-medium',
  high: 'bg-signal-high',
}

export default function HistoryTable() {
  const [rows, setRows] = useState([])
  const [loading, setLoading] = useState(true)
  const [filters, setFilters] = useState({ status: '', defect_type: '', severity: '' })
  const [error, setError] = useState(null)
  // Defect types come from whatever the backend has actually recorded, rather
  // than a hardcoded list -- the class set depends on which dataset the active
  // model was trained on (5 synthetic classes vs 6 NEU classes).
  const [defectTypes, setDefectTypes] = useState([])

  useEffect(() => {
    fetchAnalyticsSummary()
      .then((s) => setDefectTypes(Object.keys(s.defects_by_type).sort()))
      .catch(() => setDefectTypes([]))
  }, [])

  const load = async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await fetchHistory({ ...filters, limit: 50 })
      setRows(data)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filters])

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-2">
        <select
          value={filters.status}
          onChange={(e) => setFilters((f) => ({ ...f, status: e.target.value }))}
          className="bg-graphite-800 border border-graphite-600 rounded-md px-2.5 py-1.5 text-xs font-mono outline-none focus:border-amber-500"
        >
          <option value="">All statuses</option>
          <option value="DEFECTIVE">Defective</option>
          <option value="OK">Pass</option>
        </select>
        <select
          value={filters.defect_type}
          onChange={(e) => setFilters((f) => ({ ...f, defect_type: e.target.value }))}
          className="bg-graphite-800 border border-graphite-600 rounded-md px-2.5 py-1.5 text-xs font-mono outline-none focus:border-amber-500"
        >
          <option value="">All defect types</option>
          {defectTypes.map((t) => (
            <option key={t} value={t}>
              {t.replace(/[_-]/g, ' ')}
            </option>
          ))}
        </select>
        <select
          value={filters.severity}
          onChange={(e) => setFilters((f) => ({ ...f, severity: e.target.value }))}
          className="bg-graphite-800 border border-graphite-600 rounded-md px-2.5 py-1.5 text-xs font-mono outline-none focus:border-amber-500"
        >
          <option value="">All severities</option>
          <option value="low">Low</option>
          <option value="medium">Medium</option>
          <option value="high">High</option>
        </select>
        <button
          onClick={load}
          className="ml-auto text-xs font-mono px-3 py-1.5 rounded-md border border-graphite-600 hover:border-amber-500/50 hover:bg-graphite-800 transition-colors"
        >
          Refresh
        </button>
      </div>

      {error && <p className="text-signal-high text-xs font-mono">{error}</p>}

      <div className="rounded-lg border border-graphite-600 overflow-hidden">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-graphite-800 text-[10px] uppercase tracking-wider text-neutral-500">
              <th className="text-left font-medium px-3 py-2">Image</th>
              <th className="text-left font-medium px-3 py-2">Component</th>
              <th className="text-left font-medium px-3 py-2">Status</th>
              <th className="text-left font-medium px-3 py-2">Defect(s)</th>
              <th className="text-left font-medium px-3 py-2">Severity</th>
              <th className="text-left font-medium px-3 py-2">Camera</th>
              <th className="text-left font-medium px-3 py-2">Time</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id} className="border-t border-graphite-700 hover:bg-graphite-800/50">
                <td className="px-3 py-2">
                  <img src={staticUrl(r.image_url)} alt="" className="w-10 h-10 object-cover rounded-sm border border-graphite-600" />
                </td>
                <td className="px-3 py-2 font-mono text-xs text-neutral-400">{r.component_id || '—'}</td>
                <td className="px-3 py-2">
                  <span
                    className={`text-[10px] font-mono uppercase font-semibold px-1.5 py-0.5 rounded-sm ${
                      r.status === 'DEFECTIVE' ? 'bg-signal-high/15 text-signal-high' : 'bg-signal-ok/15 text-signal-ok'
                    }`}
                  >
                    {r.status}
                  </span>
                </td>
                <td className="px-3 py-2 text-xs text-neutral-300">{r.defect_types.join(', ') || '—'}</td>
                <td className="px-3 py-2">
                  {r.top_severity && (
                    <span className="flex items-center gap-1.5 text-xs">
                      <span className={`w-1.5 h-1.5 rounded-full ${SEVERITY_DOT[r.top_severity]}`} />
                      {r.top_severity}
                    </span>
                  )}
                </td>
                <td className="px-3 py-2 text-xs text-neutral-500 font-mono">{r.camera_id}</td>
                <td className="px-3 py-2 text-xs text-neutral-500 font-mono">
                  {new Date(r.created_at).toLocaleString()}
                </td>
              </tr>
            ))}
            {!loading && rows.length === 0 && (
              <tr>
                <td colSpan={7} className="px-3 py-8 text-center text-neutral-500 text-xs font-mono">
                  No inspections yet.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  )
}
