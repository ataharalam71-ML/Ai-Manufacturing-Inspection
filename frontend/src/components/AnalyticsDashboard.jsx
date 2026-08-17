import { useEffect, useState } from 'react'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  LineChart, Line, PieChart, Pie, Cell, Legend,
} from 'recharts'
import { fetchAnalyticsSummary, fetchAnalyticsTrend } from '../api.js'

const TYPE_COLORS = { crack: '#E5484D', scratch: '#5B8DBE', corrosion: '#F2A93B', porosity: '#8B93A1' }
const SEVERITY_COLORS = { low: '#5B8DBE', medium: '#F2A93B', high: '#E5484D' }

// The active model's class list depends on its training set, so any defect
// type without a named colour gets a stable one from this ramp -- same type,
// same colour on every render, no collisions with the named four.
const FALLBACK_RAMP = ['#7FA6CC', '#C9885A', '#6FA98C', '#A57FBF', '#D4A03B', '#5F7E9E']

function typeColor(type) {
  if (TYPE_COLORS[type]) return TYPE_COLORS[type]
  let hash = 0
  for (let i = 0; i < type.length; i++) hash = (hash * 31 + type.charCodeAt(i)) >>> 0
  return FALLBACK_RAMP[hash % FALLBACK_RAMP.length]
}

function StatCard({ label, value, accent }) {
  return (
    <div className="rounded-md border border-graphite-600 bg-graphite-800/50 px-4 py-3">
      <div className="text-[10px] uppercase tracking-[0.14em] text-neutral-500 mb-1">{label}</div>
      <div className={`text-2xl font-display font-semibold ${accent || 'text-neutral-100'}`}>{value}</div>
    </div>
  )
}

const tooltipStyle = {
  background: '#1B1F24',
  border: '1px solid #2E3540',
  borderRadius: 6,
  fontSize: 12,
  fontFamily: 'IBM Plex Mono, monospace',
}

export default function AnalyticsDashboard() {
  const [summary, setSummary] = useState(null)
  const [trend, setTrend] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    Promise.all([fetchAnalyticsSummary(), fetchAnalyticsTrend(30)])
      .then(([s, t]) => {
        setSummary(s)
        setTrend(t)
      })
      .catch((e) => setError(e.message))
  }, [])

  if (error) return <p className="text-signal-high text-xs font-mono">{error}</p>
  if (!summary) return <p className="text-neutral-500 text-xs font-mono">Loading analytics&hellip;</p>

  const byType = Object.entries(summary.defects_by_type).map(([type, count]) => ({ type, count }))
  const bySeverity = Object.entries(summary.defects_by_severity).map(([severity, count]) => ({ severity, count }))

  return (
    <div className="flex flex-col gap-5">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="Total inspections" value={summary.total_inspections} />
        <StatCard label="Defective" value={summary.total_defective} accent="text-signal-high" />
        <StatCard label="Defect rate" value={`${summary.defect_rate_percentage}%`} accent="text-amber-500" />
        <StatCard label="Avg. processing" value={`${summary.avg_processing_time_ms}ms`} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="rounded-md border border-graphite-600 bg-graphite-800/40 p-4">
          <div className="text-[10px] uppercase tracking-[0.14em] text-neutral-500 mb-3">Defects by type</div>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={byType}>
              <CartesianGrid stroke="#2E3540" strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="type" tick={{ fill: '#8B93A1', fontSize: 11 }} axisLine={{ stroke: '#2E3540' }} tickLine={false} />
              <YAxis tick={{ fill: '#8B93A1', fontSize: 11 }} axisLine={{ stroke: '#2E3540' }} tickLine={false} allowDecimals={false} />
              <Tooltip contentStyle={tooltipStyle} cursor={{ fill: 'rgba(255,255,255,0.03)' }} />
              <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                {byType.map((entry) => (
                  <Cell key={entry.type} fill={typeColor(entry.type)} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="rounded-md border border-graphite-600 bg-graphite-800/40 p-4">
          <div className="text-[10px] uppercase tracking-[0.14em] text-neutral-500 mb-3">Severity distribution</div>
          <ResponsiveContainer width="100%" height={220}>
            <PieChart>
              <Pie
                data={bySeverity}
                dataKey="count"
                nameKey="severity"
                innerRadius={50}
                outerRadius={80}
                paddingAngle={3}
              >
                {bySeverity.map((entry) => (
                  <Cell key={entry.severity} fill={SEVERITY_COLORS[entry.severity] || '#5B8DBE'} stroke="none" />
                ))}
              </Pie>
              <Tooltip contentStyle={tooltipStyle} />
              <Legend wrapperStyle={{ fontSize: 11, fontFamily: 'IBM Plex Mono, monospace', color: '#8B93A1' }} />
            </PieChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="rounded-md border border-graphite-600 bg-graphite-800/40 p-4">
        <div className="text-[10px] uppercase tracking-[0.14em] text-neutral-500 mb-3">
          Defect rate trend (production monitoring)
        </div>
        <ResponsiveContainer width="100%" height={220}>
          <LineChart data={trend.points}>
            <CartesianGrid stroke="#2E3540" strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="date" tick={{ fill: '#8B93A1', fontSize: 11 }} axisLine={{ stroke: '#2E3540' }} tickLine={false} />
            <YAxis
              tick={{ fill: '#8B93A1', fontSize: 11 }}
              axisLine={{ stroke: '#2E3540' }}
              tickLine={false}
              unit="%"
            />
            <Tooltip contentStyle={tooltipStyle} />
            <Line type="monotone" dataKey="defect_rate_percentage" stroke="#F2A93B" strokeWidth={2} dot={{ r: 3, fill: '#F2A93B' }} />
          </LineChart>
        </ResponsiveContainer>
        {trend.points.length === 0 && (
          <p className="text-center text-neutral-500 text-xs font-mono py-6">No inspections in this window yet.</p>
        )}
      </div>
    </div>
  )
}
