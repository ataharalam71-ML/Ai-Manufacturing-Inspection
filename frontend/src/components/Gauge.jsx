const SEVERITY_COLOR = {
  low: 'text-signal-low border-signal-low/40',
  medium: 'text-signal-medium border-signal-medium/40',
  high: 'text-signal-high border-signal-high/40',
}

export default function Gauge({ label, value, accent, mono = true, sub }) {
  return (
    <div className={`rounded-md border bg-graphite-800/60 px-3 py-2.5 ${accent || 'border-graphite-600'}`}>
      <div className="text-[10px] uppercase tracking-[0.14em] text-neutral-500 font-medium mb-1">{label}</div>
      <div className={`text-lg leading-tight ${mono ? 'font-mono' : 'font-display'} font-semibold`}>{value}</div>
      {sub && <div className="text-[11px] text-neutral-500 mt-0.5 font-mono">{sub}</div>}
    </div>
  )
}

export { SEVERITY_COLOR }
