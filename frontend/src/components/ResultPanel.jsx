import { CheckCircle2, AlertTriangle, Eye, Cpu } from 'lucide-react'
import Gauge from './Gauge.jsx'

const SEVERITY_BADGE = {
  low: 'bg-signal-low/15 text-signal-low border-signal-low/30',
  medium: 'bg-signal-medium/15 text-signal-medium border-signal-medium/30',
  high: 'bg-signal-high/15 text-signal-high border-signal-high/30',
}

function MeasurementRow({ k, v }) {
  const label = k.replace(/_/g, ' ')
  return (
    <div className="flex items-center justify-between py-1.5 border-b border-graphite-700/60 last:border-0">
      <span className="text-[11px] uppercase tracking-wide text-neutral-500">{label}</span>
      <span className="text-xs font-mono text-neutral-200">{String(v)}</span>
    </div>
  )
}

export default function ResultPanel({ result, showExplainability, onToggleExplainability }) {
  if (!result) {
    return (
      <div className="h-full flex flex-col items-center justify-center text-center text-neutral-500 font-mono text-xs gap-2 py-16">
        <Cpu size={28} strokeWidth={1.2} />
        <p>Awaiting component image.<br />Upload a photo to run inspection.</p>
      </div>
    )
  }

  const defect = result.defects?.[0]
  const isDefective = result.status === 'DEFECTIVE'

  return (
    <div className="flex flex-col gap-4">
      <div
        className={`flex items-center gap-3 rounded-md border px-4 py-3 ${
          isDefective ? 'bg-signal-high/10 border-signal-high/30' : 'bg-signal-ok/10 border-signal-ok/30'
        }`}
      >
        {isDefective ? (
          <AlertTriangle className="text-signal-high shrink-0" size={22} />
        ) : (
          <CheckCircle2 className="text-signal-ok shrink-0" size={22} />
        )}
        <div>
          <div className={`font-display font-semibold tracking-wide ${isDefective ? 'text-signal-high' : 'text-signal-ok'}`}>
            {isDefective ? 'DEFECTIVE' : 'PASS'}
          </div>
          <div className="text-[11px] text-neutral-500 font-mono">
            {result.processing_time_ms.toFixed(1)}ms &middot; backend: {result.model_backend}
          </div>
        </div>
      </div>

      {defect && (
        <>
          <div className="grid grid-cols-2 gap-2.5">
            <Gauge label="Defect type" value={defect.type.toUpperCase()} />
            <Gauge label="Confidence" value={`${(defect.confidence * 100).toFixed(1)}%`} />
            <Gauge
              label="Severity"
              value={defect.severity.toUpperCase()}
              accent={SEVERITY_BADGE[defect.severity]}
            />
            <Gauge label="Surface coverage" value={`${defect.area_percentage.toFixed(2)}%`} />
          </div>

          {defect.location && defect.location.width > 0 && (
            <Gauge
              label="Bounding box (px)"
              value={`${defect.location.width} × ${defect.location.height}`}
              sub={`origin (${defect.location.x}, ${defect.location.y})`}
            />
          )}

          {defect.measurements && Object.keys(defect.measurements).length > 0 && (
            <div className="rounded-md border border-graphite-600 bg-graphite-800/40 px-3 py-2">
              <div className="text-[10px] uppercase tracking-[0.14em] text-neutral-500 font-medium mb-1.5">
                Metallurgical measurements
              </div>
              {Object.entries(defect.measurements)
                .filter(([k]) => k !== 'note')
                .map(([k, v]) => (
                  <MeasurementRow key={k} k={k} v={v} />
                ))}
            </div>
          )}
        </>
      )}

      {result.explainability && (
        <button
          onClick={onToggleExplainability}
          className="flex items-center gap-2 text-xs font-mono rounded-md border border-graphite-600 hover:border-amber-500/50 hover:bg-graphite-800 transition-colors px-3 py-2 text-left"
        >
          <Eye size={14} className={showExplainability ? 'text-amber-500' : 'text-neutral-500'} />
          <span className="flex-1">
            {showExplainability ? 'Hide' : 'Show'} explainability &mdash; {result.explainability.method}
          </span>
        </button>
      )}
      {result.explainability && showExplainability && (
        <p className="text-[11px] text-neutral-500 -mt-2 px-1">{result.explainability.description}</p>
      )}
    </div>
  )
}
