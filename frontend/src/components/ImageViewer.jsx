import { useRef, useState } from 'react'

const SEVERITY_COLOR = {
  low: '#5B8DBE',
  medium: '#F2A93B',
  high: '#E5484D',
}

/**
 * Displays a component image inside a machine-vision-style reticle frame.
 * While `scanning` is true, an animated scan-line sweeps top-to-bottom
 * (the system's one deliberate signature flourish -- see docs/DESIGN.md).
 * When a defect location is known, draws a bounding box scaled to the
 * image's natural resolution so it lines up regardless of display size.
 */
export default function ImageViewer({ src, bbox, severity, scanning, label }) {
  const imgRef = useRef(null)
  const [natural, setNatural] = useState(null)

  const handleLoad = (e) => {
    setNatural({ w: e.target.naturalWidth, h: e.target.naturalHeight })
  }

  const bboxStyle = (() => {
    if (!bbox || !natural || bbox.width === 0) return null
    return {
      left: `${(bbox.x / natural.w) * 100}%`,
      top: `${(bbox.y / natural.h) * 100}%`,
      width: `${(bbox.width / natural.w) * 100}%`,
      height: `${(bbox.height / natural.h) * 100}%`,
      borderColor: SEVERITY_COLOR[severity] || '#F2A93B',
    }
  })()

  return (
    <div className="relative rounded-lg overflow-hidden bg-graphite-950 border border-graphite-600">
      {src ? (
        <img
          ref={imgRef}
          src={src}
          onLoad={handleLoad}
          alt="Component under inspection"
          className="w-full h-full object-contain select-none"
          draggable={false}
        />
      ) : (
        <div className="aspect-square w-full flex items-center justify-center text-graphite-500 font-mono text-xs tracking-wider">
          NO IMAGE LOADED
        </div>
      )}

      {bboxStyle && (
        <div
          className="absolute border-2 pointer-events-none"
          style={{ ...bboxStyle, boxShadow: '0 0 0 1px rgba(0,0,0,0.4)' }}
        >
          {label && (
            <span
              className="absolute -top-6 left-0 px-1.5 py-0.5 text-[10px] font-mono font-semibold uppercase tracking-wider rounded-sm"
              style={{ background: SEVERITY_COLOR[severity] || '#F2A93B', color: '#101317' }}
            >
              {label}
            </span>
          )}
        </div>
      )}

      {scanning && (
        <div className="absolute inset-0 overflow-hidden pointer-events-none">
          <div className="absolute left-0 right-0 h-16 bg-gradient-to-b from-transparent via-amber-500/25 to-transparent animate-scan" />
        </div>
      )}

      {/* reticle corner brackets -- machine-vision targeting motif */}
      <div className="reticle-corner top-2 left-2 border-t-2 border-l-2" />
      <div className="reticle-corner top-2 right-2 border-t-2 border-r-2" />
      <div className="reticle-corner bottom-2 left-2 border-b-2 border-l-2" />
      <div className="reticle-corner bottom-2 right-2 border-b-2 border-r-2" />
    </div>
  )
}
