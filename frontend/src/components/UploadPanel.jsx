import { useCallback, useRef, useState } from 'react'
import { UploadCloud, ScanLine } from 'lucide-react'

export default function UploadPanel({ onSubmit, isProcessing }) {
  const [dragActive, setDragActive] = useState(false)
  const [componentId, setComponentId] = useState('')
  const [cameraId, setCameraId] = useState('camera-1')
  const inputRef = useRef(null)

  const handleFiles = useCallback(
    (files) => {
      const file = files?.[0]
      if (file) onSubmit(file, { componentId, cameraId })
    },
    [onSubmit, componentId, cameraId],
  )

  return (
    <div className="flex flex-col gap-3">
      <div
        onDragOver={(e) => {
          e.preventDefault()
          setDragActive(true)
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragActive(false)
          handleFiles(e.dataTransfer.files)
        }}
        onClick={() => inputRef.current?.click()}
        className={`cursor-pointer rounded-lg border-2 border-dashed px-6 py-10 flex flex-col items-center justify-center gap-2.5 text-center transition-colors bg-graphite-800/40
          ${dragActive ? 'border-amber-500 bg-amber-500/5' : 'border-graphite-600 hover:border-graphite-500'}`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/png,image/jpeg,image/bmp"
          className="hidden"
          onChange={(e) => handleFiles(e.target.files)}
        />
        {isProcessing ? (
          <>
            <ScanLine className="text-amber-500 animate-pulse" size={26} />
            <p className="text-sm font-mono text-amber-500">Running inspection&hellip;</p>
          </>
        ) : (
          <>
            <UploadCloud className="text-neutral-500" size={26} />
            <p className="text-sm text-neutral-300">
              Drop a component image, or <span className="text-amber-500 underline">browse</span>
            </p>
            <p className="text-[11px] text-neutral-500 font-mono">JPG / PNG / BMP</p>
          </>
        )}
      </div>

      <div className="grid grid-cols-2 gap-2.5">
        <label className="flex flex-col gap-1">
          <span className="text-[10px] uppercase tracking-[0.14em] text-neutral-500">Component ID</span>
          <input
            value={componentId}
            onChange={(e) => setComponentId(e.target.value)}
            placeholder="optional"
            className="bg-graphite-800 border border-graphite-600 rounded-md px-2.5 py-1.5 text-sm font-mono focus:border-amber-500 outline-none"
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-[10px] uppercase tracking-[0.14em] text-neutral-500">Camera / station</span>
          <input
            value={cameraId}
            onChange={(e) => setCameraId(e.target.value)}
            placeholder="camera-1"
            className="bg-graphite-800 border border-graphite-600 rounded-md px-2.5 py-1.5 text-sm font-mono focus:border-amber-500 outline-none"
          />
        </label>
      </div>
    </div>
  )
}
