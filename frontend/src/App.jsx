import { useState } from 'react'
import Header from './components/Header.jsx'
import UploadPanel from './components/UploadPanel.jsx'
import ImageViewer from './components/ImageViewer.jsx'
import ResultPanel from './components/ResultPanel.jsx'
import HistoryTable from './components/HistoryTable.jsx'
import AnalyticsDashboard from './components/AnalyticsDashboard.jsx'
import { inspectImage, staticUrl } from './api.js'

export default function App() {
  const [tab, setTab] = useState('inspect')
  const [preview, setPreview] = useState(null)
  const [result, setResult] = useState(null)
  const [isProcessing, setIsProcessing] = useState(false)
  const [showExplainability, setShowExplainability] = useState(false)
  const [error, setError] = useState(null)

  const handleSubmit = async (file, opts) => {
    setError(null)
    setIsProcessing(true)
    setResult(null)
    setShowExplainability(false)
    const localUrl = URL.createObjectURL(file)
    setPreview(localUrl)
    try {
      const res = await inspectImage(file, opts)
      setResult(res)
      setPreview(staticUrl(res.image_url))
    } catch (e) {
      setError(e.message)
    } finally {
      setIsProcessing(false)
    }
  }

  const defect = result?.defects?.[0]
  const overlayUrl = result?.explainability?.overlay_image_url
    ? staticUrl(result.explainability.overlay_image_url)
    : null

  return (
    <div className="min-h-screen bg-grid-pattern bg-grid">
      <Header tab={tab} setTab={setTab} />

      <main className="max-w-6xl mx-auto px-5 py-6">
        {tab === 'inspect' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="flex flex-col gap-4">
              <UploadPanel onSubmit={handleSubmit} isProcessing={isProcessing} />
              {error && (
                <p className="text-signal-high text-xs font-mono border border-signal-high/30 bg-signal-high/10 rounded-md px-3 py-2">
                  {error}
                </p>
              )}
              <ImageViewer
                src={showExplainability && overlayUrl ? overlayUrl : preview}
                bbox={!showExplainability ? defect?.location : null}
                severity={defect?.severity}
                scanning={isProcessing}
                label={defect?.type}
              />
            </div>

            <div className="rounded-lg border border-graphite-600 bg-graphite-800/30 p-4">
              <ResultPanel
                result={result}
                showExplainability={showExplainability}
                onToggleExplainability={() => setShowExplainability((v) => !v)}
              />
            </div>
          </div>
        )}

        {tab === 'history' && <HistoryTable />}
        {tab === 'analytics' && <AnalyticsDashboard />}
      </main>

      <footer className="max-w-6xl mx-auto px-5 py-6 text-[11px] text-neutral-600 font-mono">
        AI Manufacturing Quality Inspection System &middot; steel/metal surface defect detection
      </footer>
    </div>
  )
}
