import { Radar } from 'lucide-react'

export default function Header({ tab, setTab }) {
  const tabs = [
    { id: 'inspect', label: 'Inspect' },
    { id: 'history', label: 'History' },
    { id: 'analytics', label: 'Analytics' },
  ]

  return (
    <header className="border-b border-graphite-600 bg-graphite-900/80 backdrop-blur sticky top-0 z-10">
      <div className="max-w-6xl mx-auto px-5 py-4 flex items-center justify-between flex-wrap gap-3">
        <div className="flex items-center gap-2.5">
          <Radar className="text-amber-500" size={22} strokeWidth={2} />
          <div>
            <h1 className="font-display font-semibold text-[15px] tracking-tight leading-none">
              AI QUALITY INSPECTION SYSTEM
            </h1>
            <p className="text-[10px] uppercase tracking-[0.16em] text-neutral-500 mt-0.5">
              Automated surface defect detection
            </p>
          </div>
        </div>

        <nav className="flex gap-1 bg-graphite-800 border border-graphite-600 rounded-md p-1">
          {tabs.map((t) => (
            <button
              key={t.id}
              onClick={() => setTab(t.id)}
              className={`px-3.5 py-1.5 rounded text-xs font-mono uppercase tracking-wide transition-colors ${
                tab === t.id ? 'bg-amber-500 text-graphite-950 font-semibold' : 'text-neutral-400 hover:text-neutral-200'
              }`}
            >
              {t.label}
            </button>
          ))}
        </nav>
      </div>
    </header>
  )
}
