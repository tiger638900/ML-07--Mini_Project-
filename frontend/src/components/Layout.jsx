import React from 'react';
import { CloudLightning } from 'lucide-react';

const CHIPS = [
  'ML Mini Project',
  '17 Classifiers · 12 Regressors',
  'K-Means · DBSCAN · Hierarchical',
  'PCA Analysis',
  '5-Fold GroupKFold CV',
];

export default function Layout({ children }) {
  return (
    <div className="min-h-screen bg-[#0a0e17] text-slate-100 flex flex-col">
      {/* Clean gradient header matching reference layout */}
      <header className="border-b border-slate-800/70 bg-gradient-to-r from-[#0b1326] via-[#0e172f] to-[#0a1020]">
        <div className="max-w-[1380px] mx-auto px-5 py-5">
          <div className="flex items-start gap-4">
            <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-cyan-400 to-blue-600 flex items-center justify-center shadow-lg shadow-cyan-500/20 shrink-0 mt-0.5">
              <CloudLightning className="w-6 h-6 text-white" />
            </div>
            <div>
              <h1 className="text-xl sm:text-2xl font-bold tracking-tight text-white">
                STORMVAULT — Extreme Weather Impact Intelligence Dashboard
              </h1>
              <p className="text-xs sm:text-sm text-slate-400 mt-0.5">
                NOAA Storm Events 2024 Dataset · 69,802 Records · 5-Fold GroupKFold CV · Retrospective ML Analysis
              </p>
              <div className="flex flex-wrap gap-2 mt-3">
                {CHIPS.map((chip) => (
                  <span
                    key={chip}
                    className="px-2.5 py-0.5 text-[11px] font-medium rounded-md bg-[#121c36] border border-[#24345a] text-sky-300/90"
                  >
                    {chip}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1380px] w-full mx-auto px-5 py-6">
        {children}
      </main>

      <footer className="py-5 px-6 text-center text-xs text-slate-500 border-t border-slate-800/50">
        STORMVAULT Mini Project · NOAA Storm Events 2024 · Built with Python + scikit-learn + FastAPI + React
      </footer>
    </div>
  );
}
