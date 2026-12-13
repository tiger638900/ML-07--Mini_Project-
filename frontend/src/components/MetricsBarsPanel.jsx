import React, { useMemo, useState } from 'react';
import { MODEL_PALETTE, formatNumber, formatPct } from '../utils/formatters';

const METRIC_FILTERS = [
  { key: 'accuracy', label: 'Accuracy' },
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
  { key: 'f1_score', label: 'F1-Score' },
  { key: 'roc_auc', label: 'ROC-AUC' },
];

export default function MetricsBarsPanel({ models }) {
  const [selectedMetric, setSelectedMetric] = useState('f1_score');
  const [hovered, setHovered] = useState(null);

  const colorBySlug = useMemo(() => {
    const palette = [
      '#eab308', // gold
      '#6ee7b7', // mint
      '#ef4444', // red
      '#60a5fa', // blue
      '#f97316', // orange
      '#4ade80', // green
      '#22d3ee', // cyan
      '#a78bfa', // violet
      '#f472b6', // pink
      '#38bdf8', // sky
      '#fbbf24', // amber
      '#2dd4bf', // teal
      '#818cf8', // indigo
      '#a3e635', // lime
      '#fb7185', // rose
      '#c084fc', // purple
      '#94a3b8', // slate
    ];
    return new Map((models || []).map((m, i) => [m.slug, palette[i % palette.length]]));
  }, [models]);

  const sorted = useMemo(() => {
    if (!models) return [];
    return [...models]
      .sort((a, b) => (b[selectedMetric] ?? -1) - (a[selectedMetric] ?? -1))
      .map((m) => ({
        ...m,
        val: m[selectedMetric] ?? 0,
        color: colorBySlug.get(m.slug) || MODEL_PALETTE[0],
      }));
  }, [models, selectedMetric, colorBySlug]);

  if (!models?.length) {
    return (
      <div className="bg-[#111827] border border-slate-800 rounded-xl p-8 text-center text-slate-400 text-sm">
        Loading model performance metrics...
      </div>
    );
  }

  return (
    <div className="bg-[#111827] border border-slate-800/90 rounded-xl p-6 shadow-lg shadow-black/30">
      <div className="mb-5">
        <h2 className="text-base font-semibold text-white">
          Model Performance — All 5 Metrics (17 Classifiers)
        </h2>
        <p className="text-xs text-slate-400 mt-0.5">
          Select a metric to filter and sort the validation performance view
        </p>

        <div className="flex flex-wrap gap-2 mt-4">
          {METRIC_FILTERS.map((f) => {
            const active = selectedMetric === f.key;
            return (
              <button
                key={f.key}
                onClick={() => setSelectedMetric(f.key)}
                className={`px-3.5 py-1.5 rounded-full text-xs font-medium transition ${
                  active
                    ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-400/70 shadow-sm shadow-cyan-500/20'
                    : 'bg-[#0c1220] text-slate-400 border border-slate-700/80 hover:text-slate-200'
                }`}
              >
                {f.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Horizontal Bars matching reference screenshot */}
      <div className="space-y-2.5">
        {sorted.map((m) => {
          const pct = Math.max(2, Math.min(100, m.val * 100));
          const isHovered = hovered?.slug === m.slug;
          return (
            <div
              key={m.slug}
              onMouseEnter={() => setHovered(m)}
              onMouseLeave={() => setHovered(null)}
              className="group relative flex flex-col sm:flex-row sm:items-center gap-1.5 sm:gap-4"
            >
              <div
                className="sm:w-56 shrink-0 sm:text-right text-xs font-medium truncate flex sm:justify-end items-center gap-1.5"
                style={{ color: m.color }}
                title={m.name}
              >
                {m.is_champion && <span title="Validation F1 Champion">★</span>}
                <span className="truncate">{m.name}</span>
                {m.is_subset && (
                  <span className="text-[10px] px-1 py-0.2 rounded bg-slate-800 text-slate-400">
                    8k
                  </span>
                )}
              </div>

              <div className="flex-1 bg-[#182032] h-7 rounded-md overflow-hidden relative flex items-center">
                <div
                  className="h-full rounded-md transition-all duration-500 flex items-center justify-end pr-1.5"
                  style={{
                    width: `${pct}%`,
                    backgroundColor: m.color,
                    minWidth: '58px',
                  }}
                >
                  <span className="px-1.5 py-0.5 rounded bg-slate-950/75 text-white font-mono text-[11px] font-semibold">
                    {formatPct(m.val, 2)}
                  </span>
                </div>
              </div>

              {isHovered && (
                <div className="hidden lg:block absolute right-4 -top-12 z-20 bg-[#0b101b] border border-slate-700 rounded-lg px-3 py-2 text-[11px] shadow-xl pointer-events-none">
                  <div className="font-semibold text-white mb-0.5">
                    {m.name} ({m.is_subset ? '8,000 subset' : `${formatNumber(m.train_sample_count)} train`})
                  </div>
                  <div className="text-slate-300 font-mono flex gap-3">
                    <span>Acc {formatPct(m.accuracy, 2)}</span>
                    <span>Prec {formatPct(m.precision, 2)}</span>
                    <span>Rec {formatPct(m.recall, 2)}</span>
                    <span className="text-cyan-300">F1 {formatPct(m.f1_score, 2)}</span>
                    <span className="text-violet-300">AUC {formatPct(m.roc_auc, 2)}</span>
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div className="mt-4 pt-3 border-t border-slate-800/80 flex flex-wrap justify-between gap-2 text-[11px] text-slate-400">
        <span>★ Validation-selected champion: Bagging Classifier (F1 = 78.29%, ROC-AUC = 93.84%)</span>
        <span>8k badge = Kernel SVMs trained on reproducible 8,000-row CPU subset</span>
      </div>
    </div>
  );
}
