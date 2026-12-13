import React from 'react';
import { formatMetric, formatPct } from '../utils/formatters';

export default function KpiStrip({ kpis }) {
  if (!kpis) return null;

  const cards = [
    {
      label: '🥇 BEST MODEL',
      value: kpis.best_model_name.replace(' Classifier', ''),
      sub: `Validation F1 champion`,
      topBorder: 'border-t-amber-400',
      valueColor: 'text-white',
    },
    {
      label: 'PEAK F1-SCORE',
      value: formatPct(kpis.peak_f1_score, 2),
      sub: `Test F1: ${formatPct(kpis.test_f1_score, 2)}`,
      topBorder: 'border-t-amber-400',
      valueColor: 'text-amber-300',
    },
    {
      label: 'PEAK ROC-AUC',
      value: formatPct(kpis.roc_auc, 2),
      sub: `Test AUC: ${formatPct(kpis.test_roc_auc, 2)}`,
      topBorder: 'border-t-cyan-400',
      valueColor: 'text-cyan-300',
    },
    {
      label: 'TOTAL MODELS',
      value: `${kpis.total_models_trained}`,
      sub: `${kpis.total_classifiers} Clf · ${kpis.total_regressors} Reg trained`,
      topBorder: 'border-t-violet-400',
      valueColor: 'text-violet-300',
    },
    {
      label: 'CV STRATEGY',
      value: `${kpis.cv_folds}-Fold GKF`,
      sub: `GroupKFold (EPISODE_ID) · ${formatMetric(kpis.cv_mean_f1, 4)} F1`,
      topBorder: 'border-t-sky-400',
      valueColor: 'text-white',
    },
    {
      label: 'PCA COMPRESSION',
      value: `${kpis.pca_compression_pct}%`,
      sub: `${kpis.pca_original_dims} → ${kpis.pca_compressed_dims} dims, ${formatPct(kpis.pca_retained_variance, 1)} var`,
      topBorder: 'border-t-emerald-400',
      valueColor: 'text-emerald-400',
    },
  ];

  return (
    <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-4">
      {cards.map((c) => (
        <div
          key={c.label}
          className={`bg-[#111827] border border-slate-800/90 border-t-2 ${c.topBorder} rounded-xl px-4 py-3.5 shadow-md shadow-black/30`}
        >
          <div className="text-[10px] font-semibold tracking-wider uppercase text-slate-400">
            {c.label}
          </div>
          <div className={`text-xl sm:text-2xl font-bold mt-2 leading-tight truncate ${c.valueColor}`} title={c.value}>
            {c.value}
          </div>
          <div className="text-[11px] text-slate-400 mt-1.5 truncate" title={c.sub}>
            {c.sub}
          </div>
        </div>
      ))}
    </section>
  );
}
