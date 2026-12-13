import React from 'react';
import { Award, BarChart3, CheckCircle2, FileText, GitBranch, Globe, Layers, ShieldCheck, Sparkles, Star } from 'lucide-react';
import { formatNumber, formatUsd } from '../utils/formatters';

export default function PanelsGuidePage({ overview }) {
  const ds = overview?.dataset_summary;
  const splits = overview?.split_manifest;

  const panels = [
    {
      icon: BarChart3,
      title: 'Metrics',
      desc: 'Interactive horizontal validation bars for all 17 trained classifiers across Accuracy, Precision, Recall, F1-Score, and ROC-AUC. Highlights the validation-selected champion (Bagging Classifier).',
    },
    {
      icon: Star,
      title: 'Radar',
      desc: 'Normalized multi-metric spider comparison across Accuracy, Balanced Accuracy, Precision, Recall, F1-Score, and ROC-AUC to inspect precision–recall trade-offs.',
    },
    {
      icon: GitBranch,
      title: 'CV Scores',
      desc: '5-Fold GroupKFold cross-validation grouped strictly by EPISODE_ID inside the training partition, verifying zero storm-episode leakage across folds.',
    },
    {
      icon: Award,
      title: 'Leaderboard',
      desc: 'Sortable validation & held-out test metrics across all 17 classifiers, plus ROC curves, confusion matrices (TN, FP, FN, TP), and CSV exports.',
    },
    {
      icon: FileText,
      title: 'Regression',
      desc: 'Conditional positive-loss USD estimation across 12 models trained exclusively on the 14,260 positive-damage events using log1p(USD) transformation.',
    },
    {
      icon: Layers,
      title: 'Clusters',
      desc: 'Target-free unsupervised pattern discovery across K-Means (full 69,802 rows), DBSCAN (noise detection), Spectral, Ward, Complete-Linkage, and Ward dendrogram.',
    },
    {
      icon: Sparkles,
      title: 'Features',
      desc: 'Correlation, Mutual Information, group-safe Forward/Backward Selection, L1 & RF Gini importance, Validation Permutation Importance, and PCA (144 → 34 dims, 95.1% variance).',
    },
    {
      icon: Globe,
      title: 'USA 3D Map',
      desc: 'Interactive Three.js 3D extruded USA terrain showing state-level property damage & event elevation, 3,200 real coordinate spikes, $1M+ pulsing rings, and animated NOAA episode arcs.',
    },
  ];

  return (
    <div className="space-y-5">
      <div className="bg-[#111827] border border-slate-800/90 rounded-xl p-6">
        <div className="flex items-center gap-2 text-base font-semibold text-white">
          <ShieldCheck className="w-5 h-5 text-cyan-400" />
          Panels Guide &amp; Verified Experimental Protocol
        </div>
        <p className="text-xs text-slate-400 mt-1">
          All numbers shown in STORMVAULT are computed directly from the NOAA Storm Events 2024 CSV dataset using saved scikit-learn pipelines and JSON evaluation reports.
        </p>

        {ds && (
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 mt-4 text-xs">
            <div className="p-3 rounded-lg bg-[#0b101b] border border-slate-800">
              <div className="text-slate-400 text-[11px]">Total Records</div>
              <div className="text-base font-bold text-white mt-0.5">{formatNumber(ds.total_records)}</div>
              <div className="text-[10px] text-slate-500">{ds.total_columns} columns · 0 duplicates</div>
            </div>
            <div className="p-3 rounded-lg bg-[#0b101b] border border-slate-800">
              <div className="text-slate-400 text-[11px]">Known Labels</div>
              <div className="text-base font-bold text-cyan-300 mt-0.5">{formatNumber(ds.known_damage_entries)}</div>
              <div className="text-[10px] text-slate-500">{formatNumber(ds.missing_damage_entries)} missing excluded</div>
            </div>
            <div className="p-3 rounded-lg bg-[#0b101b] border border-slate-800">
              <div className="text-slate-400 text-[11px]">Positive Damage</div>
              <div className="text-base font-bold text-emerald-400 mt-0.5">{formatNumber(ds.positive_damage_entries)}</div>
              <div className="text-[10px] text-slate-500">vs {formatNumber(ds.explicit_zero_damage_entries)} explicit $0</div>
            </div>
            <div className="p-3 rounded-lg bg-[#0b101b] border border-slate-800">
              <div className="text-slate-400 text-[11px]">Train / Val / Test</div>
              <div className="text-base font-bold text-white mt-0.5">60 / 20 / 20</div>
              <div className="text-[10px] text-slate-500">
                {formatNumber(splits?.classification?.train?.rows)} / {formatNumber(splits?.classification?.val?.rows)} / {formatNumber(splits?.classification?.test?.rows)}
              </div>
            </div>
            <div className="p-3 rounded-lg bg-[#0b101b] border border-slate-800">
              <div className="text-slate-400 text-[11px]">Episode Overlap</div>
              <div className="text-base font-bold text-emerald-400 mt-0.5 flex items-center gap-1">
                0 Shared <CheckCircle2 className="w-3.5 h-3.5" />
              </div>
              <div className="text-[10px] text-slate-500">{formatNumber(ds.unique_episodes)} episodes grouped</div>
            </div>
            <div className="p-3 rounded-lg bg-[#0b101b] border border-slate-800">
              <div className="text-slate-400 text-[11px]">Reported Losses</div>
              <div className="text-base font-bold text-amber-300 mt-0.5">{formatUsd(ds.damage_summary?.total_reported_usd)}</div>
              <div className="text-[10px] text-slate-500">Median positive: {formatUsd(ds.damage_summary?.median_positive_usd)}</div>
            </div>
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {panels.map(({ icon: Icon, title, desc }) => (
          <div key={title} className="bg-[#111827] border border-slate-800/90 rounded-xl p-5">
            <div className="flex items-center gap-2 text-sm font-semibold text-cyan-300">
              <Icon className="w-4 h-4" />
              {title}
            </div>
            <p className="text-xs text-slate-300 mt-2 leading-relaxed">{desc}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
