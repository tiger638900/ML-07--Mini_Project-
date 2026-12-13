import React, { useMemo, useState } from 'react';
import {
  Award,
  BarChart2,
  Cpu,
  GitBranch,
  Layers,
  Minimize2,
  ShieldCheck,
  TrendingUp,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { MODEL_PALETTE, formatMetric, formatNumber, formatPct, formatUsd } from '../utils/formatters';

const METRIC_OPTIONS = [
  {
    key: 'f1_score',
    label: 'F1-Score',
    desc: 'Harmonic mean of Precision and Recall on the validation partition (primary champion selection criterion under class imbalance).',
  },
  {
    key: 'roc_auc',
    label: 'ROC-AUC',
    desc: 'Area under the Receiver Operating Characteristic curve measuring threshold-independent ranking across positive vs zero damage.',
  },
  {
    key: 'accuracy',
    label: 'Accuracy',
    desc: 'Overall fraction of correct predictions on validation. Note: Majority baseline achieves ~74.8% without detecting any damage.',
  },
  {
    key: 'precision',
    label: 'Precision',
    desc: 'Share of predicted damage events that actually reported positive property damage (controls false alarms).',
  },
  {
    key: 'recall',
    label: 'Recall',
    desc: 'Share of actual property-damage events successfully detected by the classifier.',
  },
];

export default function OverviewPage({ overview }) {
  const [selectedMetric, setSelectedMetric] = useState('f1_score');

  const metricMeta = METRIC_OPTIONS.find((m) => m.key === selectedMetric) || METRIC_OPTIONS[0];

  const sortedModels = useMemo(() => {
    if (!overview?.classification_models) return [];
    const colorMap = new Map(
      overview.classification_models.map((m, idx) => [m.slug, MODEL_PALETTE[idx % MODEL_PALETTE.length]])
    );
    return [...overview.classification_models]
      .sort((a, b) => (b[selectedMetric] ?? -1) - (a[selectedMetric] ?? -1))
      .map((m) => ({
        ...m,
        displayName: m.is_champion ? `★ ${m.name}` : m.is_subset ? `${m.name} (8k)` : m.name,
        metricValue: m[selectedMetric] ?? 0,
        color: colorMap.get(m.slug),
      }));
  }, [overview, selectedMetric]);

  if (!overview) {
    return (
      <div className="vault-card p-8 text-center text-slate-400">
        Loading STORMVAULT overview metrics...
      </div>
    );
  }

  const { kpis, dataset_summary, regression_champion, clustering_summary, split_manifest } = overview;

  const kpiCards = [
    {
      title: 'Best Model',
      value: kpis.best_model_name,
      sub: `Validation-selected champion`,
      icon: Award,
      accent: 'text-cyan-400 border-cyan-500/30 bg-cyan-500/10',
    },
    {
      title: 'Peak F1-Score',
      value: formatMetric(kpis.peak_f1_score, 4),
      sub: `Test F1: ${formatMetric(kpis.test_f1_score, 4)}`,
      icon: TrendingUp,
      accent: 'text-emerald-400 border-emerald-500/30 bg-emerald-500/10',
    },
    {
      title: 'ROC-AUC',
      value: formatMetric(kpis.roc_auc, 4),
      sub: `Test AUC: ${formatMetric(kpis.test_roc_auc, 4)}`,
      icon: BarChart2,
      accent: 'text-violet-400 border-violet-500/30 bg-violet-500/10',
    },
    {
      title: 'Total Models',
      value: `${kpis.total_models_trained}`,
      sub: `${kpis.total_classifiers} Clf · ${kpis.total_regressors} Reg trained`,
      icon: Cpu,
      accent: 'text-amber-400 border-amber-500/30 bg-amber-500/10',
    },
    {
      title: 'Cross-Validation',
      value: formatMetric(kpis.cv_mean_f1, 4),
      sub: `${kpis.cv_folds}-fold GroupKFold (±${formatMetric(kpis.cv_std_f1, 3)})`,
      icon: GitBranch,
      accent: 'text-sky-400 border-sky-500/30 bg-sky-500/10',
    },
    {
      title: 'PCA Compression',
      value: `${kpis.pca_original_dims} → ${kpis.pca_compressed_dims}`,
      sub: `${formatPct(kpis.pca_retained_variance, 1)} var retained (-${kpis.pca_compression_pct}%)`,
      icon: Minimize2,
      accent: 'text-pink-400 border-pink-500/30 bg-pink-500/10',
    },
  ];

  return (
    <div className="space-y-6">
      {/* Six Horizontal KPI Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-4">
        {kpiCards.map((card) => {
          const Icon = card.icon;
          return (
            <div key={card.title} className="vault-card-hover p-4 flex flex-col justify-between">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
                  {card.title}
                </span>
                <div className={`p-1.5 rounded-lg border ${card.accent}`}>
                  <Icon className="w-4 h-4" />
                </div>
              </div>
              <div className="mt-3">
                <div className="text-lg sm:text-xl font-bold text-white leading-tight truncate" title={String(card.value)}>
                  {card.value}
                </div>
                <div className="text-xs text-slate-400 mt-1">{card.sub}</div>
              </div>
            </div>
          );
        })}
      </section>

      {/* Main Horizontal Model Performance Chart */}
      <section className="vault-card p-5">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 mb-4">
          <div>
            <h2 className="text-lg font-semibold text-white">
              Model Performance — Classification Metrics
            </h2>
            <p className="text-xs text-slate-400 mt-1">{metricMeta.desc}</p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {METRIC_OPTIONS.map((opt) => (
              <button
                key={opt.key}
                onClick={() => setSelectedMetric(opt.key)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                  selectedMetric === opt.key
                    ? 'bg-cyan-500 text-slate-950 font-semibold shadow-sm shadow-cyan-500/40'
                    : 'bg-slate-900 text-slate-300 border border-slate-700/80 hover:border-cyan-500/40'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="h-[520px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={sortedModels}
              layout="vertical"
              margin={{ top: 6, right: 60, left: 10, bottom: 6 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
              <XAxis
                type="number"
                domain={[0, 1.05]}
                tick={{ fill: '#94a3b8', fontSize: 11 }}
                stroke="#334155"
                tickFormatter={(v) => v.toFixed(2)}
              />
              <YAxis
                type="category"
                dataKey="displayName"
                width={215}
                tick={{ fill: '#cbd5e1', fontSize: 11 }}
                stroke="#334155"
              />
              <Tooltip
                cursor={{ fill: 'rgba(34, 211, 238, 0.06)' }}
                contentStyle={{
                  backgroundColor: '#0f172a',
                  border: '1px solid #334155',
                  borderRadius: '8px',
                  fontSize: '12px',
                  color: '#f1f5f9',
                }}
                formatter={(val, _name, props) => {
                  const row = props.payload;
                  return [
                    `${Number(val).toFixed(4)} (${row.is_subset ? '8,000-row subset' : `${formatNumber(row.train_sample_count)} train rows`})`,
                    metricMeta.label,
                  ];
                }}
              />
              <Bar dataKey="metricValue" radius={[0, 6, 6, 0]} barSize={20}>
                {sortedModels.map((entry) => (
                  <Cell
                    key={entry.slug}
                    fill={entry.is_champion ? '#22d3ee' : entry.color}
                    stroke={entry.is_champion ? '#facc15' : 'none'}
                    strokeWidth={entry.is_champion ? 1.5 : 0}
                  />
                ))}
                <LabelList
                  dataKey="metricValue"
                  position="right"
                  formatter={(v) => Number(v).toFixed(4)}
                  style={{ fill: '#e2e8f0', fontSize: 11, fontFamily: 'monospace' }}
                />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400 border-t border-slate-800/80 pt-3">
          <span>★ Highlights the validation-selected classification champion ({kpis.best_model_name}).</span>
          <span>(8k) denotes kernel SVMs trained on a reproducible 8,000-row subset for CPU tractability.</span>
        </div>
      </section>

      {/* Compact Regression + Clustering + Protocol Row */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {/* Regression Summary */}
        <div className="vault-card p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Regression — Conditional Loss</h3>
              <span className="text-[11px] px-2 py-0.5 rounded bg-amber-500/10 text-amber-300 border border-amber-500/30">
                12 Models
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-1">
              Trained on {formatNumber(split_manifest?.regression?.train?.rows)} positive-damage events ($10–$1B).
            </p>
            <div className="mt-3 p-3 rounded-lg bg-slate-900/70 border border-slate-800 space-y-1">
              <div className="text-[11px] text-slate-400">Validation MAE Champion</div>
              <div className="text-sm font-semibold text-amber-300">{regression_champion.name}</div>
              <div className="flex items-center justify-between text-xs text-slate-300 pt-1">
                <span>Val MAE: {formatUsd(regression_champion.validation_mae_usd)}</span>
                <span>Log-R²: {formatMetric(regression_champion.validation_log_r2, 4)}</span>
              </div>
            </div>
          </div>
          <div className="h-44 mt-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={overview.regression_models_summary
                  .filter((r) => r.slug !== 'mean_baseline')
                  .slice(0, 6)}
                margin={{ top: 5, right: 10, left: 0, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="name" tick={false} stroke="#334155" />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" tickFormatter={(v) => `$${Math.round(v / 1000)}k`} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }}
                  formatter={(v) => [formatUsd(v), 'Val MAE']}
                />
                <Bar dataKey="mae" fill="#fbbf24" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Clustering Summary */}
        <div className="vault-card p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Clustering — Pattern Discovery</h3>
              <span className="text-[11px] px-2 py-0.5 rounded bg-violet-500/10 text-violet-300 border border-violet-500/30">
                k = {clustering_summary.selected_k}
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-1">
              Unsupervised grouping without target variables across 5 algorithms.
            </p>
            <div className="mt-3 space-y-2">
              {clustering_summary.methods.map((m) => (
                <div
                  key={m.key}
                  className="flex items-center justify-between text-xs px-3 py-1.5 rounded-lg bg-slate-900/70 border border-slate-800/80"
                >
                  <span className="text-slate-200 truncate pr-2">{m.method}</span>
                  <div className="flex items-center gap-3 shrink-0 font-mono text-[11px]">
                    <span className="text-slate-400">n={formatNumber(m.sample_count)}</span>
                    <span className="text-violet-300">Sil {formatMetric(m.silhouette, 3)}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
          <p className="text-[11px] text-slate-500 mt-3 leading-relaxed">
            {clustering_summary.disclaimer}
          </p>
        </div>

        {/* Dataset & Leakage-Free Protocol Summary */}
        <div className="vault-card p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Dataset &amp; Leakage Protocol</h3>
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
            </div>
            <div className="grid grid-cols-2 gap-2.5 mt-3 text-xs">
              <div className="p-2.5 rounded-lg bg-slate-900/70 border border-slate-800">
                <div className="text-slate-400 text-[11px]">Total NOAA Records</div>
                <div className="text-base font-bold text-white">{formatNumber(dataset_summary.total_records)}</div>
                <div className="text-[11px] text-slate-500">{dataset_summary.total_columns} cols · {dataset_summary.unique_episodes} episodes</div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-900/70 border border-slate-800">
                <div className="text-slate-400 text-[11px]">Known Damage Labels</div>
                <div className="text-base font-bold text-cyan-300">{formatNumber(dataset_summary.known_damage_entries)}</div>
                <div className="text-[11px] text-slate-500">{formatNumber(dataset_summary.missing_damage_entries)} missing excluded</div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-900/70 border border-slate-800">
                <div className="text-slate-400 text-[11px]">Positive vs Zero</div>
                <div className="text-base font-bold text-emerald-300">{formatNumber(dataset_summary.positive_damage_entries)}</div>
                <div className="text-[11px] text-slate-500">vs {formatNumber(dataset_summary.explicit_zero_damage_entries)} explicit $0</div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-900/70 border border-slate-800">
                <div className="text-slate-400 text-[11px]">Episode Overlap</div>
                <div className="text-base font-bold text-emerald-400">0 Shared</div>
                <div className="text-[11px] text-slate-500">60% / 20% / 20% grouped</div>
              </div>
            </div>
          </div>
          <div className="mt-3 p-2.5 rounded-lg bg-emerald-500/5 border border-emerald-500/20 text-[11px] text-slate-300 leading-relaxed">
            Leakage controls: <code className="text-emerald-300">EPISODE_ID</code> grouped splits, outcome fields
            (<code className="text-slate-400">DAMAGE_CROPS</code>, injuries, deaths, narratives) excluded, and champion chosen strictly on validation.
          </div>
        </div>
      </section>

      {/* Event Distribution & Monthly Trends */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="vault-card p-5">
          <h3 className="text-sm font-semibold text-white mb-1">Top 12 NOAA Event Types (2024)</h3>
          <p className="text-xs text-slate-400 mb-3">Stacked counts of positive, zero, and unknown property damage records</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={overview.top_event_types} layout="vertical" margin={{ left: 20, right: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                <YAxis type="category" dataKey="event_type" width={145} tick={{ fill: '#cbd5e1', fontSize: 10 }} stroke="#334155" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="positive_damage" name="Positive Damage" stackId="a" fill="#22d3ee" />
                <Bar dataKey="zero_damage" name="Zero Damage ($0)" stackId="a" fill="#334155" />
                <Bar dataKey="unknown_damage" name="Missing Damage" stackId="a" fill="#a78bfa" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="vault-card p-5">
          <h3 className="text-sm font-semibold text-white mb-1">Monthly Storm Event Cadence (2024)</h3>
          <p className="text-xs text-slate-400 mb-3">Seasonal storm volume vs positive property damage events across Jan–Dec</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={overview.monthly_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="short_month" tick={{ fill: '#94a3b8', fontSize: 11 }} stroke="#334155" />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} stroke="#334155" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="positive_damage" name="Positive Damage" fill="#22d3ee" radius={[3, 3, 0, 0]} />
                <Bar dataKey="zero_damage" name="Zero Damage" fill="#475569" radius={[3, 3, 0, 0]} />
                <Bar dataKey="unknown_damage" name="Unknown Damage" fill="#a78bfa" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>
    </div>
  );
}
