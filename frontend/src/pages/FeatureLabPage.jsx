import React, { useState } from 'react';
import { Check, Download, Sparkles } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import { formatMetric, formatPct } from '../utils/formatters';

export default function FeatureLabPage({ features, pca }) {
  const [importanceView, setImportanceView] = useState('combined');

  if (!features || !pca) {
    return <div className="vault-card p-8 text-center text-slate-400">Loading Feature Lab...</div>;
  }

  const pcaPositive = pca.projection_2d.filter((p) => p.damage_occurred === 1);
  const pcaZero = pca.projection_2d.filter((p) => p.damage_occurred === 0);

  return (
    <div className="space-y-6">
      {/* Top Feature Lab Summary */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="vault-card p-4">
          <div className="text-[11px] uppercase text-slate-400">Raw Inputs → Encoded Space</div>
          <div className="text-xl font-bold text-white mt-1">
            {features.feature_space.raw_input_count} → {features.feature_space.encoded_feature_count}
          </div>
          <div className="text-xs text-slate-400 mt-1">Leakage-free predictors only</div>
        </div>
        <div className="vault-card p-4">
          <div className="text-[11px] uppercase text-slate-400">L1 Embedded Non-Zero</div>
          <div className="text-xl font-bold text-cyan-300 mt-1">
            {features.feature_space.l1_nonzero_count} / {features.feature_space.encoded_feature_count}
          </div>
          <div className="text-xs text-slate-400 mt-1">Sparse Logistic (C=0.2)</div>
        </div>
        <div className="vault-card p-4">
          <div className="text-[11px] uppercase text-slate-400">PCA 95% Variance</div>
          <div className="text-xl font-bold text-violet-300 mt-1">
            {pca.components_95_var} Components
          </div>
          <div className="text-xs text-slate-400 mt-1">
            Retains {formatPct(pca.retained_variance_at_95_target, 1)} (-{pca.compression_ratio_pct}% dims)
          </div>
        </div>
        <div className="vault-card p-4 flex flex-col justify-between">
          <div className="text-[11px] uppercase text-slate-400">Export Reports</div>
          <div className="flex gap-2 mt-2">
            <a
              href={api.exportUrl('feature_importance.csv')}
              className="px-2.5 py-1.5 rounded text-xs bg-slate-900 border border-slate-700 text-cyan-300 hover:border-cyan-400 flex items-center gap-1"
            >
              <Download className="w-3 h-3" /> Features CSV
            </a>
            <a
              href={api.exportUrl('pca_comparison.csv')}
              className="px-2.5 py-1.5 rounded text-xs bg-slate-900 border border-slate-700 text-violet-300 hover:border-violet-400 flex items-center gap-1"
            >
              <Download className="w-3 h-3" /> PCA CSV
            </a>
          </div>
        </div>
      </section>

      {/* Feature Importance Selector & Chart */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 vault-card p-5">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div>
              <h3 className="text-base font-semibold text-white flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-cyan-400" />
                Feature Importance Comparison
              </h3>
              <p className="text-xs text-slate-400">Computed strictly on development splits with group-safe controls</p>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {[
                { id: 'combined', label: 'Composite' },
                { id: 'mi', label: 'Mutual Info' },
                { id: 'corr', label: 'Correlation' },
                { id: 'rf', label: 'RF Gini' },
                { id: 'l1', label: 'L1 Embedded' },
              ].map((btn) => (
                <button
                  key={btn.id}
                  onClick={() => setImportanceView(btn.id)}
                  className={`px-2.5 py-1 rounded text-xs ${
                    importanceView === btn.id
                      ? 'bg-cyan-500 text-slate-950 font-semibold'
                      : 'bg-slate-900 text-slate-300 border border-slate-700'
                  }`}
                >
                  {btn.label}
                </button>
              ))}
            </div>
          </div>

          <div className="h-[430px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={
                  importanceView === 'combined'
                    ? features.combined_top25.slice(0, 16)
                    : importanceView === 'mi'
                    ? features.mutual_information_top20.slice(0, 16)
                    : importanceView === 'corr'
                    ? features.correlation_top20.slice(0, 16)
                    : importanceView === 'rf'
                    ? features.embedded_rf_top20.slice(0, 16)
                    : features.embedded_l1_top20.slice(0, 16)
                }
                layout="vertical"
                margin={{ left: 25, right: 20 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                <YAxis type="category" dataKey="feature" width={200} tick={{ fill: '#cbd5e1', fontSize: 10 }} stroke="#334155" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                <Bar
                  dataKey={
                    importanceView === 'combined'
                      ? 'composite_score'
                      : importanceView === 'mi'
                      ? 'mutual_info'
                      : importanceView === 'corr'
                      ? 'abs_r'
                      : importanceView === 'rf'
                      ? 'gini_importance'
                      : 'abs_l1_coef'
                  }
                  fill="#22d3ee"
                  radius={[0, 4, 4, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Permutation Importance + Forward/Backward Selection */}
        <div className="lg:col-span-5 space-y-5">
          <div className="vault-card p-5">
            <h3 className="text-sm font-semibold text-white">Validation Permutation Importance (F1 Drop)</h3>
            <p className="text-xs text-slate-400 mb-3">Measures F1 degradation on held-out Validation when shuffling each raw input</p>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={features.permutation_importance} layout="vertical" margin={{ left: 20, right: 15 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                  <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                  <YAxis type="category" dataKey="raw_feature" width={120} tick={{ fill: '#cbd5e1', fontSize: 10 }} stroke="#334155" />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                  <Bar dataKey="importance_mean" name="Mean F1 Drop" fill="#fbbf24" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="vault-card p-5 space-y-3">
            <h3 className="text-sm font-semibold text-white">Group-Safe Forward vs Backward Selection (12 of 25)</h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-[11px]">
              <div className="p-3 rounded-lg bg-slate-900/70 border border-slate-800">
                <div className="font-semibold text-cyan-300 mb-1.5">
                  Forward Selection ({features.forward_selection.runtime_sec}s)
                </div>
                <ul className="space-y-1 text-slate-300">
                  {features.forward_selection.selected_features.map((f) => (
                    <li key={f} className="flex items-center gap-1 truncate">
                      <Check className="w-3 h-3 text-emerald-400 shrink-0" />
                      <span className="truncate">{f}</span>
                    </li>
                  ))}
                </ul>
              </div>
              <div className="p-3 rounded-lg bg-slate-900/70 border border-slate-800">
                <div className="font-semibold text-violet-300 mb-1.5">
                  Backward Selection ({features.backward_selection.runtime_sec}s)
                </div>
                <ul className="space-y-1 text-slate-300">
                  {features.backward_selection.selected_features.map((f) => (
                    <li key={f} className="flex items-center gap-1 truncate">
                      <Check className="w-3 h-3 text-violet-400 shrink-0" />
                      <span className="truncate">{f}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* PCA Explained Variance + 2D Projection */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="vault-card p-5">
          <h3 className="text-sm font-semibold text-white">PCA Cumulative Explained Variance</h3>
          <p className="text-xs text-slate-400 mb-3">
            90% variance at {pca.components_90_var} components · 95% variance at {pca.components_95_var} components
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={pca.variance_curve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="components" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                <YAxis domain={[0, 1]} tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Line type="monotone" dataKey="cumulative_variance" name="Cumulative Variance" stroke="#22d3ee" strokeWidth={2.5} dot={false} />
                <Bar dataKey="individual_variance" name="Component Variance" fill="#a78bfa" />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="vault-card p-5">
          <h3 className="text-sm font-semibold text-white">PCA 2D Validation Projection (By Damage Outcome)</h3>
          <p className="text-xs text-slate-400 mb-3">
            First two principal components on standardized validation records (sample n={pca.projection_2d.length})
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ bottom: 15 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" dataKey="pc1" name="PC1" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                <YAxis type="number" dataKey="pc2" name="PC2" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Scatter name="Zero Property Damage" data={pcaZero} fill="#64748b" fillOpacity={0.45} />
                <Scatter name="Positive Property Damage" data={pcaPositive} fill="#22d3ee" fillOpacity={0.7} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Performance With vs Without PCA */}
      <section className="vault-card p-5">
        <h3 className="text-base font-semibold text-white mb-1">Performance With vs Without PCA (95% Variance Compression)</h3>
        <p className="text-xs text-slate-400 mb-4">
          Compares original {pca.original_dimensions}-dimensional features against {pca.components_95_var}-component PCA projection on Validation F1-Score.
        </p>
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-center">
          <div className="lg:col-span-6 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={pca.with_vs_without_pca}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="model" tick={{ fill: '#cbd5e1', fontSize: 10 }} stroke="#334155" />
                <YAxis domain={[0, 1]} tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="original_f1" name={`Original (${pca.original_dimensions}d) F1`} fill="#22d3ee" radius={[3, 3, 0, 0]} />
                <Bar dataKey="pca_f1" name={`With PCA (${pca.components_95_var}d) F1`} fill="#a78bfa" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="lg:col-span-6 overflow-x-auto">
            <table className="w-full text-xs text-left font-mono">
              <thead className="text-slate-400 border-b border-slate-800 font-sans">
                <tr>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-2 text-right">Orig F1</th>
                  <th className="py-2 pr-2 text-right">PCA F1</th>
                  <th className="py-2 pr-2 text-right">Orig AUC</th>
                  <th className="py-2 pr-2 text-right">PCA AUC</th>
                  <th className="py-2 text-right">Time (s)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {pca.with_vs_without_pca.map((r) => (
                  <tr key={r.model}>
                    <td className="py-2 pr-3 font-sans text-slate-200">{r.model}</td>
                    <td className="py-2 pr-2 text-right text-cyan-300">{formatMetric(r.original_f1)}</td>
                    <td className="py-2 pr-2 text-right text-violet-300">{formatMetric(r.pca_f1)}</td>
                    <td className="py-2 pr-2 text-right">{formatMetric(r.original_roc_auc)}</td>
                    <td className="py-2 pr-2 text-right">{formatMetric(r.pca_roc_auc)}</td>
                    <td className="py-2 text-right text-slate-400">{r.original_time_sec} / {r.pca_time_sec}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
