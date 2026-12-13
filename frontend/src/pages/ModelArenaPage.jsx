import React, { useMemo, useState } from 'react';
import { Download, Trophy } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  Legend,
  Line,
  LineChart,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import { MODEL_PALETTE, formatMetric, formatNumber, formatUsd } from '../utils/formatters';

const TABS = [
  { id: 'metrics', label: 'Metrics' },
  { id: 'radar', label: 'Radar' },
  { id: 'cv', label: 'CV Scores' },
  { id: 'roc', label: 'ROC Curves' },
  { id: 'confusion', label: 'Confusion Matrices' },
  { id: 'leaderboard', label: 'Leaderboard' },
  { id: 'regression', label: 'Regression' },
  { id: 'guide', label: 'Guide' },
];

const METRIC_OPTIONS = [
  { key: 'f1_score', label: 'F1-Score' },
  { key: 'roc_auc', label: 'ROC-AUC' },
  { key: 'balanced_accuracy', label: 'Balanced Acc' },
  { key: 'accuracy', label: 'Accuracy' },
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
];

export default function ModelArenaPage({ classification, regression, forcedTab }) {
  const [subTab, setSubTab] = useState(forcedTab || 'metrics');
  const [leaderboardSub, setLeaderboardSub] = useState('table');
  const [metricKey, setMetricKey] = useState('f1_score');

  React.useEffect(() => {
    if (forcedTab) {
      setSubTab(forcedTab);
    }
  }, [forcedTab]);
  const [radarSlugs, setRadarSlugs] = useState([
    'bagging',
    'decision_tree',
    'random_forest',
    'gradient_boosting',
    'logistic_regression',
  ]);
  const [rocSlugs, setRocSlugs] = useState([
    'bagging',
    'gradient_boosting',
    'random_forest',
    'mlp_classifier',
    'logistic_regression',
    'majority_baseline',
  ]);
  const [selectedCmSlug, setSelectedCmSlug] = useState(
    classification?.champion?.slug || 'bagging'
  );
  const [sortCol, setSortCol] = useState('f1_score');
  const [sortAsc, setSortAsc] = useState(false);
  const [selectedRegSlug, setSelectedRegSlug] = useState(
    regression?.champion?.slug || 'poly_deg2'
  );

  const models = classification?.models || [];
  const regModels = regression?.models || [];

  const metricBarData = useMemo(() => {
    return [...models]
      .map((m, idx) => ({
        slug: m.slug,
        name: m.is_champion ? `★ ${m.name}` : m.is_subset ? `${m.name} (8k)` : m.name,
        is_champion: m.is_champion,
        value: m.validation_metrics[metricKey] ?? 0,
        color: MODEL_PALETTE[idx % MODEL_PALETTE.length],
      }))
      .sort((a, b) => b.value - a.value);
  }, [models, metricKey]);

  const radarData = useMemo(() => {
    const dims = [
      { key: 'accuracy', label: 'Accuracy' },
      { key: 'balanced_accuracy', label: 'Balanced Acc' },
      { key: 'precision', label: 'Precision' },
      { key: 'recall', label: 'Recall' },
      { key: 'f1_score', label: 'F1-Score' },
      { key: 'roc_auc', label: 'ROC-AUC' },
    ];
    return dims.map((d) => {
      const row = { metric: d.label };
      radarSlugs.forEach((slug) => {
        const m = models.find((x) => x.slug === slug);
        if (m) row[slug] = m.validation_metrics[d.key] ?? 0;
      });
      return row;
    });
  }, [models, radarSlugs]);

  const sortedLeaderboard = useMemo(() => {
    return [...models].sort((a, b) => {
      let va, vb;
      if (sortCol === 'cv_f1') {
        va = a.cv.mean_f1;
        vb = b.cv.mean_f1;
      } else if (sortCol === 'train_time_sec') {
        va = a.train_time_sec;
        vb = b.train_time_sec;
      } else if (sortCol === 'test_f1') {
        va = a.test_metrics.f1_score;
        vb = b.test_metrics.f1_score;
      } else {
        va = a.validation_metrics[sortCol] ?? -1;
        vb = b.validation_metrics[sortCol] ?? -1;
      }
      return sortAsc ? va - vb : vb - va;
    });
  }, [models, sortCol, sortAsc]);

  const toggleSlug = (list, setter, slug, maxCount = 6) => {
    if (list.includes(slug)) {
      if (list.length > 1) setter(list.filter((s) => s !== slug));
    } else if (list.length < maxCount) {
      setter([...list, slug]);
    }
  };

  if (!classification || !regression) {
    return <div className="vault-card p-8 text-center text-slate-400">Loading Model Arena...</div>;
  }

  const cmModel = models.find((m) => m.slug === selectedCmSlug) || models[0];
  const regModel = regModels.find((r) => r.slug === selectedRegSlug) || regModels[0];

  const handleSort = (col) => {
    if (sortCol === col) setSortAsc(!sortAsc);
    else {
      setSortCol(col);
      setSortAsc(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Contextual sub-bar when inside Leaderboard (Table / ROC Curves / Confusion Matrix) + CSV Exports */}
      {subTab === 'leaderboard' && (
        <div className="bg-[#111827] border border-slate-800/90 rounded-xl p-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'table', label: 'Classification Leaderboard' },
              { id: 'roc', label: 'ROC Curves' },
              { id: 'confusion', label: 'Confusion Matrices' },
            ].map((t) => (
              <button
                key={t.id}
                onClick={() => setLeaderboardSub(t.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                  leaderboardSub === t.id
                    ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-400/70'
                    : 'bg-[#0b101b] text-slate-300 hover:text-white border border-slate-800'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <a
              href={api.exportUrl('classification_leaderboard.csv')}
              className="px-3 py-1.5 rounded-lg text-xs bg-[#0b101b] border border-slate-700 text-cyan-300 hover:border-cyan-500/60 flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5" />
              Clf CSV
            </a>
            <a
              href={api.exportUrl('regression_leaderboard.csv')}
              className="px-3 py-1.5 rounded-lg text-xs bg-[#0b101b] border border-slate-700 text-amber-300 hover:border-amber-500/60 flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5" />
              Reg CSV
            </a>
          </div>
        </div>
      )}

      {/* TAB 1: METRICS */}
      {subTab === 'metrics' && (
        <div className="vault-card p-5">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div>
              <h2 className="text-base font-semibold text-white">Classification Metric Comparison</h2>
              <p className="text-xs text-slate-400">Validation partition ({formatNumber(classification.selection_protocol.val_samples)} events)</p>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {METRIC_OPTIONS.map((opt) => (
                <button
                  key={opt.key}
                  onClick={() => setMetricKey(opt.key)}
                  className={`px-2.5 py-1 rounded text-xs ${
                    metricKey === opt.key
                      ? 'bg-cyan-500 text-slate-950 font-semibold'
                      : 'bg-slate-900 text-slate-300 border border-slate-700'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
          <div className="h-[520px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={metricBarData} layout="vertical" margin={{ right: 55, left: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                <XAxis type="number" domain={[0, 1.05]} tick={{ fill: '#94a3b8', fontSize: 11 }} stroke="#334155" />
                <YAxis type="category" dataKey="name" width={210} tick={{ fill: '#cbd5e1', fontSize: 11 }} stroke="#334155" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '12px' }} />
                <Bar dataKey="value" radius={[0, 5, 5, 0]} barSize={20}>
                  {metricBarData.map((entry) => (
                    <Cell key={entry.slug} fill={entry.is_champion ? '#22d3ee' : entry.color} />
                  ))}
                  <LabelList dataKey="value" position="right" formatter={(v) => Number(v).toFixed(4)} style={{ fill: '#e2e8f0', fontSize: 11 }} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* TAB 2: RADAR */}
      {subTab === 'radar' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-4 vault-card p-4 space-y-2">
            <h3 className="text-sm font-semibold text-white">Select Models (up to 6)</h3>
            <p className="text-xs text-slate-400 mb-2">Compare multi-metric trade-offs simultaneously.</p>
            <div className="space-y-1 max-h-[420px] overflow-y-auto pr-1">
              {models.map((m, idx) => {
                const active = radarSlugs.includes(m.slug);
                return (
                  <button
                    key={m.slug}
                    onClick={() => toggleSlug(radarSlugs, setRadarSlugs, m.slug, 6)}
                    className={`w-full text-left px-3 py-2 rounded-lg text-xs flex items-center justify-between border transition ${
                      active
                        ? 'bg-slate-800/80 border-cyan-500/50 text-white'
                        : 'bg-slate-900/50 border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <span>{m.name}</span>
                    <span
                      className="w-2.5 h-2.5 rounded-full"
                      style={{ backgroundColor: active ? MODEL_PALETTE[idx % MODEL_PALETTE.length] : '#334155' }}
                    />
                  </button>
                );
              })}
            </div>
          </div>

          <div className="lg:col-span-8 vault-card p-5">
            <h3 className="text-base font-semibold text-white mb-2">Normalized Classification Radar</h3>
            <div className="h-[440px]">
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart data={radarData}>
                  <PolarGrid stroke="#334155" />
                  <PolarAngleAxis dataKey="metric" tick={{ fill: '#cbd5e1', fontSize: 12 }} />
                  <PolarRadiusAxis domain={[0, 1]} tick={{ fill: '#94a3b8', fontSize: 10 }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '12px' }} />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  {radarSlugs.map((slug, idx) => {
                    const m = models.find((x) => x.slug === slug);
                    const color = MODEL_PALETTE[idx % MODEL_PALETTE.length];
                    return (
                      <Radar
                        key={slug}
                        name={m?.name || slug}
                        dataKey={slug}
                        stroke={color}
                        fill={color}
                        fillOpacity={0.14}
                      />
                    );
                  })}
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: CV SCORES */}
      {subTab === 'cv' && (
        <div className="space-y-5">
          <div className="vault-card p-5">
            <h3 className="text-base font-semibold text-white">5-Fold GroupKFold (EPISODE_ID) Cross-Validation</h3>
            <p className="text-xs text-slate-400 mt-1 mb-4">
              Every fold keeps entire weather episodes together, ensuring zero episode leakage during development validation.
            </p>
            <div className="h-80">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={models.map((m) => ({
                    name: m.name,
                    mean_f1: m.cv.mean_f1,
                    mean_roc_auc: m.cv.mean_roc_auc,
                    mean_accuracy: m.cv.mean_accuracy,
                  }))}
                  margin={{ bottom: 60 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" angle={-32} textAnchor="end" interval={0} height={80} tick={{ fill: '#cbd5e1', fontSize: 10 }} stroke="#334155" />
                  <YAxis domain={[0, 1]} tick={{ fill: '#94a3b8', fontSize: 11 }} stroke="#334155" />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Bar dataKey="mean_f1" name="CV Mean F1" fill="#22d3ee" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="mean_roc_auc" name="CV Mean ROC-AUC" fill="#a78bfa" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="vault-card p-5 overflow-x-auto">
            <h4 className="text-sm font-semibold text-white mb-3">Fold-by-Fold F1 Scores</h4>
            <table className="w-full text-xs text-left">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-2 text-right">Fold 1</th>
                  <th className="py-2 pr-2 text-right">Fold 2</th>
                  <th className="py-2 pr-2 text-right">Fold 3</th>
                  <th className="py-2 pr-2 text-right">Fold 4</th>
                  <th className="py-2 pr-2 text-right">Fold 5</th>
                  <th className="py-2 text-right text-cyan-300">Mean ± Std</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono">
                {models.map((m) => (
                  <tr key={m.slug} className={m.is_champion ? 'bg-cyan-500/10' : ''}>
                    <td className="py-2 pr-3 font-sans text-slate-200">{m.name}</td>
                    {m.cv.fold_f1_scores.map((f, i) => (
                      <td key={i} className="py-2 pr-2 text-right text-slate-300">{f.toFixed(4)}</td>
                    ))}
                    <td className="py-2 text-right text-cyan-300 font-semibold">
                      {m.cv.mean_f1.toFixed(4)} ± {m.cv.std_f1.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* TAB 4: ROC CURVES (inside Leaderboard sub-toggle) */}
      {(subTab === 'roc' || (subTab === 'leaderboard' && leaderboardSub === 'roc')) && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-4 vault-card p-4 space-y-2">
            <h3 className="text-sm font-semibold text-white">Toggle ROC Curves (up to 7)</h3>
            <div className="space-y-1 max-h-[420px] overflow-y-auto pr-1">
              {models.map((m, idx) => {
                const active = rocSlugs.includes(m.slug);
                return (
                  <button
                    key={m.slug}
                    onClick={() => toggleSlug(rocSlugs, setRocSlugs, m.slug, 7)}
                    className={`w-full text-left px-3 py-2 rounded-lg text-xs flex items-center justify-between border ${
                      active
                        ? 'bg-slate-800/80 border-cyan-500/50 text-white'
                        : 'bg-slate-900/50 border-slate-800 text-slate-400'
                    }`}
                  >
                    <span className="truncate pr-2">{m.name}</span>
                    <span className="font-mono text-cyan-300 shrink-0">
                      AUC {formatMetric(m.validation_metrics.roc_auc, 3)}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="lg:col-span-8 vault-card p-5">
            <h3 className="text-base font-semibold text-white mb-1">Receiver Operating Characteristic (ROC) Curves</h3>
            <p className="text-xs text-slate-400 mb-3">Computed on validation probabilities or decision-function margins</p>
            <div className="h-[420px]">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart margin={{ top: 10, right: 20, left: 5, bottom: 15 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    type="number"
                    dataKey="fpr"
                    domain={[0, 1]}
                    label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -8, fill: '#94a3b8', fontSize: 11 }}
                    tick={{ fill: '#94a3b8', fontSize: 11 }}
                    stroke="#334155"
                  />
                  <YAxis
                    type="number"
                    dataKey="tpr"
                    domain={[0, 1]}
                    label={{ value: 'True Positive Rate', angle: -90, position: 'insideLeft', fill: '#94a3b8', fontSize: 11 }}
                    tick={{ fill: '#94a3b8', fontSize: 11 }}
                    stroke="#334155"
                  />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  {rocSlugs.map((slug, idx) => {
                    const m = models.find((x) => x.slug === slug);
                    if (!m) return null;
                    return (
                      <Line
                        key={slug}
                        data={m.roc_curve}
                        type="monotone"
                        dataKey="tpr"
                        name={`${m.name} (AUC=${formatMetric(m.validation_metrics.roc_auc, 3)})`}
                        stroke={MODEL_PALETTE[idx % MODEL_PALETTE.length]}
                        strokeWidth={m.is_champion ? 3 : 2}
                        dot={false}
                      />
                    );
                  })}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* TAB 5: CONFUSION MATRICES (inside Leaderboard sub-toggle) */}
      {(subTab === 'confusion' || (subTab === 'leaderboard' && leaderboardSub === 'confusion')) && cmModel && (
        <div className="vault-card p-5 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-semibold text-white">Interactive Confusion Matrix Inspector</h3>
              <p className="text-xs text-slate-400">Side-by-side Validation and Held-Out Test confusion matrices</p>
            </div>
            <select
              value={cmModel.slug}
              onChange={(e) => setSelectedCmSlug(e.target.value)}
              className="rounded-lg bg-slate-900 border border-slate-700 px-3 py-2 text-xs text-white"
            >
              {models.map((m) => (
                <option key={m.slug} value={m.slug}>
                  {m.is_champion ? `★ ${m.name}` : m.name}
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {[
              { title: 'Validation Partition', cm: cmModel.validation_metrics.confusion_matrix, metrics: cmModel.validation_metrics },
              { title: 'Held-Out Test Partition', cm: cmModel.test_metrics.confusion_matrix, metrics: cmModel.test_metrics },
            ].map((panel) => (
              <div key={panel.title} className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-4">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-semibold text-white">{panel.title}</span>
                  <span className="text-xs font-mono text-cyan-300">
                    F1={formatMetric(panel.metrics.f1_score, 4)} · Acc={formatMetric(panel.metrics.accuracy, 4)}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-3 text-center">
                  <div className="p-4 rounded-lg bg-emerald-500/15 border border-emerald-500/30">
                    <div className="text-[11px] text-emerald-300 uppercase">True Negative (TN)</div>
                    <div className="text-2xl font-bold text-white font-mono mt-1">{formatNumber(panel.cm.tn)}</div>
                    <div className="text-[10px] text-slate-400">Actual $0 · Pred $0</div>
                  </div>
                  <div className="p-4 rounded-lg bg-amber-500/10 border border-amber-500/30">
                    <div className="text-[11px] text-amber-300 uppercase">False Positive (FP)</div>
                    <div className="text-2xl font-bold text-white font-mono mt-1">{formatNumber(panel.cm.fp)}</div>
                    <div className="text-[10px] text-slate-400">Actual $0 · Pred Damage</div>
                  </div>
                  <div className="p-4 rounded-lg bg-red-500/10 border border-red-500/30">
                    <div className="text-[11px] text-red-300 uppercase">False Negative (FN)</div>
                    <div className="text-2xl font-bold text-white font-mono mt-1">{formatNumber(panel.cm.fn)}</div>
                    <div className="text-[10px] text-slate-400">Actual Damage · Pred $0</div>
                  </div>
                  <div className="p-4 rounded-lg bg-cyan-500/15 border border-cyan-500/30">
                    <div className="text-[11px] text-cyan-300 uppercase">True Positive (TP)</div>
                    <div className="text-2xl font-bold text-white font-mono mt-1">{formatNumber(panel.cm.tp)}</div>
                    <div className="text-[10px] text-slate-400">Actual Damage · Pred Damage</div>
                  </div>
                </div>
              </div>
            ))}
          </div>
          <p className="text-xs text-slate-400">{cmModel.notes}</p>
        </div>
      )}

      {/* TAB 6: LEADERBOARD */}
      {subTab === 'leaderboard' && leaderboardSub === 'table' && (
        <div className="vault-card p-5 overflow-x-auto">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h3 className="text-base font-semibold text-white">Sortable Classification Leaderboard</h3>
              <p className="text-xs text-slate-400">Click column headers to sort. Champion selected strictly on Validation F1.</p>
            </div>
          </div>
          <table className="w-full text-xs text-left">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 pr-3">Train N</th>
                <th className="py-2 pr-2 cursor-pointer hover:text-cyan-300 text-right" onClick={() => handleSort('accuracy')}>Val Acc</th>
                <th className="py-2 pr-2 cursor-pointer hover:text-cyan-300 text-right" onClick={() => handleSort('balanced_accuracy')}>Val Bal Acc</th>
                <th className="py-2 pr-2 cursor-pointer hover:text-cyan-300 text-right" onClick={() => handleSort('precision')}>Val Prec</th>
                <th className="py-2 pr-2 cursor-pointer hover:text-cyan-300 text-right" onClick={() => handleSort('recall')}>Val Rec</th>
                <th className="py-2 pr-2 cursor-pointer hover:text-cyan-300 text-right" onClick={() => handleSort('f1_score')}>Val F1 ▾</th>
                <th className="py-2 pr-2 cursor-pointer hover:text-cyan-300 text-right" onClick={() => handleSort('roc_auc')}>Val AUC</th>
                <th className="py-2 pr-2 cursor-pointer hover:text-cyan-300 text-right" onClick={() => handleSort('cv_f1')}>CV F1</th>
                <th className="py-2 pr-2 cursor-pointer hover:text-cyan-300 text-right" onClick={() => handleSort('test_f1')}>Test F1</th>
                <th className="py-2 cursor-pointer hover:text-cyan-300 text-right" onClick={() => handleSort('train_time_sec')}>Time (s)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono">
              {sortedLeaderboard.map((m) => (
                <tr key={m.slug} className={m.is_champion ? 'bg-cyan-500/10' : 'hover:bg-slate-900/40'}>
                  <td className="py-2.5 pr-3 font-sans font-medium text-slate-200 flex items-center gap-1.5">
                    {m.is_champion && <Trophy className="w-3.5 h-3.5 text-amber-400 shrink-0" />}
                    <span>{m.name}</span>
                    {m.is_subset && <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-400">subset</span>}
                  </td>
                  <td className="py-2.5 pr-3 text-slate-400">{formatNumber(m.train_sample_count)}</td>
                  <td className="py-2.5 pr-2 text-right">{formatMetric(m.validation_metrics.accuracy)}</td>
                  <td className="py-2.5 pr-2 text-right">{formatMetric(m.validation_metrics.balanced_accuracy)}</td>
                  <td className="py-2.5 pr-2 text-right">{formatMetric(m.validation_metrics.precision)}</td>
                  <td className="py-2.5 pr-2 text-right">{formatMetric(m.validation_metrics.recall)}</td>
                  <td className="py-2.5 pr-2 text-right text-cyan-300 font-semibold">{formatMetric(m.validation_metrics.f1_score)}</td>
                  <td className="py-2.5 pr-2 text-right">{formatMetric(m.validation_metrics.roc_auc)}</td>
                  <td className="py-2.5 pr-2 text-right text-violet-300">{formatMetric(m.cv.mean_f1)}</td>
                  <td className="py-2.5 pr-2 text-right text-emerald-300">{formatMetric(m.test_metrics.f1_score)}</td>
                  <td className="py-2.5 text-right text-slate-400">{m.train_time_sec.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* TAB 7: REGRESSION */}
      {subTab === 'regression' && (
        <div className="space-y-5">
          <div className="vault-card p-4 border-amber-500/30 bg-amber-500/5 text-xs text-amber-100">
            <strong>Conditional Positive-Loss Estimation:</strong> {regression.selection_protocol.conditioning_note}{' '}
            {regression.selection_protocol.tail_caveat}
          </div>

          <div className="vault-card p-5 overflow-x-auto">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
              <h3 className="text-base font-semibold text-white">Regression Leaderboard (12 Models)</h3>
              <select
                value={regModel.slug}
                onChange={(e) => setSelectedRegSlug(e.target.value)}
                className="rounded-lg bg-slate-900 border border-slate-700 px-3 py-1.5 text-xs text-white"
              >
                {regModels.map((r) => (
                  <option key={r.slug} value={r.slug}>
                    Diagnostics: {r.is_champion ? `★ ${r.name}` : r.name}
                  </option>
                ))}
              </select>
            </div>
            <table className="w-full text-xs text-left">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-2 text-right">Val MAE (USD)</th>
                  <th className="py-2 pr-2 text-right">Val RMSE (USD)</th>
                  <th className="py-2 pr-2 text-right">Val R²</th>
                  <th className="py-2 pr-2 text-right">Val Log-R²</th>
                  <th className="py-2 pr-2 text-right">Test MAE (USD)</th>
                  <th className="py-2 text-right">Time (s)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono">
                {regModels.map((r) => (
                  <tr key={r.slug} className={r.is_champion ? 'bg-amber-500/10' : ''}>
                    <td className="py-2 pr-3 font-sans text-slate-200">
                      {r.is_champion ? `★ ${r.name}` : r.name}
                      {r.is_subset && <span className="ml-1.5 text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-400">5k</span>}
                    </td>
                    <td className="py-2 pr-2 text-right text-amber-300">{formatUsd(r.validation_metrics.mae)}</td>
                    <td className="py-2 pr-2 text-right">{formatUsd(r.validation_metrics.rmse)}</td>
                    <td className="py-2 pr-2 text-right">{formatMetric(r.validation_metrics.r2, 4)}</td>
                    <td className="py-2 pr-2 text-right text-cyan-300">{formatMetric(r.validation_metrics.log_r2, 4)}</td>
                    <td className="py-2 pr-2 text-right">{formatUsd(r.test_metrics.mae)}</td>
                    <td className="py-2 text-right text-slate-400">{r.train_time_sec.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="vault-card p-5">
              <h4 className="text-sm font-semibold text-white mb-1">Actual vs Predicted (log1p USD) — {regModel.name}</h4>
              <p className="text-xs text-slate-400 mb-3">Validation scatter sample (n={regModel.diagnostics.scatter_points.length})</p>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ bottom: 15 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis type="number" dataKey="log_actual" name="log1p(Actual USD)" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                    <YAxis type="number" dataKey="log_predicted" name="log1p(Predicted USD)" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }}
                      formatter={(v, n) => [Number(v).toFixed(2), n]}
                    />
                    <Scatter data={regModel.diagnostics.scatter_points} fill="#22d3ee" fillOpacity={0.65} />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="vault-card p-5">
              <h4 className="text-sm font-semibold text-white mb-1">Residual Plot (log1p Residuals) — {regModel.name}</h4>
              <p className="text-xs text-slate-400 mb-3">Residual = log1p(Actual) - log1p(Predicted) vs Predicted</p>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ bottom: 15 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis type="number" dataKey="log_predicted" name="log1p(Predicted)" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                    <YAxis type="number" dataKey="log_residual" name="log1p Residual" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                    <Scatter data={regModel.diagnostics.scatter_points} fill="#fbbf24" fillOpacity={0.65} />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="vault-card p-5">
              <h4 className="text-sm font-semibold text-white mb-1">Residual Distribution (log1p Scale)</h4>
              <div className="h-64 mt-3">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={regModel.diagnostics.residual_histogram}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="bin_center" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                    <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                    <Bar dataKey="count" name="Events" fill="#a78bfa" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="vault-card p-5">
              <h4 className="text-sm font-semibold text-white mb-1">Actual vs Estimated Damage Distribution</h4>
              <div className="h-64 mt-3">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={regModel.diagnostics.distribution_comparison}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="bucket" tick={{ fill: '#94a3b8', fontSize: 9 }} stroke="#334155" />
                    <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                    <Legend wrapperStyle={{ fontSize: '11px' }} />
                    <Bar dataKey="actual_count" name="Actual Reported" fill="#22d3ee" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="predicted_count" name="Model Estimated" fill="#fbbf24" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* TAB 8: GUIDE */}
      {subTab === 'guide' && (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {[
            { title: 'Accuracy', text: 'Fraction of all events classified correctly. Can look artificially high when one class dominates (74% zero-damage events).' },
            { title: 'Balanced Accuracy', text: 'Average of positive-class recall and negative-class specificity. Prevents majority-class models from scoring high by guessing zero.' },
            { title: 'Precision', text: 'Out of all events predicted to cause property damage, the share that actually caused damage.' },
            { title: 'Recall', text: 'Out of all events that truly caused property damage, the share successfully caught by the model.' },
            { title: 'F1-Score', text: 'Harmonic mean of Precision and Recall. Chosen as the primary classification champion criterion because it balances false alarms and missed storms.' },
            { title: 'ROC-AUC', text: 'Probability that a randomly chosen damaging storm receives a higher score than a non-damaging storm across all thresholds.' },
            { title: 'MAE (USD)', text: 'Mean Absolute Error in dollars between estimated and reported damage. Chosen as the regression champion criterion because it is less distorted by single $1B outliers than RMSE.' },
            { title: 'RMSE (USD)', text: 'Root Mean Squared Error in dollars. Penalizes large tail errors quadratically, which reflects extreme hurricane/flood damage spikes.' },
            { title: 'R² & Log-R²', text: 'Proportion of variance explained. Raw USD R² is near zero due to $10–$1B heavy tails; Log-R² evaluates order-of-magnitude accuracy on log1p(USD).' },
          ].map((item) => (
            <div key={item.title} className="vault-card p-4">
              <h4 className="text-sm font-semibold text-cyan-300">{item.title}</h4>
              <p className="text-xs text-slate-300 mt-1.5 leading-relaxed">{item.text}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
