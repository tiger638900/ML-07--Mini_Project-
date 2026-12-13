import React, { useMemo, useState } from 'react';
import { AlertCircle, Download, Layers } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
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
import { CLUSTER_COLORS, DARK_TOOLTIP_STYLE, formatMetric, formatNumber } from '../utils/formatters';

function ClusterScatterTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const pt = payload[0]?.payload;
  if (!pt) return null;
  return (
    <div className="bg-[#0b101b] border border-slate-700 rounded-lg px-3 py-2 text-xs shadow-xl text-slate-100 space-y-0.5">
      <div className="font-semibold text-cyan-300">
        {pt.cluster === -1 ? 'Noise / Outlier (-1)' : `Cluster ${pt.cluster}`}
      </div>
      <div className="text-slate-200">{pt.event_type}</div>
      <div className="text-slate-400 text-[11px]">
        {pt.state} · {pt.month}
      </div>
      <div className="font-mono text-[11px] text-slate-300 pt-0.5">
        PC1: {Number(pt.pc1).toFixed(3)} · PC2: {Number(pt.pc2).toFixed(3)}
      </div>
    </div>
  );
}

function WardDendrogramSvg({ dendrogram }) {
  if (!dendrogram?.icoord?.length) return null;
  const maxX = Math.max(...dendrogram.icoord.flat(), 10);
  const maxY = Math.max(...dendrogram.dcoord.flat(), 1);
  const width = 920;
  const height = 260;
  const padX = 24;
  const padY = 20;

  const mapX = (x) => padX + (x / maxX) * (width - 2 * padX);
  const mapY = (y) => height - padY - (y / maxY) * (height - 2 * padY);

  return (
    <div className="overflow-x-auto">
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full min-w-[640px] h-64 bg-slate-950/60 rounded-lg border border-slate-800">
        {dendrogram.icoord.map((xs, idx) => {
          const ys = dendrogram.dcoord[idx];
          const points = xs.map((x, j) => `${mapX(x).toFixed(1)},${mapY(ys[j]).toFixed(1)}`).join(' ');
          return (
            <polyline
              key={idx}
              fill="none"
              stroke="#22d3ee"
              strokeWidth="1.5"
              strokeOpacity="0.85"
              points={points}
            />
          );
        })}
        <text x={padX} y={14} fill="#94a3b8" fontSize="10">
          Ward Linkage Distance (max={maxY.toFixed(1)}) across {dendrogram.sample_count} sampled storm events
        </text>
      </svg>
    </div>
  );
}

export default function ClusterExplorerPage({ clustering }) {
  const [methodKey, setMethodKey] = useState('kmeans');

  const activeMethod = clustering?.methods?.[methodKey];

  const groupedPoints = useMemo(() => {
    if (!activeMethod?.pca_points) return [];
    const groups = new Map();
    for (const p of activeMethod.pca_points) {
      if (!groups.has(p.cluster)) groups.set(p.cluster, []);
      groups.get(p.cluster).push(p);
    }
    return Array.from(groups.entries()).sort((a, b) => a[0] - b[0]);
  }, [activeMethod]);

  if (!clustering) {
    return <div className="vault-card p-8 text-center text-slate-400">Loading Cluster Explorer...</div>;
  }

  const methodKeys = ['kmeans', 'dbscan', 'spectral', 'ward', 'complete'];

  return (
    <div className="space-y-6">
      {/* Disclaimer & Method Selector */}
      <section className="vault-card p-4 border-violet-500/30 bg-violet-500/5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="flex items-start gap-2.5 text-xs text-violet-100">
          <AlertCircle className="w-4 h-4 text-violet-300 shrink-0 mt-0.5" />
          <span>{clustering.disclaimer}</span>
        </div>
        <a
          href={api.exportUrl('clustering_summary.csv')}
          className="px-3 py-1.5 rounded-lg text-xs bg-slate-900 border border-slate-700 text-violet-300 hover:border-violet-400 flex items-center gap-1.5 self-start shrink-0"
        >
          <Download className="w-3.5 h-3.5" />
          Export CSV
        </a>
      </section>

      <section className="vault-card p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-2">
          {methodKeys.map((key) => {
            const m = clustering.methods[key];
            if (!m) return null;
            return (
              <button
                key={key}
                onClick={() => setMethodKey(key)}
                className={`px-3.5 py-2 rounded-lg text-xs font-medium transition ${
                  methodKey === key
                    ? 'bg-violet-500 text-slate-950 font-semibold shadow-sm shadow-violet-500/40'
                    : 'bg-slate-900 text-slate-300 border border-slate-800 hover:border-violet-400/50'
                }`}
              >
                {m.name}
              </button>
            );
          })}
        </div>
        {activeMethod && (
          <div className="flex flex-wrap items-center gap-4 text-xs font-mono">
            <span className="text-slate-300">Samples: <strong className="text-white">{formatNumber(activeMethod.sample_count)}</strong></span>
            <span className="text-slate-300">Clusters: <strong className="text-cyan-300">{activeMethod.n_clusters}</strong></span>
            <span className="text-slate-300">Silhouette: <strong className="text-violet-300">{formatMetric(activeMethod.silhouette_score, 4)}</strong></span>
            {activeMethod.key === 'dbscan' && (
              <span className="text-amber-300">Noise (-1): <strong>{formatNumber(activeMethod.noise_count)}</strong></span>
            )}
          </div>
        )}
      </section>

      {activeMethod && (
        <>
          {/* PCA 2D Cluster Scatter + Cluster Size Distribution */}
          <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-7 vault-card p-5">
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <Layers className="w-4 h-4 text-violet-400" />
                PCA 2D Cluster Projection — {activeMethod.name}
              </h3>
              <p className="text-xs text-slate-400 mt-1 mb-3">
                {activeMethod.notes} (2D PCA explains {(clustering.pca_2d_explained_variance * 100).toFixed(1)}% variance across target-free features).
              </p>
              <div className="h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ bottom: 15 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis type="number" dataKey="pc1" name="PC1" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                    <YAxis type="number" dataKey="pc2" name="PC2" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                    <Tooltip
                      cursor={{ strokeDasharray: '3 3', stroke: '#475569' }}
                      content={<ClusterScatterTooltip />}
                    />
                    <Legend wrapperStyle={{ fontSize: '11px' }} />
                    {groupedPoints.slice(0, 10).map(([clusterId, pts], idx) => (
                      <Scatter
                        key={clusterId}
                        name={clusterId === -1 ? 'Noise (-1)' : `Cluster ${clusterId}`}
                        data={pts}
                        fill={clusterId === -1 ? '#64748b' : CLUSTER_COLORS[idx % CLUSTER_COLORS.length]}
                        fillOpacity={clusterId === -1 ? 0.35 : 0.7}
                      />
                    ))}
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="lg:col-span-5 vault-card p-5">
              <h3 className="text-sm font-semibold text-white">Cluster-Size Distribution</h3>
              <p className="text-xs text-slate-400 mt-1 mb-3">Event counts per discovered group</p>
              <div className="h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={activeMethod.cluster_sizes}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="label" tick={{ fill: '#cbd5e1', fontSize: 10 }} stroke="#334155" />
                    <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                    <Tooltip {...DARK_TOOLTIP_STYLE} />
                    <Bar dataKey="count" name="Events" radius={[4, 4, 0, 0]}>
                      {activeMethod.cluster_sizes.map((entry, idx) => (
                        <Cell
                          key={entry.cluster}
                          fill={entry.cluster === -1 ? '#64748b' : CLUSTER_COLORS[idx % CLUSTER_COLORS.length]}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          {/* Cluster Profiles Table */}
          <section className="vault-card p-5 overflow-x-auto">
            <h3 className="text-sm font-semibold text-white mb-3">Discovered Cluster Profiles — {activeMethod.name}</h3>
            <table className="w-full text-xs text-left">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-3">Cluster</th>
                  <th className="py-2 pr-3 text-right">Count</th>
                  <th className="py-2 pr-3">Dominant Event Types</th>
                  <th className="py-2 pr-3">Peak Months</th>
                  <th className="py-2 pr-3 text-right">Mean Lat / Lon</th>
                  <th className="py-2 pr-3 text-right">Mean Mag</th>
                  <th className="py-2 text-right">Coords Present</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {activeMethod.cluster_profiles.map((p) => (
                  <tr key={p.cluster} className="hover:bg-slate-900/40">
                    <td className="py-2 pr-3 font-medium text-violet-300">{p.label}</td>
                    <td className="py-2 pr-3 text-right font-mono text-slate-200">{formatNumber(p.count)}</td>
                    <td className="py-2 pr-3 text-slate-300">{p.top_event_types}</td>
                    <td className="py-2 pr-3 text-slate-300">{p.peak_months}</td>
                    <td className="py-2 pr-3 text-right font-mono text-slate-400">
                      {p.mean_lat !== null ? `${p.mean_lat}, ${p.mean_lon}` : '—'}
                    </td>
                    <td className="py-2 pr-3 text-right font-mono text-slate-300">{p.mean_magnitude ?? '—'}</td>
                    <td className="py-2 text-right font-mono text-cyan-300">{p.coord_pct}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </>
      )}

      {/* K-Means Elbow + Silhouette Comparison */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="vault-card p-5">
          <h3 className="text-sm font-semibold text-white">K-Means Elbow &amp; Silhouette Curve (k = 2..10)</h3>
          <p className="text-xs text-slate-400 mt-1 mb-3">Computed on reproducible 8,000-row target-free sample</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={clustering.elbow_analysis}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="k" tick={{ fill: '#94a3b8', fontSize: 11 }} stroke="#334155" />
                <YAxis yAxisId="left" tick={{ fill: '#22d3ee', fontSize: 10 }} stroke="#334155" />
                <YAxis yAxisId="right" orientation="right" domain={[0, 0.5]} tick={{ fill: '#a78bfa', fontSize: 10 }} stroke="#334155" />
                <Tooltip {...DARK_TOOLTIP_STYLE} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Line yAxisId="left" type="monotone" dataKey="inertia" name="Within-Cluster Inertia" stroke="#22d3ee" strokeWidth={2} />
                <Line yAxisId="right" type="monotone" dataKey="silhouette" name="Silhouette Score" stroke="#a78bfa" strokeWidth={2} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="vault-card p-5">
          <h3 className="text-sm font-semibold text-white">Silhouette Score Comparison Across All 5 Methods</h3>
          <p className="text-xs text-slate-400 mt-1 mb-3">Note sample sizes: K-Means ran on all 69,802 records; graph/hierarchical methods used bounded subsets</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={clustering.silhouette_comparison} margin={{ bottom: 35 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="method" angle={-18} textAnchor="end" interval={0} height={60} tick={{ fill: '#cbd5e1', fontSize: 10 }} stroke="#334155" />
                <YAxis domain={[0, 0.5]} tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                <Tooltip {...DARK_TOOLTIP_STYLE} />
                <Bar dataKey="silhouette" name="Silhouette Score" fill="#a78bfa" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Hierarchical Dendrogram */}
      <section className="vault-card p-5">
        <h3 className="text-sm font-semibold text-white mb-1">
          Ward Hierarchical Clustering Dendrogram (Bounded 60-Event Sample)
        </h3>
        <p className="text-xs text-slate-400 mb-3">
          Visualizes agglomerative merge heights computed via SciPy Ward linkage on standardized event descriptors.
        </p>
        <WardDendrogramSvg dendrogram={clustering.dendrogram} />
      </section>
    </div>
  );
}
