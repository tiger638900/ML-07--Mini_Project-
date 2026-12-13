import React, { useMemo, useState } from 'react';
import { CheckCircle2, Database, MapPin, Search } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { formatNumber, formatUsd } from '../utils/formatters';

export default function DataAtlasPage({ stats, audit, preview }) {
  const [colQuery, setColQuery] = useState('');

  const missingColumns = useMemo(() => {
    if (!audit?.column_audit) return [];
    return audit.column_audit
      .filter((c) => c.missing_count > 0)
      .sort((a, b) => b.missing_pct - a.missing_pct);
  }, [audit]);

  const filteredCols = useMemo(() => {
    if (!audit?.column_audit) return [];
    const q = colQuery.trim().toLowerCase();
    if (!q) return audit.column_audit;
    return audit.column_audit.filter(
      (c) => c.column.toLowerCase().includes(q) || c.description.toLowerCase().includes(q)
    );
  }, [audit, colQuery]);

  if (!stats || !audit) {
    return <div className="vault-card p-8 text-center text-slate-400">Loading Data Atlas...</div>;
  }

  const { summary, event_type_distribution, state_distribution, monthly_distribution, damage_buckets, correlation_matrix, geo_sample } = stats;

  const damageBreakdown = [
    { name: 'Positive Damage', count: summary.positive_damage_entries, color: '#22d3ee' },
    { name: 'Explicit Zero ($0)', count: summary.explicit_zero_damage_entries, color: '#475569' },
    { name: 'Missing (Unknown)', count: summary.missing_damage_entries, color: '#a78bfa' },
  ];

  const geoPositive = geo_sample.points.filter((p) => p.damage_status === 'Positive');
  const geoZero = geo_sample.points.filter((p) => p.damage_status === 'Zero');
  const geoUnknown = geo_sample.points.filter((p) => p.damage_status === 'Unknown');

  return (
    <div className="space-y-6">
      {/* Top Dataset Audit Banner */}
      <section className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-6 gap-4">
        <div className="vault-card p-4">
          <div className="text-[11px] text-slate-400 uppercase">Records</div>
          <div className="text-xl font-bold text-white mt-1">{formatNumber(summary.total_records)}</div>
        </div>
        <div className="vault-card p-4">
          <div className="text-[11px] text-slate-400 uppercase">Columns</div>
          <div className="text-xl font-bold text-cyan-300 mt-1">{summary.total_columns}</div>
        </div>
        <div className="vault-card p-4">
          <div className="text-[11px] text-slate-400 uppercase">Event Types</div>
          <div className="text-xl font-bold text-white mt-1">{summary.unique_event_types}</div>
        </div>
        <div className="vault-card p-4">
          <div className="text-[11px] text-slate-400 uppercase">Episodes</div>
          <div className="text-xl font-bold text-violet-300 mt-1">{formatNumber(summary.unique_episodes)}</div>
        </div>
        <div className="vault-card p-4">
          <div className="text-[11px] text-slate-400 uppercase">Duplicate Rows</div>
          <div className="text-xl font-bold text-emerald-400 mt-1 flex items-center gap-1.5">
            {summary.completely_duplicate_rows}
            <CheckCircle2 className="w-4 h-4" />
          </div>
        </div>
        <div className="vault-card p-4">
          <div className="text-[11px] text-slate-400 uppercase">Total Reported USD</div>
          <div className="text-xl font-bold text-amber-300 mt-1">{formatUsd(summary.damage_summary.total_reported_usd)}</div>
        </div>
      </section>

      {/* Missingness & Damage Breakdown */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 vault-card p-5">
          <h3 className="text-sm font-semibold text-white">Missing-Value Audit (% Missing Across Columns)</h3>
          <p className="text-xs text-slate-400 mb-3">Showing all {missingColumns.length} NOAA columns with non-zero missingness</p>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={missingColumns} layout="vertical" margin={{ left: 25, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                <YAxis type="category" dataKey="column" width={145} tick={{ fill: '#cbd5e1', fontSize: 10 }} stroke="#334155" />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }}
                  formatter={(v, _n, p) => [`${v}% (${formatNumber(p.payload.missing_count)} rows)`, 'Missing']}
                />
                <Bar dataKey="missing_pct" fill="#f87171" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-5 vault-card p-5 space-y-5">
          <div>
            <h3 className="text-sm font-semibold text-white">Property Damage Reporting Breakdown</h3>
            <p className="text-xs text-slate-400 mb-3">Missing damage (15,046 rows) is preserved as unknown, never coerced to $0</p>
            <div className="h-44">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={damageBreakdown}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" tick={{ fill: '#cbd5e1', fontSize: 11 }} stroke="#334155" />
                  <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                  <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                    {damageBreakdown.map((d) => (
                      <Cell key={d.name} fill={d.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div>
            <h3 className="text-sm font-semibold text-white">Positive Property Damage Histogram (USD)</h3>
            <div className="h-44 mt-2">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={damage_buckets}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="bucket" tick={{ fill: '#94a3b8', fontSize: 9 }} stroke="#334155" />
                  <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                  <Bar dataKey="count" name="Events" fill="#fbbf24" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </section>

      {/* States & Monthly Patterns */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="vault-card p-5">
          <h3 className="text-sm font-semibold text-white">Top 20 States / Marine Zones by Event Count</h3>
          <div className="h-72 mt-3">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={state_distribution.slice(0, 20)} margin={{ bottom: 45 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="state" angle={-40} textAnchor="end" interval={0} height={65} tick={{ fill: '#cbd5e1', fontSize: 9 }} stroke="#334155" />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="positive_damage" name="Positive Damage" stackId="a" fill="#22d3ee" />
                <Bar dataKey="zero_damage" name="Zero Damage" stackId="a" fill="#475569" />
                <Bar dataKey="unknown_damage" name="Unknown" stackId="a" fill="#a78bfa" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="vault-card p-5">
          <h3 className="text-sm font-semibold text-white">Top 20 Event Types by Volume</h3>
          <div className="h-72 mt-3">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={event_type_distribution.slice(0, 20)} margin={{ bottom: 55 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="event_type" angle={-40} textAnchor="end" interval={0} height={75} tick={{ fill: '#cbd5e1', fontSize: 9 }} stroke="#334155" />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                <Bar dataKey="total" name="Total Events" fill="#38bdf8" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Correlation Heatmap + Geographical Coordinates Scatter */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-6 vault-card p-5 overflow-x-auto">
          <h3 className="text-sm font-semibold text-white">Numerical Feature Correlation Heatmap (Pearson r)</h3>
          <p className="text-xs text-slate-400 mb-3">Computed pairwise across observed numerical NOAA variables</p>
          <table className="w-full text-[10px] font-mono border-collapse">
            <thead>
              <tr>
                <th className="p-1 text-left text-slate-400" />
                {correlation_matrix.features.map((f) => (
                  <th key={f} className="p-1 text-center text-slate-300 font-normal">
                    {f.replace('_', '\n')}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {correlation_matrix.features.map((rowName, i) => (
                <tr key={rowName}>
                  <td className="p-1.5 text-slate-300 font-semibold whitespace-nowrap">{rowName}</td>
                  {correlation_matrix.matrix[i].map((val, j) => {
                    const abs = Math.min(1, Math.abs(val));
                    const bg =
                      val >= 0
                        ? `rgba(34, 211, 238, ${0.1 + abs * 0.65})`
                        : `rgba(248, 113, 113, ${0.1 + abs * 0.65})`;
                    return (
                      <td
                        key={j}
                        className="p-1.5 text-center border border-slate-900 text-white"
                        style={{ backgroundColor: bg }}
                        title={`${rowName} vs ${correlation_matrix.features[j]}: ${val.toFixed(3)}`}
                      >
                        {val.toFixed(2)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="lg:col-span-6 vault-card p-5">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white flex items-center gap-1.5">
              <MapPin className="w-4 h-4 text-cyan-400" />
              Observed Geographical Event Coordinates (Sample n={formatNumber(geo_sample.sampled_count)})
            </h3>
          </div>
          <p className="text-xs text-slate-400 mt-1 mb-3">{geo_sample.note}</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ bottom: 15 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" dataKey="lon" name="Longitude" domain={[-170, -60]} tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                <YAxis type="number" dataKey="lat" name="Latitude" domain={[15, 72]} tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '11px' }} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Scatter name="Zero Damage" data={geoZero} fill="#64748b" fillOpacity={0.45} />
                <Scatter name="Unknown Damage" data={geoUnknown} fill="#a78bfa" fillOpacity={0.5} />
                <Scatter name="Positive Damage" data={geoPositive} fill="#22d3ee" fillOpacity={0.7} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* All 51 Columns Audit Table */}
      <section className="vault-card p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <Database className="w-4 h-4 text-cyan-400" />
              All 51 NOAA Schema Columns
            </h3>
          </div>
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-2.5" />
            <input
              type="text"
              placeholder="Search columns..."
              value={colQuery}
              onChange={(e) => setColQuery(e.target.value)}
              className="pl-8 pr-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-white focus:border-cyan-400 focus:outline-none"
            />
          </div>
        </div>
        <div className="overflow-x-auto max-h-80">
          <table className="w-full text-xs text-left">
            <thead className="text-slate-400 border-b border-slate-800 sticky top-0 bg-[#0d1424]">
              <tr>
                <th className="py-2 pr-3">Column</th>
                <th className="py-2 pr-3">Type</th>
                <th className="py-2 pr-3 text-right">Missing</th>
                <th className="py-2 pr-3 text-right">Unique</th>
                <th className="py-2">Description</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {filteredCols.map((c) => (
                <tr key={c.column} className="hover:bg-slate-900/40">
                  <td className="py-2 pr-3 font-mono text-cyan-300">{c.column}</td>
                  <td className="py-2 pr-3 font-mono text-slate-400">{c.dtype}</td>
                  <td className="py-2 pr-3 text-right font-mono text-slate-300">
                    {formatNumber(c.missing_count)} ({c.missing_pct}%)
                  </td>
                  <td className="py-2 pr-3 text-right font-mono text-slate-300">{formatNumber(c.unique_count)}</td>
                  <td className="py-2 text-slate-300">{c.description}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Dataset Preview */}
      {preview?.rows && (
        <section className="vault-card p-5">
          <h3 className="text-sm font-semibold text-white mb-2">Dataset Preview (First {preview.rows.length} NOAA Records)</h3>
          <div className="overflow-x-auto max-h-72">
            <table className="w-full text-[11px] text-left">
              <thead className="text-slate-400 border-b border-slate-800 sticky top-0 bg-[#0d1424]">
                <tr>
                  <th className="py-2 pr-3">EVENT_ID</th>
                  <th className="py-2 pr-3">EPISODE_ID</th>
                  <th className="py-2 pr-3">STATE</th>
                  <th className="py-2 pr-3">MONTH</th>
                  <th className="py-2 pr-3">EVENT_TYPE</th>
                  <th className="py-2 pr-3">MAG</th>
                  <th className="py-2 pr-3">DAMAGE_PROPERTY</th>
                  <th className="py-2">LAT / LON</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono">
                {preview.rows.map((r) => (
                  <tr key={r.EVENT_ID} className="hover:bg-slate-900/40">
                    <td className="py-1.5 pr-3 text-slate-400">{r.EVENT_ID}</td>
                    <td className="py-1.5 pr-3 text-slate-400">{r.EPISODE_ID}</td>
                    <td className="py-1.5 pr-3 font-sans text-slate-200">{r.STATE}</td>
                    <td className="py-1.5 pr-3 font-sans text-slate-300">{r.MONTH_NAME}</td>
                    <td className="py-1.5 pr-3 font-sans text-cyan-300">{r.EVENT_TYPE}</td>
                    <td className="py-1.5 pr-3 text-slate-300">{r.MAGNITUDE ?? '—'} {r.MAGNITUDE_TYPE || ''}</td>
                    <td className="py-1.5 pr-3 text-amber-300">{r.DAMAGE_PROPERTY ?? 'NULL'}</td>
                    <td className="py-1.5 text-slate-400">
                      {r.BEGIN_LAT !== null ? `${r.BEGIN_LAT}, ${r.BEGIN_LON}` : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
