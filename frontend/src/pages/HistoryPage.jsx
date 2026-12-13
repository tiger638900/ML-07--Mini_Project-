import React, { useState } from 'react';
import { Download, History, Search, Trash2 } from 'lucide-react';
import { api } from '../services/api';
import { formatMetric, formatPct, formatUsdExact } from '../utils/formatters';

export default function HistoryPage({ items, onRefresh }) {
  const [search, setSearch] = useState('');
  const [classFilter, setClassFilter] = useState('');
  const [busy, setBusy] = useState(false);

  const handleFilter = async (e) => {
    e?.preventDefault();
    setBusy(true);
    try {
      await onRefresh({ search, predicted_class: classFilter });
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteOne = async (id) => {
    setBusy(true);
    try {
      await api.deleteHistory(id);
      await onRefresh({ search, predicted_class: classFilter });
    } finally {
      setBusy(false);
    }
  };

  const handleClearAll = async () => {
    setBusy(true);
    try {
      await api.deleteHistory(null);
      await onRefresh({ search: '', predicted_class: '' });
      setSearch('');
      setClassFilter('');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="vault-card p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold text-white flex items-center gap-2">
            <History className="w-5 h-5 text-cyan-400" />
            SQLite Experiment &amp; Prediction History
          </h2>
          <p className="text-xs text-slate-400 mt-1">
            Persistent log of local inference runs, thresholds, model versions, conditional USD estimates, and warnings.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <a
            href={api.exportUrl('history.csv')}
            className="px-3 py-2 rounded-lg text-xs bg-slate-900 border border-slate-700 text-cyan-300 hover:border-cyan-400 flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            Export CSV
          </a>
          <button
            onClick={handleClearAll}
            disabled={busy || !items?.length}
            className="px-3 py-2 rounded-lg text-xs bg-red-500/10 border border-red-500/30 text-red-300 hover:bg-red-500/20 disabled:opacity-40 flex items-center gap-1.5"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Clear All
          </button>
        </div>
      </div>

      {/* Filter Bar */}
      <form onSubmit={handleFilter} className="vault-card p-4 flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[200px]">
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-2.5" />
          <input
            type="text"
            placeholder="Search by event type, state, month, or model..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-white focus:border-cyan-400 focus:outline-none"
          />
        </div>
        <select
          value={classFilter}
          onChange={(e) => setClassFilter(e.target.value)}
          className="rounded-lg bg-slate-900 border border-slate-700 px-3 py-1.5 text-xs text-white"
        >
          <option value="">All Predicted Outcomes</option>
          <option value="1">Positive Property Damage (1)</option>
          <option value="0">Zero Property Damage (0)</option>
        </select>
        <button
          type="submit"
          disabled={busy}
          className="px-4 py-1.5 rounded-lg bg-cyan-500 text-slate-950 font-semibold text-xs hover:bg-cyan-400"
        >
          Apply Filters
        </button>
      </form>

      {/* History Table */}
      <div className="vault-card p-5 overflow-x-auto">
        {!items?.length ? (
          <div className="py-10 text-center text-xs text-slate-400">
            No prediction runs recorded yet. Submit an event in Prediction Studio to log an experiment.
          </div>
        ) : (
          <table className="w-full text-xs text-left">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-3">ID</th>
                <th className="py-2 pr-3">Timestamp (UTC)</th>
                <th className="py-2 pr-3">Event &amp; Location</th>
                <th className="py-2 pr-3">Champion Model</th>
                <th className="py-2 pr-3">Predicted Class</th>
                <th className="py-2 pr-3 text-right">Score</th>
                <th className="py-2 pr-3 text-right">Cond. Est. (USD)</th>
                <th className="py-2 pr-3">Warnings</th>
                <th className="py-2 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {items.map((row) => (
                <tr key={row.id} className="hover:bg-slate-900/40">
                  <td className="py-2.5 pr-3 font-mono text-slate-500">#{row.id}</td>
                  <td className="py-2.5 pr-3 font-mono text-slate-400 whitespace-nowrap">
                    {row.timestamp.replace('T', ' ').slice(0, 19)}
                  </td>
                  <td className="py-2.5 pr-3">
                    <div className="font-medium text-slate-200">{row.event_type}</div>
                    <div className="text-[11px] text-slate-400">
                      {row.state} · {row.month_name} · {String(row.begin_time).padStart(4, '0')}
                      {row.magnitude !== null ? ` · Mag ${row.magnitude}` : ''}
                    </div>
                  </td>
                  <td className="py-2.5 pr-3">
                    <div className="text-slate-200">{row.model_name}</div>
                    <div className="text-[10px] text-slate-500">v{row.model_version} · thr {row.threshold.toFixed(2)}</div>
                  </td>
                  <td className="py-2.5 pr-3">
                    <span
                      className={`px-2 py-0.5 rounded text-[11px] font-medium ${
                        row.predicted_class === 1
                          ? 'bg-amber-500/15 text-amber-300'
                          : 'bg-emerald-500/15 text-emerald-300'
                      }`}
                    >
                      {row.predicted_label}
                    </span>
                  </td>
                  <td className="py-2.5 pr-3 text-right font-mono text-cyan-300">
                    {row.score_type === 'probability'
                      ? formatPct(row.prediction_score, 1)
                      : formatMetric(row.prediction_score, 3)}
                  </td>
                  <td className="py-2.5 pr-3 text-right font-mono text-amber-300">
                    {formatUsdExact(row.regression_estimate_usd)}
                  </td>
                  <td className="py-2.5 pr-3 text-[11px] text-slate-400 max-w-[220px]">
                    {row.warnings?.length ? `${row.warnings.length} flag(s)` : 'None'}
                  </td>
                  <td className="py-2.5 text-right">
                    <button
                      onClick={() => handleDeleteOne(row.id)}
                      title="Delete record"
                      className="p-1.5 rounded hover:bg-red-500/15 text-slate-400 hover:text-red-300 transition"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
