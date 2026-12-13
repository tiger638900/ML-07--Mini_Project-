import React, { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Crosshair,
  DollarSign,
  Loader2,
  ShieldAlert,
  Sliders,
} from 'lucide-react';
import { api } from '../services/api';
import { formatMetric, formatPct, formatUsdExact } from '../utils/formatters';

const PRESETS = [
  {
    label: 'Severe T-Storm Wind (OK)',
    values: {
      event_type: 'Thunderstorm Wind',
      state: 'OKLAHOMA',
      month_name: 'May',
      begin_time: 1830,
      magnitude: 68,
      magnitude_type: 'EG',
      begin_lat: 35.47,
      begin_lon: -97.52,
    },
  },
  {
    label: 'Large Hail (TX)',
    values: {
      event_type: 'Hail',
      state: 'TEXAS',
      month_name: 'April',
      begin_time: 1715,
      magnitude: 2.5,
      magnitude_type: 'NONE',
      begin_lat: 32.78,
      begin_lon: -96.8,
    },
  },
  {
    label: 'Tornado (KS)',
    values: {
      event_type: 'Tornado',
      state: 'KANSAS',
      month_name: 'May',
      begin_time: 1945,
      magnitude: '',
      magnitude_type: 'NONE',
      begin_lat: 37.69,
      begin_lon: -97.34,
    },
  },
  {
    label: 'Drought Zone (AZ)',
    values: {
      event_type: 'Drought',
      state: 'ARIZONA',
      month_name: 'July',
      begin_time: 0,
      magnitude: '',
      magnitude_type: 'NONE',
      begin_lat: '',
      begin_lon: '',
    },
  },
];

export default function PredictionStudioPage({ metadataOptions, onPredictionSaved }) {
  const eventTypes = metadataOptions?.event_types || ['Thunderstorm Wind', 'Hail', 'Flash Flood', 'Tornado', 'High Wind'];
  const states = metadataOptions?.states || ['TEXAS', 'OKLAHOMA', 'KANSAS', 'FLORIDA', 'CALIFORNIA'];
  const months = metadataOptions?.months || [
    'January', 'February', 'March', 'April', 'May', 'June',
    'July', 'August', 'September', 'October', 'November', 'December',
  ];
  const magTypes = metadataOptions?.magnitude_types || ['NONE', 'EG', 'MG', 'MS', 'ES'];

  const [form, setForm] = useState({
    event_type: 'Thunderstorm Wind',
    state: 'OKLAHOMA',
    month_name: 'May',
    begin_time: 1830,
    magnitude: 65,
    magnitude_type: 'EG',
    begin_lat: 35.47,
    begin_lon: -97.52,
    threshold: 0.5,
  });

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  const isWind = form.event_type.includes('Wind');
  const isHail = form.event_type.includes('Hail');

  const applyPreset = (preset) => {
    setForm((prev) => ({
      ...prev,
      ...preset.values,
    }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError(null);

    const timeInt = parseInt(form.begin_time, 10);
    if (Number.isNaN(timeInt) || timeInt < 0 || timeInt > 2359 || timeInt % 100 >= 60) {
      setError('Start Time must be a valid 24-hour HHMM integer (e.g., 0830 or 1845).');
      return;
    }

    const payload = {
      event_type: form.event_type,
      state: form.state,
      month_name: form.month_name,
      begin_time: timeInt,
      magnitude: form.magnitude === '' || form.magnitude === null ? null : Number(form.magnitude),
      magnitude_type: form.magnitude_type || 'NONE',
      begin_lat: form.begin_lat === '' || form.begin_lat === null ? null : Number(form.begin_lat),
      begin_lon: form.begin_lon === '' || form.begin_lon === null ? null : Number(form.begin_lon),
      threshold: Number(form.threshold),
      save_history: true,
    };

    setLoading(true);
    try {
      const res = await api.predict(payload);
      setResult(res);
      if (onPredictionSaved) onPredictionSaved();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
      {/* Input Form */}
      <section className="xl:col-span-5 vault-card p-5 space-y-5">
        <div>
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold text-white flex items-center gap-2">
              <Crosshair className="w-5 h-5 text-cyan-400" />
              Event Parameters
            </h2>
            <span className="text-[11px] text-slate-400">Retrospective Inference</span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            All inputs map directly to the 8 trained pipeline fields. Unavailable coordinates or magnitudes are left blank rather than fabricated.
          </p>
        </div>

        {/* Presets */}
        <div>
          <div className="text-[11px] uppercase tracking-wider text-slate-400 mb-2">Quick Scenarios</div>
          <div className="flex flex-wrap gap-1.5">
            {PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => applyPreset(p)}
                className="px-2.5 py-1 rounded-md text-xs bg-slate-900 border border-slate-700/80 text-slate-300 hover:border-cyan-500/50 hover:text-cyan-300 transition"
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
            <div>
              <label className="block text-xs text-slate-300 mb-1">Event Type</label>
              <select
                value={form.event_type}
                onChange={(e) => setForm({ ...form, event_type: e.target.value })}
                className="w-full rounded-lg bg-slate-900 border border-slate-700 px-3 py-2 text-sm text-white focus:border-cyan-400 focus:outline-none"
              >
                {eventTypes.map((ev) => (
                  <option key={ev} value={ev}>{ev}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs text-slate-300 mb-1">State / Zone</label>
              <select
                value={form.state}
                onChange={(e) => setForm({ ...form, state: e.target.value })}
                className="w-full rounded-lg bg-slate-900 border border-slate-700 px-3 py-2 text-sm text-white focus:border-cyan-400 focus:outline-none"
              >
                {states.map((st) => (
                  <option key={st} value={st}>{st}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs text-slate-300 mb-1">Month</label>
              <select
                value={form.month_name}
                onChange={(e) => setForm({ ...form, month_name: e.target.value })}
                className="w-full rounded-lg bg-slate-900 border border-slate-700 px-3 py-2 text-sm text-white focus:border-cyan-400 focus:outline-none"
              >
                {months.map((m) => (
                  <option key={m} value={m}>{m}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs text-slate-300 mb-1">Start Time (HHMM, 0–2359)</label>
              <input
                type="number"
                min="0"
                max="2359"
                value={form.begin_time}
                onChange={(e) => setForm({ ...form, begin_time: e.target.value })}
                className="w-full rounded-lg bg-slate-900 border border-slate-700 px-3 py-2 text-sm text-white focus:border-cyan-400 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs text-slate-300 mb-1">
                Magnitude {isWind ? '(knots)' : isHail ? '(inches)' : '(optional)'}
              </label>
              <input
                type="number"
                step="0.01"
                min="0"
                max="500"
                placeholder={isWind ? 'e.g. 58' : isHail ? 'e.g. 1.75' : 'Leave blank if N/A'}
                value={form.magnitude}
                onChange={(e) => setForm({ ...form, magnitude: e.target.value })}
                className="w-full rounded-lg bg-slate-900 border border-slate-700 px-3 py-2 text-sm text-white focus:border-cyan-400 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs text-slate-300 mb-1">Magnitude Type</label>
              <select
                value={form.magnitude_type}
                onChange={(e) => setForm({ ...form, magnitude_type: e.target.value })}
                className="w-full rounded-lg bg-slate-900 border border-slate-700 px-3 py-2 text-sm text-white focus:border-cyan-400 focus:outline-none"
              >
                {magTypes.map((mt) => (
                  <option key={mt} value={mt}>{mt}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs text-slate-300 mb-1">Optional Latitude</label>
              <input
                type="number"
                step="0.0001"
                min="-90"
                max="90"
                placeholder="e.g. 35.47"
                value={form.begin_lat}
                onChange={(e) => setForm({ ...form, begin_lat: e.target.value })}
                className="w-full rounded-lg bg-slate-900 border border-slate-700 px-3 py-2 text-sm text-white focus:border-cyan-400 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs text-slate-300 mb-1">Optional Longitude</label>
              <input
                type="number"
                step="0.0001"
                min="-180"
                max="180"
                placeholder="e.g. -97.52"
                value={form.begin_lon}
                onChange={(e) => setForm({ ...form, begin_lon: e.target.value })}
                className="w-full rounded-lg bg-slate-900 border border-slate-700 px-3 py-2 text-sm text-white focus:border-cyan-400 focus:outline-none"
              />
            </div>
          </div>

          <div className="p-3 rounded-lg bg-slate-900/70 border border-slate-800">
            <div className="flex items-center justify-between text-xs mb-1.5">
              <span className="text-slate-300 flex items-center gap-1.5">
                <Sliders className="w-3.5 h-3.5 text-cyan-400" />
                Probability Decision Threshold
              </span>
              <span className="font-mono text-cyan-300 font-semibold">{Number(form.threshold).toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0.05"
              max="0.95"
              step="0.05"
              value={form.threshold}
              onChange={(e) => setForm({ ...form, threshold: Number(e.target.value) })}
              className="w-full accent-cyan-400"
            />
            <div className="flex justify-between text-[10px] text-slate-500 mt-0.5">
              <span>0.05 (High Recall)</span>
              <span>0.50 (Default)</span>
              <span>0.95 (High Precision)</span>
            </div>
          </div>

          {error && (
            <div className="p-3 rounded-lg bg-red-500/10 border border-red-500/30 text-xs text-red-300">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading}
            className="w-full py-2.5 px-4 rounded-lg bg-cyan-500 hover:bg-cyan-400 disabled:opacity-60 text-slate-950 font-semibold text-sm flex items-center justify-center gap-2 transition shadow-lg shadow-cyan-500/20"
          >
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Crosshair className="w-4 h-4" />}
            {loading ? 'Running Saved Pipelines...' : 'Run Multi-Model Inference'}
          </button>
        </form>
      </section>

      {/* Prediction Results */}
      <section className="xl:col-span-7 space-y-5">
        {!result ? (
          <div className="vault-card p-10 text-center space-y-2">
            <Crosshair className="w-10 h-10 text-cyan-400/60 mx-auto" />
            <h3 className="text-base font-semibold text-white">Ready for Live Artifact Inference</h3>
            <p className="text-xs text-slate-400 max-w-md mx-auto">
              Select a scenario or enter NOAA weather event parameters and click Run Multi-Model Inference.
              All 17 trained classifiers and 12 regressors execute locally from saved joblib pipelines and log to SQLite.
            </p>
          </div>
        ) : (
          <>
            {/* Top Result Summary Cards */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="vault-card p-4 border-l-4 border-l-cyan-400">
                <div className="text-[11px] uppercase tracking-wider text-slate-400">
                  Champion Classification ({result.champion_classification.name})
                </div>
                <div className="mt-2 flex items-center gap-2">
                  {result.champion_classification.predicted_class === 1 ? (
                    <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0" />
                  ) : (
                    <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0" />
                  )}
                  <span className="text-base font-bold text-white">
                    {result.champion_classification.predicted_label}
                  </span>
                </div>
                <div className="text-xs text-slate-300 mt-2">
                  Score:{' '}
                  <span className="font-mono text-cyan-300">
                    {formatPct(result.champion_classification.probability, 1)}
                  </span>{' '}
                  (threshold {result.threshold.toFixed(2)})
                </div>
              </div>

              <div className="vault-card p-4 border-l-4 border-l-amber-400">
                <div className="text-[11px] uppercase tracking-wider text-slate-400">
                  Conditional Positive-Loss Estimate
                </div>
                <div className="mt-2 flex items-center gap-1.5">
                  <DollarSign className="w-5 h-5 text-amber-400 shrink-0" />
                  <span className="text-xl font-bold text-amber-300 font-mono">
                    {formatUsdExact(result.conditional_regression.estimated_damage_usd)}
                  </span>
                </div>
                <div className="text-[11px] text-slate-400 mt-1.5 leading-snug">
                  Via {result.conditional_regression.champion_name}. Assumes positive damage occurs; historical approximation only.
                </div>
              </div>

              <div className="vault-card p-4 border-l-4 border-l-violet-400">
                <div className="text-[11px] uppercase tracking-wider text-slate-400">
                  Cross-Model Agreement
                </div>
                <div className="mt-2 text-xl font-bold text-violet-300 font-mono">
                  {result.model_agreement.agree_with_champion_count} / {result.model_agreement.total_models}
                  <span className="text-sm font-normal text-slate-400 ml-2">
                    ({formatPct(result.model_agreement.agreement_ratio, 0)})
                  </span>
                </div>
                <div className="text-[11px] text-slate-400 mt-1.5 leading-snug">
                  {result.model_agreement.disclaimer}
                </div>
              </div>
            </div>

            {/* Warnings */}
            {result.warnings?.length > 0 && (
              <div className="vault-card p-4 border-amber-500/40 bg-amber-500/5">
                <div className="flex items-center gap-2 text-xs font-semibold text-amber-300 mb-1.5">
                  <ShieldAlert className="w-4 h-4" />
                  Input &amp; Out-of-Range Diagnostics
                </div>
                <ul className="list-disc list-inside text-xs text-amber-100/90 space-y-1">
                  {result.warnings.map((w, idx) => (
                    <li key={idx}>{w}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* All 17 Classifier Predictions */}
            <div className="vault-card p-5">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-semibold text-white">All 17 Trained Classifier Predictions</h3>
                <span className="text-[11px] text-slate-400">
                  Probabilities vs SVM decision margins kept distinct
                </span>
              </div>
              <div className="overflow-x-auto max-h-72">
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-slate-800 sticky top-0 bg-[#0d1424]">
                    <tr>
                      <th className="py-2 pr-3">Model</th>
                      <th className="py-2 pr-3">Family</th>
                      <th className="py-2 pr-3">Prediction</th>
                      <th className="py-2 pr-3">Output Type</th>
                      <th className="py-2 text-right">Score</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {result.all_classifiers.map((c) => (
                      <tr key={c.slug} className={c.is_champion ? 'bg-cyan-500/10' : 'hover:bg-slate-900/40'}>
                        <td className="py-2 pr-3 font-medium text-slate-200">
                          {c.is_champion ? `★ ${c.name}` : c.name}
                        </td>
                        <td className="py-2 pr-3 text-slate-400">{c.family}</td>
                        <td className="py-2 pr-3">
                          <span
                            className={`px-2 py-0.5 rounded text-[11px] font-medium ${
                              c.predicted_class === 1
                                ? 'bg-amber-500/15 text-amber-300'
                                : 'bg-emerald-500/15 text-emerald-300'
                            }`}
                          >
                            {c.predicted_class === 1 ? 'Positive Damage' : 'Zero Damage'}
                          </span>
                        </td>
                        <td className="py-2 pr-3 text-slate-400 font-mono text-[11px]">
                          {c.score_type === 'probability' ? 'Probability' : 'Decision Margin'}
                        </td>
                        <td className="py-2 text-right font-mono text-cyan-300">
                          {c.probability !== null
                            ? formatPct(c.probability, 1)
                            : `${c.decision_score >= 0 ? '+' : ''}${formatMetric(c.decision_score, 3)}`}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Similar Historical Development Events */}
            <div className="vault-card p-5">
              <h3 className="text-sm font-semibold text-white mb-1">
                Similar Historical Development Events (Train + Val Only)
              </h3>
              <p className="text-xs text-slate-400 mb-3">
                Nearest matching 2024 NOAA records retrieved strictly from development partitions (never Test).
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="py-2 pr-3">Event ID</th>
                      <th className="py-2 pr-3">Type</th>
                      <th className="py-2 pr-3">State</th>
                      <th className="py-2 pr-3">Date/Time</th>
                      <th className="py-2 pr-3">Magnitude</th>
                      <th className="py-2 text-right">Reported Damage</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {result.similar_development_events.map((ev) => (
                      <tr key={ev.event_id} className="hover:bg-slate-900/40">
                        <td className="py-2 pr-3 font-mono text-slate-400">{ev.event_id}</td>
                        <td className="py-2 pr-3 text-slate-200">{ev.event_type}</td>
                        <td className="py-2 pr-3 text-slate-300">{ev.state}</td>
                        <td className="py-2 pr-3 text-slate-400">{ev.begin_date_time}</td>
                        <td className="py-2 pr-3 font-mono text-slate-300">
                          {ev.magnitude !== null ? `${ev.magnitude} ${ev.magnitude_type || ''}` : '—'}
                        </td>
                        <td className="py-2 text-right font-mono text-amber-300">
                          {ev.damage_property_str} ({formatUsdExact(ev.damage_property_usd)})
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
