/** Formatting helpers for STORMVAULT numbers, currency, and colors. */

export const MODEL_PALETTE = [
  '#22d3ee', // cyan
  '#a78bfa', // violet
  '#34d399', // emerald
  '#fbbf24', // amber
  '#38bdf8', // sky
  '#f472b6', // pink
  '#60a5fa', // blue
  '#4ade80', // green
  '#fb923c', // orange
  '#c084fc', // purple
  '#2dd4bf', // teal
  '#facc15', // yellow
  '#818cf8', // indigo
  '#a3e635', // lime
  '#e879f9', // fuchsia
  '#fb7185', // rose
  '#94a3b8', // slate
];

export const CLUSTER_COLORS = [
  '#22d3ee',
  '#a78bfa',
  '#34d399',
  '#fbbf24',
  '#f472b6',
  '#38bdf8',
  '#fb923c',
  '#a3e635',
  '#f87171',
];

export const DARK_TOOLTIP_STYLE = {
  contentStyle: {
    backgroundColor: '#0b101b',
    border: '1px solid #334155',
    borderRadius: '8px',
    fontSize: '11px',
    color: '#f1f5f9',
    boxShadow: '0 10px 25px rgba(0,0,0,0.45)',
  },
  itemStyle: {
    color: '#e2e8f0',
    padding: '2px 0',
  },
  labelStyle: {
    color: '#22d3ee',
    fontWeight: 600,
    marginBottom: '2px',
  },
  cursor: {
    fill: 'rgba(34, 211, 238, 0.08)',
    stroke: '#475569',
    strokeWidth: 1,
  },
};

export function formatNumber(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return Number(val).toLocaleString('en-US');
}

export function formatUsd(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  const num = Number(val);
  if (num >= 1e9) return `$${(num / 1e9).toFixed(2)}B`;
  if (num >= 1e6) return `$${(num / 1e6).toFixed(2)}M`;
  if (num >= 1e3) return `$${num.toLocaleString('en-US', { maximumFractionDigits: 0 })}`;
  return `$${num.toFixed(0)}`;
}

export function formatUsdExact(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return Number(val).toLocaleString('en-US', {
    style: 'currency',
    currency: 'USD',
    maximumFractionDigits: 0,
  });
}

export function formatMetric(val, digits = 4) {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return Number(val).toFixed(digits);
}

export function formatPct(val, digits = 1) {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return `${(Number(val) * 100).toFixed(digits)}%`;
}
