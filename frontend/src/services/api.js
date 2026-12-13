/** API client for STORMVAULT (uses FastAPI in local dev, static-api JSON/CSV in production builds). */

const API_BASE = import.meta.env.VITE_API_BASE || '/api';
const USE_STATIC = import.meta.env.PROD && !import.meta.env.VITE_API_BASE;

const STATIC_MAP = {
  '/overview': '/static-api/overview.json',
  '/models/classification': '/static-api/classification.json',
  '/models/regression': '/static-api/regression.json',
  '/clustering/results': '/static-api/clustering.json',
  '/features/importance': '/static-api/features_importance.json',
  '/features/pca': '/static-api/features_pca.json',
  '/dataset/usa-3d': '/static-api/usa_3d_map.json',
};

async function request(path, options = {}) {
  const url = USE_STATIC && STATIC_MAP[path] ? STATIC_MAP[path] : `${API_BASE}${path}`;
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      detail = errBody.detail || detail;
    } catch {
      // ignore non-JSON error
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  getHealth: () => request('/health'),
  getOverview: () => request('/overview'),
  getDatasetStats: () => request('/dataset/stats'),
  getDatasetPreview: (limit = 50) => request(`/dataset/preview?limit=${limit}`),
  getDatasetAudit: () => request('/dataset/audit'),
  getUsa3dMap: () => request('/dataset/usa-3d'),
  getClassification: () => request('/models/classification'),
  getRegression: () => request('/models/regression'),
  getRocCurves: () => request('/models/roc'),
  getConfusionMatrices: () => request('/models/confusion'),
  getCrossValidation: () => request('/models/cross-validation'),
  getClustering: () => request('/clustering/results'),
  getFeatureImportance: () => request('/features/importance'),
  getPca: () => request('/features/pca'),
  predict: (payload) =>
    request('/predict', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getHistory: (params = {}) => {
    const qs = new URLSearchParams();
    if (params.search) qs.set('search', params.search);
    if (params.event_type) qs.set('event_type', params.event_type);
    if (params.state) qs.set('state', params.state);
    if (params.predicted_class !== undefined && params.predicted_class !== '') {
      qs.set('predicted_class', params.predicted_class);
    }
    const query = qs.toString();
    return request(`/history${query ? `?${query}` : ''}`);
  },
  deleteHistory: (id = null) =>
    request(`/history${id !== null ? `?id=${id}` : ''}`, {
      method: 'DELETE',
    }),
  exportUrl: (reportName) =>
    USE_STATIC ? `/static-api/exports/${reportName}` : `${API_BASE}/export/${reportName}`,
};
