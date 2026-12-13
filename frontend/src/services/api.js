/** API client for STORMVAULT FastAPI backend. */

const API_BASE = '/api';

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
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
  exportUrl: (reportName) => `${API_BASE}/export/${reportName}`,
};
