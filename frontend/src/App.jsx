import React, { Suspense, lazy, useEffect, useState } from 'react';
import {
  BarChart3,
  ClipboardList,
  Globe,
  Layers,
  LineChart,
  Sparkles,
  Star,
  TrendingUp,
  Trophy,
} from 'lucide-react';
import KpiStrip from './components/KpiStrip';
import Layout from './components/Layout';
import MetricsBarsPanel from './components/MetricsBarsPanel';
import ClusterExplorerPage from './pages/ClusterExplorerPage';
import FeatureLabPage from './pages/FeatureLabPage';
import ModelArenaPage from './pages/ModelArenaPage';
import PanelsGuidePage from './pages/PanelsGuidePage';
import { api } from './services/api';

const Usa3DMapPage = lazy(() => import('./pages/Usa3DMapPage'));

const TABS = [
  { id: 'metrics', label: 'Metrics', icon: BarChart3 },
  { id: 'radar', label: 'Radar', icon: Star },
  { id: 'cv', label: 'CV Scores', icon: LineChart },
  { id: 'leaderboard', label: 'Leaderboard', icon: Trophy },
  { id: 'regression', label: 'Regression', icon: TrendingUp },
  { id: 'clusters', label: 'Clusters', icon: Layers },
  { id: 'features', label: 'Features', icon: Sparkles },
  { id: 'usa3d', label: 'USA 3D Map', icon: Globe },
  { id: 'guide', label: 'Panels Guide', icon: ClipboardList },
];

export default function App() {
  const [activeTab, setActiveTab] = useState('metrics');
  const [overview, setOverview] = useState(null);
  const [classification, setClassification] = useState(null);
  const [regression, setRegression] = useState(null);
  const [clustering, setClustering] = useState(null);
  const [features, setFeatures] = useState(null);
  const [pca, setPca] = useState(null);
  const [usa3d, setUsa3d] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let mounted = true;
    async function loadReports() {
      try {
        const [ov, clf, reg, clu, ft, pc] = await Promise.all([
          api.getOverview(),
          api.getClassification(),
          api.getRegression(),
          api.getClustering(),
          api.getFeatureImportance(),
          api.getPca(),
        ]);
        if (!mounted) return;
        setOverview(ov);
        setClassification(clf);
        setRegression(reg);
        setClustering(clu);
        setFeatures(ft);
        setPca(pc);
      } catch (err) {
        if (mounted) setError(err.message);
      }
    }
    loadReports();
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    if (activeTab === 'usa3d' && !usa3d) {
      api.getUsa3dMap().then(setUsa3d).catch((err) => setError(err.message));
    }
  }, [activeTab, usa3d]);

  return (
    <Layout>
      <div className="space-y-5">
        {error && (
          <div className="p-3.5 rounded-xl bg-red-500/10 border border-red-500/30 text-xs text-red-200">
            Backend notice: {error}. Ensure FastAPI is running on port 8000 and trained reports exist.
          </div>
        )}

        {/* Six Horizontal Top-Accented KPI Cards */}
        <KpiStrip kpis={overview?.kpis} />

        {/* Clean Underline Tab Strip */}
        <div className="border-b border-slate-800/90 flex items-center gap-1 overflow-x-auto no-scrollbar">
          {TABS.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                onClick={() => setActiveTab(id)}
                className={`flex items-center gap-2 px-4 py-2.5 text-xs sm:text-sm font-medium whitespace-nowrap border-b-2 transition-all ${
                  active
                    ? 'border-cyan-400 text-white'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className={`w-4 h-4 ${active ? 'text-cyan-400' : 'text-slate-500'}`} />
                {label}
              </button>
            );
          })}
        </div>

        {/* Active Panel */}
        {activeTab === 'metrics' && (
          <MetricsBarsPanel models={overview?.classification_models} />
        )}

        {(activeTab === 'radar' ||
          activeTab === 'cv' ||
          activeTab === 'leaderboard' ||
          activeTab === 'regression') && (
          <ModelArenaPage
            classification={classification}
            regression={regression}
            forcedTab={activeTab}
          />
        )}

        {activeTab === 'clusters' && <ClusterExplorerPage clustering={clustering} />}

        {activeTab === 'features' && <FeatureLabPage features={features} pca={pca} />}

        {activeTab === 'usa3d' && (
          <Suspense
            fallback={
              <div className="bg-[#111827] border border-slate-800 rounded-xl p-10 text-center text-slate-400 text-sm">
                Initializing Three.js 3D USA Engine...
              </div>
            }
          >
            <Usa3DMapPage mapData={usa3d} />
          </Suspense>
        )}

        {activeTab === 'guide' && <PanelsGuidePage overview={overview} />}
      </div>
    </Layout>
  );
}
