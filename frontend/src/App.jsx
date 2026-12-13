import React, { useEffect, useState } from 'react';
import {
  BarChart3,
  ClipboardList,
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

const TABS = [
  { id: 'metrics', label: 'Metrics', icon: BarChart3 },
  { id: 'radar', label: 'Radar', icon: Star },
  { id: 'cv', label: 'CV Scores', icon: LineChart },
  { id: 'leaderboard', label: 'Leaderboard', icon: Trophy },
  { id: 'regression', label: 'Regression', icon: TrendingUp },
  { id: 'clusters', label: 'Clusters', icon: Layers },
  { id: 'features', label: 'Features', icon: Sparkles },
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

        {/* Clean Underline Tab Strip matching reference screenshot */}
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

        {activeTab === 'guide' && <PanelsGuidePage overview={overview} />}
      </div>
    </Layout>
  );
}
