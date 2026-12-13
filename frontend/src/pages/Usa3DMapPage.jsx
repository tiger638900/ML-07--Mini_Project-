import React, { useEffect, useMemo, useState } from 'react';
import {
  Camera,
  Eye,
  Flame,
  Globe,
  Layers,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Tag,
} from 'lucide-react';
import UsaMapCanvas, { CAMERA_PRESETS, HAZARD_COLORS } from '../components/UsaMapCanvas';
import { formatNumber, formatPct, formatUsd } from '../utils/formatters';

const VIEW_MODES = [
  {
    id: 'states',
    label: 'State Impact',
    desc: '3D stepped US states colored & elevated by storm impact + major $5M+ landmarks',
    icon: Layers,
  },
  {
    id: 'hotspots',
    label: 'Storm Hotspots',
    desc: 'Clean dark US base highlighting real coordinate storm spikes by hazard type',
    icon: Flame,
  },
  {
    id: 'arcs',
    label: 'Episode Arcs',
    desc: 'Top multi-county 2024 NOAA weather episode trajectories across the USA',
    icon: Sparkles,
  },
];

const METRIC_MODES = [
  { id: 'damage', label: 'Damage (USD)' },
  { id: 'events', label: 'Event Count' },
  { id: 'rate', label: 'Damage Rate %' },
];

const HAZARD_FILTERS = ['All', 'Tornado', 'Thunderstorm Wind', 'Hail', 'Flash Flood', 'Winter / Cold'];

export default function Usa3DMapPage({ mapData }) {
  const [viewMode, setViewMode] = useState('states');
  const [metricMode, setMetricMode] = useState('damage');
  const [hazardFilter, setHazardFilter] = useState('All');
  const [monthNum, setMonthNum] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [showLabels, setShowLabels] = useState(true);
  const [cameraPreset, setCameraPreset] = useState('full');
  const [selectedState, setSelectedState] = useState('TEXAS');
  const [hoveredState, setHoveredState] = useState(null);

  useEffect(() => {
    if (!isPlaying) return undefined;
    const id = setInterval(() => {
      setMonthNum((prev) => (prev >= 12 ? 1 : prev + 1));
    }, 1100);
    return () => clearInterval(id);
  }, [isPlaying]);

  const visiblePoints = useMemo(() => {
    if (!mapData?.points) return [];
    return mapData.points.filter((pt) => {
      if (monthNum !== 0 && pt.m !== monthNum) return false;
      if (hazardFilter !== 'All' && pt.hz !== hazardFilter) return false;
      return true;
    });
  }, [mapData, monthNum, hazardFilter]);

  const visibleArcs = useMemo(() => {
    if (!mapData?.episode_arcs) return [];
    return mapData.episode_arcs.filter((arc) => {
      if (monthNum !== 0 && arc.month !== monthNum) return false;
      if (hazardFilter !== 'All' && arc.hazard !== hazardFilter) return false;
      return true;
    });
  }, [mapData, monthNum, hazardFilter]);

  if (!mapData) {
    return (
      <div className="bg-[#111827] border border-slate-800 rounded-xl p-10 text-center text-slate-400 text-sm">
        Loading 3D USA Storm Intelligence Map...
      </div>
    );
  }

  const activeViewMeta = VIEW_MODES.find((v) => v.id === viewMode) || VIEW_MODES[0];
  const activeStateStats = selectedState ? mapData.states?.[selectedState] : null;
  const topStatesList = Object.values(mapData.states || {})
    .sort((a, b) => b.total_damage_usd - a.total_damage_usd)
    .slice(0, 6);
  const months = mapData.months || [];

  return (
    <div className="space-y-4">
      {/* Structured Clean Control Header */}
      <section className="bg-[#111827] border border-slate-800/90 rounded-xl p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <Globe className="w-4 h-4 text-cyan-400" />
              3D USA Storm Impact Explorer — NOAA 2024
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">{activeViewMeta.desc}</p>
          </div>

          {/* 3 Clean Story Modes */}
          <div className="flex flex-wrap gap-1.5">
            {VIEW_MODES.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                onClick={() => setViewMode(id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 border transition ${
                  viewMode === id
                    ? 'bg-cyan-500 text-slate-950 font-semibold border-cyan-400'
                    : 'bg-[#0b101b] text-slate-300 border-slate-800 hover:border-slate-700'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* Context-Aware Controls Row */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-2.5 border-t border-slate-800/80">
          {viewMode === 'states' ? (
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[11px] text-slate-400 mr-1">Elevation Metric:</span>
              {METRIC_MODES.map((m) => (
                <button
                  key={m.id}
                  onClick={() => setMetricMode(m.id)}
                  className={`px-2.5 py-1 rounded-md text-[11px] font-medium border transition ${
                    metricMode === m.id
                      ? 'bg-cyan-500/15 text-cyan-300 border-cyan-400/60'
                      : 'bg-[#0b101b] text-slate-400 border-slate-800 hover:text-slate-200'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          ) : (
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[11px] text-slate-400 mr-1">Hazard:</span>
              {HAZARD_FILTERS.map((hz) => (
                <button
                  key={hz}
                  onClick={() => setHazardFilter(hz)}
                  className={`px-2.5 py-1 rounded-full text-[11px] font-medium flex items-center gap-1.5 border transition ${
                    hazardFilter === hz
                      ? 'bg-slate-800 text-white border-cyan-400/60'
                      : 'bg-[#0b101b] text-slate-400 border-slate-800 hover:text-slate-200'
                  }`}
                >
                  {HAZARD_COLORS[hz] && (
                    <span className="w-2 h-2 rounded-full" style={{ backgroundColor: HAZARD_COLORS[hz] }} />
                  )}
                  {hz}
                </button>
              ))}
            </div>
          )}

          {/* Month Replay + Camera + Labels */}
          <div className="flex flex-wrap items-center gap-2">
            {viewMode !== 'states' && (
              <div className="flex items-center gap-1.5 mr-2">
                <button
                  onClick={() => {
                    if (!isPlaying && monthNum === 0) setMonthNum(1);
                    setIsPlaying(!isPlaying);
                  }}
                  className="px-2.5 py-1 rounded bg-cyan-500/15 border border-cyan-400/50 text-cyan-300 text-[11px] font-medium flex items-center gap-1"
                >
                  {isPlaying ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
                  {isPlaying ? 'Pause' : 'Play'}
                </button>
                <button
                  onClick={() => {
                    setIsPlaying(false);
                    setMonthNum(0);
                  }}
                  className="p-1 rounded bg-[#0b101b] border border-slate-800 text-slate-400 hover:text-white"
                  title="All 2024"
                >
                  <RotateCcw className="w-3 h-3" />
                </button>
                <input
                  type="range"
                  min="0"
                  max="12"
                  value={monthNum}
                  onChange={(e) => {
                    setIsPlaying(false);
                    setMonthNum(Number(e.target.value));
                  }}
                  className="w-24 accent-cyan-400"
                />
                <span className="text-[11px] font-mono text-cyan-300 w-20">
                  {monthNum === 0 ? 'All 2024' : months[monthNum - 1]}
                </span>
              </div>
            )}

            <button
              onClick={() => setShowLabels(!showLabels)}
              className={`px-2.5 py-1 rounded text-[11px] flex items-center gap-1 border ${
                showLabels
                  ? 'bg-slate-800 text-slate-200 border-slate-600'
                  : 'bg-[#0b101b] text-slate-500 border-slate-800'
              }`}
            >
              <Tag className="w-3 h-3" />
              Labels
            </button>

            <div className="flex items-center gap-1">
              <Camera className="w-3.5 h-3.5 text-slate-500 mr-0.5" />
              {Object.entries(CAMERA_PRESETS).map(([key, preset]) => (
                <button
                  key={key}
                  onClick={() => setCameraPreset(key)}
                  className={`px-2 py-1 rounded text-[11px] border transition ${
                    cameraPreset === key
                      ? 'bg-cyan-500/15 text-cyan-300 border-cyan-400/60'
                      : 'bg-[#0b101b] text-slate-400 border-slate-800 hover:text-slate-200'
                  }`}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Main 3D Map + Clean State Breakdown Sidebar */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <div className="xl:col-span-9 relative h-[540px] bg-[#080d18] border border-slate-800/90 rounded-xl overflow-hidden shadow-xl">
          <UsaMapCanvas
            mapData={mapData}
            viewMode={viewMode}
            metricMode={metricMode}
            selectedState={selectedState}
            hoveredState={hoveredState}
            onHoverState={setHoveredState}
            onSelectState={setSelectedState}
            visiblePoints={visiblePoints}
            visibleArcs={visibleArcs}
            showLabels={showLabels}
            cameraPreset={cameraPreset}
          />

          {/* Hover Tooltip */}
          {hoveredState?.stats && (
            <div className="pointer-events-none absolute top-3 left-3 z-20 bg-[#0b101b]/95 border border-cyan-500/40 rounded-lg px-3.5 py-2.5 text-xs shadow-2xl space-y-1">
              <div className="font-semibold text-cyan-300 flex items-center gap-2">
                <span>{hoveredState.stats.state}</span>
                <span className="text-[10px] px-1.5 rounded bg-slate-800 text-slate-300 font-mono">
                  {hoveredState.stats.abbr}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-x-4 gap-y-0.5 text-[11px] font-mono">
                <span className="text-slate-400">Events:</span>
                <span className="text-white text-right">{formatNumber(hoveredState.stats.total_events)}</span>
                <span className="text-slate-400">Positive Damage:</span>
                <span className="text-emerald-300 text-right">{formatNumber(hoveredState.stats.positive_damage)}</span>
                <span className="text-slate-400">Damage Rate:</span>
                <span className="text-cyan-300 text-right">{formatPct(hoveredState.stats.positive_rate, 1)}</span>
                <span className="text-slate-400">Reported Loss:</span>
                <span className="text-amber-300 text-right">{formatUsd(hoveredState.stats.total_damage_usd)}</span>
              </div>
            </div>
          )}

          {/* Clean Bottom Legend */}
          <div className="pointer-events-none absolute bottom-3 left-3 z-10 bg-[#0b101b]/90 border border-slate-800 rounded-lg px-3 py-2 text-[11px] text-slate-300 flex flex-wrap items-center gap-4">
            {viewMode === 'states' ? (
              <div className="flex items-center gap-2">
                <span className="text-slate-400 font-medium">State Impact Scale:</span>
                <span>Low</span>
                <span className="w-24 h-2 rounded-full bg-gradient-to-r from-[#162238] via-[#0284c7] to-[#f59e0b]" />
                <span>Severe</span>
                <span className="text-slate-500 ml-2">· Gold pins = $5M+ events</span>
              </div>
            ) : (
              <div className="flex flex-wrap items-center gap-3">
                {Object.entries(HAZARD_COLORS)
                  .slice(0, 5)
                  .map(([name, color]) => (
                    <span key={name} className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: color }} />
                      <span>{name}</span>
                    </span>
                  ))}
              </div>
            )}
          </div>
        </div>

        {/* Right Side State Inspector */}
        <div className="xl:col-span-3 space-y-4">
          <div className="bg-[#111827] border border-slate-800/90 rounded-xl p-4 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <Eye className="w-3.5 h-3.5 text-cyan-400" />
                Selected State
              </span>
              {activeStateStats && (
                <span className="px-2 py-0.5 rounded bg-cyan-500/15 text-cyan-300 font-mono text-[11px]">
                  {activeStateStats.abbr}
                </span>
              )}
            </div>

            {activeStateStats ? (
              <div className="space-y-3">
                <div>
                  <div className="text-lg font-bold text-white">{activeStateStats.state}</div>
                  <div className="text-xs text-amber-300 font-mono">
                    Reported Loss: {formatUsd(activeStateStats.total_damage_usd)}
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="p-2.5 rounded-lg bg-[#0b101b] border border-slate-800">
                    <div className="text-slate-400 text-[10px]">Total Events</div>
                    <div className="text-sm font-bold text-white font-mono">
                      {formatNumber(activeStateStats.total_events)}
                    </div>
                  </div>
                  <div className="p-2.5 rounded-lg bg-[#0b101b] border border-slate-800">
                    <div className="text-slate-400 text-[10px]">Damage Rate</div>
                    <div className="text-sm font-bold text-cyan-300 font-mono">
                      {formatPct(activeStateStats.positive_rate, 1)}
                    </div>
                  </div>
                  <div className="p-2.5 rounded-lg bg-[#0b101b] border border-slate-800">
                    <div className="text-slate-400 text-[10px]">Positive / $0</div>
                    <div className="text-xs font-mono text-emerald-300">
                      {formatNumber(activeStateStats.positive_damage)} / {formatNumber(activeStateStats.zero_damage)}
                    </div>
                  </div>
                  <div className="p-2.5 rounded-lg bg-[#0b101b] border border-slate-800">
                    <div className="text-slate-400 text-[10px]">Missing Labels</div>
                    <div className="text-xs font-mono text-violet-300">
                      {formatNumber(activeStateStats.unknown_damage)}
                    </div>
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-slate-400 mb-1.5">Top Hazards in {activeStateStats.abbr}</div>
                  <div className="space-y-1">
                    {activeStateStats.top_hazards.map((h) => (
                      <div
                        key={h.name}
                        className="flex items-center justify-between text-xs px-2.5 py-1 rounded bg-[#0b101b] border border-slate-800/80"
                      >
                        <span className="text-slate-200 truncate pr-2">{h.name}</span>
                        <span className="font-mono text-cyan-300">{formatNumber(h.count)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              <div className="text-xs text-slate-400 py-4">
                Click any US state on the 3D map to inspect its NOAA 2024 breakdown.
              </div>
            )}
          </div>

          <div className="bg-[#111827] border border-slate-800/90 rounded-xl p-4 space-y-2">
            <div className="text-xs font-semibold text-white">Highest Property-Loss States</div>
            <div className="space-y-1.5">
              {topStatesList.map((s) => (
                <button
                  key={s.state}
                  onClick={() => setSelectedState(s.state)}
                  className={`w-full text-left px-2.5 py-1.5 rounded-lg text-xs flex items-center justify-between border transition ${
                    selectedState === s.state
                      ? 'bg-cyan-500/15 border-cyan-400/60 text-white'
                      : 'bg-[#0b101b] border-slate-800 text-slate-300 hover:border-slate-700'
                  }`}
                >
                  <span className="truncate">{s.state}</span>
                  <span className="font-mono text-amber-300 shrink-0">{formatUsd(s.total_damage_usd)}</span>
                </button>
              ))}
            </div>
            <div className="pt-2 border-t border-slate-800/80 text-[10px] text-slate-500">
              Drag to rotate · Scroll to zoom · {mapData.non_continental_zones.length} marine/territory zones excluded from 50-state mesh.
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
