import React, { useEffect, useMemo, useState } from 'react';
import {
  Camera,
  Eye,
  Flame,
  Globe,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Tag,
  Waves,
} from 'lucide-react';
import UsaMapCanvas, { CAMERA_PRESETS, HAZARD_COLORS } from '../components/UsaMapCanvas';
import { formatNumber, formatPct, formatUsd } from '../utils/formatters';

const METRIC_MODES = [
  { id: 'damage', label: 'Property Damage (USD)' },
  { id: 'events', label: 'Storm Event Volume' },
  { id: 'rate', label: 'Positive Damage Rate (%)' },
];

const HAZARD_FILTERS = [
  'All',
  'Tornado',
  'Thunderstorm Wind',
  'Hail',
  'Flash Flood',
  'Flood / Rain',
  'Winter / Cold',
];

export default function Usa3DMapPage({ mapData }) {
  const [metricMode, setMetricMode] = useState('damage');
  const [hazardFilter, setHazardFilter] = useState('All');
  const [monthNum, setMonthNum] = useState(0); // 0 = Full Year 2024
  const [isPlaying, setIsPlaying] = useState(false);
  const [showSpikes, setShowSpikes] = useState(true);
  const [showArcs, setShowArcs] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showRings, setShowRings] = useState(true);
  const [cameraPreset, setCameraPreset] = useState('full');
  const [selectedState, setSelectedState] = useState('TEXAS');
  const [hoveredState, setHoveredState] = useState(null);

  // Seasonal replay timer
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

  const activeStateStats = selectedState ? mapData.states?.[selectedState] : null;
  const topStatesList = Object.values(mapData.states || {})
    .sort((a, b) => b.total_damage_usd - a.total_damage_usd)
    .slice(0, 6);

  const months = mapData.months || [];

  return (
    <div className="space-y-4">
      {/* Control Toolbar */}
      <section className="bg-[#111827] border border-slate-800/90 rounded-xl p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <Globe className="w-4 h-4 text-cyan-400" />
              3D USA Storm Impact Terrain — NOAA 2024
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Drag to orbit · Scroll to zoom · Click any state to inspect · {formatNumber(visiblePoints.length)} active spikes · {visibleArcs.length} episode trajectories
            </p>
          </div>

          {/* Elevation Metric Mode */}
          <div className="flex flex-wrap gap-1.5">
            {METRIC_MODES.map((m) => (
              <button
                key={m.id}
                onClick={() => setMetricMode(m.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                  metricMode === m.id
                    ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-400/70'
                    : 'bg-[#0b101b] text-slate-400 border border-slate-800 hover:text-slate-200'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        {/* Hazard Filters + Layer Toggles */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-800/80">
          <div className="flex flex-wrap items-center gap-1.5">
            {HAZARD_FILTERS.map((hz) => {
              const active = hazardFilter === hz;
              const dot = HAZARD_COLORS[hz];
              return (
                <button
                  key={hz}
                  onClick={() => setHazardFilter(hz)}
                  className={`px-2.5 py-1 rounded-full text-[11px] font-medium flex items-center gap-1.5 border transition ${
                    active
                      ? 'bg-slate-800 text-white border-cyan-400/60'
                      : 'bg-[#0b101b] text-slate-400 border-slate-800 hover:text-slate-200'
                  }`}
                >
                  {dot && <span className="w-2 h-2 rounded-full" style={{ backgroundColor: dot }} />}
                  {hz}
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {[
              { active: showSpikes, toggle: () => setShowSpikes(!showSpikes), label: 'Spikes', icon: Flame },
              { active: showArcs, toggle: () => setShowArcs(!showArcs), label: 'Episode Arcs', icon: Sparkles },
              { active: showRings, toggle: () => setShowRings(!showRings), label: '$1M+ Rings', icon: Waves },
              { active: showLabels, toggle: () => setShowLabels(!showLabels), label: 'State Labels', icon: Tag },
            ].map(({ active, toggle, label, icon: Icon }) => (
              <button
                key={label}
                onClick={toggle}
                className={`px-2.5 py-1 rounded-lg text-[11px] font-medium flex items-center gap-1 border transition ${
                  active
                    ? 'bg-violet-500/15 text-violet-300 border-violet-400/50'
                    : 'bg-[#0b101b] text-slate-500 border-slate-800'
                }`}
              >
                <Icon className="w-3 h-3" />
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* Seasonal Month Replay + Camera Presets */}
        <div className="flex flex-wrap items-center justify-between gap-4 pt-2 border-t border-slate-800/80">
          <div className="flex items-center gap-2.5 flex-1 min-w-[260px]">
            <button
              onClick={() => {
                if (!isPlaying && monthNum === 0) setMonthNum(1);
                setIsPlaying(!isPlaying);
              }}
              className="px-3 py-1.5 rounded-lg bg-cyan-500 text-slate-950 font-semibold text-xs flex items-center gap-1.5 hover:bg-cyan-400 transition shrink-0"
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              {isPlaying ? 'Pause' : 'Play 2024'}
            </button>
            <button
              onClick={() => {
                setIsPlaying(false);
                setMonthNum(0);
              }}
              title="Reset to Full Year 2024"
              className="p-1.5 rounded-lg bg-[#0b101b] border border-slate-700 text-slate-300 hover:text-white"
            >
              <RotateCcw className="w-3.5 h-3.5" />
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
              className="flex-1 accent-cyan-400"
            />
            <span className="text-xs font-mono text-cyan-300 w-24 text-right shrink-0">
              {monthNum === 0 ? 'All 2024' : months[monthNum - 1] || `Month ${monthNum}`}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] text-slate-400 flex items-center gap-1 mr-1">
              <Camera className="w-3.5 h-3.5" /> View:
            </span>
            {Object.entries(CAMERA_PRESETS).map(([key, preset]) => (
              <button
                key={key}
                onClick={() => setCameraPreset(key)}
                className={`px-2.5 py-1 rounded text-[11px] border transition ${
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
      </section>

      {/* Main 3D Viewport + State Inspector */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <div className="xl:col-span-9 relative h-[560px] bg-[#070b14] border border-slate-800/90 rounded-xl overflow-hidden shadow-xl">
          <UsaMapCanvas
            mapData={mapData}
            metricMode={metricMode}
            selectedState={selectedState}
            hoveredState={hoveredState}
            onHoverState={setHoveredState}
            onSelectState={setSelectedState}
            visiblePoints={visiblePoints}
            visibleArcs={visibleArcs}
            showSpikes={showSpikes}
            showArcs={showArcs}
            showLabels={showLabels}
            showRings={showRings}
            cameraPreset={cameraPreset}
          />

          {/* Floating High-Contrast State Hover Tooltip */}
          {hoveredState?.stats && (
            <div className="pointer-events-none absolute top-3 left-3 z-20 bg-[#0b101b]/95 border border-cyan-500/40 rounded-lg px-3.5 py-2.5 text-xs shadow-2xl space-y-1">
              <div className="font-semibold text-cyan-300 flex items-center gap-2">
                <span>{hoveredState.stats.state}</span>
                <span className="text-[10px] px-1.5 py-0.2 rounded bg-slate-800 text-slate-300 font-mono">
                  {hoveredState.stats.abbr}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-x-4 gap-y-0.5 text-[11px] font-mono">
                <span className="text-slate-400">Events:</span>
                <span className="text-white text-right">{formatNumber(hoveredState.stats.total_events)}</span>
                <span className="text-slate-400">Positive Damage:</span>
                <span className="text-emerald-300 text-right">{formatNumber(hoveredState.stats.positive_damage)}</span>
                <span className="text-slate-400">Positive Rate:</span>
                <span className="text-cyan-300 text-right">{formatPct(hoveredState.stats.positive_rate, 1)}</span>
                <span className="text-slate-400">Reported Loss:</span>
                <span className="text-amber-300 text-right">{formatUsd(hoveredState.stats.total_damage_usd)}</span>
              </div>
            </div>
          )}

          {/* Bottom-Left Color Legend */}
          <div className="pointer-events-none absolute bottom-3 left-3 z-10 bg-[#0b101b]/85 border border-slate-800 rounded-lg px-3 py-2 text-[10px] text-slate-300 flex flex-wrap items-center gap-3">
            <span className="text-slate-400 font-semibold uppercase">Elevation:</span>
            <div className="flex items-center gap-1.5">
              <span>Low</span>
              <span className="w-20 h-2 rounded-full bg-gradient-to-r from-[#13213c] via-[#22d3ee] to-[#f59e0b]" />
              <span>Peak</span>
            </div>
            <span className="text-slate-500">|</span>
            <span>{mapData.note}</span>
          </div>
        </div>

        {/* Right Side State Inspector & Top States */}
        <div className="xl:col-span-3 space-y-4">
          <div className="bg-[#111827] border border-slate-800/90 rounded-xl p-4 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <Eye className="w-3.5 h-3.5 text-cyan-400" />
                State Inspector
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
                    Total Loss: {formatUsd(activeStateStats.total_damage_usd)}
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
                    <div className="text-slate-400 text-[10px]">Positive Rate</div>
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
                    <div className="text-slate-400 text-[10px]">Missing Damage</div>
                    <div className="text-xs font-mono text-violet-300">
                      {formatNumber(activeStateStats.unknown_damage)}
                    </div>
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-slate-400 mb-1.5">Dominant Hazards in {activeStateStats.abbr}</div>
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
                Click any 3D US state mesh to inspect its 2024 NOAA storm breakdown.
              </div>
            )}
          </div>

          {/* Top Loss States Quick Jump */}
          <div className="bg-[#111827] border border-slate-800/90 rounded-xl p-4 space-y-2.5">
            <div className="text-xs font-semibold text-white">Top Reported Damage States</div>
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
              Excluded from 50-state mesh: {mapData.non_continental_zones.length} marine &amp; territory zones (e.g., Gulf of Mexico, Puerto Rico).
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
