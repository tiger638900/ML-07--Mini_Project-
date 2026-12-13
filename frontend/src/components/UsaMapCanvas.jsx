import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Html, Line, OrbitControls } from '@react-three/drei';
import { geoAlbersUsa, geoPath } from 'd3-geo';
import { feature } from 'topojson-client';
import statesAtlas from 'us-atlas/states-10m.json';

const MAP_SCALE = 0.028;

export const HAZARD_COLORS = {
  Tornado: '#f43f5e',
  'Thunderstorm Wind': '#22d3ee',
  Hail: '#fbbf24',
  'Flash Flood': '#3b82f6',
  'Flood / Rain': '#6366f1',
  'Winter / Cold': '#a78bfa',
  Other: '#34d399',
};

export const CAMERA_PRESETS = {
  full: { label: 'USA Overview', pos: [0, 13.5, 14.5], target: [0, 0.2, 0.3] },
  alley: { label: 'Central Plains', pos: [-1.2, 7.2, 7.8], target: [-0.7, 0.3, 1.0] },
  east: { label: 'East Coast', pos: [9.5, 7.6, 8.0], target: [5.5, 0.3, -0.2] },
  top: { label: 'Top-Down', pos: [0, 20.0, 2.0], target: [0, 0, 0] },
};

// States large enough for permanent clean abbreviation labels without overlap
const MAJOR_LABEL_STATES = new Set([
  'WA', 'OR', 'CA', 'NV', 'ID', 'MT', 'WY', 'UT', 'AZ', 'CO', 'NM',
  'ND', 'SD', 'NE', 'KS', 'OK', 'TX', 'MN', 'IA', 'MO', 'AR', 'LA',
  'WI', 'IL', 'MI', 'IN', 'OH', 'KY', 'TN', 'MS', 'AL', 'GA', 'FL',
  'SC', 'NC', 'VA', 'PA', 'NY', 'ME', 'AK', 'HI',
]);

function interpolateChoroplethColor(t) {
  const c = new THREE.Color();
  const clamped = Math.max(0, Math.min(1, t));
  if (clamped < 0.35) {
    c.lerpColors(new THREE.Color('#162238'), new THREE.Color('#0c4a6e'), clamped / 0.35);
  } else if (clamped < 0.7) {
    c.lerpColors(new THREE.Color('#0c4a6e'), new THREE.Color('#0284c7'), (clamped - 0.35) / 0.35);
  } else {
    c.lerpColors(new THREE.Color('#0284c7'), new THREE.Color('#f59e0b'), (clamped - 0.7) / 0.3);
  }
  return c;
}

function buildStateGeometries() {
  const projection = geoAlbersUsa().scale(1000).translate([0, 0]);
  const pathGen = geoPath(projection);
  const geo = feature(statesAtlas, statesAtlas.objects.states);

  const items = [];
  for (const feat of geo.features) {
    const rawName = (feat.properties?.name || '').toUpperCase();
    if (!rawName) continue;

    const polys =
      feat.geometry.type === 'Polygon'
        ? [feat.geometry.coordinates]
        : feat.geometry.type === 'MultiPolygon'
        ? feat.geometry.coordinates
        : [];

    const shapes = [];
    const borderLoops = [];

    for (const poly of polys) {
      if (!poly.length) continue;
      const outer = poly[0];
      const pts2d = [];
      for (const coord of outer) {
        const p = projection(coord);
        if (!p) continue;
        const x = p[0] * MAP_SCALE;
        const yShape = -(p[1] * MAP_SCALE);
        if (
          pts2d.length === 0 ||
          Math.hypot(x - pts2d[pts2d.length - 1].x, yShape - pts2d[pts2d.length - 1].y) > 0.004
        ) {
          pts2d.push(new THREE.Vector2(x, yShape));
        }
      }
      if (pts2d.length < 3) continue;

      const shape = new THREE.Shape(pts2d);
      for (let h = 1; h < poly.length; h++) {
        const holePts = [];
        for (const coord of poly[h]) {
          const p = projection(coord);
          if (!p) continue;
          holePts.push(new THREE.Vector2(p[0] * MAP_SCALE, -(p[1] * MAP_SCALE)));
        }
        if (holePts.length >= 3) {
          shape.holes.push(new THREE.Path(holePts));
        }
      }
      shapes.push(shape);

      const loopPts = pts2d.map((v) => [v.x, 0, -v.y]);
      loopPts.push([pts2d[0].x, 0, -pts2d[0].y]);
      borderLoops.push(loopPts);
    }

    if (!shapes.length) continue;

    // Zero outward bevel prevents neighboring states from overlapping/clipping along borders
    const geometry = new THREE.ExtrudeGeometry(shapes, {
      depth: 1.0,
      bevelEnabled: false,
      curveSegments: 4,
    });

    const c2d = pathGen.centroid(feat);
    const centroid =
      c2d && Number.isFinite(c2d[0]) && Number.isFinite(c2d[1])
        ? [c2d[0] * MAP_SCALE, c2d[1] * MAP_SCALE]
        : [0, 0];

    items.push({
      name: rawName,
      geometry,
      borderLoops,
      centroid,
    });
  }

  return { projection, states: items };
}

function StateMesh({
  item,
  stats,
  targetHeight,
  heatNorm,
  isSelected,
  isHovered,
  showLabels,
  flatBase,
  onHover,
  onSelect,
}) {
  const meshRef = useRef();
  const borderGroupRef = useRef();
  const labelRef = useRef();

  const materials = useMemo(() => {
    const topColor = isSelected
      ? new THREE.Color('#0ea5e9')
      : flatBase
      ? new THREE.Color('#131d31')
      : interpolateChoroplethColor(heatNorm);

    const topMat = new THREE.MeshStandardMaterial({
      color: topColor,
      roughness: 0.52,
      metalness: 0.16,
      emissive: isSelected ? '#0284c7' : isHovered ? '#1e3a5f' : '#060c18',
      emissiveIntensity: isSelected ? 0.38 : isHovered ? 0.35 : 0.12,
    });

    // Darker architectural side walls create crisp step contrast between states
    const sideMat = new THREE.MeshStandardMaterial({
      color: isSelected ? '#0369a1' : '#0a1220',
      roughness: 0.72,
      metalness: 0.3,
    });

    return [topMat, sideMat];
  }, [heatNorm, isSelected, isHovered, flatBase]);

  useEffect(() => {
    return () => {
      materials.forEach((m) => m.dispose());
    };
  }, [materials]);

  useFrame((_, delta) => {
    const step = Math.min(1, delta * 8);
    if (meshRef.current) {
      const nextH = THREE.MathUtils.lerp(meshRef.current.scale.z, targetHeight, step);
      meshRef.current.scale.z = nextH;
      if (borderGroupRef.current) {
        borderGroupRef.current.position.y = nextH + 0.008;
      }
      if (labelRef.current) {
        labelRef.current.position.y = nextH + 0.12;
      }
    }
  });

  const abbr = stats?.abbr || item.name.slice(0, 2);
  const shouldShowLabel =
    showLabels && stats && (MAJOR_LABEL_STATES.has(abbr) || isSelected || isHovered);

  return (
    <group>
      <mesh
        ref={meshRef}
        geometry={item.geometry}
        material={materials}
        rotation={[-Math.PI / 2, 0, 0]}
        scale={[1, 1, targetHeight]}
        castShadow
        receiveShadow
        onPointerOver={(e) => {
          e.stopPropagation();
          onHover({ name: item.name, stats });
        }}
        onPointerMove={(e) => {
          e.stopPropagation();
          onHover({ name: item.name, stats });
        }}
        onPointerOut={(e) => {
          e.stopPropagation();
          onHover(null);
        }}
        onClick={(e) => {
          e.stopPropagation();
          onSelect(isSelected ? null : item.name);
        }}
      />

      <group ref={borderGroupRef} position={[0, targetHeight + 0.008, 0]}>
        {item.borderLoops.map((pts, idx) => (
          <Line
            key={idx}
            points={pts}
            color={isSelected ? '#fde047' : isHovered ? '#67e8f9' : '#64748b'}
            lineWidth={isSelected ? 2.2 : isHovered ? 1.8 : 1.1}
            transparent
            opacity={isSelected || isHovered ? 1.0 : 0.78}
          />
        ))}
      </group>

      {shouldShowLabel && (
        <group ref={labelRef} position={[item.centroid[0], targetHeight + 0.12, item.centroid[1]]}>
          <Html center distanceFactor={15} style={{ pointerEvents: 'none' }}>
            <span
              className={`px-1 py-0.5 rounded text-[9px] font-mono font-semibold select-none ${
                isSelected
                  ? 'bg-amber-400 text-slate-950 shadow-md'
                  : isHovered
                  ? 'bg-cyan-400 text-slate-950 shadow-md'
                  : 'text-slate-200/90 drop-shadow-[0_1px_2px_rgba(0,0,0,0.95)]'
              }`}
            >
              {abbr}
            </span>
          </Html>
        </group>
      )}
    </group>
  );
}

function StormMarkers({ points, projection, stateHeightByAbbr }) {
  const meshRef = useRef();
  const maxCount = Math.max(1, points.length);

  const projectedData = useMemo(() => {
    const out = [];
    for (const pt of points) {
      const p = projection([pt.lon, pt.lat]);
      if (!p) continue;
      const x = p[0] * MAP_SCALE;
      const z = p[1] * MAP_SCALE;
      const baseH = stateHeightByAbbr.get(pt.st) ?? 0.16;
      const usd = pt.usd && pt.usd > 0 ? pt.usd : 0;
      const spikeH = usd > 0 ? 0.12 + Math.log1p(usd) * 0.055 : 0.09;
      const color = new THREE.Color(HAZARD_COLORS[pt.hz] || HAZARD_COLORS.Other);
      out.push({ x, z, baseH, spikeH, color });
    }
    return out;
  }, [points, projection, stateHeightByAbbr]);

  useEffect(() => {
    if (!meshRef.current) return;
    const dummy = new THREE.Object3D();
    projectedData.forEach((d, i) => {
      dummy.position.set(d.x, d.baseH + d.spikeH / 2 + 0.01, d.z);
      dummy.scale.set(1, d.spikeH, 1);
      dummy.updateMatrix();
      meshRef.current.setMatrixAt(i, dummy.matrix);
      meshRef.current.setColorAt(i, d.color);
    });
    meshRef.current.count = projectedData.length;
    meshRef.current.instanceMatrix.needsUpdate = true;
    if (meshRef.current.instanceColor) {
      meshRef.current.instanceColor.needsUpdate = true;
    }
  }, [projectedData]);

  if (!points.length) return null;

  return (
    <instancedMesh ref={meshRef} args={[null, null, maxCount]}>
      <cylinderGeometry args={[0.02, 0.032, 1, 8]} />
      <meshStandardMaterial color="#ffffff" roughness={0.25} metalness={0.15} />
    </instancedMesh>
  );
}

function EpisodeArcsLayer({ arcs, projection, stateHeightByAbbr }) {
  const pulseRefs = useRef([]);

  const preparedArcs = useMemo(() => {
    return arcs
      .slice(0, 18) // Keep trajectories uncluttered and legible
      .map((arc, idx) => {
        const p1 = projection([arc.from_lon, arc.from_lat]);
        const p2 = projection([arc.to_lon, arc.to_lat]);
        if (!p1 || !p2) return null;

        const x1 = p1[0] * MAP_SCALE;
        const z1 = p1[1] * MAP_SCALE;
        const x2 = p2[0] * MAP_SCALE;
        const z2 = p2[1] * MAP_SCALE;

        const y1 = (stateHeightByAbbr.get(arc.from_state) ?? 0.16) + 0.04;
        const y2 = (stateHeightByAbbr.get(arc.to_state) ?? 0.16) + 0.04;
        const dist = Math.hypot(x2 - x1, z2 - z1);
        const peakY = Math.max(y1, y2) + 0.55 + dist * 0.42;

        const curve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(x1, y1, z1),
          new THREE.Vector3((x1 + x2) / 2, peakY, (z1 + z2) / 2),
          new THREE.Vector3(x2, y2, z2)
        );
        const curvePts = curve.getPoints(32).map((v) => [v.x, v.y, v.z]);
        return {
          id: arc.episode_id,
          curve,
          curvePts,
          start: [x1, y1, z1],
          end: [x2, y2, z2],
          color: HAZARD_COLORS[arc.hazard] || '#22d3ee',
          speed: 0.28 + (idx % 4) * 0.04,
          offset: (idx * 0.19) % 1,
        };
      })
      .filter(Boolean);
  }, [arcs, projection, stateHeightByAbbr]);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    preparedArcs.forEach((a, idx) => {
      const orb = pulseRefs.current[idx];
      if (!orb) return;
      const u = (t * a.speed + a.offset) % 1;
      orb.position.copy(a.curve.getPoint(u));
    });
  });

  if (!preparedArcs.length) return null;

  return (
    <group>
      {preparedArcs.map((a, idx) => (
        <group key={a.id}>
          <Line points={a.curvePts} color={a.color} lineWidth={1.8} transparent opacity={0.75} />
          <mesh position={a.start}>
            <sphereGeometry args={[0.045, 10, 10]} />
            <meshBasicMaterial color={a.color} />
          </mesh>
          <mesh position={a.end}>
            <sphereGeometry args={[0.045, 10, 10]} />
            <meshBasicMaterial color="#ffffff" />
          </mesh>
          <mesh
            ref={(el) => {
              pulseRefs.current[idx] = el;
            }}
          >
            <sphereGeometry args={[0.06, 12, 12]} />
            <meshBasicMaterial color="#ffffff" />
          </mesh>
        </group>
      ))}
    </group>
  );
}

function CameraRig({ presetKey, controlsRef }) {
  const { camera } = useThree();
  const glidedRef = useRef(true);
  const lastPresetRef = useRef(presetKey);

  useEffect(() => {
    if (lastPresetRef.current !== presetKey) {
      lastPresetRef.current = presetKey;
      glidedRef.current = true;
    }
  }, [presetKey]);

  useFrame((_, delta) => {
    if (!glidedRef.current || !controlsRef.current) return;
    const preset = CAMERA_PRESETS[presetKey] || CAMERA_PRESETS.full;
    const targetPos = new THREE.Vector3(...preset.pos);
    const targetLook = new THREE.Vector3(...preset.target);
    const step = Math.min(1, delta * 5);
    camera.position.lerp(targetPos, step);
    controlsRef.current.target.lerp(targetLook, step);
    controlsRef.current.update();
    if (camera.position.distanceTo(targetPos) < 0.08) {
      glidedRef.current = false;
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      enableDamping
      dampingFactor={0.07}
      minDistance={5}
      maxDistance={30}
      maxPolarAngle={Math.PI / 2.15}
      onStart={() => {
        glidedRef.current = false;
      }}
    />
  );
}

export default function UsaMapCanvas({
  mapData,
  viewMode,
  metricMode,
  selectedState,
  hoveredState,
  onHoverState,
  onSelectState,
  visiblePoints,
  visibleArcs,
  showLabels,
  cameraPreset,
}) {
  const controlsRef = useRef();
  const { projection, states: geoStates } = useMemo(() => buildStateGeometries(), []);

  const isFlatBase = viewMode !== 'states';

  const { stateMetrics, stateHeightByAbbr } = useMemo(() => {
    const rawMap = mapData?.states || {};
    const values = Object.values(rawMap).map((s) => {
      if (metricMode === 'damage') return Math.log1p(s.total_damage_usd || 0);
      if (metricMode === 'events') return s.total_events || 0;
      return (s.positive_rate || 0) * 100;
    });
    const maxVal = Math.max(1, ...values);

    const byName = new Map();
    const byAbbr = new Map();

    for (const [name, s] of Object.entries(rawMap)) {
      let val = 0;
      if (metricMode === 'damage') val = Math.log1p(s.total_damage_usd || 0);
      else if (metricMode === 'events') val = s.total_events || 0;
      else val = (s.positive_rate || 0) * 100;

      const norm = Math.max(0, Math.min(1, val / maxVal));
      // Controlled, structured step height so tall states never obscure neighboring states
      const height = isFlatBase ? 0.16 : 0.15 + norm * 0.62;
      byName.set(name, { stats: s, norm, height });
      byAbbr.set(s.abbr, height);
    }
    return { stateMetrics: byName, stateHeightByAbbr: byAbbr };
  }, [mapData, metricMode, isFlatBase]);

  // In 'states' mode show only top major $5M+ landmarks; in 'hotspots' show filtered spikes cleanly
  const displayedPoints = useMemo(() => {
    if (viewMode === 'states') {
      return visiblePoints.filter((p) => (p.usd || 0) >= 5_000_000).slice(0, 60);
    }
    if (viewMode === 'hotspots') {
      return visiblePoints.slice(0, 900);
    }
    return [];
  }, [viewMode, visiblePoints]);

  return (
    <Canvas
      shadows
      dpr={[1, 2]}
      camera={{ position: CAMERA_PRESETS.full.pos, fov: 40 }}
      gl={{ antialias: true }}
      onPointerMissed={() => onSelectState(null)}
    >
      <color attach="background" args={['#080d18']} />

      {/* Clean Architectural Studio Lighting */}
      <hemisphereLight args={['#cbd5e1', '#0f172a', 0.65]} />
      <directionalLight
        position={[10, 18, 12]}
        intensity={1.25}
        color="#ffffff"
        castShadow
        shadow-mapSize={[1024, 1024]}
      />
      <directionalLight position={[-12, 10, -8]} intensity={0.45} color="#38bdf8" />

      {/* Ground Map Pedestal */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.015, 0]} receiveShadow>
        <planeGeometry args={[52, 52]} />
        <meshStandardMaterial color="#070b14" roughness={0.95} metalness={0.05} />
      </mesh>
      <gridHelper args={[32, 32, '#1e293b', '#0f172a']} position={[0, 0.001, 0]} />

      {/* Extruded US States with Sharp Edge Borders */}
      {geoStates.map((item) => {
        const entry = stateMetrics.get(item.name);
        return (
          <StateMesh
            key={item.name}
            item={item}
            stats={entry?.stats}
            targetHeight={entry?.height ?? 0.15}
            heatNorm={entry?.norm ?? 0}
            isSelected={selectedState === item.name}
            isHovered={hoveredState?.name === item.name}
            showLabels={showLabels}
            flatBase={isFlatBase}
            onHover={onHoverState}
            onSelect={onSelectState}
          />
        );
      })}

      {/* Structured Storm Markers */}
      {displayedPoints.length > 0 && (
        <StormMarkers
          points={displayedPoints}
          projection={projection}
          stateHeightByAbbr={stateHeightByAbbr}
        />
      )}

      {/* Clean Real NOAA Episode Progression Arcs */}
      {viewMode === 'arcs' && (
        <EpisodeArcsLayer
          arcs={visibleArcs}
          projection={projection}
          stateHeightByAbbr={stateHeightByAbbr}
        />
      )}

      <CameraRig presetKey={cameraPreset} controlsRef={controlsRef} />
    </Canvas>
  );
}
