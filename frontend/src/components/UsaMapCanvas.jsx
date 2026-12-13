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
  full: { label: 'Full USA', pos: [0, 14.5, 16.5], target: [0, 0.3, 0.4] },
  alley: { label: 'Tornado Alley', pos: [-1.5, 6.8, 7.6], target: [-0.8, 0.5, 1.2] },
  east: { label: 'East Coast', pos: [10.5, 7.5, 8.2], target: [6.0, 0.5, -0.2] },
  midwest: { label: 'Midwest', pos: [2.2, 7.2, 6.2], target: [1.5, 0.5, -1.2] },
  top: { label: 'Top-Down 2.5D', pos: [0, 21.5, 2.2], target: [0, 0, 0] },
};

function interpolateHeatColor(t) {
  const c = new THREE.Color();
  const clamped = Math.max(0, Math.min(1, t));
  if (clamped < 0.33) {
    c.lerpColors(new THREE.Color('#13213c'), new THREE.Color('#0284c7'), clamped / 0.33);
  } else if (clamped < 0.68) {
    c.lerpColors(new THREE.Color('#0284c7'), new THREE.Color('#22d3ee'), (clamped - 0.33) / 0.35);
  } else {
    c.lerpColors(new THREE.Color('#22d3ee'), new THREE.Color('#f59e0b'), (clamped - 0.68) / 0.32);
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

      // 3D border loop in XZ plane (y=0 local; shifted by state height)
      const loopPts = pts2d.map((v) => [v.x, 0, -v.y]);
      loopPts.push([pts2d[0].x, 0, -pts2d[0].y]);
      borderLoops.push(loopPts);
    }

    if (!shapes.length) continue;

    const geometry = new THREE.ExtrudeGeometry(shapes, {
      depth: 1.0,
      bevelEnabled: true,
      bevelThickness: 0.014,
      bevelSize: 0.012,
      bevelSegments: 2,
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
  onHover,
  onSelect,
}) {
  const meshRef = useRef();
  const borderGroupRef = useRef();
  const labelRef = useRef();

  const baseColor = useMemo(() => interpolateHeatColor(heatNorm), [heatNorm]);

  useFrame((_, delta) => {
    const step = Math.min(1, delta * 7);
    if (meshRef.current) {
      const nextH = THREE.MathUtils.lerp(meshRef.current.scale.z, targetHeight, step);
      meshRef.current.scale.z = nextH;
      if (borderGroupRef.current) {
        borderGroupRef.current.position.y = nextH + 0.022;
      }
      if (labelRef.current) {
        labelRef.current.position.y = nextH + 0.24;
      }
    }
  });

  const tinyLabelStates = new Set(['RI', 'DE', 'DC', 'CT', 'NJ', 'MA', 'MD', 'NH', 'VT']);
  const abbr = stats?.abbr || item.name.slice(0, 2);

  return (
    <group>
      <mesh
        ref={meshRef}
        geometry={item.geometry}
        rotation={[-Math.PI / 2, 0, 0]}
        scale={[1, 1, targetHeight]}
        castShadow
        receiveShadow
        onPointerOver={(e) => {
          e.stopPropagation();
          onHover({ name: item.name, stats, clientX: e.clientX, clientY: e.clientY });
        }}
        onPointerMove={(e) => {
          e.stopPropagation();
          onHover({ name: item.name, stats, clientX: e.clientX, clientY: e.clientY });
        }}
        onPointerOut={(e) => {
          e.stopPropagation();
          onHover(null);
        }}
        onClick={(e) => {
          e.stopPropagation();
          onSelect(isSelected ? null : item.name);
        }}
      >
        <meshStandardMaterial
          color={isSelected ? '#38bdf8' : baseColor}
          roughness={0.38}
          metalness={0.28}
          emissive={isSelected ? '#0ea5e9' : isHovered ? '#22d3ee' : '#081226'}
          emissiveIntensity={isSelected ? 0.45 : isHovered ? 0.28 : 0.18}
        />
      </mesh>

      <group ref={borderGroupRef} position={[0, targetHeight + 0.022, 0]}>
        {item.borderLoops.map((pts, idx) => (
          <Line
            key={idx}
            points={pts}
            color={isSelected ? '#facc15' : isHovered ? '#67e8f9' : '#38bdf8'}
            lineWidth={isSelected ? 1.8 : 0.85}
            transparent
            opacity={isSelected ? 0.95 : isHovered ? 0.85 : 0.35}
          />
        ))}
      </group>

      {showLabels && stats && !tinyLabelStates.has(abbr) && (
        <group ref={labelRef} position={[item.centroid[0], targetHeight + 0.24, item.centroid[1]]}>
          <Html center distanceFactor={16} style={{ pointerEvents: 'none' }}>
            <span
              className={`px-1.5 py-0.5 rounded text-[9px] font-mono font-semibold tracking-tight select-none ${
                isSelected
                  ? 'bg-amber-400 text-slate-950 shadow'
                  : 'bg-[#0b101b]/80 text-slate-200 border border-slate-700/70'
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

function StormSpikes({ points, projection, stateHeightByAbbr }) {
  const meshRef = useRef();
  const maxCount = Math.max(1, points.length);

  const projectedData = useMemo(() => {
    const out = [];
    for (const pt of points) {
      const p = projection([pt.lon, pt.lat]);
      if (!p) continue;
      const x = p[0] * MAP_SCALE;
      const z = p[1] * MAP_SCALE;
      const baseH = stateHeightByAbbr.get(pt.st) ?? 0.22;
      const usd = pt.usd && pt.usd > 0 ? pt.usd : 0;
      const spikeH = usd > 0 ? 0.14 + Math.log1p(usd) * 0.075 : 0.08;
      const color = new THREE.Color(HAZARD_COLORS[pt.hz] || HAZARD_COLORS.Other);
      out.push({ x, z, baseH, spikeH, color });
    }
    return out;
  }, [points, projection, stateHeightByAbbr]);

  useEffect(() => {
    if (!meshRef.current) return;
    const dummy = new THREE.Object3D();
    projectedData.forEach((d, i) => {
      dummy.position.set(d.x, d.baseH + d.spikeH / 2 + 0.02, d.z);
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
      <cylinderGeometry args={[0.018, 0.036, 1, 6]} />
      <meshStandardMaterial
        color="#ffffff"
        roughness={0.25}
        metalness={0.2}
        emissive="#1e293b"
        emissiveIntensity={0.45}
      />
    </instancedMesh>
  );
}

function MajorShockwaveRings({ points, projection, stateHeightByAbbr }) {
  const groupRef = useRef();

  const rings = useMemo(() => {
    return points
      .filter((pt) => (pt.usd || 0) >= 1_000_000)
      .slice(0, 35)
      .map((pt, idx) => {
        const p = projection([pt.lon, pt.lat]);
        if (!p) return null;
        return {
          id: idx,
          x: p[0] * MAP_SCALE,
          z: p[1] * MAP_SCALE,
          y: (stateHeightByAbbr.get(pt.st) ?? 0.25) + 0.03,
          color: HAZARD_COLORS[pt.hz] || '#f43f5e',
          phase: idx * 0.45,
        };
      })
      .filter(Boolean);
  }, [points, projection, stateHeightByAbbr]);

  useFrame(({ clock }) => {
    if (!groupRef.current) return;
    const t = clock.getElapsedTime();
    groupRef.current.children.forEach((child, idx) => {
      const r = rings[idx];
      if (!r) return;
      const cycle = (t * 0.8 + r.phase) % 1;
      const scale = 0.6 + cycle * 1.9;
      child.scale.set(scale, scale, 1);
      if (child.material) {
        child.material.opacity = (1 - cycle) * 0.8;
      }
    });
  });

  if (!rings.length) return null;

  return (
    <group ref={groupRef}>
      {rings.map((r) => (
        <mesh key={r.id} position={[r.x, r.y, r.z]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.07, 0.115, 24]} />
          <meshBasicMaterial color={r.color} transparent opacity={0.75} side={THREE.DoubleSide} />
        </mesh>
      ))}
    </group>
  );
}

function EpisodeArcsLayer({ arcs, projection, stateHeightByAbbr }) {
  const pulseRefs = useRef([]);

  const preparedArcs = useMemo(() => {
    return arcs
      .map((arc, idx) => {
        const p1 = projection([arc.from_lon, arc.from_lat]);
        const p2 = projection([arc.to_lon, arc.to_lat]);
        if (!p1 || !p2) return null;

        const x1 = p1[0] * MAP_SCALE;
        const z1 = p1[1] * MAP_SCALE;
        const x2 = p2[0] * MAP_SCALE;
        const z2 = p2[1] * MAP_SCALE;

        const y1 = (stateHeightByAbbr.get(arc.from_state) ?? 0.28) + 0.08;
        const y2 = (stateHeightByAbbr.get(arc.to_state) ?? 0.28) + 0.08;
        const dist = Math.hypot(x2 - x1, z2 - z1);
        const peakY = Math.max(y1, y2) + 0.55 + dist * 0.35;

        const curve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(x1, y1, z1),
          new THREE.Vector3((x1 + x2) / 2, peakY, (z1 + z2) / 2),
          new THREE.Vector3(x2, y2, z2)
        );
        const curvePts = curve.getPoints(28).map((v) => [v.x, v.y, v.z]);
        return {
          id: arc.episode_id,
          curve,
          curvePts,
          color: HAZARD_COLORS[arc.hazard] || '#22d3ee',
          speed: 0.22 + (idx % 5) * 0.04,
          offset: (idx * 0.17) % 1,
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
      const pos = a.curve.getPoint(u);
      orb.position.copy(pos);
    });
  });

  if (!preparedArcs.length) return null;

  return (
    <group>
      {preparedArcs.map((a, idx) => (
        <group key={a.id}>
          <Line
            points={a.curvePts}
            color={a.color}
            lineWidth={1.35}
            transparent
            opacity={0.55}
          />
          <mesh
            ref={(el) => {
              pulseRefs.current[idx] = el;
            }}
          >
            <sphereGeometry args={[0.055, 10, 10]} />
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
    const step = Math.min(1, delta * 4.5);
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
      minDistance={4.5}
      maxDistance={32}
      maxPolarAngle={Math.PI / 2.08}
      onStart={() => {
        glidedRef.current = false;
      }}
    />
  );
}

export default function UsaMapCanvas({
  mapData,
  metricMode,
  selectedState,
  hoveredState,
  onHoverState,
  onSelectState,
  visiblePoints,
  visibleArcs,
  showSpikes,
  showArcs,
  showLabels,
  showRings,
  cameraPreset,
}) {
  const controlsRef = useRef();
  const { projection, states: geoStates } = useMemo(() => buildStateGeometries(), []);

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
      const height = 0.14 + norm * 1.15;
      byName.set(name, { stats: s, norm, height });
      byAbbr.set(s.abbr, height);
    }
    return { stateMetrics: byName, stateHeightByAbbr: byAbbr };
  }, [mapData, metricMode]);

  return (
    <Canvas
      shadows
      dpr={[1, 2]}
      camera={{ position: CAMERA_PRESETS.full.pos, fov: 42 }}
      gl={{ antialias: true }}
      onPointerMissed={() => onSelectState(null)}
    >
      <color attach="background" args={['#070b14']} />
      <fog attach="fog" args={['#070b14', 24, 48]} />

      {/* Studio Three-Point Lighting */}
      <ambientLight intensity={0.48} />
      <directionalLight
        position={[12, 20, 12]}
        intensity={1.35}
        color="#f8fafc"
        castShadow
        shadow-mapSize={[1024, 1024]}
      />
      <directionalLight position={[-14, 10, -10]} intensity={0.75} color="#22d3ee" />
      <pointLight position={[0, 8, 2]} intensity={0.55} color="#a78bfa" />

      {/* Ground Pedestal & Subtle Coordinate Grid */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.02, 0]} receiveShadow>
        <planeGeometry args={[64, 64]} />
        <meshStandardMaterial color="#060a12" roughness={0.9} metalness={0.1} />
      </mesh>
      <gridHelper args={[36, 36, '#1e293b', '#0f172a']} position={[0, 0.002, 0]} />

      {/* Extruded 3D US States */}
      {geoStates.map((item) => {
        const entry = stateMetrics.get(item.name);
        return (
          <StateMesh
            key={item.name}
            item={item}
            stats={entry?.stats}
            targetHeight={entry?.height ?? 0.14}
            heatNorm={entry?.norm ?? 0}
            isSelected={selectedState === item.name}
            isHovered={hoveredState?.name === item.name}
            showLabels={showLabels}
            onHover={onHoverState}
            onSelect={onSelectState}
          />
        );
      })}

      {/* 3D Storm Spikes */}
      {showSpikes && (
        <StormSpikes
          points={visiblePoints}
          projection={projection}
          stateHeightByAbbr={stateHeightByAbbr}
        />
      )}

      {/* Pulsing $1M+ Shockwave Rings */}
      {showRings && (
        <MajorShockwaveRings
          points={visiblePoints}
          projection={projection}
          stateHeightByAbbr={stateHeightByAbbr}
        />
      )}

      {/* Animated Real Episode Storm Arcs */}
      {showArcs && (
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
