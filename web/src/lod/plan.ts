import type { ControlMode, FullbrightMode, LodPreset, QualityPreset } from '../types';
import { clamp3dSettingRadius, clampLodPreset, normalizeDimSlug } from '../types';

const LOD_MIN_CHUNKS = [16, 32, 56] as const;
const LOD_RADIUS_PAD = [8, 20, 44] as const;

export function qualityDprCap(quality: QualityPreset): number {
  return quality === 'low' ? 0.8 : quality === 'ultra' ? 2.0 : 1.25;
}

export function qualityMsaa(quality: QualityPreset): 1 | 4 {
  return quality === 'low' ? 1 : 4;
}

export function extractFrustumPlanes(
  vp: Float32Array,
  zeroToOne: boolean,
  out: Float32Array = new Float32Array(24),
): Float32Array {
  const r00 = vp[0]!, r01 = vp[4]!, r02 = vp[8]!, r03 = vp[12]!;
  const r10 = vp[1]!, r11 = vp[5]!, r12 = vp[9]!, r13 = vp[13]!;
  const r20 = vp[2]!, r21 = vp[6]!, r22 = vp[10]!, r23 = vp[14]!;
  const r30 = vp[3]!, r31 = vp[7]!, r32 = vp[11]!, r33 = vp[15]!;

  out[0] = r30 + r00; out[1] = r31 + r01; out[2] = r32 + r02; out[3] = r33 + r03;
  out[4] = r30 - r00; out[5] = r31 - r01; out[6] = r32 - r02; out[7] = r33 - r03;
  out[8] = r30 + r10; out[9] = r31 + r11; out[10] = r32 + r12; out[11] = r33 + r13;
  out[12] = r30 - r10; out[13] = r31 - r11; out[14] = r32 - r12; out[15] = r33 - r13;
  if (zeroToOne) {
    out[16] = r20; out[17] = r21; out[18] = r22; out[19] = r23;
  } else {
    out[16] = r30 + r20; out[17] = r31 + r21; out[18] = r32 + r22; out[19] = r33 + r23;
  }
  out[20] = r30 - r20; out[21] = r31 - r21; out[22] = r32 - r22; out[23] = r33 - r23;
  return out;
}

export function aabbInFrustum(
  planes: Float32Array,
  bounds: Float32Array | readonly number[],
): boolean {
  if (bounds.length < 6) return false;
  const minX = bounds[0]!;
  const minY = bounds[1]!;
  const minZ = bounds[2]!;
  const maxX = bounds[3]!;
  const maxY = bounds[4]!;
  const maxZ = bounds[5]!;
  if (maxX < minX || maxY < minY || maxZ < minZ) return false;

  for (let p = 0; p < 24; p += 4) {
    const a = planes[p]!;
    const b = planes[p + 1]!;
    const c = planes[p + 2]!;
    const d = planes[p + 3]!;
    const px = a >= 0 ? maxX : minX;
    const py = b >= 0 ? maxY : minY;
    const pz = c >= 0 ? maxZ : minZ;
    if (a * px + b * py + c * pz + d < 0) return false;
  }
  return true;
}

export function intersectRayAabb(
  origin: readonly [number, number, number],
  dir: readonly [number, number, number],
  bounds: Float32Array | readonly number[],
): number | null {
  if (bounds.length < 6) return null;
  if (bounds[3]! < bounds[0]! || bounds[4]! < bounds[1]! || bounds[5]! < bounds[2]!) return null;
  let tMin = -Infinity;
  let tMax = Infinity;
  for (let axis = 0; axis < 3; axis++) {
    const min = bounds[axis]!;
    const max = bounds[axis + 3]!;
    const o = origin[axis]!;
    const d = dir[axis]!;
    if (Math.abs(d) < 1e-8) {
      if (o < min || o > max) return null;
      continue;
    }
    const inv = 1 / d;
    let t1 = (min - o) * inv;
    let t2 = (max - o) * inv;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return null;
  }
  if (tMax < 0) return null;
  return tMin >= 0 ? tMin : 0;
}

export function projectWorldToScreen(
  vp: Float32Array,
  wx: number,
  wy: number,
  wz: number,
  width: number,
  height: number,
  zeroToOne: boolean,
): { x: number; y: number; depth: number } | null {
  const cx = vp[0]! * wx + vp[4]! * wy + vp[8]! * wz + vp[12]!;
  const cy = vp[1]! * wx + vp[5]! * wy + vp[9]! * wz + vp[13]!;
  const cz = vp[2]! * wx + vp[6]! * wy + vp[10]! * wz + vp[14]!;
  const cw = vp[3]! * wx + vp[7]! * wy + vp[11]! * wz + vp[15]!;
  if (!Number.isFinite(cw) || cw <= 1e-4) return null;
  const ndcX = cx / cw;
  const ndcY = cy / cw;
  const ndcZ = cz / cw;
  if (zeroToOne ? ndcZ < 0 || ndcZ > 1 : ndcZ < -1 || ndcZ > 1) return null;
  return {
    x: (ndcX * 0.5 + 0.5) * width,
    y: (0.5 - ndcY * 0.5) * height,
    depth: cw,
  };
}

export interface LightingResult {
  sun: [number, number, number, number];
  sky: [number, number, number];
}

export function computeLighting(
  dim: string,
  night: boolean,
  fullbrightMode: FullbrightMode = 'auto',
): LightingResult {
  const d = normalizeDimSlug(dim);
  const fullbright =
    fullbrightMode === 'on'
      ? 1.0
      : fullbrightMode === 'off'
        ? 0.0
        : d === 'the_end' && !night
          ? 1.0
          : 0.0;

  let intensity: number;
  if (fullbright >= 0.5) {
    intensity = 1.0;
  } else if (d === 'the_end') {
    intensity = night ? 0.82 : 1.0;
  } else {
    intensity = night ? 0.32 : 1.0;
  }

  let sky: [number, number, number];
  if (d === 'the_end') {
    sky = fullbright >= 0.5 ? [0.36, 0.28, 0.44] : [0.06, 0.04, 0.09];
  } else if (d === 'the_nether') {
    sky = fullbright >= 0.5 ? [0.38, 0.14, 0.12] : night ? [0.12, 0.03, 0.03] : [0.22, 0.06, 0.05];
  } else {
    sky = fullbright >= 0.5 || !night ? [0.38, 0.62, 0.92] : [0.03, 0.05, 0.1];
  }

  return {
    sun: [1e6, 0.85, fullbright, intensity],
    sky,
  };
}

export function computeCameraVectors(yaw: number, pitch: number): {
  forward: [number, number, number];
  right: [number, number, number];
  flatForward: [number, number];
} {
  const cp = Math.cos(pitch);
  return {
    forward: [-Math.sin(yaw) * cp, -Math.sin(pitch), -Math.cos(yaw) * cp],
    right: [Math.cos(yaw), 0, -Math.sin(yaw)],
    flatForward: [-Math.sin(yaw), -Math.cos(yaw)],
  };
}

export function computeCameraPose(
  controlMode: ControlMode,
  x: number,
  y: number,
  z: number,
  yaw: number,
  pitch: number,
  dist: number,
): { eye: [number, number, number]; target: [number, number, number] } {
  const { forward } = computeCameraVectors(yaw, pitch);
  if (controlMode === 'spectate') {
    return {
      eye: [x, y, z],
      target: [x + forward[0], y + forward[1], z + forward[2]],
    };
  }
  return {
    eye: [x - forward[0] * dist, y - forward[1] * dist, z - forward[2] * dist],
    target: [x, y, z],
  };
}

export function convertControlModeAnchor(
  fromMode: ControlMode,
  toMode: ControlMode,
  x: number,
  y: number,
  z: number,
  yaw: number,
  pitch: number,
  dist: number,
): [number, number, number] {
  const wasSpectate = fromMode === 'spectate';
  const isSpectate = toMode === 'spectate';
  if (wasSpectate === isSpectate) return [x, y, z];
  const { forward } = computeCameraVectors(yaw, pitch);
  if (isSpectate) {
    return [x - forward[0] * dist, y - forward[1] * dist, z - forward[2] * dist];
  }
  return [x + forward[0] * dist, y + forward[1] * dist, z + forward[2] * dist];
}

export interface TileCoord {
  key: string;
  tx: number;
  tz: number;
  minCx: number;
  maxCx: number;
  minCz: number;
  maxCz: number;
}

export interface LodSectionCoord {
  key: string;
  level: 1 | 2 | 3;
  sx: number;
  sz: number;
}

export interface SectionBounds {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export interface QuadtreePlan {
  l0: TileCoord[];
  l1: LodSectionCoord[];
  l2: LodSectionCoord[];
  l3: LodSectionCoord[];
  l1Prefetch: LodSectionCoord[];
  chunkBounds: SectionBounds;
  anchor: [number, number];
  bounds: {
    l0: SectionBounds;
    l1: SectionBounds | null;
    l2: SectionBounds | null;
    l3: SectionBounds | null;
  };
}

/**
 * L0 tile span in 4-chunk (64-block) tiles: covers the requested radius in chunks
 * (`2*r+1` chunks across) instead of a fixed 4x4+ window, keeping client geometry bounded.
 */
export function l0TileSpan(r0: number): number {
  const r = Number.isFinite(r0) ? Math.max(0, Math.trunc(r0)) : 2;
  return Math.max(1, Math.ceil((2 * r + 1) / 4));
}

/**
 * Anchor (L0 bounds min tile) that centers the chunk window around `posBlocks`.
 * Stays on the previous anchor while the camera remains inside most of the window
 * (hysteresis from each edge) so small moves do not refetch tiles.
 */
export function updateGridAnchor(
  posBlocks: number,
  prevAnchor: number | null,
  span: number,
  hysteresis = 12,
): number {
  const halfBlocks = (span * 64) / 2;
  if (!Number.isFinite(posBlocks)) return 0;
  const desired = Math.round((posBlocks - halfBlocks) / 64);
  if (prevAnchor === null) return desired;
  const center = prevAnchor * 64 + halfBlocks;
  const limit = Math.max(1, halfBlocks - hysteresis);
  if (Math.abs(posBlocks - center) <= limit) return prevAnchor;
  return desired;
}

function lodHorizonChunks(level: 1 | 2 | 3, r0: number): number {
  return Math.max(LOD_MIN_CHUNKS[level - 1]!, r0 + LOD_RADIUS_PAD[level - 1]!);
}

export function computeFogRange(
  lodPreset: LodPreset,
  maxLodLevel: number,
  l0Radius = 2,
): [number, number] {
  const maxL = Number.isFinite(maxLodLevel) ? Math.max(0, Math.trunc(maxLodLevel)) : 0;
  const clamped = clampLodPreset(lodPreset, maxL);
  if (clamped === 'off') return [0, 0];
  const level: 1 | 2 | 3 = clamped === 'near' ? 1 : clamped === 'med' ? 2 : 3;
  const r0 = Number.isFinite(l0Radius) ? Math.max(0, Math.trunc(l0Radius)) : 2;
  const horizonBlocks = lodHorizonChunks(level, r0) * 16;
  return [horizonBlocks * 0.58, horizonBlocks * 0.98];
}

function collectSortedGrid<T>(
  bounds: SectionBounds,
  shouldSkip: (sx: number, sz: number) => boolean,
  stepBlocks: number,
  camX: number,
  camZ: number,
  make: (sx: number, sz: number) => T,
): T[] {
  const items: Array<{ item: T; dist2: number }> = [];
  for (let sx = bounds.minX; sx <= bounds.maxX; sx++) {
    for (let sz = bounds.minZ; sz <= bounds.maxZ; sz++) {
      if (shouldSkip(sx, sz)) continue;
      const dx = (sx + 0.5) * stepBlocks - camX;
      const dz = (sz + 0.5) * stepBlocks - camZ;
      items.push({ item: make(sx, sz), dist2: dx * dx + dz * dz });
    }
  }
  items.sort((a, b) => a.dist2 - b.dist2);
  return items.map((e) => e.item);
}

const inSectionBounds = (b: SectionBounds | null | undefined, x: number, z: number): boolean =>
  !!b && x >= b.minX && x <= b.maxX && z >= b.minZ && z <= b.maxZ;

export function planQuadtreeView(
  cx: number,
  cz: number,
  l0Radius: number,
  lodPreset: LodPreset,
  maxLodLevel: number,
  anchorOverride?: readonly [number, number],
): QuadtreePlan {
  const baseCx = Math.trunc(cx);
  const baseCz = Math.trunc(cz);
  const r0 = Number.isFinite(l0Radius) ? Math.max(0, Math.trunc(l0Radius)) : 2;
  const maxL = Number.isFinite(maxLodLevel) ? Math.max(0, Math.trunc(maxLodLevel)) : 0;
  const clamped = clampLodPreset(lodPreset, maxL);
  const targetLevel = clamped === 'near' ? 1 : clamped === 'med' ? 2 : clamped === 'far' ? 3 : 0;
  const camX = (baseCx + 0.5) * 16;
  const camZ = (baseCz + 0.5) * 16;

  const span = l0TileSpan(r0);
  const half = span / 2;
  const ax = anchorOverride
    ? Math.trunc(anchorOverride[0])
    : Math.round((camX - half * 64) / 64);
  const az = anchorOverride
    ? Math.trunc(anchorOverride[1])
    : Math.round((camZ - half * 64) / 64);

  const l0Bounds: SectionBounds = {
    minX: ax,
    maxX: ax + span - 1,
    minZ: az,
    maxZ: az + span - 1,
  };
  const chunkBounds: SectionBounds = {
    minX: l0Bounds.minX * 4,
    maxX: l0Bounds.maxX * 4 + 3,
    minZ: l0Bounds.minZ * 4,
    maxZ: l0Bounds.maxZ * 4 + 3,
  };

  const l0 = collectSortedGrid(
    l0Bounds,
    () => false,
    64,
    camX,
    camZ,
    (tx, tz) => ({
      key: `l0:${tx}:${tz}`,
      tx,
      tz,
      minCx: tx * 4,
      maxCx: tx * 4 + 3,
      minCz: tz * 4,
      maxCz: tz * 4 + 3,
    }),
  );

  let l1Bounds: SectionBounds | null = null;
  let l2Bounds: SectionBounds | null = null;
  let l3Bounds: SectionBounds | null = null;
  let l1: LodSectionCoord[] = [];
  let l2: LodSectionCoord[] = [];
  let l3: LodSectionCoord[] = [];
  let l1Prefetch: LodSectionCoord[] = [];

  if (targetLevel >= 1) {
    const r1 = lodHorizonChunks(1, r0);
    l1Bounds = {
      minX: Math.min(Math.floor((baseCx - r1) / 4), l0Bounds.minX - 1) & ~1,
      maxX: Math.max(Math.floor((baseCx + r1) / 4), l0Bounds.maxX + 1) | 1,
      minZ: Math.min(Math.floor((baseCz - r1) / 4), l0Bounds.minZ - 1) & ~1,
      maxZ: Math.max(Math.floor((baseCz + r1) / 4), l0Bounds.maxZ + 1) | 1,
    };
    l1 = collectSortedGrid(
      l1Bounds,
      (sx, sz) => inSectionBounds(l0Bounds, sx, sz),
      64,
      camX,
      camZ,
      (sx, sz) => ({ key: `lod:1:${sx}:${sz}`, level: 1 as const, sx, sz }),
    );
    l1Prefetch = collectSortedGrid(
      l0Bounds,
      () => false,
      64,
      camX,
      camZ,
      (sx, sz) => ({ key: `lod:1:${sx}:${sz}`, level: 1 as const, sx, sz }),
    );
  }

  if (targetLevel >= 2 && l1Bounds) {
    const r2 = lodHorizonChunks(2, r0);
    const l1InL2: SectionBounds = {
      minX: l1Bounds.minX >> 1,
      maxX: l1Bounds.maxX >> 1,
      minZ: l1Bounds.minZ >> 1,
      maxZ: l1Bounds.maxZ >> 1,
    };
    l2Bounds = {
      minX: Math.min(Math.floor((baseCx - r2) / 8), l1InL2.minX - 1) & ~1,
      maxX: Math.max(Math.floor((baseCx + r2) / 8), l1InL2.maxX + 1) | 1,
      minZ: Math.min(Math.floor((baseCz - r2) / 8), l1InL2.minZ - 1) & ~1,
      maxZ: Math.max(Math.floor((baseCz + r2) / 8), l1InL2.maxZ + 1) | 1,
    };
    l2 = collectSortedGrid(
      l2Bounds,
      (sx, sz) => inSectionBounds(l1InL2, sx, sz),
      128,
      camX,
      camZ,
      (sx, sz) => ({ key: `lod:2:${sx}:${sz}`, level: 2 as const, sx, sz }),
    );
  }

  if (targetLevel >= 3 && l2Bounds) {
    const r3 = lodHorizonChunks(3, r0);
    const l2InL3: SectionBounds = {
      minX: l2Bounds.minX >> 1,
      maxX: l2Bounds.maxX >> 1,
      minZ: l2Bounds.minZ >> 1,
      maxZ: l2Bounds.maxZ >> 1,
    };
    l3Bounds = {
      minX: Math.min(Math.floor((baseCx - r3) / 16), l2InL3.minX - 1) & ~1,
      maxX: Math.max(Math.floor((baseCx + r3) / 16), l2InL3.maxX + 1) | 1,
      minZ: Math.min(Math.floor((baseCz - r3) / 16), l2InL3.minZ - 1) & ~1,
      maxZ: Math.max(Math.floor((baseCz + r3) / 16), l2InL3.maxZ + 1) | 1,
    };
    l3 = collectSortedGrid(
      l3Bounds,
      (sx, sz) => inSectionBounds(l2InL3, sx, sz),
      256,
      camX,
      camZ,
      (sx, sz) => ({ key: `lod:3:${sx}:${sz}`, level: 3 as const, sx, sz }),
    );
  }

  return {
    l0,
    l1,
    l2,
    l3,
    l1Prefetch,
    chunkBounds,
    anchor: [ax, az],
    bounds: { l0: l0Bounds, l1: l1Bounds, l2: l2Bounds, l3: l3Bounds },
  };
}

export function clamp3dRadius(radius: number | undefined, maxRadius: number): number {
  return clamp3dSettingRadius(radius ?? 2, maxRadius);
}

export function computePassRanges(
  indexCount: number,
  opaqueIndexCount?: number,
  cutoutIndexCount?: number,
): { opaqueCount: number; cutoutCount: number; translucentCount: number } {
  const total = Number.isFinite(indexCount) ? Math.max(0, Math.trunc(indexCount)) : 0;
  const rawOpaque =
    opaqueIndexCount !== undefined && Number.isFinite(opaqueIndexCount)
      ? Math.trunc(opaqueIndexCount)
      : total;
  const opaqueCount = Math.min(total, Math.max(0, rawOpaque));
  const remaining = total - opaqueCount;
  const rawCutout =
    cutoutIndexCount !== undefined && Number.isFinite(cutoutIndexCount)
      ? Math.trunc(cutoutIndexCount)
      : 0;
  const cutoutCount = Math.min(remaining, Math.max(0, rawCutout));
  return { opaqueCount, cutoutCount, translucentCount: remaining - cutoutCount };
}

function writePerspective(
  out: Float32Array,
  fovRad: number,
  aspect: number,
  near: number,
  far: number,
  zeroToOne: boolean,
): void {
  const f = 1 / Math.tan(fovRad / 2);
  const nf = 1 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = zeroToOne ? far * nf : (far + near) * nf;
  out[11] = -1;
  out[14] = zeroToOne ? far * near * nf : 2 * far * near * nf;
}

export function lookAtViewProjInto(
  out: Float32Array,
  projTmp: Float32Array,
  eye: [number, number, number],
  target: [number, number, number],
  aspect: number,
  zeroToOne: boolean,
  fovDeg = 70,
  far = 2400,
): Float32Array {
  let fx = target[0] - eye[0];
  let fy = target[1] - eye[1];
  let fz = target[2] - eye[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;

  let sx = -fz;
  let sz = fx;
  const sl = Math.hypot(sx, sz) || 1;
  sx /= sl; sz /= sl;

  const ux = -sz * fy;
  const uy = sz * fx - sx * fz;
  const uz = sx * fy;

  const v0 = sx, v1 = ux, v2 = -fx;
  const v4 = 0, v5 = uy, v6 = -fy;
  const v8 = sz, v9 = uz, v10 = -fz;
  const v12 = -(sx * eye[0] + sz * eye[2]);
  const v13 = -(ux * eye[0] + uy * eye[1] + uz * eye[2]);
  const v14 = fx * eye[0] + fy * eye[1] + fz * eye[2];

  writePerspective(projTmp, (fovDeg * Math.PI) / 180, aspect, 0.25, far, zeroToOne);
  const p0 = projTmp[0]!;
  const p5 = projTmp[5]!;
  const p10 = projTmp[10]!;
  const p11 = projTmp[11]!;
  const p14 = projTmp[14]!;

  out[0] = p0 * v0;
  out[1] = p5 * v1;
  out[2] = p10 * v2;
  out[3] = p11 * v2;

  out[4] = p0 * v4;
  out[5] = p5 * v5;
  out[6] = p10 * v6;
  out[7] = p11 * v6;

  out[8] = p0 * v8;
  out[9] = p5 * v9;
  out[10] = p10 * v10;
  out[11] = p11 * v10;

  out[12] = p0 * v12;
  out[13] = p5 * v13;
  out[14] = p10 * v14 + p14;
  out[15] = p11 * v14;
  return out;
}

export function lookAtViewProj(
  eye: [number, number, number],
  target: [number, number, number],
  aspect: number,
  zeroToOne: boolean,
): Float32Array {
  return lookAtViewProjInto(new Float32Array(16), new Float32Array(16), eye, target, aspect, zeroToOne, 60, 2400);
}
