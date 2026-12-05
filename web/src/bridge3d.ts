import type { ControlMode, FullbrightMode, LodPreset, QualityPreset } from './types';
import { clamp3dSettingRadius, clampFlySpeed, clampLodPreset, normalizeDimSlug } from './types';

const FLOATS_PER_VERTEX = 12;
const MAX_ORBIT_DIST = 480;
const MAX_IN_FLIGHT_L0 = 4;
const MAX_IN_FLIGHT_LOD = 6;
const L0_THROTTLE_MS = 60;
const LOD_MIN_CHUNKS = [16, 32, 56] as const;
const LOD_RADIUS_PAD = [8, 20, 44] as const;
const EMPTY_BOUNDS = new Float32Array([0, 0, 0, -1, -1, -1]);

interface GpuMesh {
  indexCount: number;
  opaqueIndexCount: number;
  cutoutIndexCount: number;
  bounds: Float32Array;
  destroy: () => void;
}

interface RendererBackend {
  readonly kind: 'webgpu' | 'webgl2';
  uploadMesh(
    key: string,
    vertices: Float32Array,
    indices: Uint32Array,
    opaqueIndexCount: number,
    cutoutIndexCount: number,
    bounds: Float32Array,
  ): void;
  removeMesh(key: string): void;
  clearMeshes(): void;
  setSampleCount?(count: 1 | 4): Promise<void>;
  render(
    viewProj: Float32Array,
    sun: Float32Array,
    sky: [number, number, number],
    fogColor: Float32Array,
    camPos: Float32Array,
  ): void;
  resize(w: number, h: number): void;
  destroy(): void;
}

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

  // Left: row3 + row0
  out[0] = r30 + r00; out[1] = r31 + r01; out[2] = r32 + r02; out[3] = r33 + r03;
  // Right: row3 - row0
  out[4] = r30 - r00; out[5] = r31 - r01; out[6] = r32 - r02; out[7] = r33 - r03;
  // Bottom: row3 + row1
  out[8] = r30 + r10; out[9] = r31 + r11; out[10] = r32 + r12; out[11] = r33 + r13;
  // Top: row3 - row1
  out[12] = r30 - r10; out[13] = r31 - r11; out[14] = r32 - r12; out[15] = r33 - r13;
  // Near: row2 (WebGPU 0..1) or row3 + row2 (WebGL2 -1..1)
  if (zeroToOne) {
    out[16] = r20; out[17] = r21; out[18] = r22; out[19] = r23;
  } else {
    out[16] = r30 + r20; out[17] = r31 + r21; out[18] = r32 + r22; out[19] = r33 + r23;
  }
  // Far: row3 - row2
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
  full: boolean;
  clipSig: string;
}

export interface LodSectionCoord {
  key: string;
  level: 1 | 2 | 3;
  sx: number;
  sz: number;
  clipBounds?: [number, number, number, number];
  clipSig?: string;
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
  l0ClipWorld: [number, number, number, number];
  bounds: {
    l0: SectionBounds;
    l1: SectionBounds | null;
    l2: SectionBounds | null;
    l3: SectionBounds | null;
  };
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
): QuadtreePlan {
  const baseCx = Math.trunc(cx);
  const baseCz = Math.trunc(cz);
  const r0 = Number.isFinite(l0Radius) ? Math.max(0, Math.trunc(l0Radius)) : 2;
  const maxL = Number.isFinite(maxLodLevel) ? Math.max(0, Math.trunc(maxLodLevel)) : 0;
  const clamped = clampLodPreset(lodPreset, maxL);
  const targetLevel = clamped === 'near' ? 1 : clamped === 'med' ? 2 : clamped === 'far' ? 3 : 0;
  const camX = (baseCx + 0.5) * 16;
  const camZ = (baseCz + 0.5) * 16;

  const chunkBounds: SectionBounds = {
    minX: baseCx - r0,
    maxX: baseCx + r0,
    minZ: baseCz - r0,
    maxZ: baseCz + r0,
  };
  const l0ClipWorld: [number, number, number, number] = [
    chunkBounds.minX * 16,
    (chunkBounds.maxX + 1) * 16,
    chunkBounds.minZ * 16,
    (chunkBounds.maxZ + 1) * 16,
  ];
  const l0ClipSig = l0ClipWorld.join(',');

  const l0Bounds: SectionBounds = {
    minX: Math.floor(chunkBounds.minX / 4),
    maxX: Math.floor(chunkBounds.maxX / 4),
    minZ: Math.floor(chunkBounds.minZ / 4),
    maxZ: Math.floor(chunkBounds.maxZ / 4),
  };
  const isFullL0 = (tx: number, tz: number) =>
    tx * 4 >= chunkBounds.minX &&
    tx * 4 + 3 <= chunkBounds.maxX &&
    tz * 4 >= chunkBounds.minZ &&
    tz * 4 + 3 <= chunkBounds.maxZ;

  const l0 = collectSortedGrid(
    l0Bounds,
    () => false,
    64,
    camX,
    camZ,
    (tx, tz) => {
      const minCx = Math.max(tx * 4, chunkBounds.minX);
      const maxCx = Math.min(tx * 4 + 3, chunkBounds.maxX);
      const minCz = Math.max(tz * 4, chunkBounds.minZ);
      const maxCz = Math.min(tz * 4 + 3, chunkBounds.maxZ);
      return {
        key: `l0:${tx}:${tz}`,
        tx,
        tz,
        minCx,
        maxCx,
        minCz,
        maxCz,
        full: minCx === tx * 4 && maxCx === tx * 4 + 3 && minCz === tz * 4 && maxCz === tz * 4 + 3,
        clipSig: `${minCx}:${maxCx}:${minCz}:${maxCz}`,
      };
    },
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
      minX: Math.floor((baseCx - r1) / 4) & ~1,
      maxX: Math.floor((baseCx + r1) / 4) | 1,
      minZ: Math.floor((baseCz - r1) / 4) & ~1,
      maxZ: Math.floor((baseCz + r1) / 4) | 1,
    };
    const [clipMinX, clipMaxX, clipMinZ, clipMaxZ] = l0ClipWorld;
    l1 = collectSortedGrid(
      l1Bounds,
      (sx, sz) => isFullL0(sx, sz),
      64,
      camX,
      camZ,
      (sx, sz) => {
        const wMinX = sx * 64 - 2;
        const wMaxX = sx * 64 + 66;
        const wMinZ = sz * 64 - 2;
        const wMaxZ = sz * 64 + 66;
        const touchesL0 = wMaxX > clipMinX && wMinX < clipMaxX && wMaxZ > clipMinZ && wMinZ < clipMaxZ;
        return {
          key: `lod:1:${sx}:${sz}`,
          level: 1 as const,
          sx,
          sz,
          clipBounds: touchesL0 ? l0ClipWorld : undefined,
          clipSig: touchesL0 ? l0ClipSig : '',
        };
      },
    );

    const b1 = l1Bounds;
    l1Prefetch = collectSortedGrid(
      l0Bounds,
      (tx, tz) => {
        if (!isFullL0(tx, tz) || !inSectionBounds(b1, tx, tz)) return true;
        const touchesNonFull =
          (inSectionBounds(b1, tx - 1, tz) && !isFullL0(tx - 1, tz)) ||
          (inSectionBounds(b1, tx + 1, tz) && !isFullL0(tx + 1, tz)) ||
          (inSectionBounds(b1, tx, tz - 1) && !isFullL0(tx, tz - 1)) ||
          (inSectionBounds(b1, tx, tz + 1) && !isFullL0(tx, tz + 1));
        return !touchesNonFull;
      },
      64,
      camX,
      camZ,
      (sx, sz) => ({
        key: `lod:1:${sx}:${sz}`,
        level: 1 as const,
        sx,
        sz,
      }),
    );
  }

  if (targetLevel >= 2 && l1Bounds) {
    const r2 = lodHorizonChunks(2, r0);
    l2Bounds = {
      minX: Math.floor((baseCx - r2) / 8) & ~1,
      maxX: Math.floor((baseCx + r2) / 8) | 1,
      minZ: Math.floor((baseCz - r2) / 8) & ~1,
      maxZ: Math.floor((baseCz + r2) / 8) | 1,
    };
    const l1InL2: SectionBounds = {
      minX: l1Bounds.minX >> 1,
      maxX: l1Bounds.maxX >> 1,
      minZ: l1Bounds.minZ >> 1,
      maxZ: l1Bounds.maxZ >> 1,
    };
    l2 = collectSortedGrid(
      l2Bounds,
      (sx, sz) => inSectionBounds(l1InL2, sx, sz),
      128,
      camX,
      camZ,
      (sx, sz) => ({
        key: `lod:2:${sx}:${sz}`,
        level: 2 as const,
        sx,
        sz,
      }),
    );
  }

  if (targetLevel >= 3 && l2Bounds) {
    const r3 = lodHorizonChunks(3, r0);
    l3Bounds = {
      minX: Math.floor((baseCx - r3) / 16),
      maxX: Math.floor((baseCx + r3) / 16),
      minZ: Math.floor((baseCz - r3) / 16),
      maxZ: Math.floor((baseCz + r3) / 16),
    };
    const l2InL3: SectionBounds = {
      minX: l2Bounds.minX >> 1,
      maxX: l2Bounds.maxX >> 1,
      minZ: l2Bounds.minZ >> 1,
      maxZ: l2Bounds.maxZ >> 1,
    };
    l3 = collectSortedGrid(
      l3Bounds,
      (sx, sz) => inSectionBounds(l2InL3, sx, sz),
      256,
      camX,
      camZ,
      (sx, sz) => ({
        key: `lod:3:${sx}:${sz}`,
        level: 3 as const,
        sx,
        sz,
      }),
    );
  }

  return {
    l0,
    l1,
    l2,
    l3,
    l1Prefetch,
    chunkBounds,
    l0ClipWorld,
    bounds: { l0: l0Bounds, l1: l1Bounds, l2: l2Bounds, l3: l3Bounds },
  };
}

export function clamp3dRadius(maxRadius: number): number {
  return Number.isFinite(maxRadius) ? Math.min(2, Math.max(0, maxRadius)) : 2;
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

function lookAtViewProjInto(
  out: Float32Array,
  projTmp: Float32Array,
  eye: [number, number, number],
  target: [number, number, number],
  aspect: number,
  zeroToOne: boolean,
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

  writePerspective(projTmp, (60 * Math.PI) / 180, aspect, 0.25, 2400, zeroToOne);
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
  return lookAtViewProjInto(new Float32Array(16), new Float32Array(16), eye, target, aspect, zeroToOne);
}

async function createWebGpuBackend(
  canvas: HTMLCanvasElement,
  atlas: ImageBitmap,
  wgslCode: string,
  initialMsaa: 1 | 4,
  onRuntimeFault: () => void,
): Promise<RendererBackend | null> {
  const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
  if (!gpu) return null;
  const adapter = await gpu.requestAdapter();
  if (!adapter) return null;
  const device = await adapter.requestDevice();

  let destroyed = false;
  let faulted = false;
  const reportFault = (reason: string) => {
    if (destroyed || faulted) return;
    faulted = true;
    console.warn('[WebGPU] runtime fault, falling back to WebGL2:', reason);
    onRuntimeFault();
  };

  device.addEventListener('uncapturederror', (ev) => {
    reportFault(ev.error?.message ?? 'uncaptured WebGPU error');
  });
  void device.lost.then((info) => {
    if (info.reason !== 'destroyed') reportFault(info.message || info.reason);
  });

  const format = gpu.getPreferredCanvasFormat();
  const module = device.createShaderModule({ code: wgslCode });
  if (typeof module.getCompilationInfo === 'function') {
    const info = await module.getCompilationInfo();
    const errMsg = info.messages.find((m) => m.type === 'error');
    if (errMsg) {
      console.warn('[WebGPU] WGSL compilation error:', errMsg.message);
      destroyed = true;
      device.destroy();
      return null;
    }
  }

  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });

  const vertexState = {
    module,
    entryPoint: 'vs_main',
    buffers: [
      {
        arrayStride: FLOATS_PER_VERTEX * 4,
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x2' },
          { shaderLocation: 2, offset: 20, format: 'float32x4' },
          { shaderLocation: 3, offset: 36, format: 'float32x3' },
        ],
      },
    ],
  };

  const tryBuildPipelines = async (sc: 1 | 4) => {
    device.pushErrorScope('validation');
    const opaquePipeline = device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: vertexState,
      fragment: { module, entryPoint: 'fs_main', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      multisample: { count: sc },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const cutoutPipeline = device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: vertexState,
      fragment: { module, entryPoint: 'fs_cutout', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      multisample: { count: sc },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const translucentPipeline = device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: vertexState,
      fragment: {
        module,
        entryPoint: 'fs_translucent',
        targets: [
          {
            format,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      multisample: { count: sc },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
    });
    const probeDepth = device.createTexture({
      size: [1, 1, 1],
      format: 'depth24plus',
      sampleCount: sc,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const probeColor =
      sc > 1
        ? device.createTexture({
            size: [1, 1, 1],
            format,
            sampleCount: sc,
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
          })
        : null;
    probeDepth.destroy();
    probeColor?.destroy();
    const err = await device.popErrorScope();
    if (err) return { err: err.message, pipelines: null };
    return { err: null, pipelines: { opaquePipeline, cutoutPipeline, translucentPipeline } };
  };

  let sampleCount: 1 | 4 = initialMsaa;
  let built = await tryBuildPipelines(sampleCount);
  if ((built.err || !built.pipelines) && sampleCount > 1) {
    console.warn('[WebGPU] 4x MSAA validation failed, retrying 1x:', built.err);
    sampleCount = 1;
    built = await tryBuildPipelines(sampleCount);
  }
  if (built.err || !built.pipelines) {
    console.warn('[WebGPU] pipeline validation failed:', built.err);
    destroyed = true;
    device.destroy();
    return null;
  }

  const ctx = canvas.getContext('webgpu') as GPUCanvasContext | null;
  if (!ctx) {
    destroyed = true;
    device.destroy();
    return null;
  }

  device.pushErrorScope('validation');
  ctx.configure({ device, format, alphaMode: 'opaque' });
  const cfgErr = await device.popErrorScope();
  if (cfgErr) {
    console.warn('[WebGPU] ctx.configure failed:', cfgErr.message);
    destroyed = true;
    ctx.unconfigure?.();
    device.destroy();
    return null;
  }

  let { opaquePipeline, cutoutPipeline, translucentPipeline } = built.pipelines;
  const uniformBuf = device.createBuffer({
    size: 112,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const uniformData = new Float32Array(28);
  const frustumPlanes = new Float32Array(24);
  const visibleMeshes: Array<GpuMesh & { vb: GPUBuffer; ib: GPUBuffer }> = [];

  const tex = device.createTexture({
    size: [atlas.width, atlas.height, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.copyExternalImageToTexture({ source: atlas }, { texture: tex }, [atlas.width, atlas.height]);
  const sampler = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest' });

  const bindGroup = device.createBindGroup({
    layout: bindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: uniformBuf } },
      { binding: 1, resource: sampler },
      { binding: 2, resource: tex.createView() },
    ],
  });

  const meshes = new Map<string, GpuMesh & { vb: GPUBuffer; ib: GPUBuffer }>();
  let rtWidth = Math.max(1, canvas.width);
  let rtHeight = Math.max(1, canvas.height);
  const createAttachments = (w: number, h: number, sc: 1 | 4) => ({
    msaaColorTex:
      sc > 1
        ? device.createTexture({
            size: [w, h, 1],
            format,
            sampleCount: sc,
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
          })
        : null,
    depthTex: device.createTexture({
      size: [w, h, 1],
      format: 'depth24plus',
      sampleCount: sc,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    }),
  });
  let { msaaColorTex, depthTex } = createAttachments(rtWidth, rtHeight, sampleCount);

  const resizeTargets = (w: number, h: number) => {
    rtWidth = Math.max(1, w);
    rtHeight = Math.max(1, h);
    msaaColorTex?.destroy();
    depthTex.destroy();
    ({ msaaColorTex, depthTex } = createAttachments(rtWidth, rtHeight, sampleCount));
  };

  return {
    kind: 'webgpu',
    uploadMesh(key, vertices, indices, opaqueIndexCount, cutoutIndexCount, bounds) {
      meshes.get(key)?.destroy();
      if (indices.length === 0) {
        meshes.delete(key);
        return;
      }
      const { opaqueCount, cutoutCount } = computePassRanges(indices.length, opaqueIndexCount, cutoutIndexCount);
      const vb = device.createBuffer({
        size: vertices.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(vb, 0, vertices.buffer, vertices.byteOffset, vertices.byteLength);
      const ib = device.createBuffer({
        size: indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(ib, 0, indices.buffer, indices.byteOffset, indices.byteLength);
      meshes.set(key, {
        vb,
        ib,
        indexCount: indices.length,
        opaqueIndexCount: opaqueCount,
        cutoutIndexCount: cutoutCount,
        bounds: new Float32Array(bounds),
        destroy: () => {
          vb.destroy();
          ib.destroy();
        },
      });
    },
    removeMesh(key) {
      meshes.get(key)?.destroy();
      meshes.delete(key);
    },
    clearMeshes() {
      for (const m of meshes.values()) m.destroy();
      meshes.clear();
    },
    async setSampleCount(nextCount) {
      if (destroyed || faulted || nextCount === sampleCount) return;
      const next = await tryBuildPipelines(nextCount);
      if (destroyed || faulted || next.err || !next.pipelines) return;
      opaquePipeline = next.pipelines.opaquePipeline;
      cutoutPipeline = next.pipelines.cutoutPipeline;
      translucentPipeline = next.pipelines.translucentPipeline;
      sampleCount = nextCount;
      resizeTargets(rtWidth, rtHeight);
    },
    resize: resizeTargets,
    render(viewProj, sun, sky, fogColor, camPos) {
      if (destroyed || faulted || canvas.width === 0 || canvas.height === 0) return;
      if (canvas.width !== rtWidth || canvas.height !== rtHeight) {
        resizeTargets(canvas.width, canvas.height);
      }
      uniformData.set(viewProj, 0);
      uniformData.set(sun, 16);
      uniformData.set(fogColor, 20);
      uniformData.set(camPos, 24);
      device.queue.writeBuffer(uniformBuf, 0, uniformData);

      extractFrustumPlanes(viewProj, true, frustumPlanes);
      visibleMeshes.length = 0;
      for (const m of meshes.values()) {
        if (aabbInFrustum(frustumPlanes, m.bounds)) visibleMeshes.push(m);
      }

      const swapView = ctx.getCurrentTexture().createView();
      const clearValue = { r: sky[0], g: sky[1], b: sky[2], a: 1 };
      const colorAttachment = msaaColorTex
        ? {
            view: msaaColorTex.createView(),
            resolveTarget: swapView,
            clearValue,
            loadOp: 'clear',
            storeOp: 'discard',
          }
        : {
            view: swapView,
            clearValue,
            loadOp: 'clear',
            storeOp: 'store',
          };

      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [colorAttachment],
        depthStencilAttachment: {
          view: depthTex.createView(),
          depthClearValue: 1,
          depthLoadOp: 'clear',
          depthStoreOp: 'discard',
        },
      });
      pass.setBindGroup(0, bindGroup);
      pass.setPipeline(opaquePipeline);
      for (let i = 0; i < visibleMeshes.length; i++) {
        const m = visibleMeshes[i]!;
        if (m.opaqueIndexCount === 0) continue;
        pass.setVertexBuffer(0, m.vb);
        pass.setIndexBuffer(m.ib, 'uint32');
        pass.drawIndexed(m.opaqueIndexCount);
      }
      pass.setPipeline(cutoutPipeline);
      for (let i = 0; i < visibleMeshes.length; i++) {
        const m = visibleMeshes[i]!;
        if (m.cutoutIndexCount === 0) continue;
        pass.setVertexBuffer(0, m.vb);
        pass.setIndexBuffer(m.ib, 'uint32');
        pass.drawIndexed(m.cutoutIndexCount, 1, m.opaqueIndexCount);
      }
      pass.setPipeline(translucentPipeline);
      for (let i = 0; i < visibleMeshes.length; i++) {
        const m = visibleMeshes[i]!;
        const firstTrans = m.opaqueIndexCount + m.cutoutIndexCount;
        const transCount = m.indexCount - firstTrans;
        if (transCount <= 0) continue;
        pass.setVertexBuffer(0, m.vb);
        pass.setIndexBuffer(m.ib, 'uint32');
        pass.drawIndexed(transCount, 1, firstTrans);
      }
      pass.end();
      device.queue.submit([enc.finish()]);
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      for (const m of meshes.values()) m.destroy();
      meshes.clear();
      msaaColorTex?.destroy();
      depthTex.destroy();
      tex.destroy();
      uniformBuf.destroy();
      ctx.unconfigure?.();
      device.destroy();
    },
  };
}

function isPopoverOpen(id: string): boolean {
  const el = document.getElementById(id);
  if (!el) return false;
  try {
    return el.matches(':popover-open');
  } catch {
    return false;
  }
}

function isUiInputActive(target: EventTarget | null): boolean {
  for (const el of [target, document.activeElement]) {
    if (
      el instanceof HTMLInputElement ||
      el instanceof HTMLTextAreaElement ||
      el instanceof HTMLSelectElement ||
      (el instanceof HTMLElement && el.isContentEditable)
    ) {
      return true;
    }
  }
  const searchDialog = document.getElementById('search-dialog') as HTMLDialogElement | null;
  if (searchDialog?.open) return true;
  return isPopoverOpen('bookmarks-panel') || isPopoverOpen('players-panel');
}

export async function mountBridge3D(opts: {
  canvas: HTMLCanvasElement;
  base: string;
  assetsRev?: string;
  buildVer?: string;
  dim: string;
  x: number;
  y: number;
  z: number;
  yaw?: number;
  pitch?: number;
  night: boolean;
  maxRadius: number;
  radius?: number;
  controlMode?: ControlMode;
  fullbright?: FullbrightMode;
  lodPreset?: LodPreset;
  maxLodLevel?: number;
  quality?: QualityPreset;
  flySpeed?: number;
  cutY?: number | null;
  isRulerActive?: () => boolean;
  onRulerClick3D?: (x: number, y: number, z: number) => void;
  onRulerUndo3D?: () => void;
  onPick3D?: (x: number, y: number, z: number) => void;
  onUserInteract?: () => void;
  onFrameCamera?: (
    viewProj: Float32Array,
    eye: readonly [number, number, number],
    width: number,
    height: number,
    yaw: number,
    zeroToOne: boolean,
  ) => void;
  onCanvasReplaced?: (next: HTMLCanvasElement) => void;
  onPositionChange: (x: number, y: number, z: number, yaw?: number, pitch?: number) => void;
  onError: (msg: string) => void;
}): Promise<{
  setState: (s: {
    dim: string;
    x: number;
    y: number;
    z: number;
    night: boolean;
    radius?: number;
    controlMode?: ControlMode;
    fullbright?: FullbrightMode;
    lodPreset?: LodPreset;
    quality?: QualityPreset;
    flySpeed?: number;
    cutY?: number | null;
  }) => void;
  setYawPitch: (yaw: number, pitch?: number) => void;
  requestRender: () => void;
  destroy: () => void;
}> {
  const revQuery = opts.assetsRev ? `?rev=${encodeURIComponent(opts.assetsRev)}` : '';
  const vQuery = opts.buildVer ? `?v=${encodeURIComponent(opts.buildVer)}` : '';
  const atlasRes = await fetch(`${opts.base}/api/v1/assets/atlas.webp${revQuery}`);
  if (!atlasRes.ok) throw new Error(`atlas.webp HTTP ${atlasRes.status}`);
  const atlas = await createImageBitmap(await atlasRes.blob());

  const workerUrl = new URL(`./worker3d.js${vQuery}`, import.meta.url);
  const worker = new Worker(workerUrl, { type: 'module' });

  const workerReady = await new Promise<{ wgsl?: string; glslVert?: string; glslFrag?: string }>((resolve, reject) => {
    worker.onmessage = (ev) => {
      if (ev.data.type === 'ready') resolve(ev.data);
      else if (ev.data.type === 'error') reject(new Error(ev.data.message));
    };
    worker.onerror = (ev) => reject(new Error(ev.message || '3D worker failed'));
    worker.postMessage({ type: 'init', base: opts.base, assetsRev: opts.assetsRev, buildVer: opts.buildVer });
  });

  if (!workerReady.wgsl || !workerReady.glslVert || !workerReady.glslFrag) {
    worker.terminate();
    atlas.close();
    throw new Error('WASM 3D shaders unavailable');
  }
  const wgslCode = workerReady.wgsl;
  const glslVertCode = workerReady.glslVert;
  const glslFragCode = workerReady.glslFrag;

  let activeCanvas = opts.canvas;
  let quality: QualityPreset = opts.quality ?? 'balanced';
  let flySpeed = clampFlySpeed(opts.flySpeed ?? 1.0);
  let cutY: number | null = opts.cutY ?? null;

  const resizeCanvas = (): boolean => {
    const dpr = Math.min(window.devicePixelRatio || 1, qualityDprCap(quality));
    const w = Math.max(1, Math.round(activeCanvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(activeCanvas.clientHeight * dpr));
    if (activeCanvas.width !== w || activeCanvas.height !== h) {
      activeCanvas.width = w;
      activeCanvas.height = h;
      return true;
    }
    return false;
  };
  resizeCanvas();

  let destroyed = false;
  let needsRender = true;
  const markDirty = () => {
    needsRender = true;
  };

  let backend: RendererBackend | null = null;
  const ro = new ResizeObserver(() => {
    if (resizeCanvas()) {
      backend?.resize(activeCanvas.width, activeCanvas.height);
      markDirty();
    }
  });

  const pointers = new Map<
    number,
    { startX: number; startY: number; x: number; y: number; button: number; moved: boolean }
  >();
  let prevPinchDist = 0;
  let prevMidX = 0;
  let prevMidY = 0;
  let lastClickAt = 0;
  let lastClickX = 0;
  let lastClickY = 0;

  const seedPinchState = () => {
    const pts = [...pointers.values()];
    if (pts.length === 2) {
      prevMidX = (pts[0]!.x + pts[1]!.x) / 2;
      prevMidY = (pts[0]!.y + pts[1]!.y) / 2;
      prevPinchDist = Math.hypot(pts[0]!.x - pts[1]!.x, pts[0]!.y - pts[1]!.y);
    } else {
      prevPinchDist = 0;
    }
  };

  const onDown = (e: PointerEvent) => {
    activeCanvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, {
      startX: e.clientX,
      startY: e.clientY,
      x: e.clientX,
      y: e.clientY,
      button: e.button,
      moved: false,
    });
    if (pointers.size > 1) {
      for (const p of pointers.values()) p.moved = true;
    }
    if (pointers.size === 2) seedPinchState();
  };

  let dim = opts.dim;
  let night = opts.night;
  let controlMode: ControlMode = opts.controlMode ?? 'orbit';
  let fullbright: FullbrightMode = opts.fullbright ?? 'auto';
  const maxLodLevel =
    opts.maxLodLevel !== undefined && Number.isFinite(opts.maxLodLevel)
      ? Math.max(0, Math.trunc(opts.maxLodLevel))
      : 0;
  let lodPreset: LodPreset = clampLodPreset(opts.lodPreset ?? 'off', maxLodLevel);
  let targetX = opts.x;
  let targetY = opts.y;
  let targetZ = opts.z;
  let yaw = opts.yaw ?? 0.7;
  let pitch = opts.pitch ?? 0.55;
  let dist = 42;
  let epoch = 0;
  let areaTimer: number | null = null;
  let lastPlanKey = '';
  let activeBounds: QuadtreePlan['bounds'] | null = null;
  let activeL1ClipWorld: [number, number, number, number] = [0, 0, 0, 0];
  let activeL1ClipSig = '';
  const desiredL0 = new Set<string>();
  const desiredL0Map = new Map<string, TileCoord>();
  const readyL0 = new Map<string, string>();
  const desiredL1 = new Set<string>();
  const desiredL1Map = new Map<string, LodSectionCoord>();
  const desiredL2 = new Set<string>();
  const desiredL3 = new Set<string>();
  const readyLodData = new Set<string>();
  const uploadedLodState = new Map<string, { mask: number; clipSig: string }>();
  const emptyLod = new Set<string>();
  const l0InFlight = new Map<string, string>();
  let l0Queue: TileCoord[] = [];
  const lodFetchInFlight = new Set<string>();
  const lodPrefetchInFlight = new Set<string>();
  const lodRemeshInFlight = new Map<string, string>();
  let lodQueue: Array<LodSectionCoord & { secKey: string; prefetchOnly?: boolean }> = [];
  const meshBounds = new Map<string, Float32Array>();
  const keys = new Set<string>();
  const padActions = new Set<string>();

  const maxAllowed = Number.isFinite(opts.maxRadius) ? Math.max(1, Math.trunc(opts.maxRadius)) : 8;
  let reqRadius =
    opts.radius !== undefined ? clamp3dSettingRadius(opts.radius, maxAllowed) : clamp3dRadius(maxAllowed);

  const bumpEpoch = () => {
    const prev = epoch;
    epoch++;
    worker.postMessage({ type: 'abort_epoch', epoch: prev });
  };

  const isDesiredLod = (level: 1 | 2 | 3, secKey: string): boolean =>
    level === 1 ? desiredL1.has(secKey) : level === 2 ? desiredL2.has(secKey) : desiredL3.has(secKey);

  const isL1ChildCovered = (cx1: number, cz1: number): boolean => {
    const tKey = `${cx1},${cz1}`;
    const d0 = desiredL0Map.get(tKey);
    if (d0?.full && readyL0.has(tKey)) return true;
    const sKey = `1:${cx1}:${cz1}`;
    const lodReady = uploadedLodState.has(sKey) || emptyLod.has(sKey);
    if (d0 && !d0.full) return readyL0.has(tKey) && lodReady;
    return desiredL1.has(sKey) && lodReady;
  };

  const computeL2QuadMask = (sx2: number, sz2: number): number => {
    let mask = 0;
    for (let dz = 0; dz < 2; dz++) {
      for (let dx = 0; dx < 2; dx++) {
        if (isL1ChildCovered(sx2 * 2 + dx, sz2 * 2 + dz)) {
          mask |= 1 << ((dz << 1) | dx);
        }
      }
    }
    return mask;
  };

  const isL2ChildCovered = (cx2: number, cz2: number): boolean => {
    const sKey = `2:${cx2}:${cz2}`;
    if (desiredL2.has(sKey) && (uploadedLodState.has(sKey) || emptyLod.has(sKey))) return true;
    return inSectionBounds(activeBounds?.l1, cx2 * 2, cz2 * 2) && computeL2QuadMask(cx2, cz2) === 15;
  };

  const computeL3QuadMask = (sx3: number, sz3: number): number => {
    let mask = 0;
    for (let dz = 0; dz < 2; dz++) {
      for (let dx = 0; dx < 2; dx++) {
        if (isL2ChildCovered(sx3 * 2 + dx, sz3 * 2 + dz)) {
          mask |= 1 << ((dz << 1) | dx);
        }
      }
    }
    return mask;
  };

  const computeDesiredQuadMask = (level: 1 | 2 | 3, sx: number, sz: number): number =>
    level === 1 ? 0 : level === 2 ? computeL2QuadMask(sx, sz) : computeL3QuadMask(sx, sz);

  const removeBackendMesh = (key: string) => {
    meshBounds.delete(key);
    backend?.removeMesh(key);
  };

  const uploadOrRemoveMesh = (
    key: string,
    vertices: Float32Array,
    indices: Uint32Array,
    opaqueIndexCount: number,
    cutoutIndexCount: number,
    bounds: Float32Array,
  ) => {
    if (indices.length === 0) {
      removeBackendMesh(key);
      return;
    }
    const copyBounds = bounds.length >= 6 ? new Float32Array(bounds) : new Float32Array(EMPTY_BOUNDS);
    meshBounds.set(key, copyBounds);
    const { opaqueCount, cutoutCount } = computePassRanges(
      indices.length,
      opaqueIndexCount,
      cutoutIndexCount,
    );
    backend?.uploadMesh(key, vertices, indices, opaqueCount, cutoutCount, copyBounds);
  };

  const requestLodRemesh = (
    level: 1 | 2 | 3,
    sx: number,
    sz: number,
    quadMask: number,
    clipBounds?: [number, number, number, number],
    clipSig = '',
  ) => {
    const secKey = `${level}:${sx}:${sz}`;
    if (!readyLodData.has(secKey) || emptyLod.has(secKey)) return;
    const inflightSig = `${quadMask}:${clipSig}`;
    if (lodRemeshInFlight.get(secKey) === inflightSig) return;
    lodRemeshInFlight.set(secKey, inflightSig);
    worker.postMessage({
      type: 'lod_remesh',
      key: `lod:${secKey}`,
      epoch,
      dim,
      level,
      sx,
      sz,
      quadMask,
      clipBounds,
      clipSig,
    });
  };

  const reconcileSection = (level: 2 | 3, sx: number, sz: number) => {
    const secKey = `${level}:${sx}:${sz}`;
    const curState = uploadedLodState.get(secKey);
    if (!curState) return;
    const nextMask = computeDesiredQuadMask(level, sx, sz);
    if (nextMask >= 15) {
      removeBackendMesh(`lod:${secKey}`);
      uploadedLodState.delete(secKey);
      markDirty();
    } else if (nextMask !== curState.mask && readyLodData.has(secKey)) {
      requestLodRemesh(level, sx, sz, nextMask);
    }
  };

  const evictChildIfUnmasked = (
    parentLevel: 2 | 3,
    psx: number,
    psz: number,
    uploadedMask: number,
  ) => {
    const childLevel = (parentLevel - 1) as 1 | 2;
    for (let dz = 0; dz < 2; dz++) {
      for (let dx = 0; dx < 2; dx++) {
        const bit = (dz << 1) | dx;
        if ((uploadedMask & (1 << bit)) !== 0) continue;
        const cxChild = psx * 2 + dx;
        const czChild = psz * 2 + dz;
        const cKey = `${childLevel}:${cxChild}:${czChild}`;
        if (!isDesiredLod(childLevel, cKey) && uploadedLodState.has(cKey)) {
          removeBackendMesh(`lod:${cKey}`);
          uploadedLodState.delete(cKey);
        }
      }
    }
  };

  const reconcileAncestorsFromL1 = (sx1: number, sz1: number) => {
    reconcileSection(2, sx1 >> 1, sz1 >> 1);
    reconcileSection(3, sx1 >> 2, sz1 >> 2);
  };

  const resetStreamState = (clearLodCacheData: boolean) => {
    if (areaTimer !== null) {
      clearTimeout(areaTimer);
      areaTimer = null;
    }
    lastPlanKey = '';
    activeBounds = null;
    desiredL0.clear();
    desiredL0Map.clear();
    readyL0.clear();
    desiredL1.clear();
    desiredL1Map.clear();
    desiredL2.clear();
    desiredL3.clear();
    uploadedLodState.clear();
    l0InFlight.clear();
    l0Queue = [];
    lodFetchInFlight.clear();
    lodPrefetchInFlight.clear();
    lodRemeshInFlight.clear();
    lodQueue = [];
    meshBounds.clear();
    if (clearLodCacheData) {
      readyLodData.clear();
      emptyLod.clear();
    }
  };

  const pumpL0Queue = () => {
    while (l0InFlight.size < MAX_IN_FLIGHT_L0 && l0Queue.length > 0) {
      const next = l0Queue.shift()!;
      const tKey = `${next.tx},${next.tz}`;
      if (!desiredL0.has(tKey) || readyL0.get(tKey) === next.clipSig || l0InFlight.get(tKey) === next.clipSig) {
        continue;
      }
      l0InFlight.set(tKey, next.clipSig);
      worker.postMessage({
        type: 'tile',
        key: next.key,
        epoch,
        dim,
        tx: next.tx,
        tz: next.tz,
        minCx: next.minCx,
        maxCx: next.maxCx,
        minCz: next.minCz,
        maxCz: next.maxCz,
        clipSig: next.clipSig,
      });
    }
  };

  const pumpLodQueue = () => {
    while (lodFetchInFlight.size + lodPrefetchInFlight.size < MAX_IN_FLIGHT_LOD && lodQueue.length > 0) {
      const next = lodQueue.shift()!;
      if (emptyLod.has(next.secKey) || lodFetchInFlight.has(next.secKey)) continue;
      if (next.prefetchOnly) {
        if (readyLodData.has(next.secKey) || lodPrefetchInFlight.has(next.secKey)) continue;
        lodPrefetchInFlight.add(next.secKey);
        worker.postMessage({
          type: 'lod_fetch',
          key: next.key,
          epoch,
          dim,
          level: next.level,
          sx: next.sx,
          sz: next.sz,
          quadMask: 0,
          prefetchOnly: true,
        });
        continue;
      }

      const quadMask = computeDesiredQuadMask(next.level, next.sx, next.sz);
      if (quadMask >= 15) continue;
      const wantClipSig = next.clipSig ?? '';
      if (readyLodData.has(next.secKey)) {
        const cur = uploadedLodState.get(next.secKey);
        if (!cur || cur.mask !== quadMask || cur.clipSig !== wantClipSig) {
          requestLodRemesh(next.level, next.sx, next.sz, quadMask, next.clipBounds, wantClipSig);
        }
        continue;
      }
      lodFetchInFlight.add(next.secKey);
      worker.postMessage({
        type: 'lod_fetch',
        key: next.key,
        epoch,
        dim,
        level: next.level,
        sx: next.sx,
        sz: next.sz,
        quadMask,
        clipBounds: next.clipBounds,
        clipSig: wantClipSig,
      });
    }
  };

  const syncView = () => {
    const cx = Math.floor(targetX / 16);
    const cz = Math.floor(targetZ / 16);
    const planKey = `${dim}:${cx}:${cz}:${reqRadius}:${lodPreset}:${maxLodLevel}`;
    if (planKey === lastPlanKey) return;
    lastPlanKey = planKey;

    const plan = planQuadtreeView(cx, cz, reqRadius, lodPreset, maxLodLevel);
    activeBounds = plan.bounds;
    activeL1ClipWorld = plan.l0ClipWorld;
    activeL1ClipSig = plan.l0ClipWorld.join(',');

    desiredL0.clear();
    desiredL0Map.clear();
    for (const t of plan.l0) {
      const k = `${t.tx},${t.tz}`;
      desiredL0.add(k);
      desiredL0Map.set(k, t);
    }
    desiredL1.clear();
    desiredL1Map.clear();
    for (const s of plan.l1) {
      const k = `${s.level}:${s.sx}:${s.sz}`;
      desiredL1.add(k);
      desiredL1Map.set(k, s);
    }
    desiredL2.clear();
    for (const s of plan.l2) desiredL2.add(`${s.level}:${s.sx}:${s.sz}`);
    desiredL3.clear();
    for (const s of plan.l3) desiredL3.add(`${s.level}:${s.sx}:${s.sz}`);

    let removedAny = false;
    for (const tKey of [...readyL0.keys()]) {
      if (desiredL0.has(tKey)) continue;
      const [txStr, tzStr] = tKey.split(',');
      const tx = Number(txStr);
      const tz = Number(tzStr);
      const l1Key = `1:${tx}:${tz}`;
      if (
        lodPreset === 'off' ||
        !inSectionBounds(activeBounds.l1, tx, tz) ||
        uploadedLodState.has(l1Key) ||
        emptyLod.has(l1Key)
      ) {
        removeBackendMesh(`l0:${tx}:${tz}`);
        readyL0.delete(tKey);
        removedAny = true;
      }
    }

    for (const [secKey, curState] of [...uploadedLodState.entries()]) {
      const [lStr, sxStr, szStr] = secKey.split(':');
      const level = Number(lStr) as 1 | 2 | 3;
      const sx = Number(sxStr);
      const sz = Number(szStr);
      const b = level === 1 ? activeBounds.l1 : level === 2 ? activeBounds.l2 : activeBounds.l3;

      if (!inSectionBounds(b, sx, sz)) {
        let keepForParent = false;
        if (level < 3) {
          const pLevel = (level + 1) as 2 | 3;
          const pBounds = pLevel === 2 ? activeBounds.l2 : activeBounds.l3;
          const px = sx >> 1;
          const pz = sz >> 1;
          const pKey = `${pLevel}:${px}:${pz}`;
          if (inSectionBounds(pBounds, px, pz)) {
            const pExpected = computeDesiredQuadMask(pLevel, px, pz);
            keepForParent = !emptyLod.has(pKey) && uploadedLodState.get(pKey)?.mask !== pExpected;
          }
        }
        if (!keepForParent) {
          removeBackendMesh(`lod:${secKey}`);
          uploadedLodState.delete(secKey);
          removedAny = true;
        }
      } else if (level === 1) {
        const tKey = `${sx},${sz}`;
        const d0 = desiredL0Map.get(tKey);
        if (d0?.full && readyL0.get(tKey) === d0.clipSig) {
          removeBackendMesh(`lod:${secKey}`);
          uploadedLodState.delete(secKey);
          removedAny = true;
        } else {
          const d1 = desiredL1Map.get(secKey);
          const wantClipSig = d1?.clipSig ?? '';
          if (curState.clipSig !== wantClipSig && readyLodData.has(secKey)) {
            requestLodRemesh(1, sx, sz, 0, d1?.clipBounds, wantClipSig);
          }
        }
      } else {
        const nextMask = computeDesiredQuadMask(level, sx, sz);
        if (nextMask >= 15) {
          removeBackendMesh(`lod:${secKey}`);
          uploadedLodState.delete(secKey);
          removedAny = true;
        } else if (nextMask !== curState.mask && readyLodData.has(secKey)) {
          requestLodRemesh(level, sx, sz, nextMask);
        }
      }
    }
    if (removedAny) markDirty();

    l0Queue = plan.l0.filter((t) => {
      const k = `${t.tx},${t.tz}`;
      return readyL0.get(k) !== t.clipSig && l0InFlight.get(k) !== t.clipSig;
    });
    pumpL0Queue();

    const nextLodQueue: Array<LodSectionCoord & { secKey: string; prefetchOnly?: boolean }> = [];
    for (const req of [...plan.l1, ...plan.l2, ...plan.l3]) {
      const secKey = `${req.level}:${req.sx}:${req.sz}`;
      if (emptyLod.has(secKey)) continue;
      const quadMask = computeDesiredQuadMask(req.level, req.sx, req.sz);
      if (quadMask >= 15) continue;
      const wantClipSig = req.clipSig ?? '';
      if (readyLodData.has(secKey)) {
        const cur = uploadedLodState.get(secKey);
        if (!cur || cur.mask !== quadMask || cur.clipSig !== wantClipSig) {
          requestLodRemesh(req.level, req.sx, req.sz, quadMask, req.clipBounds, wantClipSig);
        }
      } else if (!lodFetchInFlight.has(secKey)) {
        nextLodQueue.push({ ...req, secKey });
      }
    }
    for (const pre of plan.l1Prefetch) {
      const secKey = `${pre.level}:${pre.sx}:${pre.sz}`;
      if (readyLodData.has(secKey) || emptyLod.has(secKey) || lodFetchInFlight.has(secKey) || lodPrefetchInFlight.has(secKey)) {
        continue;
      }
      nextLodQueue.push({ ...pre, secKey, prefetchOnly: true });
    }
    lodQueue = nextLodQueue;
    pumpLodQueue();
  };

  const requestArea = (immediate = false) => {
    if (immediate) {
      if (areaTimer !== null) {
        clearTimeout(areaTimer);
        areaTimer = null;
      }
      syncView();
      return;
    }
    const cx = Math.floor(targetX / 16);
    const cz = Math.floor(targetZ / 16);
    if (`${dim}:${cx}:${cz}:${reqRadius}:${lodPreset}:${maxLodLevel}` === lastPlanKey) return;
    if (areaTimer !== null) return;
    const reqEpoch = epoch;
    areaTimer = window.setTimeout(() => {
      areaTimer = null;
      if (!destroyed && reqEpoch === epoch) syncView();
    }, L0_THROTTLE_MS);
  };

  const pickWorldPoint = (clientX: number, clientY: number): [number, number, number] => {
    const pose = computeCameraPose(controlMode, targetX, targetY, targetZ, yaw, pitch, dist);
    const rect = activeCanvas.getBoundingClientRect();
    const w = Math.max(1, rect.width);
    const h = Math.max(1, rect.height);
    const ndcX = ((clientX - rect.left) / w) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / h) * 2;
    const aspect = w / h;
    const tanHalf = Math.tan((30 * Math.PI) / 180);

    let fx = pose.target[0] - pose.eye[0];
    let fy = pose.target[1] - pose.eye[1];
    let fz = pose.target[2] - pose.eye[2];
    const fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl; fy /= fl; fz /= fl;

    let rx = -fz;
    let rz = fx;
    const rl = Math.hypot(rx, rz) || 1;
    rx /= rl; rz /= rl;

    const ux = -rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy;

    let dx = fx + rx * (ndcX * tanHalf * aspect) + ux * (ndcY * tanHalf);
    let dy = fy + uy * (ndcY * tanHalf);
    let dz = fz + rz * (ndcX * tanHalf * aspect) + uz * (ndcY * tanHalf);
    const dl = Math.hypot(dx, dy, dz) || 1;
    dx /= dl; dy /= dl; dz /= dl;

    const dir: readonly [number, number, number] = [dx, dy, dz];
    let bestL0T = Infinity;
    let bestLodT = Infinity;
    for (const [k, b] of meshBounds) {
      const hit = intersectRayAabb(pose.eye, dir, b);
      if (hit === null || hit <= 1e-3) continue;
      if (k.startsWith('l0:')) {
        if (hit < bestL0T) bestL0T = hit;
      } else if (hit < bestLodT) {
        bestLodT = hit;
      }
    }

    let bestT = Infinity;
    if (Number.isFinite(bestL0T) && (!Number.isFinite(bestLodT) || bestL0T <= bestLodT + 2)) {
      bestT = bestL0T;
    } else if (Number.isFinite(bestLodT)) {
      bestT = bestLodT;
    }

    if (Number.isFinite(bestT)) {
      return [pose.eye[0] + dx * bestT, pose.eye[1] + dy * bestT, pose.eye[2] + dz * bestT];
    }
    if (Math.abs(dy) > 1e-4) {
      const planeT = (targetY - pose.eye[1]) / dy;
      if (planeT > 0 && planeT < 1024) {
        return [pose.eye[0] + dx * planeT, targetY, pose.eye[2] + dz * planeT];
      }
    }
    return [targetX, targetY, targetZ];
  };

  const onMove = (e: PointerEvent) => {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const dx = e.clientX - prev.x;
    const dy = e.clientY - prev.y;
    prev.x = e.clientX;
    prev.y = e.clientY;
    if (!prev.moved && Math.hypot(e.clientX - prev.startX, e.clientY - prev.startY) <= 5) {
      return;
    }
    prev.moved = true;

    if (pointers.size === 1) {
      opts.onUserInteract?.();
      if (controlMode === 'spectate') {
        yaw -= dx * 0.005;
        pitch = Math.max(-1.45, Math.min(1.45, pitch + dy * 0.005));
        opts.onPositionChange(targetX, targetY, targetZ, yaw, pitch);
      } else if (e.pointerType === 'mouse' && prev.button !== 0) {
        const speed = dist * 0.002;
        targetX -= (Math.cos(yaw) * dx + Math.sin(yaw) * dy) * speed;
        targetZ -= (-Math.sin(yaw) * dx + Math.cos(yaw) * dy) * speed;
        opts.onPositionChange(targetX, targetY, targetZ, yaw, pitch);
        requestArea();
      } else {
        const sign = controlMode === 'invert' ? -1 : 1;
        yaw -= dx * 0.006 * sign;
        pitch = Math.max(-1.45, Math.min(1.45, pitch + dy * 0.006 * sign));
        opts.onPositionChange(targetX, targetY, targetZ, yaw, pitch);
      }
      markDirty();
    } else if (pointers.size === 2) {
      opts.onUserInteract?.();
      const pts = [...pointers.values()];
      const curMidX = (pts[0]!.x + pts[1]!.x) / 2;
      const curMidY = (pts[0]!.y + pts[1]!.y) / 2;
      const curDist = Math.hypot(pts[0]!.x - pts[1]!.x, pts[0]!.y - pts[1]!.y);
      const midDx = curMidX - prevMidX;
      const midDy = curMidY - prevMidY;

      if (controlMode === 'spectate') {
        const { forward, right, flatForward } = computeCameraVectors(yaw, pitch);
        const speed = 0.15;
        targetX += (-right[0] * midDx + flatForward[0] * midDy) * speed;
        targetZ += (-right[2] * midDx + flatForward[1] * midDy) * speed;
        if (prevPinchDist > 0 && curDist > 0) {
          const dolly = (curDist - prevPinchDist) * 0.25;
          targetX += forward[0] * dolly;
          targetY += forward[1] * dolly;
          targetZ += forward[2] * dolly;
        }
      } else {
        const speed = dist * 0.002;
        targetX -= (Math.cos(yaw) * midDx + Math.sin(yaw) * midDy) * speed;
        targetZ -= (-Math.sin(yaw) * midDx + Math.cos(yaw) * midDy) * speed;
        if (prevPinchDist > 0 && curDist > 0) {
          dist = Math.max(4, Math.min(MAX_ORBIT_DIST, dist * (prevPinchDist / curDist)));
        }
      }
      prevMidX = curMidX;
      prevMidY = curMidY;
      prevPinchDist = curDist;
      opts.onPositionChange(targetX, targetY, targetZ, yaw, pitch);
      requestArea();
      markDirty();
    }
  };

  const onUp = (e: PointerEvent) => {
    const p = pointers.get(e.pointerId);
    const wasSingleClick = e.type === 'pointerup' && pointers.size === 1 && p && !p.moved;
    pointers.delete(e.pointerId);
    seedPinchState();

    if (!wasSingleClick || !p) return;
    if (p.button === 2 && opts.isRulerActive?.()) {
      opts.onRulerUndo3D?.();
      return;
    }
    if (p.button !== 0) return;

    if (opts.isRulerActive?.()) {
      const pt = pickWorldPoint(e.clientX, e.clientY);
      opts.onRulerClick3D?.(pt[0], pt[1], pt[2]);
      return;
    }

    const now = performance.now();
    if (now - lastClickAt <= 320 && Math.hypot(e.clientX - lastClickX, e.clientY - lastClickY) <= 12) {
      lastClickAt = 0;
      const pt = pickWorldPoint(e.clientX, e.clientY);
      opts.onUserInteract?.();
      targetX = pt[0];
      targetY = pt[1];
      targetZ = pt[2];
      opts.onPositionChange(targetX, targetY, targetZ, yaw, pitch);
      opts.onPick3D?.(pt[0], pt[1], pt[2]);
      requestArea();
      markDirty();
    } else {
      lastClickAt = now;
      lastClickX = e.clientX;
      lastClickY = e.clientY;
    }
  };

  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    if (controlMode === 'spectate') {
      opts.onUserInteract?.();
      const { forward } = computeCameraVectors(yaw, pitch);
      const step = -e.deltaY * 0.05 * flySpeed;
      targetX += forward[0] * step;
      targetY += forward[1] * step;
      targetZ += forward[2] * step;
      opts.onPositionChange(targetX, targetY, targetZ, yaw, pitch);
      requestArea();
    } else {
      dist = Math.max(4, Math.min(MAX_ORBIT_DIST, dist * (1 + e.deltaY * 0.001)));
    }
    markDirty();
  };
  const onCtx = (e: MouseEvent) => e.preventDefault();

  const attachCanvas = (el: HTMLCanvasElement) => {
    el.addEventListener('pointerdown', onDown);
    el.addEventListener('pointermove', onMove);
    el.addEventListener('pointerup', onUp);
    el.addEventListener('pointercancel', onUp);
    el.addEventListener('lostpointercapture', onUp);
    el.addEventListener('wheel', onWheel, { passive: false });
    el.addEventListener('contextmenu', onCtx);
    ro.observe(el);
  };
  const detachCanvas = (el: HTMLCanvasElement) => {
    ro.unobserve(el);
    el.removeEventListener('pointerdown', onDown);
    el.removeEventListener('pointermove', onMove);
    el.removeEventListener('pointerup', onUp);
    el.removeEventListener('pointercancel', onUp);
    el.removeEventListener('lostpointercapture', onUp);
    el.removeEventListener('wheel', onWheel);
    el.removeEventListener('contextmenu', onCtx);
  };
  const replaceCanvas = (): HTMLCanvasElement => {
    const next = activeCanvas.cloneNode(false) as HTMLCanvasElement;
    next.width = activeCanvas.width;
    next.height = activeCanvas.height;
    detachCanvas(activeCanvas);
    activeCanvas.replaceWith(next);
    activeCanvas = next;
    attachCanvas(activeCanvas);
    opts.onCanvasReplaced?.(activeCanvas);
    return activeCanvas;
  };

  const fallbackToWebGl2 = () => {
    if (destroyed || backend?.kind === 'webgl2') return;
    backend?.destroy();
    backend = null;
    const glCanvas = replaceCanvas();
    try {
      backend = createWebGl2BackendWithDraw(glCanvas, atlas, glslVertCode, glslFragCode);
      glCanvas.dataset.renderer = backend.kind;
      bumpEpoch();
      resetStreamState(false);
      requestArea(true);
      markDirty();
    } catch (err) {
      opts.onError(err instanceof Error ? err.message : 'WebGL2 fallback failed');
    }
  };

  try {
    backend = await createWebGpuBackend(activeCanvas, atlas, wgslCode, qualityMsaa(quality), fallbackToWebGl2);
  } catch {
    backend = null;
  }
  if (!backend) {
    // If canvas already had getContext('webgpu') called, clone a fresh canvas so WebGL2 can attach cleanly.
    const targetCanvas = activeCanvas.getContext('webgl2', { antialias: true, alpha: false })
      ? activeCanvas
      : replaceCanvas();
    backend = createWebGl2BackendWithDraw(targetCanvas, atlas, glslVertCode, glslFragCode);
  }
  activeCanvas.dataset.renderer = backend.kind;
  attachCanvas(activeCanvas);

  worker.onmessage = (ev) => {
    if (destroyed) return;
    if (ev.data.epoch !== epoch) return;

    if (ev.data.type === 'tile_mesh') {
      const tx = ev.data.tx as number;
      const tz = ev.data.tz as number;
      const clipSig = (ev.data.clipSig as string) ?? '';
      const tKey = `${tx},${tz}`;
      if (l0InFlight.get(tKey) === clipSig) l0InFlight.delete(tKey);

      const d0 = desiredL0Map.get(tKey);
      if (d0 && d0.clipSig === clipSig) {
        uploadOrRemoveMesh(
          ev.data.key,
          ev.data.vertices,
          ev.data.indices,
          ev.data.opaqueIndexCount,
          ev.data.cutoutIndexCount,
          ev.data.bounds,
        );
        readyL0.set(tKey, clipSig);
        const l1Key = `1:${tx}:${tz}`;
        if (d0.full && uploadedLodState.has(l1Key)) {
          removeBackendMesh(`lod:${l1Key}`);
          uploadedLodState.delete(l1Key);
        }
        reconcileAncestorsFromL1(tx, tz);
        markDirty();
      } else if (!d0 && lodPreset !== 'off' && inSectionBounds(activeBounds?.l1, tx, tz)) {
        const l1Key = `1:${tx}:${tz}`;
        if (!uploadedLodState.has(l1Key) && !emptyLod.has(l1Key)) {
          uploadOrRemoveMesh(
            ev.data.key,
            ev.data.vertices,
            ev.data.indices,
            ev.data.opaqueIndexCount,
            ev.data.cutoutIndexCount,
            ev.data.bounds,
          );
          readyL0.set(tKey, clipSig);
          if (readyLodData.has(l1Key)) {
            const d1 = desiredL1Map.get(l1Key);
            requestLodRemesh(1, tx, tz, 0, d1?.clipBounds, d1?.clipSig ?? '');
          } else if (!lodFetchInFlight.has(l1Key) && !lodQueue.some((q) => q.secKey === l1Key && !q.prefetchOnly)) {
            const d1 = desiredL1Map.get(l1Key);
            lodQueue.unshift({
              key: `lod:${l1Key}`,
              level: 1,
              sx: tx,
              sz: tz,
              secKey: l1Key,
              clipBounds: d1?.clipBounds,
              clipSig: d1?.clipSig ?? '',
            });
            pumpLodQueue();
          }
          markDirty();
        }
      }
      pumpL0Queue();
    } else if (ev.data.type === 'tile_error') {
      l0InFlight.delete(`${ev.data.tx},${ev.data.tz}`);
      console.warn('[L0]', ev.data.key, ev.data.message);
      pumpL0Queue();
    } else if (ev.data.type === 'lod_prefetched') {
      const level = ev.data.level as 1 | 2 | 3;
      const sx = ev.data.sx as number;
      const sz = ev.data.sz as number;
      const secKey = `${level}:${sx}:${sz}`;
      lodPrefetchInFlight.delete(secKey);
      if (ev.data.empty) {
        emptyLod.add(secKey);
      } else {
        readyLodData.add(secKey);
        for (const [nx, nz] of [[sx - 1, sz], [sx + 1, sz], [sx, sz - 1], [sx, sz + 1]] as const) {
          const nKey = `${level}:${nx}:${nz}`;
          const nState = uploadedLodState.get(nKey);
          if (nState && nState.mask < 15 && readyLodData.has(nKey)) {
            const nD1 = level === 1 ? desiredL1Map.get(nKey) : undefined;
            requestLodRemesh(level, nx, nz, nState.mask, nD1?.clipBounds, nD1?.clipSig ?? '');
          }
        }
        if (isDesiredLod(level, secKey) && !uploadedLodState.has(secKey)) {
          const d1 = level === 1 ? desiredL1Map.get(secKey) : undefined;
          const qm = computeDesiredQuadMask(level, sx, sz);
          if (qm < 15) requestLodRemesh(level, sx, sz, qm, d1?.clipBounds, d1?.clipSig ?? '');
        }
      }
      pumpLodQueue();
    } else if (ev.data.type === 'lod_mesh') {
      const level = ev.data.level as 1 | 2 | 3;
      const sx = ev.data.sx as number;
      const sz = ev.data.sz as number;
      const quadMask = ev.data.quadMask as number;
      const clipSig = (ev.data.clipSig as string) ?? '';
      const secKey = `${level}:${sx}:${sz}`;
      lodFetchInFlight.delete(secKey);
      lodPrefetchInFlight.delete(secKey);
      if (lodRemeshInFlight.get(secKey) === `${quadMask}:${clipSig}`) {
        lodRemeshInFlight.delete(secKey);
      }

      if (ev.data.empty) {
        emptyLod.add(secKey);
        removeBackendMesh(ev.data.key);
        uploadedLodState.delete(secKey);
        if (level === 1) {
          const tKey = `${sx},${sz}`;
          if (!desiredL0.has(tKey) && readyL0.has(tKey)) {
            removeBackendMesh(`l0:${sx}:${sz}`);
            readyL0.delete(tKey);
          }
          reconcileAncestorsFromL1(sx, sz);
        } else {
          if (level === 2) reconcileSection(3, sx >> 1, sz >> 1);
          evictChildIfUnmasked(level, sx, sz, 0);
        }
        markDirty();
      } else {
        const isNewFromHttp = !readyLodData.has(secKey);
        readyLodData.add(secKey);
        const targetMask = computeDesiredQuadMask(level, sx, sz);
        const d0 = level === 1 ? desiredL0Map.get(`${sx},${sz}`) : undefined;
        const isL0Covered = !!(d0?.full && readyL0.get(`${sx},${sz}`) === d0.clipSig);
        const d1 = level === 1 ? desiredL1Map.get(secKey) : undefined;
        const wantClipSig = d1?.clipSig ?? (level === 1 ? activeL1ClipSig : '');
        const stillNeeded =
          !isL0Covered && targetMask < 15 && (isDesiredLod(level, secKey) || uploadedLodState.has(secKey));

        if (!stillNeeded) {
          removeBackendMesh(ev.data.key);
          uploadedLodState.delete(secKey);
        } else {
          uploadOrRemoveMesh(
            ev.data.key,
            ev.data.vertices,
            ev.data.indices,
            ev.data.opaqueIndexCount,
            ev.data.cutoutIndexCount,
            ev.data.bounds,
          );
          uploadedLodState.set(secKey, { mask: quadMask, clipSig });
          if (targetMask !== quadMask || (level === 1 && clipSig !== wantClipSig)) {
            requestLodRemesh(level, sx, sz, targetMask, d1?.clipBounds ?? activeL1ClipWorld, wantClipSig);
          }
          if (level === 1) {
            const tKey = `${sx},${sz}`;
            if (!desiredL0.has(tKey) && readyL0.has(tKey)) {
              removeBackendMesh(`l0:${sx}:${sz}`);
              readyL0.delete(tKey);
            }
          } else {
            evictChildIfUnmasked(level, sx, sz, quadMask);
          }
        }

        if (level === 1) {
          reconcileAncestorsFromL1(sx, sz);
        } else if (level === 2) {
          reconcileSection(3, sx >> 1, sz >> 1);
        }

        if (isNewFromHttp) {
          for (const [nx, nz] of [[sx - 1, sz], [sx + 1, sz], [sx, sz - 1], [sx, sz + 1]] as const) {
            const nKey = `${level}:${nx}:${nz}`;
            const nState = uploadedLodState.get(nKey);
            if (nState && nState.mask < 15 && readyLodData.has(nKey)) {
              const nD1 = level === 1 ? desiredL1Map.get(nKey) : undefined;
              requestLodRemesh(level, nx, nz, nState.mask, nD1?.clipBounds, nD1?.clipSig ?? '');
            }
          }
        }
        markDirty();
      }
      pumpLodQueue();
    } else if (ev.data.type === 'lod_error') {
      const level = ev.data.level as 1 | 2 | 3;
      const sx = ev.data.sx as number;
      const sz = ev.data.sz as number;
      const secKey = `${level}:${sx}:${sz}`;
      lodFetchInFlight.delete(secKey);
      lodPrefetchInFlight.delete(secKey);
      lodRemeshInFlight.delete(secKey);
      if (readyLodData.delete(secKey)) {
        if (
          (isDesiredLod(level, secKey) || uploadedLodState.has(secKey)) &&
          !lodFetchInFlight.has(secKey) &&
          !lodQueue.some((q) => q.secKey === secKey)
        ) {
          const d1 = level === 1 ? desiredL1Map.get(secKey) : undefined;
          lodQueue.push({
            key: ev.data.key,
            level,
            sx,
            sz,
            secKey,
            clipBounds: d1?.clipBounds,
            clipSig: d1?.clipSig ?? '',
          });
        }
      } else {
        console.warn('[LOD]', ev.data.key, ev.data.message);
      }
      pumpLodQueue();
    }
  };

  const clearKeys = () => {
    keys.clear();
    padActions.clear();
  };
  const onKeyDown = (e: KeyboardEvent) => {
    if (e.ctrlKey || e.metaKey || e.altKey || isUiInputActive(e.target)) {
      keys.clear();
      return;
    }
    keys.add(e.code);
  };
  const onKeyUp = (e: KeyboardEvent) => {
    if (isUiInputActive(e.target)) {
      keys.clear();
      return;
    }
    keys.delete(e.code);
  };
  const onFocusIn = (e: FocusEvent) => {
    if (isUiInputActive(e.target)) keys.clear();
  };

  const touchPad = document.getElementById('touch-3d-pad');
  const padActivePointers = new Map<number, string>();
  const onPadDown = (e: PointerEvent) => {
    const btn = (e.target as HTMLElement | null)?.closest<HTMLElement>('[data-action]');
    const action = btn?.dataset.action;
    if (!action) return;
    e.preventDefault();
    btn!.setPointerCapture?.(e.pointerId);
    padActivePointers.set(e.pointerId, action);
    padActions.add(action);
  };
  const onPadUp = (e: PointerEvent) => {
    const action = padActivePointers.get(e.pointerId);
    if (!action) return;
    padActivePointers.delete(e.pointerId);
    if (![...padActivePointers.values()].includes(action)) {
      padActions.delete(action);
    }
  };

  window.addEventListener('keydown', onKeyDown);
  window.addEventListener('keyup', onKeyUp);
  window.addEventListener('blur', clearKeys);
  document.addEventListener('focusin', onFocusIn);
  touchPad?.addEventListener('pointerdown', onPadDown);
  touchPad?.addEventListener('pointerup', onPadUp);
  touchPad?.addEventListener('pointercancel', onPadUp);
  touchPad?.addEventListener('lostpointercapture', onPadUp);

  const viewProjBuf = new Float32Array(16);
  const projTmpBuf = new Float32Array(16);
  const sunBuf = new Float32Array(4);
  const fogBuf = new Float32Array(4);
  const camBuf = new Float32Array(4);

  let prevTime = performance.now();
  let rafId = 0;
  const frame = (now: number) => {
    if (destroyed) return;
    rafId = requestAnimationFrame(frame);
    if (isUiInputActive(document.activeElement)) keys.clear();
    if (resizeCanvas()) {
      backend?.resize(activeCanvas.width, activeCanvas.height);
      markDirty();
    }
    const dt = Math.min(0.1, (now - prevTime) / 1000);
    prevTime = now;

    const stepSpeed = 28 * flySpeed * dt;
    let moved = false;
    let zoomed = false;
    const { forward, right, flatForward } = computeCameraVectors(yaw, pitch);
    const fwd: readonly [number, number, number] =
      controlMode === 'spectate' ? forward : [flatForward[0], 0, flatForward[1]];
    if (keys.has('KeyW') || padActions.has('fwd')) {
      targetX += fwd[0] * stepSpeed;
      targetY += fwd[1] * stepSpeed;
      targetZ += fwd[2] * stepSpeed;
      moved = true;
    }
    if (keys.has('KeyS') || padActions.has('back')) {
      targetX -= fwd[0] * stepSpeed;
      targetY -= fwd[1] * stepSpeed;
      targetZ -= fwd[2] * stepSpeed;
      moved = true;
    }
    if (keys.has('KeyD') || padActions.has('right')) {
      targetX += right[0] * stepSpeed;
      targetZ += right[2] * stepSpeed;
      moved = true;
    }
    if (keys.has('KeyA') || padActions.has('left')) {
      targetX -= right[0] * stepSpeed;
      targetZ -= right[2] * stepSpeed;
      moved = true;
    }
    if (keys.has('Space') || padActions.has('up')) { targetY += stepSpeed; moved = true; }
    if (keys.has('ShiftLeft') || keys.has('ShiftRight') || padActions.has('down')) { targetY -= stepSpeed; moved = true; }
    if (padActions.has('zoom-in')) {
      if (controlMode === 'spectate') {
        targetX += forward[0] * stepSpeed;
        targetY += forward[1] * stepSpeed;
        targetZ += forward[2] * stepSpeed;
        moved = true;
      } else {
        dist = Math.max(4, dist * Math.exp(-1.5 * dt));
        zoomed = true;
      }
    }
    if (padActions.has('zoom-out')) {
      if (controlMode === 'spectate') {
        targetX -= forward[0] * stepSpeed;
        targetY -= forward[1] * stepSpeed;
        targetZ -= forward[2] * stepSpeed;
        moved = true;
      } else {
        dist = Math.min(MAX_ORBIT_DIST, dist * Math.exp(1.5 * dt));
        zoomed = true;
      }
    }

    if (moved) {
      opts.onUserInteract?.();
      opts.onPositionChange(targetX, targetY, targetZ, yaw, pitch);
      requestArea();
    }
    if (moved || zoomed) {
      markDirty();
    }

    if (needsRender && backend) {
      needsRender = false;
      const pose = computeCameraPose(controlMode, targetX, targetY, targetZ, yaw, pitch, dist);
      const zeroToOne = backend.kind === 'webgpu';
      lookAtViewProjInto(
        viewProjBuf,
        projTmpBuf,
        pose.eye,
        pose.target,
        activeCanvas.width / Math.max(1, activeCanvas.height),
        zeroToOne,
      );
      const lighting = computeLighting(dim, night, fullbright);
      sunBuf[0] = cutY !== null && Number.isFinite(cutY) ? cutY : lighting.sun[0];
      sunBuf[1] = lighting.sun[1];
      sunBuf[2] = lighting.sun[2];
      sunBuf[3] = lighting.sun[3];
      const [fogStart, fogEnd] = computeFogRange(lodPreset, maxLodLevel, reqRadius);
      fogBuf[0] = lighting.sky[0];
      fogBuf[1] = lighting.sky[1];
      fogBuf[2] = lighting.sky[2];
      fogBuf[3] = fogStart;
      camBuf[0] = pose.eye[0];
      camBuf[1] = pose.eye[1];
      camBuf[2] = pose.eye[2];
      camBuf[3] = fogEnd;
      backend.render(viewProjBuf, sunBuf, lighting.sky, fogBuf, camBuf);
      opts.onFrameCamera?.(
        viewProjBuf,
        pose.eye,
        activeCanvas.clientWidth,
        activeCanvas.clientHeight,
        yaw,
        zeroToOne,
      );
    }
  };
  requestArea(true);
  rafId = requestAnimationFrame(frame);

  return {
    setState(s) {
      const nextControlMode = s.controlMode ?? controlMode;
      const modeChanged = nextControlMode !== controlMode;
      const nextRadius =
        s.radius !== undefined ? clamp3dSettingRadius(s.radius, maxAllowed) : reqRadius;
      const nextLod = s.lodPreset !== undefined ? clampLodPreset(s.lodPreset, maxLodLevel) : lodPreset;
      const dimChanged = s.dim !== dim;
      dim = s.dim;
      night = s.night;
      reqRadius = nextRadius;
      lodPreset = nextLod;
      if (s.fullbright) fullbright = s.fullbright;
      if (s.flySpeed !== undefined) flySpeed = clampFlySpeed(s.flySpeed);
      if (s.cutY !== undefined) cutY = s.cutY;

      if (s.quality && s.quality !== quality) {
        quality = s.quality;
        if (resizeCanvas()) backend?.resize(activeCanvas.width, activeCanvas.height);
        if (backend?.setSampleCount) {
          void backend.setSampleCount(qualityMsaa(quality)).then(() => markDirty());
        }
      }

      if (modeChanged) {
        const prevMode = controlMode;
        controlMode = nextControlMode;
        const [nx, ny, nz] = convertControlModeAnchor(
          prevMode,
          nextControlMode,
          s.x,
          s.y,
          s.z,
          yaw,
          pitch,
          dist,
        );
        targetX = nx;
        targetY = ny;
        targetZ = nz;
        if (nx !== s.x || ny !== s.y || nz !== s.z) {
          opts.onPositionChange(targetX, targetY, targetZ, yaw, pitch);
        }
      } else {
        targetX = s.x;
        targetY = s.y;
        targetZ = s.z;
      }

      if (dimChanged) {
        bumpEpoch();
        resetStreamState(true);
        backend?.clearMeshes();
        worker.postMessage({ type: 'clear_lod' });
      }
      markDirty();
      requestArea(true);
    },
    setYawPitch(nextYaw, nextPitch) {
      yaw = nextYaw;
      if (nextPitch !== undefined && Number.isFinite(nextPitch)) {
        pitch = Math.max(-1.45, Math.min(1.45, nextPitch));
      }
      opts.onPositionChange(targetX, targetY, targetZ, yaw, pitch);
      markDirty();
    },
    requestRender: markDirty,
    destroy() {
      destroyed = true;
      bumpEpoch();
      if (areaTimer !== null) clearTimeout(areaTimer);
      cancelAnimationFrame(rafId);
      ro.disconnect();
      detachCanvas(activeCanvas);
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', clearKeys);
      document.removeEventListener('focusin', onFocusIn);
      touchPad?.removeEventListener('pointerdown', onPadDown);
      touchPad?.removeEventListener('pointerup', onPadUp);
      touchPad?.removeEventListener('pointercancel', onPadUp);
      touchPad?.removeEventListener('lostpointercapture', onPadUp);
      worker.postMessage({ type: 'clear_lod' });
      worker.terminate();
      backend?.destroy();
      atlas.close();
    },
  };
}

function createWebGl2BackendWithDraw(
  canvas: HTMLCanvasElement,
  atlas: ImageBitmap,
  vertSrc: string,
  fragSrc: string,
): RendererBackend {
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
  if (!gl) throw new Error('Neither WebGPU nor WebGL2 is supported');

  const compile = (type: number, src: string) => {
    const sh = gl.createShader(type)!;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(sh) || 'Shader compile error');
    }
    return sh;
  };

  const prog = gl.createProgram()!;
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, vertSrc));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fragSrc));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(prog) || 'Program link error');
  }

  const tex = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, atlas);

  const uViewProj = gl.getUniformLocation(prog, 'u_viewProj');
  const uSun = gl.getUniformLocation(prog, 'u_sun');
  const uFogColor = gl.getUniformLocation(prog, 'u_fogColor');
  const uCamPos = gl.getUniformLocation(prog, 'u_camPos');
  const uTranslucent = gl.getUniformLocation(prog, 'u_translucent');
  const uPass = gl.getUniformLocation(prog, 'u_pass');
  const meshes = new Map<string, GpuMesh & { vao: WebGLVertexArrayObject }>();
  const frustumPlanes = new Float32Array(24);
  const visibleMeshes: Array<GpuMesh & { vao: WebGLVertexArrayObject }> = [];

  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.CULL_FACE);
  let vpW = 0;
  let vpH = 0;

  return {
    kind: 'webgl2',
    uploadMesh(key, vertices, indices, opaqueIndexCount, cutoutIndexCount, bounds) {
      meshes.get(key)?.destroy();
      if (indices.length === 0) {
        meshes.delete(key);
        return;
      }
      const { opaqueCount, cutoutCount } = computePassRanges(indices.length, opaqueIndexCount, cutoutIndexCount);
      const vao = gl.createVertexArray()!;
      const vbo = gl.createBuffer()!;
      const ibo = gl.createBuffer()!;
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

      const stride = FLOATS_PER_VERTEX * 4;
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 2, gl.FLOAT, false, stride, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, stride, 20);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 3, gl.FLOAT, false, stride, 36);
      gl.bindVertexArray(null);

      meshes.set(key, {
        vao,
        indexCount: indices.length,
        opaqueIndexCount: opaqueCount,
        cutoutIndexCount: cutoutCount,
        bounds: new Float32Array(bounds),
        destroy: () => {
          gl.deleteVertexArray(vao);
          gl.deleteBuffer(vbo);
          gl.deleteBuffer(ibo);
        },
      });
    },
    removeMesh(key) {
      meshes.get(key)?.destroy();
      meshes.delete(key);
    },
    clearMeshes() {
      for (const m of meshes.values()) m.destroy();
      meshes.clear();
    },
    resize(w, h) {
      gl.viewport(0, 0, w, h);
    },
    render(viewProj, sun, sky, fogColor, camPos) {
      if (canvas.width === 0 || canvas.height === 0) return;
      if (canvas.width !== vpW || canvas.height !== vpH) {
        vpW = canvas.width;
        vpH = canvas.height;
        gl.viewport(0, 0, vpW, vpH);
      }
      extractFrustumPlanes(viewProj, false, frustumPlanes);
      visibleMeshes.length = 0;
      for (const m of meshes.values()) {
        if (aabbInFrustum(frustumPlanes, m.bounds)) visibleMeshes.push(m);
      }

      gl.clearColor(sky[0], sky[1], sky[2], 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(prog);
      gl.uniformMatrix4fv(uViewProj, false, viewProj);
      gl.uniform4fv(uSun, sun);
      if (uFogColor) gl.uniform4fv(uFogColor, fogColor);
      if (uCamPos) gl.uniform4fv(uCamPos, camPos);

      gl.disable(gl.BLEND);
      gl.depthMask(true);
      gl.enable(gl.CULL_FACE);
      if (uPass) gl.uniform1i(uPass, 0);
      if (uTranslucent) gl.uniform1f(uTranslucent, 0);
      for (let i = 0; i < visibleMeshes.length; i++) {
        const m = visibleMeshes[i]!;
        if (m.opaqueIndexCount === 0) continue;
        gl.bindVertexArray(m.vao);
        gl.drawElements(gl.TRIANGLES, m.opaqueIndexCount, gl.UNSIGNED_INT, 0);
      }

      gl.disable(gl.CULL_FACE);
      if (uPass) gl.uniform1i(uPass, 1);
      if (uTranslucent) gl.uniform1f(uTranslucent, 0);
      for (let i = 0; i < visibleMeshes.length; i++) {
        const m = visibleMeshes[i]!;
        if (m.cutoutIndexCount === 0) continue;
        gl.bindVertexArray(m.vao);
        gl.drawElements(gl.TRIANGLES, m.cutoutIndexCount, gl.UNSIGNED_INT, m.opaqueIndexCount * 4);
      }

      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.enable(gl.CULL_FACE);
      if (uPass) gl.uniform1i(uPass, 2);
      if (uTranslucent) gl.uniform1f(uTranslucent, 1);
      for (let i = 0; i < visibleMeshes.length; i++) {
        const m = visibleMeshes[i]!;
        const firstTrans = m.opaqueIndexCount + m.cutoutIndexCount;
        const transCount = m.indexCount - firstTrans;
        if (transCount <= 0) continue;
        gl.bindVertexArray(m.vao);
        gl.drawElements(gl.TRIANGLES, transCount, gl.UNSIGNED_INT, firstTrans * 4);
      }

      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.enable(gl.CULL_FACE);
      gl.bindVertexArray(null);
    },
    destroy() {
      for (const m of meshes.values()) m.destroy();
      meshes.clear();
      gl.deleteTexture(tex);
      gl.deleteProgram(prog);
    },
  };
}
