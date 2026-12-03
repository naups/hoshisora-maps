import type { ControlMode, FullbrightMode, LodPreset } from './types';
import { clamp3dSettingRadius, clampLodPreset, normalizeDimSlug } from './types';

const FALLBACK_WGSL = /* wgsl */ `
struct Uniforms {
  viewProj: mat4x4<f32>,
  sun: vec4<f32>,
  fogColor: vec4<f32>,
  camPos: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var atlas: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) local_uv: vec2<f32>,
  @location(1) tile_rect: vec4<f32>,
  @location(2) tint: vec3<f32>,
  @location(3) world_pos: vec3<f32>,
};

@vertex fn vs_main(
  @location(0) p: vec3<f32>,
  @location(1) local_uv: vec2<f32>,
  @location(2) tile_rect: vec4<f32>,
  @location(3) tint: vec3<f32>,
) -> VsOut {
  var o: VsOut;
  o.pos = u.viewProj * vec4<f32>(p, 1.0);
  o.local_uv = local_uv;
  o.tile_rect = tile_rect;
  o.tint = tint;
  o.world_pos = p;
  return o;
}

fn tiled_atlas_uv(local_uv: vec2<f32>, tile_rect: vec4<f32>) -> vec2<f32> {
  let rect_min = min(tile_rect.xy, tile_rect.xy + tile_rect.zw);
  let rect_max = max(tile_rect.xy, tile_rect.xy + tile_rect.zw);
  let tex_dims = max(vec2<f32>(textureDimensions(atlas)), vec2<f32>(1.0));
  let half_texel = 0.5 / tex_dims;
  let rect_mid = 0.5 * (rect_min + rect_max);
  let uv_min = min(rect_min + half_texel, rect_mid);
  let uv_max = max(rect_max - half_texel, rect_mid);
  let tiled = tile_rect.xy + fract(local_uv) * tile_rect.zw;
  return clamp(tiled, uv_min, uv_max);
}

fn sample_tile(i: VsOut) -> vec4<f32> {
  if (i.tile_rect.z <= 0.0) {
    return vec4<f32>(1.0, 1.0, 1.0, clamp(i.local_uv.x, 0.0, 1.0));
  }
  return textureSampleLevel(atlas, samp, tiled_atlas_uv(i.local_uv, i.tile_rect), 0.0);
}

fn shade_color(tex: vec4<f32>, i: VsOut, alpha: f32) -> vec4<f32> {
  let fullbright = u.sun.z > 0.5;
  let ambient = select(u.sun.w, max(u.sun.w, 1.0), fullbright);
  let day_factor = clamp((ambient - 0.32) / 0.68, 0.0, 1.0);
  let moon_tint = mix(vec3<f32>(0.78, 0.85, 1.08), vec3<f32>(1.0), day_factor);
  var rgb: vec3<f32>;
  if (i.tile_rect.z <= 0.0) {
    let lod_light = select(clamp(i.local_uv.y, 0.05, 1.0), 1.0, i.local_uv.y <= 0.0);
    rgb = select(
      i.tint * lod_light * ambient * moon_tint,
      i.tint * mix(0.88, 1.0, lod_light),
      fullbright,
    );
  } else {
    var lit_tint = i.tint;
    if (fullbright) {
      let peak = max(i.tint.r, max(i.tint.g, i.tint.b));
      let target_luma = mix(0.84, 1.0, clamp(peak, 0.0, 1.0));
      let boost = clamp(target_luma / max(peak, 0.015), 1.0, 14.0);
      lit_tint = min(i.tint * boost, vec3<f32>(1.0));
    }
    rgb = tex.rgb * lit_tint * ambient * moon_tint;
  }
  if (u.camPos.w > u.fogColor.w) {
    let dist = distance(i.world_pos, u.camPos.xyz);
    let fog_t = clamp((dist - u.fogColor.w) / max(u.camPos.w - u.fogColor.w, 1.0), 0.0, 1.0);
    rgb = mix(rgb, u.fogColor.rgb, fog_t * fog_t);
  }
  return vec4<f32>(rgb, alpha);
}

@fragment fn fs_main(i: VsOut) -> @location(0) vec4<f32> {
  let tex = sample_tile(i);
  if (tex.a < 0.1) { discard; }
  return shade_color(tex, i, tex.a);
}

@fragment fn fs_cutout(i: VsOut) -> @location(0) vec4<f32> {
  let tex = sample_tile(i);
  if (tex.a < 0.5) { discard; }
  return shade_color(tex, i, 1.0);
}

@fragment fn fs_translucent(i: VsOut) -> @location(0) vec4<f32> {
  let tex = sample_tile(i);
  if (tex.a < 0.01) { discard; }
  return shade_color(tex, i, tex.a);
}
`;

const FALLBACK_GLSL_VERT = `#version 300 es
layout(location=0) in vec3 a_pos;
layout(location=1) in vec2 a_local_uv;
layout(location=2) in vec4 a_tile_rect;
layout(location=3) in vec3 a_tint;
uniform mat4 u_viewProj;
out vec2 v_local_uv;
out vec4 v_tile_rect;
out vec3 v_tint;
out vec3 v_world_pos;
void main() {
  gl_Position = u_viewProj * vec4(a_pos, 1.0);
  v_local_uv = a_local_uv;
  v_tile_rect = a_tile_rect;
  v_tint = a_tint;
  v_world_pos = a_pos;
}`;

const FALLBACK_GLSL_FRAG = `#version 300 es
precision highp float;
in vec2 v_local_uv;
in vec4 v_tile_rect;
in vec3 v_tint;
in vec3 v_world_pos;
uniform sampler2D u_atlas;
uniform vec4 u_sun;
uniform vec4 u_fogColor;
uniform vec4 u_camPos;
uniform float u_translucent;
uniform int u_pass;
out vec4 fragColor;
vec2 tiled_atlas_uv() {
  vec2 rect_min = min(v_tile_rect.xy, v_tile_rect.xy + v_tile_rect.zw);
  vec2 rect_max = max(v_tile_rect.xy, v_tile_rect.xy + v_tile_rect.zw);
  vec2 tex_dims = max(vec2(textureSize(u_atlas, 0)), vec2(1.0));
  vec2 half_texel = 0.5 / tex_dims;
  vec2 rect_mid = 0.5 * (rect_min + rect_max);
  vec2 uv_min = min(rect_min + half_texel, rect_mid);
  vec2 uv_max = max(rect_max - half_texel, rect_mid);
  vec2 tiled = v_tile_rect.xy + fract(v_local_uv) * v_tile_rect.zw;
  return clamp(tiled, uv_min, uv_max);
}
void main() {
  bool is_lod = v_tile_rect.z <= 0.0;
  vec4 tex = is_lod
    ? vec4(1.0, 1.0, 1.0, clamp(v_local_uv.x, 0.0, 1.0))
    : texture(u_atlas, tiled_atlas_uv());
  float cutoff = (u_pass == 2 || u_translucent > 0.5) ? 0.01 : (u_pass == 1 ? 0.5 : 0.1);
  if (tex.a < cutoff) discard;
  bool fullbright = u_sun.z > 0.5;
  float ambient = fullbright ? max(u_sun.w, 1.0) : u_sun.w;
  float day_factor = clamp((ambient - 0.32) / 0.68, 0.0, 1.0);
  vec3 moon_tint = mix(vec3(0.78, 0.85, 1.08), vec3(1.0), day_factor);
  vec3 rgb;
  if (is_lod) {
    float lod_light = v_local_uv.y <= 0.0 ? 1.0 : clamp(v_local_uv.y, 0.05, 1.0);
    rgb = fullbright
      ? v_tint * mix(0.88, 1.0, lod_light)
      : v_tint * lod_light * ambient * moon_tint;
  } else {
    vec3 lit_tint = v_tint;
    if (fullbright) {
      float peak = max(v_tint.r, max(v_tint.g, v_tint.b));
      float target_luma = mix(0.84, 1.0, clamp(peak, 0.0, 1.0));
      float boost = clamp(target_luma / max(peak, 0.015), 1.0, 14.0);
      lit_tint = min(v_tint * boost, vec3(1.0));
    }
    rgb = tex.rgb * lit_tint * ambient * moon_tint;
  }
  if (u_camPos.w > u_fogColor.w) {
    float dist = distance(v_world_pos, u_camPos.xyz);
    float fog_t = clamp((dist - u_fogColor.w) / max(u_camPos.w - u_fogColor.w, 1.0), 0.0, 1.0);
    rgb = mix(rgb, u_fogColor.rgb, fog_t * fog_t);
  }
  fragColor = vec4(rgb, u_pass == 1 ? 1.0 : tex.a);
}`;

const FLOATS_PER_VERTEX = 12;
const MSAA_SAMPLE_COUNT = 4;
const MAX_ORBIT_DIST = 480;
const MAX_IN_FLIGHT_L0 = 4;
const MAX_IN_FLIGHT_LOD = 6;
const L0_THROTTLE_MS = 60;
const LOD_MIN_CHUNKS = [16, 32, 56] as const;
const LOD_RADIUS_PAD = [8, 20, 44] as const;

interface GpuMesh {
  indexCount: number;
  opaqueIndexCount: number;
  cutoutIndexCount: number;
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
  ): void;
  removeMesh(key: string): void;
  clearMeshes(): void;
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
    sun: [0.4, 0.85, fullbright, intensity],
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

export function selectCompatibleWgsl(wgsl?: string): string {
  return wgsl && wgsl.includes('@location(3)') && wgsl.includes('fogColor') ? wgsl : FALLBACK_WGSL;
}

export function selectCompatibleGlsl(
  vert?: string,
  frag?: string,
): { vert: string; frag: string } {
  return vert && frag && vert.includes('a_tile_rect') && frag.includes('u_fogColor')
    ? { vert, frag }
    : { vert: FALLBACK_GLSL_VERT, frag: FALLBACK_GLSL_FRAG };
}

export interface TileCoord {
  key: string;
  tx: number;
  tz: number;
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
  exclude: SectionBounds | null,
  stepBlocks: number,
  camX: number,
  camZ: number,
  make: (sx: number, sz: number) => T,
): T[] {
  const items: Array<{ item: T; dist2: number }> = [];
  for (let sx = bounds.minX; sx <= bounds.maxX; sx++) {
    for (let sz = bounds.minZ; sz <= bounds.maxZ; sz++) {
      if (exclude && sx >= exclude.minX && sx <= exclude.maxX && sz >= exclude.minZ && sz <= exclude.maxZ) {
        continue;
      }
      const dx = (sx + 0.5) * stepBlocks - camX;
      const dz = (sz + 0.5) * stepBlocks - camZ;
      items.push({ item: make(sx, sz), dist2: dx * dx + dz * dz });
    }
  }
  items.sort((a, b) => a.dist2 - b.dist2);
  return items.map((e) => e.item);
}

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

  const l0Bounds: SectionBounds = {
    minX: Math.floor((baseCx - r0) / 4),
    maxX: Math.floor((baseCx + r0) / 4),
    minZ: Math.floor((baseCz - r0) / 4),
    maxZ: Math.floor((baseCz + r0) / 4),
  };
  const l0 = collectSortedGrid(l0Bounds, null, 64, camX, camZ, (tx, tz) => ({
    key: `l0:${tx}:${tz}`,
    tx,
    tz,
  }));

  let l1Bounds: SectionBounds | null = null;
  let l2Bounds: SectionBounds | null = null;
  let l3Bounds: SectionBounds | null = null;
  let l1: LodSectionCoord[] = [];
  let l2: LodSectionCoord[] = [];
  let l3: LodSectionCoord[] = [];

  if (targetLevel >= 1) {
    const r1 = lodHorizonChunks(1, r0);
    l1Bounds = {
      minX: Math.floor((baseCx - r1) / 4) & ~1,
      maxX: Math.floor((baseCx + r1) / 4) | 1,
      minZ: Math.floor((baseCz - r1) / 4) & ~1,
      maxZ: Math.floor((baseCz + r1) / 4) | 1,
    };
    l1 = collectSortedGrid(l1Bounds, l0Bounds, 64, camX, camZ, (sx, sz) => ({
      key: `lod:1:${sx}:${sz}`,
      level: 1 as const,
      sx,
      sz,
    }));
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
    l2 = collectSortedGrid(l2Bounds, l1InL2, 128, camX, camZ, (sx, sz) => ({
      key: `lod:2:${sx}:${sz}`,
      level: 2 as const,
      sx,
      sz,
    }));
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
    l3 = collectSortedGrid(l3Bounds, l2InL3, 256, camX, camZ, (sx, sz) => ({
      key: `lod:3:${sx}:${sz}`,
      level: 3 as const,
      sx,
      sz,
    }));
  }

  return {
    l0,
    l1,
    l2,
    l3,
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

function perspective(
  fovRad: number,
  aspect: number,
  near: number,
  far: number,
  zeroToOne: boolean,
): Float32Array {
  const f = 1 / Math.tan(fovRad / 2);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, zeroToOne ? far * nf : (far + near) * nf, -1,
    0, 0, zeroToOne ? far * near * nf : 2 * far * near * nf, 0,
  ]);
}

function lookAtViewProj(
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
  let sy = 0;
  let sz = fx;
  const sl = Math.hypot(sx, sy, sz) || 1;
  sx /= sl; sz /= sl;

  const ux = sy * fz - sz * fy;
  const uy = sz * fx - sx * fz;
  const uz = sx * fy - sy * fx;

  const v = [
    sx, ux, -fx, 0,
    sy, uy, -fy, 0,
    sz, uz, -fz, 0,
    -(sx * eye[0] + sy * eye[1] + sz * eye[2]),
    -(ux * eye[0] + uy * eye[1] + uz * eye[2]),
    fx * eye[0] + fy * eye[1] + fz * eye[2],
    1,
  ];
  const p = perspective((60 * Math.PI) / 180, aspect, 0.25, 2400, zeroToOne);
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        p[r]! * v[c * 4]! +
        p[4 + r]! * v[c * 4 + 1]! +
        p[8 + r]! * v[c * 4 + 2]! +
        p[12 + r]! * v[c * 4 + 3]!;
    }
  }
  return out;
}

async function createWebGpuBackend(
  canvas: HTMLCanvasElement,
  atlas: ImageBitmap,
  wgslCode: string,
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

  const cutoutEntry = wgslCode.includes('fn fs_cutout') ? 'fs_cutout' : 'fs_main';

  const tryBuildPipelines = async (sampleCount: 1 | 4) => {
    device.pushErrorScope('validation');
    const opaquePipeline = device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: vertexState,
      fragment: { module, entryPoint: 'fs_main', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      multisample: { count: sampleCount },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const cutoutPipeline = device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: vertexState,
      fragment: { module, entryPoint: cutoutEntry, targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      multisample: { count: sampleCount },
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
      multisample: { count: sampleCount },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
    });
    const probeDepth = device.createTexture({
      size: [1, 1, 1],
      format: 'depth24plus',
      sampleCount,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const probeColor =
      sampleCount > 1
        ? device.createTexture({
            size: [1, 1, 1],
            format,
            sampleCount,
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
          })
        : null;
    probeDepth.destroy();
    probeColor?.destroy();
    const err = await device.popErrorScope();
    if (err) return { err: err.message, pipelines: null };
    return { err: null, pipelines: { opaquePipeline, cutoutPipeline, translucentPipeline } };
  };

  let sampleCount: 1 | 4 = MSAA_SAMPLE_COUNT;
  let built = await tryBuildPipelines(sampleCount);
  if (built.err || !built.pipelines) {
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

  const { opaquePipeline, cutoutPipeline, translucentPipeline } = built.pipelines;
  const uniformBuf = device.createBuffer({
    size: 112,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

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
  const createAttachments = (w: number, h: number) => ({
    msaaColorTex:
      sampleCount > 1
        ? device.createTexture({
            size: [w, h, 1],
            format,
            sampleCount,
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
          })
        : null,
    depthTex: device.createTexture({
      size: [w, h, 1],
      format: 'depth24plus',
      sampleCount,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    }),
  });
  let { msaaColorTex, depthTex } = createAttachments(rtWidth, rtHeight);

  const resizeTargets = (w: number, h: number) => {
    rtWidth = Math.max(1, w);
    rtHeight = Math.max(1, h);
    msaaColorTex?.destroy();
    depthTex.destroy();
    ({ msaaColorTex, depthTex } = createAttachments(rtWidth, rtHeight));
  };

  return {
    kind: 'webgpu',
    uploadMesh(key, vertices, indices, opaqueIndexCount, cutoutIndexCount) {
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
    resize: resizeTargets,
    render(viewProj, sun, sky, fogColor, camPos) {
      if (destroyed || faulted || canvas.width === 0 || canvas.height === 0) return;
      if (canvas.width !== rtWidth || canvas.height !== rtHeight) {
        resizeTargets(canvas.width, canvas.height);
      }
      const uniformData = new Float32Array(28);
      uniformData.set(viewProj, 0);
      uniformData.set(sun, 16);
      uniformData.set(fogColor, 20);
      uniformData.set(camPos, 24);
      device.queue.writeBuffer(uniformBuf, 0, uniformData);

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
      for (const m of meshes.values()) {
        if (m.opaqueIndexCount === 0) continue;
        pass.setVertexBuffer(0, m.vb);
        pass.setIndexBuffer(m.ib, 'uint32');
        pass.drawIndexed(m.opaqueIndexCount);
      }
      pass.setPipeline(cutoutPipeline);
      for (const m of meshes.values()) {
        if (m.cutoutIndexCount === 0) continue;
        pass.setVertexBuffer(0, m.vb);
        pass.setIndexBuffer(m.ib, 'uint32');
        pass.drawIndexed(m.cutoutIndexCount, 1, m.opaqueIndexCount);
      }
      pass.setPipeline(translucentPipeline);
      for (const m of meshes.values()) {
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
  }) => void;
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

  let activeCanvas = opts.canvas;
  const wgslCode = selectCompatibleWgsl(workerReady.wgsl);
  const glslCode = selectCompatibleGlsl(workerReady.glslVert, workerReady.glslFrag);

  const resizeCanvas = (): boolean => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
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

  const pointers = new Map<number, { x: number; y: number; button: number }>();
  let prevPinchDist = 0;
  let prevMidX = 0;
  let prevMidY = 0;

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
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, button: e.button });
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
  const desiredL0 = new Set<string>();
  const readyL0 = new Set<string>();
  const desiredL1 = new Set<string>();
  const desiredL2 = new Set<string>();
  const desiredL3 = new Set<string>();
  const readyLodData = new Set<string>();
  const uploadedLodMask = new Map<string, number>();
  const emptyLod = new Set<string>();
  const l0InFlight = new Set<string>();
  let l0Queue: TileCoord[] = [];
  const lodFetchInFlight = new Set<string>();
  const lodRemeshInFlight = new Map<string, number>();
  let lodQueue: Array<LodSectionCoord & { secKey: string }> = [];
  const keys = new Set<string>();
  const padActions = new Set<string>();

  const maxAllowed = Number.isFinite(opts.maxRadius) ? Math.max(1, Math.trunc(opts.maxRadius)) : 8;
  let reqRadius =
    opts.radius !== undefined ? clamp3dSettingRadius(opts.radius, maxAllowed) : clamp3dRadius(maxAllowed);

  const inBounds = (b: SectionBounds | null | undefined, x: number, z: number): boolean =>
    !!b && x >= b.minX && x <= b.maxX && z >= b.minZ && z <= b.maxZ;

  const isDesiredLod = (level: 1 | 2 | 3, secKey: string): boolean =>
    level === 1 ? desiredL1.has(secKey) : level === 2 ? desiredL2.has(secKey) : desiredL3.has(secKey);

  const isL1ChildCovered = (cx1: number, cz1: number): boolean => {
    const tKey = `${cx1},${cz1}`;
    if (readyL0.has(tKey)) return true;
    const sKey = `1:${cx1}:${cz1}`;
    return desiredL1.has(sKey) && (uploadedLodMask.has(sKey) || emptyLod.has(sKey));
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
    if (desiredL2.has(sKey) && (uploadedLodMask.has(sKey) || emptyLod.has(sKey))) return true;
    return inBounds(activeBounds?.l1, cx2 * 2, cz2 * 2) && computeL2QuadMask(cx2, cz2) === 15;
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

  const uploadOrRemoveMesh = (
    key: string,
    vertices: Float32Array,
    indices: Uint32Array,
    opaqueIndexCount?: number,
    cutoutIndexCount?: number,
  ) => {
    if (indices.length === 0) {
      backend?.removeMesh(key);
      return;
    }
    const { opaqueCount, cutoutCount } = computePassRanges(
      indices.length,
      opaqueIndexCount,
      cutoutIndexCount,
    );
    backend?.uploadMesh(key, vertices, indices, opaqueCount, cutoutCount);
  };

  const requestLodRemesh = (level: 1 | 2 | 3, sx: number, sz: number, quadMask: number) => {
    const secKey = `${level}:${sx}:${sz}`;
    if (!readyLodData.has(secKey) || emptyLod.has(secKey)) return;
    if (lodRemeshInFlight.get(secKey) === quadMask) return;
    lodRemeshInFlight.set(secKey, quadMask);
    worker.postMessage({
      type: 'lod_remesh',
      key: `lod:${secKey}`,
      epoch,
      dim,
      level,
      sx,
      sz,
      quadMask,
    });
  };

  const reconcileSection = (level: 2 | 3, sx: number, sz: number) => {
    const secKey = `${level}:${sx}:${sz}`;
    const curMask = uploadedLodMask.get(secKey);
    if (curMask === undefined) return;
    const nextMask = computeDesiredQuadMask(level, sx, sz);
    if (nextMask >= 15) {
      backend?.removeMesh(`lod:${secKey}`);
      uploadedLodMask.delete(secKey);
      markDirty();
    } else if (nextMask !== curMask && readyLodData.has(secKey)) {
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
        if (!isDesiredLod(childLevel, cKey) && uploadedLodMask.has(cKey)) {
          backend?.removeMesh(`lod:${cKey}`);
          uploadedLodMask.delete(cKey);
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
    readyL0.clear();
    desiredL1.clear();
    desiredL2.clear();
    desiredL3.clear();
    uploadedLodMask.clear();
    l0InFlight.clear();
    l0Queue = [];
    lodFetchInFlight.clear();
    lodRemeshInFlight.clear();
    lodQueue = [];
    if (clearLodCacheData) {
      readyLodData.clear();
      emptyLod.clear();
    }
  };

  const pumpL0Queue = () => {
    while (l0InFlight.size < MAX_IN_FLIGHT_L0 && l0Queue.length > 0) {
      const next = l0Queue.shift()!;
      const tKey = `${next.tx},${next.tz}`;
      if (!desiredL0.has(tKey) || readyL0.has(tKey) || l0InFlight.has(tKey)) continue;
      l0InFlight.add(tKey);
      worker.postMessage({
        type: 'tile',
        key: next.key,
        epoch,
        dim,
        tx: next.tx,
        tz: next.tz,
      });
    }
  };

  const pumpLodQueue = () => {
    while (lodFetchInFlight.size < MAX_IN_FLIGHT_LOD && lodQueue.length > 0) {
      const next = lodQueue.shift()!;
      if (emptyLod.has(next.secKey) || lodFetchInFlight.has(next.secKey)) continue;
      const quadMask = computeDesiredQuadMask(next.level, next.sx, next.sz);
      if (quadMask >= 15) continue;
      if (readyLodData.has(next.secKey)) {
        if (uploadedLodMask.get(next.secKey) !== quadMask) {
          requestLodRemesh(next.level, next.sx, next.sz, quadMask);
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

    desiredL0.clear();
    for (const t of plan.l0) desiredL0.add(`${t.tx},${t.tz}`);
    desiredL1.clear();
    for (const s of plan.l1) desiredL1.add(`${s.level}:${s.sx}:${s.sz}`);
    desiredL2.clear();
    for (const s of plan.l2) desiredL2.add(`${s.level}:${s.sx}:${s.sz}`);
    desiredL3.clear();
    for (const s of plan.l3) desiredL3.add(`${s.level}:${s.sx}:${s.sz}`);

    let removedAny = false;
    for (const tKey of [...readyL0]) {
      if (desiredL0.has(tKey)) continue;
      const [txStr, tzStr] = tKey.split(',');
      const tx = Number(txStr);
      const tz = Number(tzStr);
      const l1Key = `1:${tx}:${tz}`;
      if (
        lodPreset === 'off' ||
        !inBounds(activeBounds.l1, tx, tz) ||
        uploadedLodMask.has(l1Key) ||
        emptyLod.has(l1Key)
      ) {
        backend?.removeMesh(`l0:${tx}:${tz}`);
        readyL0.delete(tKey);
        removedAny = true;
      }
    }

    for (const [secKey, curMask] of [...uploadedLodMask.entries()]) {
      const [lStr, sxStr, szStr] = secKey.split(':');
      const level = Number(lStr) as 1 | 2 | 3;
      const sx = Number(sxStr);
      const sz = Number(szStr);
      const b = level === 1 ? activeBounds.l1 : level === 2 ? activeBounds.l2 : activeBounds.l3;

      if (!inBounds(b, sx, sz)) {
        let keepForParent = false;
        if (level < 3) {
          const pLevel = (level + 1) as 2 | 3;
          const pBounds = pLevel === 2 ? activeBounds.l2 : activeBounds.l3;
          const px = sx >> 1;
          const pz = sz >> 1;
          const pKey = `${pLevel}:${px}:${pz}`;
          if (inBounds(pBounds, px, pz)) {
            const pExpected = computeDesiredQuadMask(pLevel, px, pz);
            keepForParent = !emptyLod.has(pKey) && uploadedLodMask.get(pKey) !== pExpected;
          }
        }
        if (!keepForParent) {
          backend?.removeMesh(`lod:${secKey}`);
          uploadedLodMask.delete(secKey);
          removedAny = true;
        }
      } else if (level === 1 && desiredL0.has(`${sx},${sz}`)) {
        if (readyL0.has(`${sx},${sz}`)) {
          backend?.removeMesh(`lod:${secKey}`);
          uploadedLodMask.delete(secKey);
          removedAny = true;
        }
      } else if (level === 2 || level === 3) {
        const nextMask = computeDesiredQuadMask(level, sx, sz);
        if (nextMask >= 15) {
          backend?.removeMesh(`lod:${secKey}`);
          uploadedLodMask.delete(secKey);
          removedAny = true;
        } else if (nextMask !== curMask && readyLodData.has(secKey)) {
          requestLodRemesh(level, sx, sz, nextMask);
        }
      }
    }
    if (removedAny) markDirty();

    l0Queue = plan.l0.filter((t) => !readyL0.has(`${t.tx},${t.tz}`) && !l0InFlight.has(`${t.tx},${t.tz}`));
    pumpL0Queue();

    const nextLodQueue: Array<LodSectionCoord & { secKey: string }> = [];
    for (const req of [...plan.l1, ...plan.l2, ...plan.l3]) {
      const secKey = `${req.level}:${req.sx}:${req.sz}`;
      if (emptyLod.has(secKey)) continue;
      const quadMask = computeDesiredQuadMask(req.level, req.sx, req.sz);
      if (quadMask >= 15) continue;
      if (readyLodData.has(secKey)) {
        if (uploadedLodMask.get(secKey) !== quadMask) {
          requestLodRemesh(req.level, req.sx, req.sz, quadMask);
        }
      } else if (!lodFetchInFlight.has(secKey)) {
        nextLodQueue.push({ ...req, secKey });
      }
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

  const onMove = (e: PointerEvent) => {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const dx = e.clientX - prev.x;
    const dy = e.clientY - prev.y;
    prev.x = e.clientX;
    prev.y = e.clientY;

    if (pointers.size === 1) {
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
    pointers.delete(e.pointerId);
    seedPinchState();
  };
  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    if (controlMode === 'spectate') {
      const { forward } = computeCameraVectors(yaw, pitch);
      const step = -e.deltaY * 0.05;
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
      backend = createWebGl2BackendWithDraw(glCanvas, atlas, glslCode.vert, glslCode.frag);
      glCanvas.dataset.renderer = backend.kind;
      epoch++;
      resetStreamState(false);
      requestArea(true);
      markDirty();
    } catch (err) {
      opts.onError(err instanceof Error ? err.message : 'WebGL2 fallback failed');
    }
  };

  try {
    backend = await createWebGpuBackend(activeCanvas, atlas, wgslCode, fallbackToWebGl2);
  } catch {
    backend = null;
  }
  if (!backend) {
    // If canvas already had getContext('webgpu') called, clone a fresh canvas so WebGL2 can attach cleanly.
    const targetCanvas = activeCanvas.getContext('webgl2', { antialias: true, alpha: false })
      ? activeCanvas
      : replaceCanvas();
    backend = createWebGl2BackendWithDraw(targetCanvas, atlas, glslCode.vert, glslCode.frag);
  }
  activeCanvas.dataset.renderer = backend.kind;
  attachCanvas(activeCanvas);

  worker.onmessage = (ev) => {
    if (destroyed) return;
    if (ev.data.epoch !== epoch) return;

    if (ev.data.type === 'tile_mesh') {
      const tx = ev.data.tx as number;
      const tz = ev.data.tz as number;
      const tKey = `${tx},${tz}`;
      l0InFlight.delete(tKey);

      if (desiredL0.has(tKey)) {
        uploadOrRemoveMesh(
          ev.data.key,
          ev.data.vertices,
          ev.data.indices,
          ev.data.opaqueIndexCount,
          ev.data.cutoutIndexCount,
        );
        readyL0.add(tKey);
        const l1Key = `1:${tx}:${tz}`;
        if (uploadedLodMask.has(l1Key)) {
          backend?.removeMesh(`lod:${l1Key}`);
          uploadedLodMask.delete(l1Key);
        }
        reconcileAncestorsFromL1(tx, tz);
        markDirty();
      } else if (lodPreset !== 'off' && inBounds(activeBounds?.l1, tx, tz)) {
        // Camera moved while tile was in flight: hold L0 until L1 covers it, or drop if L1 is ready.
        const l1Key = `1:${tx}:${tz}`;
        if (!uploadedLodMask.has(l1Key) && !emptyLod.has(l1Key)) {
          uploadOrRemoveMesh(
            ev.data.key,
            ev.data.vertices,
            ev.data.indices,
            ev.data.opaqueIndexCount,
            ev.data.cutoutIndexCount,
          );
          readyL0.add(tKey);
          if (readyLodData.has(l1Key)) {
            requestLodRemesh(1, tx, tz, 0);
          } else if (!lodFetchInFlight.has(l1Key) && !lodQueue.some((q) => q.secKey === l1Key)) {
            lodQueue.unshift({ key: `lod:${l1Key}`, level: 1, sx: tx, sz: tz, secKey: l1Key });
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
    } else if (ev.data.type === 'lod_mesh') {
      const level = ev.data.level as 1 | 2 | 3;
      const sx = ev.data.sx as number;
      const sz = ev.data.sz as number;
      const quadMask = ev.data.quadMask as number;
      const secKey = `${level}:${sx}:${sz}`;
      lodFetchInFlight.delete(secKey);
      if (lodRemeshInFlight.get(secKey) === quadMask) {
        lodRemeshInFlight.delete(secKey);
      }

      if (ev.data.empty) {
        emptyLod.add(secKey);
        backend?.removeMesh(ev.data.key);
        uploadedLodMask.delete(secKey);
        if (level === 1) {
          const tKey = `${sx},${sz}`;
          if (!desiredL0.has(tKey) && readyL0.has(tKey)) {
            backend?.removeMesh(`l0:${sx}:${sz}`);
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
        const isL0Covered = level === 1 && desiredL0.has(`${sx},${sz}`) && readyL0.has(`${sx},${sz}`);
        const stillNeeded =
          !isL0Covered && targetMask < 15 && (isDesiredLod(level, secKey) || uploadedLodMask.has(secKey));

        if (!stillNeeded) {
          backend?.removeMesh(ev.data.key);
          uploadedLodMask.delete(secKey);
        } else {
          uploadOrRemoveMesh(
            ev.data.key,
            ev.data.vertices,
            ev.data.indices,
            ev.data.opaqueIndexCount,
            ev.data.cutoutIndexCount,
          );
          uploadedLodMask.set(secKey, quadMask);
          if (targetMask !== quadMask) {
            requestLodRemesh(level, sx, sz, targetMask);
          }
          if (level === 1) {
            const tKey = `${sx},${sz}`;
            if (!desiredL0.has(tKey) && readyL0.has(tKey)) {
              backend?.removeMesh(`l0:${sx}:${sz}`);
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
            const nMask = uploadedLodMask.get(nKey);
            if (nMask !== undefined && nMask < 15 && readyLodData.has(nKey)) {
              requestLodRemesh(level, nx, nz, nMask);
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
      if (lodRemeshInFlight.get(secKey) === ev.data.quadMask) {
        lodRemeshInFlight.delete(secKey);
      }
      if (readyLodData.delete(secKey)) {
        // Evicted from WASM 192-entry LRU cache: re-queue HTTP fetch if still needed.
        if (
          (isDesiredLod(level, secKey) || uploadedLodMask.has(secKey)) &&
          !lodFetchInFlight.has(secKey) &&
          !lodQueue.some((q) => q.secKey === secKey)
        ) {
          lodQueue.push({ key: ev.data.key, level, sx, sz, secKey });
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

    const flySpeed = 28 * dt;
    let moved = false;
    let zoomed = false;
    const { forward, right, flatForward } = computeCameraVectors(yaw, pitch);
    const fwd: readonly [number, number, number] =
      controlMode === 'spectate' ? forward : [flatForward[0], 0, flatForward[1]];
    if (keys.has('KeyW') || padActions.has('fwd')) {
      targetX += fwd[0] * flySpeed;
      targetY += fwd[1] * flySpeed;
      targetZ += fwd[2] * flySpeed;
      moved = true;
    }
    if (keys.has('KeyS') || padActions.has('back')) {
      targetX -= fwd[0] * flySpeed;
      targetY -= fwd[1] * flySpeed;
      targetZ -= fwd[2] * flySpeed;
      moved = true;
    }
    if (keys.has('KeyD') || padActions.has('right')) {
      targetX += right[0] * flySpeed;
      targetZ += right[2] * flySpeed;
      moved = true;
    }
    if (keys.has('KeyA') || padActions.has('left')) {
      targetX -= right[0] * flySpeed;
      targetZ -= right[2] * flySpeed;
      moved = true;
    }
    if (keys.has('Space') || padActions.has('up')) { targetY += flySpeed; moved = true; }
    if (keys.has('ShiftLeft') || keys.has('ShiftRight') || padActions.has('down')) { targetY -= flySpeed; moved = true; }
    if (padActions.has('zoom-in')) {
      if (controlMode === 'spectate') {
        targetX += forward[0] * flySpeed;
        targetY += forward[1] * flySpeed;
        targetZ += forward[2] * flySpeed;
        moved = true;
      } else {
        dist = Math.max(4, dist * Math.exp(-1.5 * dt));
        zoomed = true;
      }
    }
    if (padActions.has('zoom-out')) {
      if (controlMode === 'spectate') {
        targetX -= forward[0] * flySpeed;
        targetY -= forward[1] * flySpeed;
        targetZ -= forward[2] * flySpeed;
        moved = true;
      } else {
        dist = Math.min(MAX_ORBIT_DIST, dist * Math.exp(1.5 * dt));
        zoomed = true;
      }
    }

    if (moved) {
      opts.onPositionChange(targetX, targetY, targetZ, yaw, pitch);
      requestArea();
    }
    if (moved || zoomed) {
      markDirty();
    }

    if (needsRender && backend) {
      needsRender = false;
      const pose = computeCameraPose(controlMode, targetX, targetY, targetZ, yaw, pitch, dist);
      const vp = lookAtViewProj(
        pose.eye,
        pose.target,
        activeCanvas.width / Math.max(1, activeCanvas.height),
        backend.kind === 'webgpu',
      );
      const lighting = computeLighting(dim, night, fullbright);
      const [fogStart, fogEnd] = computeFogRange(lodPreset, maxLodLevel, reqRadius);
      const fogColor = new Float32Array([lighting.sky[0], lighting.sky[1], lighting.sky[2], fogStart]);
      const camPos = new Float32Array([pose.eye[0], pose.eye[1], pose.eye[2], fogEnd]);
      backend.render(vp, new Float32Array(lighting.sun), lighting.sky, fogColor, camPos);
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
        epoch++;
        resetStreamState(true);
        backend?.clearMeshes();
        worker.postMessage({ type: 'clear_lod' });
      }
      markDirty();
      requestArea(true);
    },
    destroy() {
      destroyed = true;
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

  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.CULL_FACE);
  let vpW = 0;
  let vpH = 0;

  return {
    kind: 'webgl2',
    uploadMesh(key, vertices, indices, opaqueIndexCount, cutoutIndexCount) {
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
      for (const m of meshes.values()) {
        if (m.opaqueIndexCount === 0) continue;
        gl.bindVertexArray(m.vao);
        gl.drawElements(gl.TRIANGLES, m.opaqueIndexCount, gl.UNSIGNED_INT, 0);
      }

      gl.disable(gl.CULL_FACE);
      if (uPass) gl.uniform1i(uPass, 1);
      if (uTranslucent) gl.uniform1f(uTranslucent, 0);
      for (const m of meshes.values()) {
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
      for (const m of meshes.values()) {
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
