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

fn shade_color(tex: vec4<f32>, tint: vec3<f32>, world_pos: vec3<f32>, alpha: f32) -> vec4<f32> {
  let fullbright = u.sun.z > 0.5;
  let ambient = select(u.sun.w, max(u.sun.w, 1.0), fullbright);
  let day_factor = clamp((ambient - 0.32) / 0.68, 0.0, 1.0);
  let moon_tint = mix(vec3<f32>(0.78, 0.85, 1.08), vec3<f32>(1.0), day_factor);
  var lit_tint = tint;
  if (fullbright) {
    let peak = max(tint.r, max(tint.g, tint.b));
    let target_luma = mix(0.84, 1.0, clamp(peak, 0.0, 1.0));
    let boost = clamp(target_luma / max(peak, 0.015), 1.0, 14.0);
    lit_tint = min(tint * boost, vec3<f32>(1.0));
  }
  var rgb = tex.rgb * lit_tint * ambient * moon_tint;
  if (u.camPos.w > u.fogColor.w) {
    let dist = distance(world_pos, u.camPos.xyz);
    let fog_t = clamp((dist - u.fogColor.w) / max(u.camPos.w - u.fogColor.w, 1.0), 0.0, 1.0);
    rgb = mix(rgb, u.fogColor.rgb, fog_t * fog_t);
  }
  return vec4<f32>(rgb, alpha);
}

@fragment fn fs_main(i: VsOut) -> @location(0) vec4<f32> {
  let tex = sample_tile(i);
  if (tex.a < 0.1) { discard; }
  return shade_color(tex, i.tint, i.world_pos, tex.a);
}

@fragment fn fs_cutout(i: VsOut) -> @location(0) vec4<f32> {
  let tex = sample_tile(i);
  if (tex.a < 0.5) { discard; }
  return shade_color(tex, i.tint, i.world_pos, 1.0);
}

@fragment fn fs_translucent(i: VsOut) -> @location(0) vec4<f32> {
  let tex = sample_tile(i);
  if (tex.a < 0.01) { discard; }
  return shade_color(tex, i.tint, i.world_pos, tex.a);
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
  vec4 tex = v_tile_rect.z <= 0.0
    ? vec4(1.0, 1.0, 1.0, clamp(v_local_uv.x, 0.0, 1.0))
    : texture(u_atlas, tiled_atlas_uv());
  float cutoff = (u_pass == 2 || u_translucent > 0.5) ? 0.01 : (u_pass == 1 ? 0.5 : 0.1);
  if (tex.a < cutoff) discard;
  bool fullbright = u_sun.z > 0.5;
  float ambient = fullbright ? max(u_sun.w, 1.0) : u_sun.w;
  float day_factor = clamp((ambient - 0.32) / 0.68, 0.0, 1.0);
  vec3 moon_tint = mix(vec3(0.78, 0.85, 1.08), vec3(1.0), day_factor);
  vec3 lit_tint = v_tint;
  if (fullbright) {
    float peak = max(v_tint.r, max(v_tint.g, v_tint.b));
    float target_luma = mix(0.84, 1.0, clamp(peak, 0.0, 1.0));
    float boost = clamp(target_luma / max(peak, 0.015), 1.0, 14.0);
    lit_tint = min(v_tint * boost, vec3(1.0));
  }
  vec3 rgb = tex.rgb * lit_tint * ambient * moon_tint;
  if (u_camPos.w > u_fogColor.w) {
    float dist = distance(v_world_pos, u_camPos.xyz);
    float fog_t = clamp((dist - u_fogColor.w) / max(u_camPos.w - u_fogColor.w, 1.0), 0.0, 1.0);
    rgb = mix(rgb, u_fogColor.rgb, fog_t * fog_t);
  }
  fragColor = vec4(rgb, u_pass == 1 ? 1.0 : tex.a);
}`;

const FLOATS_PER_VERTEX = 12;
const MSAA_SAMPLE_COUNT = 4;
const MAX_IN_FLIGHT_LOD = 6;
const LOD_RING_RADII_CHUNKS = [12, 24, 48] as const;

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

export interface LodRingRequest {
  key: string;
  level: number;
  sx: number;
  sz: number;
  clipMinX: number;
  clipMaxX: number;
  clipMinZ: number;
  clipMaxZ: number;
}

export function computeFogRange(lodPreset: LodPreset, maxLodLevel: number): [number, number] {
  const maxL = Number.isFinite(maxLodLevel) ? Math.max(0, Math.trunc(maxLodLevel)) : 0;
  const clamped = clampLodPreset(lodPreset, maxL);
  if (clamped === 'off') return [0, 0];
  const level = clamped === 'near' ? 1 : clamped === 'med' ? 2 : 3;
  const horizonBlocks = LOD_RING_RADII_CHUNKS[level - 1]! * 16;
  return [horizonBlocks * 0.58, horizonBlocks * 0.98];
}

export function planLodRingRequests(
  cx: number,
  cz: number,
  l0Radius: number,
  lodPreset: LodPreset,
  maxLodLevel: number,
): LodRingRequest[] {
  const maxL = Number.isFinite(maxLodLevel) ? Math.max(0, Math.trunc(maxLodLevel)) : 0;
  const clamped = clampLodPreset(lodPreset, maxL);
  if (clamped === 'off') return [];
  const targetLevel = clamped === 'near' ? 1 : clamped === 'med' ? 2 : 3;
  const centerX = (cx + 0.5) * 16;
  const centerZ = (cz + 0.5) * 16;
  const r0 = Number.isFinite(l0Radius) ? Math.max(0, Math.trunc(l0Radius)) : 2;

  let clipMinX = (cx - r0) * 16;
  let clipMaxX = (cx + r0 + 1) * 16;
  let clipMinZ = (cz - r0) * 16;
  let clipMaxZ = (cz + r0 + 1) * 16;

  const out: LodRingRequest[] = [];
  for (let level = 1; level <= targetLevel; level++) {
    const ringCh = LOD_RING_RADII_CHUNKS[level - 1]!;
    const secSize = 32 * (1 << level);
    const wantMinX = (cx - ringCh) * 16;
    const wantMaxX = (cx + ringCh + 1) * 16;
    const wantMinZ = (cz - ringCh) * 16;
    const wantMaxZ = (cz + ringCh + 1) * 16;

    const minSx = Math.floor(wantMinX / secSize);
    const maxSx = Math.floor((wantMaxX - 1) / secSize);
    const minSz = Math.floor(wantMinZ / secSize);
    const maxSz = Math.floor((wantMaxZ - 1) / secSize);

    const ring: Array<LodRingRequest & { dist2: number }> = [];
    for (let sx = minSx; sx <= maxSx; sx++) {
      const sMinX = sx * secSize;
      const sMaxX = (sx + 1) * secSize;
      for (let sz = minSz; sz <= maxSz; sz++) {
        const sMinZ = sz * secSize;
        const sMaxZ = (sz + 1) * secSize;
        if (sMinX >= clipMinX && sMaxX <= clipMaxX && sMinZ >= clipMinZ && sMaxZ <= clipMaxZ) {
          continue;
        }
        const dx = (sMinX + sMaxX) * 0.5 - centerX;
        const dz = (sMinZ + sMaxZ) * 0.5 - centerZ;
        ring.push({
          key: `lod:${level}:${sx}:${sz}`,
          level,
          sx,
          sz,
          clipMinX,
          clipMaxX,
          clipMinZ,
          clipMaxZ,
          dist2: dx * dx + dz * dz,
        });
      }
    }
    ring.sort((a, b) => a.dist2 - b.dist2);
    for (const { dist2: _, ...req } of ring) out.push(req);

    clipMinX = Math.min(clipMinX, minSx * secSize);
    clipMaxX = Math.max(clipMaxX, (maxSx + 1) * secSize);
    clipMinZ = Math.min(clipMinZ, minSz * secSize);
    clipMaxZ = Math.max(clipMaxZ, (maxSz + 1) * secSize);
  }
  return out;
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
  let lastMeshData: {
    vertices: Float32Array;
    indices: Uint32Array;
    opaqueCount: number;
    cutoutCount: number;
  } | null = null;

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
  let lastAreaKey = '';
  let pendingAreaKey = '';
  let scheduledAreaKey = '';
  let areaTimer: number | null = null;
  let lastLodPlanKey = '';
  const lodUploaded = new Map<string, string>();
  const lodDesiredClips = new Map<string, string>();
  const lodInFlight = new Set<string>();
  let lodQueue: Array<{ req: LodRingRequest; clipKey: string }> = [];
  const keys = new Set<string>();
  const padActions = new Set<string>();

  const maxAllowed = Number.isFinite(opts.maxRadius) ? Math.max(1, Math.trunc(opts.maxRadius)) : 2;
  let reqRadius =
    opts.radius !== undefined ? clamp3dSettingRadius(opts.radius, maxAllowed) : clamp3dRadius(maxAllowed);

  const clearLodState = (dropUploaded: boolean) => {
    lastLodPlanKey = '';
    lodQueue = [];
    lodInFlight.clear();
    if (dropUploaded) {
      lodUploaded.clear();
      lodDesiredClips.clear();
    }
  };

  const pumpLodQueue = () => {
    while (lodInFlight.size < MAX_IN_FLIGHT_LOD && lodQueue.length > 0) {
      const next = lodQueue.shift()!;
      const token = `${next.req.key}|${next.clipKey}`;
      if (lodInFlight.has(token)) continue;
      lodInFlight.add(token);
      worker.postMessage({
        type: 'lod',
        key: next.req.key,
        clipKey: next.clipKey,
        epoch,
        dim,
        level: next.req.level,
        sx: next.req.sx,
        sz: next.req.sz,
        clipMinX: next.req.clipMinX,
        clipMaxX: next.req.clipMaxX,
        clipMinZ: next.req.clipMinZ,
        clipMaxZ: next.req.clipMaxZ,
      });
    }
  };

  const syncLod = (cx: number, cz: number) => {
    const planKey = `${dim}:${cx}:${cz}:${reqRadius}:${lodPreset}:${maxLodLevel}`;
    if (planKey === lastLodPlanKey) return;
    lastLodPlanKey = planKey;

    const desired = planLodRingRequests(cx, cz, reqRadius, lodPreset, maxLodLevel);
    lodDesiredClips.clear();
    for (const req of desired) {
      lodDesiredClips.set(
        req.key,
        `${req.clipMinX},${req.clipMaxX},${req.clipMinZ},${req.clipMaxZ}`,
      );
    }

    let removedAny = false;
    for (const key of [...lodUploaded.keys()]) {
      if (!lodDesiredClips.has(key)) {
        backend?.removeMesh(key);
        lodUploaded.delete(key);
        removedAny = true;
      }
    }
    if (removedAny) markDirty();

    const nextQueue: Array<{ req: LodRingRequest; clipKey: string }> = [];
    for (const req of desired) {
      const clipKey = lodDesiredClips.get(req.key)!;
      if (lodUploaded.get(req.key) === clipKey) continue;
      if (lodInFlight.has(`${req.key}|${clipKey}`)) continue;
      nextQueue.push({ req, clipKey });
    }
    lodQueue = nextQueue;
    pumpLodQueue();
  };

  const clearAreaState = () => {
    if (areaTimer !== null) {
      clearTimeout(areaTimer);
      areaTimer = null;
    }
    lastAreaKey = '';
    pendingAreaKey = '';
    scheduledAreaKey = '';
  };

  const dispatchAreaMesh = (areaKey: string, reqEpoch: number, cx: number, cz: number) => {
    pendingAreaKey = areaKey;
    worker.postMessage({ type: 'mesh', key: 'active', areaKey, epoch: reqEpoch, dim, cx, cz, r: reqRadius });
  };

  const requestArea = (immediate = false) => {
    const cx = Math.floor(targetX / 16);
    const cz = Math.floor(targetZ / 16);
    const areaKey = `${dim}:${cx}:${cz}:${reqRadius}`;

    if (immediate) {
      if (areaTimer !== null) {
        clearTimeout(areaTimer);
        areaTimer = null;
      }
      scheduledAreaKey = '';
      if (areaKey !== lastAreaKey && areaKey !== pendingAreaKey) {
        dispatchAreaMesh(areaKey, epoch, cx, cz);
      }
      syncLod(cx, cz);
      return;
    }

    if (areaKey === lastAreaKey || areaKey === pendingAreaKey) return;
    if (areaKey === scheduledAreaKey && areaTimer !== null) return;
    if (areaTimer !== null) clearTimeout(areaTimer);
    scheduledAreaKey = areaKey;
    const reqEpoch = epoch;
    areaTimer = window.setTimeout(() => {
      areaTimer = null;
      scheduledAreaKey = '';
      if (destroyed || reqEpoch !== epoch) return;
      const curCx = Math.floor(targetX / 16);
      const curCz = Math.floor(targetZ / 16);
      const curKey = `${dim}:${curCx}:${curCz}:${reqRadius}`;
      if (curKey !== lastAreaKey && curKey !== pendingAreaKey) {
        dispatchAreaMesh(curKey, reqEpoch, curCx, curCz);
      }
      syncLod(curCx, curCz);
    }, 180);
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
          dist = Math.max(4, Math.min(220, dist * (prevPinchDist / curDist)));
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
      dist = Math.max(4, Math.min(220, dist * (1 + e.deltaY * 0.001)));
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
      if (lastMeshData) {
        backend.uploadMesh(
          'active',
          lastMeshData.vertices,
          lastMeshData.indices,
          lastMeshData.opaqueCount,
          lastMeshData.cutoutCount,
        );
      }
      clearLodState(true);
      syncLod(Math.floor(targetX / 16), Math.floor(targetZ / 16));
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
    if (ev.data.type === 'chunk') {
      lastAreaKey = ev.data.areaKey ?? '';
      if (pendingAreaKey === ev.data.areaKey) pendingAreaKey = '';
      const { opaqueCount, cutoutCount } = computePassRanges(
        ev.data.indices.length,
        ev.data.opaqueIndexCount,
        ev.data.cutoutIndexCount,
      );
      lastMeshData = {
        vertices: ev.data.vertices,
        indices: ev.data.indices,
        opaqueCount,
        cutoutCount,
      };
      backend?.uploadMesh('active', ev.data.vertices, ev.data.indices, opaqueCount, cutoutCount);
      markDirty();
    } else if (ev.data.type === 'chunk_error') {
      if (pendingAreaKey) pendingAreaKey = '';
      opts.onError(ev.data.message);
    } else if (ev.data.type === 'lod_chunk') {
      const key = ev.data.key as string;
      const clipKey = ev.data.clipKey as string;
      lodInFlight.delete(`${key}|${clipKey}`);
      if (lodDesiredClips.get(key) === clipKey) {
        if (ev.data.indices.length === 0) {
          backend?.removeMesh(key);
        } else {
          const { opaqueCount, cutoutCount } = computePassRanges(
            ev.data.indices.length,
            ev.data.opaqueIndexCount,
            ev.data.cutoutIndexCount,
          );
          backend?.uploadMesh(key, ev.data.vertices, ev.data.indices, opaqueCount, cutoutCount);
        }
        lodUploaded.set(key, clipKey);
        markDirty();
      }
      pumpLodQueue();
    } else if (ev.data.type === 'lod_error') {
      lodInFlight.delete(`${ev.data.key}|${ev.data.clipKey}`);
      console.warn('[LOD]', ev.data.key, ev.data.message);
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
        dist = Math.min(220, dist * Math.exp(1.5 * dt));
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
      const [fogStart, fogEnd] = computeFogRange(lodPreset, maxLodLevel);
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
      const radiusChanged = nextRadius !== reqRadius;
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
        lastMeshData = null;
        clearAreaState();
        clearLodState(true);
        backend?.clearMeshes();
      } else if (radiusChanged) {
        epoch++;
        clearAreaState();
        clearLodState(false);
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
