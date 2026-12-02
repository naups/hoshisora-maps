const FALLBACK_WGSL = /* wgsl */ `
struct Uniforms {
  viewProj: mat4x4<f32>,
  sun: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var atlas: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) local_uv: vec2<f32>,
  @location(1) tile_rect: vec4<f32>,
  @location(2) tint: vec3<f32>,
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
  return o;
}

fn sample_tile(i: VsOut) -> vec4<f32> {
  let uv = i.tile_rect.xy + fract(i.local_uv) * i.tile_rect.zw;
  return textureSample(atlas, samp, uv);
}

@fragment fn fs_main(i: VsOut) -> @location(0) vec4<f32> {
  let tex = sample_tile(i);
  if (tex.a < 0.1) { discard; }
  return vec4<f32>(tex.rgb * i.tint * u.sun.w, tex.a);
}

@fragment fn fs_cutout(i: VsOut) -> @location(0) vec4<f32> {
  let tex = sample_tile(i);
  if (tex.a < 0.5) { discard; }
  return vec4<f32>(tex.rgb * i.tint * u.sun.w, 1.0);
}

@fragment fn fs_translucent(i: VsOut) -> @location(0) vec4<f32> {
  let tex = sample_tile(i);
  if (tex.a < 0.01) { discard; }
  return vec4<f32>(tex.rgb * i.tint * u.sun.w, tex.a);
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
void main() {
  gl_Position = u_viewProj * vec4(a_pos, 1.0);
  v_local_uv = a_local_uv;
  v_tile_rect = a_tile_rect;
  v_tint = a_tint;
}`;

const FALLBACK_GLSL_FRAG = `#version 300 es
precision mediump float;
in vec2 v_local_uv;
in vec4 v_tile_rect;
in vec3 v_tint;
uniform sampler2D u_atlas;
uniform vec4 u_sun;
uniform float u_translucent;
uniform int u_pass;
out vec4 fragColor;
void main() {
  vec2 uv = v_tile_rect.xy + fract(v_local_uv) * v_tile_rect.zw;
  vec4 tex = texture(u_atlas, uv);
  float cutoff = (u_pass == 2 || u_translucent > 0.5) ? 0.01 : (u_pass == 1 ? 0.5 : 0.1);
  if (tex.a < cutoff) discard;
  fragColor = vec4(tex.rgb * v_tint * u_sun.w, u_pass == 1 ? 1.0 : tex.a);
}`;

const FLOATS_PER_VERTEX = 12;
const MSAA_SAMPLE_COUNT = 4;

interface GpuMesh {
  indexCount: number;
  opaqueIndexCount: number;
  cutoutIndexCount: number;
  destroy: () => void;
}

interface RendererBackend {
  uploadMesh(
    key: string,
    vertices: Float32Array,
    indices: Uint32Array,
    opaqueIndexCount: number,
    cutoutIndexCount: number,
  ): void;
  clearMeshes(): void;
  render(viewProj: Float32Array, sun: Float32Array, night: boolean): void;
  resize(w: number, h: number): void;
  destroy(): void;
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

function perspective(fovRad: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1 / Math.tan(fovRad / 2);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

function lookAtViewProj(
  eye: [number, number, number],
  target: [number, number, number],
  aspect: number,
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
  const p = perspective((60 * Math.PI) / 180, aspect, 0.25, 800);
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
): Promise<RendererBackend | null> {
  const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
  if (!gpu) return null;
  const adapter = await gpu.requestAdapter();
  if (!adapter) return null;
  const device = await adapter.requestDevice();
  const ctx = canvas.getContext('webgpu') as GPUCanvasContext | null;
  if (!ctx) return null;

  const format = gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: 'opaque' });

  const module = device.createShaderModule({ code: wgslCode });
  const uniformBuf = device.createBuffer({
    size: 80,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const tex = device.createTexture({
    size: [atlas.width, atlas.height, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.copyExternalImageToTexture({ source: atlas }, { texture: tex }, [atlas.width, atlas.height]);
  const sampler = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest' });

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

  const opaquePipeline = device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: vertexState,
    fragment: {
      module,
      entryPoint: 'fs_main',
      targets: [{ format }],
    },
    primitive: { topology: 'triangle-list', cullMode: 'back' },
    multisample: { count: MSAA_SAMPLE_COUNT },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });

  const cutoutPipeline = device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: vertexState,
    fragment: {
      module,
      entryPoint: cutoutEntry,
      targets: [{ format }],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    multisample: { count: MSAA_SAMPLE_COUNT },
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
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    multisample: { count: MSAA_SAMPLE_COUNT },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
  });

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
    msaaColorTex: device.createTexture({
      size: [w, h, 1],
      format,
      sampleCount: MSAA_SAMPLE_COUNT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    }),
    depthTex: device.createTexture({
      size: [w, h, 1],
      format: 'depth24plus',
      sampleCount: MSAA_SAMPLE_COUNT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    }),
  });
  let { msaaColorTex, depthTex } = createAttachments(rtWidth, rtHeight);

  const resizeTargets = (w: number, h: number) => {
    rtWidth = Math.max(1, w);
    rtHeight = Math.max(1, h);
    msaaColorTex.destroy();
    depthTex.destroy();
    ({ msaaColorTex, depthTex } = createAttachments(rtWidth, rtHeight));
  };

  return {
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
    clearMeshes() {
      for (const m of meshes.values()) m.destroy();
      meshes.clear();
    },
    resize: resizeTargets,
    render(viewProj, sun, night) {
      if (canvas.width === 0 || canvas.height === 0) return;
      if (canvas.width !== rtWidth || canvas.height !== rtHeight) {
        resizeTargets(canvas.width, canvas.height);
      }
      const uniformData = new Float32Array(20);
      uniformData.set(viewProj, 0);
      uniformData.set(sun, 16);
      device.queue.writeBuffer(uniformBuf, 0, uniformData);

      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: msaaColorTex.createView(),
            resolveTarget: ctx.getCurrentTexture().createView(),
            clearValue: night ? { r: 0.03, g: 0.05, b: 0.1, a: 1 } : { r: 0.38, g: 0.62, b: 0.92, a: 1 },
            loadOp: 'clear',
            storeOp: 'discard',
          },
        ],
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
      for (const m of meshes.values()) m.destroy();
      meshes.clear();
      msaaColorTex.destroy();
      depthTex.destroy();
      tex.destroy();
      uniformBuf.destroy();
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
  dim: string;
  x: number;
  y: number;
  z: number;
  yaw?: number;
  pitch?: number;
  night: boolean;
  maxRadius: number;
  onPositionChange: (x: number, y: number, z: number, yaw?: number, pitch?: number) => void;
  onError: (msg: string) => void;
}): Promise<{
  setState: (s: { dim: string; x: number; y: number; z: number; night: boolean }) => void;
  destroy: () => void;
}> {
  const atlasRes = await fetch(`${opts.base}/api/v1/assets/atlas.webp`);
  if (!atlasRes.ok) throw new Error(`atlas.webp HTTP ${atlasRes.status}`);
  const atlas = await createImageBitmap(await atlasRes.blob());

  const worker = new Worker(new URL('./worker3d.js', import.meta.url), { type: 'module' });

  const workerReady = await new Promise<{ wgsl?: string; glslVert?: string; glslFrag?: string }>((resolve, reject) => {
    worker.onmessage = (ev) => {
      if (ev.data.type === 'ready') resolve(ev.data);
      else if (ev.data.type === 'error') reject(new Error(ev.data.message));
    };
    worker.onerror = (ev) => reject(new Error(ev.message || '3D worker failed'));
    worker.postMessage({ type: 'init', base: opts.base });
  });

  const resizeCanvas = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    opts.canvas.width = Math.max(1, Math.round(opts.canvas.clientWidth * dpr));
    opts.canvas.height = Math.max(1, Math.round(opts.canvas.clientHeight * dpr));
  };
  resizeCanvas();

  let backend: RendererBackend | null = null;
  try {
    backend = await createWebGpuBackend(opts.canvas, atlas, workerReady.wgsl || FALLBACK_WGSL);
  } catch {
    backend = null;
  }
  if (!backend) {
    // WebGL2 fallback stores VAOs inside a typed array-backed map
    backend = createWebGl2BackendWithDraw(
      opts.canvas,
      atlas,
      workerReady.glslVert || FALLBACK_GLSL_VERT,
      workerReady.glslFrag || FALLBACK_GLSL_FRAG,
    );
  }

  let dim = opts.dim;
  let night = opts.night;
  let targetX = opts.x;
  let targetY = opts.y;
  let targetZ = opts.z;
  let yaw = opts.yaw ?? 0.7;
  let pitch = opts.pitch ?? 0.55;
  let dist = 42;
  let destroyed = false;
  let epoch = 0;
  let lastAreaKey = '';
  let pendingAreaKey = '';
  let scheduledAreaKey = '';
  let areaTimer: number | null = null;
  const loadedChunks = new Set<string>();
  const keys = new Set<string>();
  const padActions = new Set<string>();

  const reqRadius = clamp3dRadius(opts.maxRadius);

  const clearAreaState = () => {
    if (areaTimer !== null) {
      clearTimeout(areaTimer);
      areaTimer = null;
    }
    lastAreaKey = '';
    pendingAreaKey = '';
    scheduledAreaKey = '';
    loadedChunks.clear();
  };

  const dispatchAreaMesh = (areaKey: string, reqEpoch: number, cx: number, cz: number) => {
    pendingAreaKey = areaKey;
    loadedChunks.clear();
    loadedChunks.add(areaKey);
    worker.postMessage({ type: 'mesh', key: 'active', areaKey, epoch: reqEpoch, dim, cx, cz, r: reqRadius });
  };

  const requestArea = (immediate = false) => {
    const cx = Math.floor(targetX / 16);
    const cz = Math.floor(targetZ / 16);
    const areaKey = `${dim}:${cx}:${cz}`;
    if (areaKey === lastAreaKey || areaKey === pendingAreaKey) return;

    if (immediate) {
      if (areaTimer !== null) {
        clearTimeout(areaTimer);
        areaTimer = null;
      }
      scheduledAreaKey = '';
      dispatchAreaMesh(areaKey, epoch, cx, cz);
      return;
    }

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
      const curKey = `${dim}:${curCx}:${curCz}`;
      if (curKey === lastAreaKey || curKey === pendingAreaKey) return;
      dispatchAreaMesh(curKey, reqEpoch, curCx, curCz);
    }, 180);
  };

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
      backend?.uploadMesh('active', ev.data.vertices, ev.data.indices, opaqueCount, cutoutCount);
    } else if (ev.data.type === 'chunk_error') {
      if (pendingAreaKey) pendingAreaKey = '';
      opts.onError(ev.data.message);
    }
  };

  const ro = new ResizeObserver(() => {
    resizeCanvas();
    backend?.resize(opts.canvas.width, opts.canvas.height);
  });
  ro.observe(opts.canvas);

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
    opts.canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, button: e.button });
    if (pointers.size === 2) seedPinchState();
  };

  const onMove = (e: PointerEvent) => {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const dx = e.clientX - prev.x;
    const dy = e.clientY - prev.y;
    prev.x = e.clientX;
    prev.y = e.clientY;

    if (pointers.size === 1) {
      if (e.pointerType === 'mouse' && prev.button !== 0) {
        const speed = dist * 0.002;
        targetX -= (Math.cos(yaw) * dx + Math.sin(yaw) * dy) * speed;
        targetZ -= (-Math.sin(yaw) * dx + Math.cos(yaw) * dy) * speed;
        opts.onPositionChange(targetX, targetY, targetZ, yaw, pitch);
        requestArea();
      } else {
        yaw -= dx * 0.006;
        pitch = Math.max(-1.45, Math.min(1.45, pitch + dy * 0.006));
        opts.onPositionChange(targetX, targetY, targetZ, yaw, pitch);
      }
    } else if (pointers.size === 2) {
      const pts = [...pointers.values()];
      const curMidX = (pts[0]!.x + pts[1]!.x) / 2;
      const curMidY = (pts[0]!.y + pts[1]!.y) / 2;
      const curDist = Math.hypot(pts[0]!.x - pts[1]!.x, pts[0]!.y - pts[1]!.y);
      const midDx = curMidX - prevMidX;
      const midDy = curMidY - prevMidY;

      const speed = dist * 0.002;
      targetX -= (Math.cos(yaw) * midDx + Math.sin(yaw) * midDy) * speed;
      targetZ -= (-Math.sin(yaw) * midDx + Math.cos(yaw) * midDy) * speed;
      if (prevPinchDist > 0 && curDist > 0) {
        dist = Math.max(4, Math.min(220, dist * (prevPinchDist / curDist)));
      }
      prevMidX = curMidX;
      prevMidY = curMidY;
      prevPinchDist = curDist;
      opts.onPositionChange(targetX, targetY, targetZ, yaw, pitch);
      requestArea();
    }
  };

  const onUp = (e: PointerEvent) => {
    pointers.delete(e.pointerId);
    seedPinchState();
  };
  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    dist = Math.max(4, Math.min(220, dist * (1 + e.deltaY * 0.001)));
  };
  const onCtx = (e: MouseEvent) => e.preventDefault();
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

  opts.canvas.addEventListener('pointerdown', onDown);
  opts.canvas.addEventListener('pointermove', onMove);
  opts.canvas.addEventListener('pointerup', onUp);
  opts.canvas.addEventListener('pointercancel', onUp);
  opts.canvas.addEventListener('lostpointercapture', onUp);
  opts.canvas.addEventListener('wheel', onWheel, { passive: false });
  opts.canvas.addEventListener('contextmenu', onCtx);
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
    const dt = Math.min(0.1, (now - prevTime) / 1000);
    prevTime = now;

    const flySpeed = 28 * dt;
    let moved = false;
    const fx = -Math.sin(yaw);
    const fz = -Math.cos(yaw);
    const rx = Math.cos(yaw);
    const rz = -Math.sin(yaw);
    if (keys.has('KeyW') || padActions.has('fwd')) { targetX += fx * flySpeed; targetZ += fz * flySpeed; moved = true; }
    if (keys.has('KeyS') || padActions.has('back')) { targetX -= fx * flySpeed; targetZ -= fz * flySpeed; moved = true; }
    if (keys.has('KeyD') || padActions.has('right')) { targetX += rx * flySpeed; targetZ += rz * flySpeed; moved = true; }
    if (keys.has('KeyA') || padActions.has('left')) { targetX -= rx * flySpeed; targetZ -= rz * flySpeed; moved = true; }
    if (keys.has('Space') || padActions.has('up')) { targetY += flySpeed; moved = true; }
    if (keys.has('ShiftLeft') || padActions.has('down')) { targetY -= flySpeed; moved = true; }
    if (padActions.has('zoom-in')) { dist = Math.max(4, dist * Math.exp(-1.5 * dt)); }
    if (padActions.has('zoom-out')) { dist = Math.min(220, dist * Math.exp(1.5 * dt)); }

    if (moved) {
      opts.onPositionChange(targetX, targetY, targetZ, yaw, pitch);
      requestArea();
    }

    const eye: [number, number, number] = [
      targetX + Math.sin(yaw) * Math.cos(pitch) * dist,
      targetY + Math.sin(pitch) * dist,
      targetZ + Math.cos(yaw) * Math.cos(pitch) * dist,
    ];
    const vp = lookAtViewProj(eye, [targetX, targetY, targetZ], opts.canvas.width / Math.max(1, opts.canvas.height));
    const sun = new Float32Array([0.4, 0.85, 0.35, night ? 0.32 : 1.0]);
    backend?.render(vp, sun, night);
  };
  requestArea(true);
  rafId = requestAnimationFrame(frame);

  return {
    setState(s) {
      const dimChanged = s.dim !== dim;
      dim = s.dim;
      targetX = s.x;
      targetY = s.y;
      targetZ = s.z;
      night = s.night;
      if (dimChanged) {
        epoch++;
        clearAreaState();
        backend?.clearMeshes();
      }
      requestArea(true);
    },
    destroy() {
      destroyed = true;
      if (areaTimer !== null) clearTimeout(areaTimer);
      cancelAnimationFrame(rafId);
      ro.disconnect();
      opts.canvas.removeEventListener('pointerdown', onDown);
      opts.canvas.removeEventListener('pointermove', onMove);
      opts.canvas.removeEventListener('pointerup', onUp);
      opts.canvas.removeEventListener('pointercancel', onUp);
      opts.canvas.removeEventListener('lostpointercapture', onUp);
      opts.canvas.removeEventListener('wheel', onWheel);
      opts.canvas.removeEventListener('contextmenu', onCtx);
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
  const uTranslucent = gl.getUniformLocation(prog, 'u_translucent');
  const uPass = gl.getUniformLocation(prog, 'u_pass');
  const meshes = new Map<string, GpuMesh & { vao: WebGLVertexArrayObject }>();

  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.CULL_FACE);

  return {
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
    clearMeshes() {
      for (const m of meshes.values()) m.destroy();
      meshes.clear();
    },
    resize(w, h) {
      gl.viewport(0, 0, w, h);
    },
    render(viewProj, sun, night) {
      gl.clearColor(night ? 0.03 : 0.38, night ? 0.05 : 0.62, night ? 0.1 : 0.92, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(prog);
      gl.uniformMatrix4fv(uViewProj, false, viewProj);
      gl.uniform4fv(uSun, sun);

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
      gl.disable(gl.CULL_FACE);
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
