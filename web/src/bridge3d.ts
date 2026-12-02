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
  @location(0) uv: vec2<f32>,
  @location(1) tint: vec3<f32>,
};

@vertex fn vs_main(
  @location(0) p: vec3<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) tint: vec3<f32>,
) -> VsOut {
  var o: VsOut;
  o.pos = u.viewProj * vec4<f32>(p, 1.0);
  o.uv = uv;
  o.tint = tint;
  return o;
}

@fragment fn fs_main(i: VsOut) -> @location(0) vec4<f32> {
  let tex = textureSample(atlas, samp, i.uv);
  if (tex.a < 0.1) { discard; }
  return vec4<f32>(tex.rgb * i.tint * u.sun.w, tex.a);
}

@fragment fn fs_translucent(i: VsOut) -> @location(0) vec4<f32> {
  let tex = textureSample(atlas, samp, i.uv);
  if (tex.a < 0.01) { discard; }
  return vec4<f32>(tex.rgb * i.tint * u.sun.w, tex.a);
}
`;

const FALLBACK_GLSL_VERT = `#version 300 es
layout(location=0) in vec3 a_pos;
layout(location=1) in vec2 a_uv;
layout(location=2) in vec3 a_tint;
uniform mat4 u_viewProj;
out vec2 v_uv;
out vec3 v_tint;
void main() {
  gl_Position = u_viewProj * vec4(a_pos, 1.0);
  v_uv = a_uv;
  v_tint = a_tint;
}`;

const FALLBACK_GLSL_FRAG = `#version 300 es
precision mediump float;
in vec2 v_uv;
in vec3 v_tint;
uniform sampler2D u_atlas;
uniform vec4 u_sun;
uniform float u_translucent;
out vec4 fragColor;
void main() {
  vec4 tex = texture(u_atlas, v_uv);
  float cutoff = u_translucent > 0.5 ? 0.01 : 0.1;
  if (tex.a < cutoff) discard;
  fragColor = vec4(tex.rgb * v_tint * u_sun.w, tex.a);
}`;

const FLOATS_PER_VERTEX = 8;

interface GpuMesh {
  indexCount: number;
  opaqueIndexCount: number;
  destroy: () => void;
}

interface RendererBackend {
  uploadMesh(key: string, vertices: Float32Array, indices: Uint32Array, opaqueIndexCount: number): void;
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
): { opaqueCount: number; translucentCount: number } {
  const total = Number.isFinite(indexCount) ? Math.max(0, Math.trunc(indexCount)) : 0;
  const rawOpaque =
    opaqueIndexCount !== undefined && Number.isFinite(opaqueIndexCount)
      ? Math.trunc(opaqueIndexCount)
      : total;
  const opaqueCount = Math.min(total, Math.max(0, rawOpaque));
  return { opaqueCount, translucentCount: total - opaqueCount };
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
          { shaderLocation: 2, offset: 20, format: 'float32x3' },
        ],
      },
    ],
  };

  const pipeline = device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: vertexState,
    fragment: {
      module,
      entryPoint: 'fs_main',
      targets: [{ format }],
    },
    primitive: { topology: 'triangle-list', cullMode: 'back' },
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
  let depthTex = device.createTexture({
    size: [Math.max(1, canvas.width), Math.max(1, canvas.height), 1],
    format: 'depth24plus',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });

  return {
    uploadMesh(key, vertices, indices, opaqueIndexCount) {
      meshes.get(key)?.destroy();
      if (indices.length === 0) {
        meshes.delete(key);
        return;
      }
      const { opaqueCount } = computePassRanges(indices.length, opaqueIndexCount);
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
        destroy: () => {
          vb.destroy();
          ib.destroy();
        },
      });
    },
    resize(w, h) {
      depthTex.destroy();
      depthTex = device.createTexture({
        size: [Math.max(1, w), Math.max(1, h), 1],
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    },
    render(viewProj, sun, night) {
      const uniformData = new Float32Array(20);
      uniformData.set(viewProj, 0);
      uniformData.set(sun, 16);
      device.queue.writeBuffer(uniformBuf, 0, uniformData);

      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: ctx.getCurrentTexture().createView(),
            clearValue: night ? { r: 0.03, g: 0.05, b: 0.1, a: 1 } : { r: 0.38, g: 0.62, b: 0.92, a: 1 },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
        depthStencilAttachment: {
          view: depthTex.createView(),
          depthClearValue: 1,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      pass.setBindGroup(0, bindGroup);
      pass.setPipeline(pipeline);
      for (const m of meshes.values()) {
        if (m.opaqueIndexCount === 0) continue;
        pass.setVertexBuffer(0, m.vb);
        pass.setIndexBuffer(m.ib, 'uint32');
        pass.drawIndexed(m.opaqueIndexCount);
      }
      pass.setPipeline(translucentPipeline);
      for (const m of meshes.values()) {
        const transCount = m.indexCount - m.opaqueIndexCount;
        if (transCount <= 0) continue;
        pass.setVertexBuffer(0, m.vb);
        pass.setIndexBuffer(m.ib, 'uint32');
        pass.drawIndexed(transCount, 1, m.opaqueIndexCount);
      }
      pass.end();
      device.queue.submit([enc.finish()]);
    },
    destroy() {
      for (const m of meshes.values()) m.destroy();
      meshes.clear();
      depthTex.destroy();
      tex.destroy();
      uniformBuf.destroy();
      device.destroy();
    },
  };
}

export async function mountBridge3D(opts: {
  canvas: HTMLCanvasElement;
  base: string;
  dim: string;
  x: number;
  y: number;
  z: number;
  night: boolean;
  maxRadius: number;
  onPositionChange: (x: number, y: number, z: number) => void;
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
  let yaw = 0.7;
  let pitch = 0.55;
  let dist = 42;
  let destroyed = false;
  const loadedChunks = new Set<string>();
  const keys = new Set<string>();

  const reqRadius = clamp3dRadius(opts.maxRadius);

  const requestArea = () => {
    const cx = Math.floor(targetX / 16);
    const cz = Math.floor(targetZ / 16);
    const key = `${dim}:${cx}:${cz}`;
    if (loadedChunks.has(key)) return;
    loadedChunks.add(key);
    worker.postMessage({ type: 'mesh', key, dim, cx, cz, r: reqRadius });
  };

  worker.onmessage = (ev) => {
    if (destroyed) return;
    if (ev.data.type === 'chunk') {
      const { opaqueCount } = computePassRanges(ev.data.indices.length, ev.data.opaqueIndexCount);
      backend?.uploadMesh(ev.data.key, ev.data.vertices, ev.data.indices, opaqueCount);
    } else if (ev.data.type === 'chunk_error') {
      opts.onError(ev.data.message);
    }
  };

  const ro = new ResizeObserver(() => {
    resizeCanvas();
    backend?.resize(opts.canvas.width, opts.canvas.height);
  });
  ro.observe(opts.canvas);

  let dragButton = -1;
  let lastX = 0;
  let lastY = 0;
  const onDown = (e: PointerEvent) => {
    opts.canvas.setPointerCapture(e.pointerId);
    dragButton = e.button;
    lastX = e.clientX;
    lastY = e.clientY;
  };
  const onMove = (e: PointerEvent) => {
    if (dragButton === -1) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    if (dragButton === 0) {
      yaw -= dx * 0.006;
      pitch = Math.max(-1.45, Math.min(1.45, pitch + dy * 0.006));
    } else {
      const speed = dist * 0.002;
      targetX -= (Math.cos(yaw) * dx + Math.sin(yaw) * dy) * speed;
      targetZ -= (-Math.sin(yaw) * dx + Math.cos(yaw) * dy) * speed;
      opts.onPositionChange(targetX, targetY, targetZ);
      requestArea();
    }
  };
  const onUp = () => { dragButton = -1; };
  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    dist = Math.max(4, Math.min(220, dist * (1 + e.deltaY * 0.001)));
  };
  const onCtx = (e: MouseEvent) => e.preventDefault();
  const onKeyDown = (e: KeyboardEvent) => keys.add(e.code);
  const onKeyUp = (e: KeyboardEvent) => keys.delete(e.code);

  opts.canvas.addEventListener('pointerdown', onDown);
  opts.canvas.addEventListener('pointermove', onMove);
  opts.canvas.addEventListener('pointerup', onUp);
  opts.canvas.addEventListener('wheel', onWheel, { passive: false });
  opts.canvas.addEventListener('contextmenu', onCtx);
  window.addEventListener('keydown', onKeyDown);
  window.addEventListener('keyup', onKeyUp);

  let prevTime = performance.now();
  let rafId = 0;
  const frame = (now: number) => {
    if (destroyed) return;
    rafId = requestAnimationFrame(frame);
    const dt = Math.min(0.1, (now - prevTime) / 1000);
    prevTime = now;

    const flySpeed = 28 * dt;
    let moved = false;
    const fx = -Math.sin(yaw);
    const fz = -Math.cos(yaw);
    const rx = Math.cos(yaw);
    const rz = -Math.sin(yaw);
    if (keys.has('KeyW')) { targetX += fx * flySpeed; targetZ += fz * flySpeed; moved = true; }
    if (keys.has('KeyS')) { targetX -= fx * flySpeed; targetZ -= fz * flySpeed; moved = true; }
    if (keys.has('KeyD')) { targetX += rx * flySpeed; targetZ += rz * flySpeed; moved = true; }
    if (keys.has('KeyA')) { targetX -= rx * flySpeed; targetZ -= rz * flySpeed; moved = true; }
    if (keys.has('Space')) { targetY += flySpeed; moved = true; }
    if (keys.has('ShiftLeft')) { targetY -= flySpeed; moved = true; }

    if (moved) {
      opts.onPositionChange(targetX, targetY, targetZ);
      requestArea();
    }

    const eye: [number, number, number] = [
      targetX + Math.sin(yaw) * Math.cos(pitch) * dist,
      targetY + Math.sin(pitch) * dist,
      targetZ + Math.cos(yaw) * Math.cos(pitch) * dist,
    ];
    const vp = lookAtViewProj(eye, [targetX, targetY, targetZ], opts.canvas.width / opts.canvas.height);
    const sun = new Float32Array([0.4, 0.85, 0.35, night ? 0.32 : 1.0]);
    backend?.render(vp, sun, night);
  };
  requestArea();
  rafId = requestAnimationFrame(frame);

  return {
    setState(s) {
      const dimChanged = s.dim !== dim;
      dim = s.dim;
      targetX = s.x;
      targetY = s.y;
      targetZ = s.z;
      night = s.night;
      if (dimChanged) loadedChunks.clear();
      requestArea();
    },
    destroy() {
      destroyed = true;
      cancelAnimationFrame(rafId);
      ro.disconnect();
      opts.canvas.removeEventListener('pointerdown', onDown);
      opts.canvas.removeEventListener('pointermove', onMove);
      opts.canvas.removeEventListener('pointerup', onUp);
      opts.canvas.removeEventListener('wheel', onWheel);
      opts.canvas.removeEventListener('contextmenu', onCtx);
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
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
  const meshes = new Map<string, GpuMesh & { vao: WebGLVertexArrayObject }>();

  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.CULL_FACE);

  return {
    uploadMesh(key, vertices, indices, opaqueIndexCount) {
      meshes.get(key)?.destroy();
      if (indices.length === 0) {
        meshes.delete(key);
        return;
      }
      const { opaqueCount } = computePassRanges(indices.length, opaqueIndexCount);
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
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 20);
      gl.bindVertexArray(null);

      meshes.set(key, {
        vao,
        indexCount: indices.length,
        opaqueIndexCount: opaqueCount,
        destroy: () => {
          gl.deleteVertexArray(vao);
          gl.deleteBuffer(vbo);
          gl.deleteBuffer(ibo);
        },
      });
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
      if (uTranslucent) gl.uniform1f(uTranslucent, 0);
      for (const m of meshes.values()) {
        if (m.opaqueIndexCount === 0) continue;
        gl.bindVertexArray(m.vao);
        gl.drawElements(gl.TRIANGLES, m.opaqueIndexCount, gl.UNSIGNED_INT, 0);
      }

      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);
      if (uTranslucent) gl.uniform1f(uTranslucent, 1);
      for (const m of meshes.values()) {
        const transCount = m.indexCount - m.opaqueIndexCount;
        if (transCount <= 0) continue;
        gl.bindVertexArray(m.vao);
        gl.drawElements(gl.TRIANGLES, transCount, gl.UNSIGNED_INT, m.opaqueIndexCount * 4);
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
