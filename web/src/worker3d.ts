/// <reference lib="webworker" />

interface ChunkMeshResult {
  vertices: Float32Array;
  indices: Uint32Array;
  opaque_index_count: number;
  cutout_index_count: number;
  bounds: Float32Array;
  free?: () => void;
}

interface MeshEngineInstance {
  mesh_chunk_tile_zst(
    bytes: Uint8Array,
    minCx: number,
    maxCx: number,
    minCz: number,
    maxCz: number,
  ): ChunkMeshResult;
  put_lod_zst(bytes: Uint8Array): void;
  mesh_cached_lod(
    level: number,
    sx: number,
    sz: number,
    clipMinX: number,
    clipMaxX: number,
    clipMinZ: number,
    clipMaxZ: number,
    quadMask: number,
  ): ChunkMeshResult;
  clear_lod_cache(): void;
  free?: () => void;
}

interface Wasm3dModule {
  default?: (input?: string | { module_or_path: string }) => Promise<unknown>;
  MeshEngine: new (modelsBin: Uint8Array) => MeshEngineInstance;
  wgsl_shader(): string;
  glsl_vertex_shader(): string;
  glsl_fragment_shader(): string;
}

type ClipRect = readonly [number, number, number, number];

type WorkerReq =
  | { type: 'init'; base: string; assetsRev?: string; buildVer?: string }
  | { type: 'clear_lod' }
  | { type: 'abort_epoch'; epoch: number }
  | {
      type: 'tile';
      key: string;
      epoch: number;
      dim: string;
      tx: number;
      tz: number;
      minCx: number;
      maxCx: number;
      minCz: number;
      maxCz: number;
      clipSig: string;
    }
  | {
      type: 'lod_fetch';
      key: string;
      epoch: number;
      dim: string;
      level: number;
      sx: number;
      sz: number;
      quadMask: number;
      clipBounds?: ClipRect;
      clipSig?: string;
      prefetchOnly?: boolean;
    }
  | {
      type: 'lod_remesh';
      key: string;
      epoch: number;
      dim?: string;
      level: number;
      sx: number;
      sz: number;
      quadMask: number;
      clipBounds?: ClipRect;
      clipSig?: string;
    };

const MAX_RAW_TILE_CACHE = 48;
const RETRY_DELAYS_MS = [300, 700, 1400] as const;

const cachedLodKeys = new Set<string>();
const emptyLodKeys = new Set<string>();
const rawTileCache = new Map<string, Uint8Array | null>();
const epochAborts = new Map<number, Set<AbortController>>();
let base = '';
let engine: MeshEngineInstance | null = null;
let lodEpochGen = 0;

function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === 'AbortError';
}

function abortEpochsUpTo(maxEpoch: number): void {
  for (const [ep, set] of epochAborts) {
    if (ep > maxEpoch) continue;
    for (const ac of set) ac.abort();
    epochAborts.delete(ep);
  }
}

function waitAbortable(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.reject(new DOMException('Aborted', 'AbortError'));
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

async function fetchWithRetry(url: string, epoch: number): Promise<Response> {
  const ac = new AbortController();
  let set = epochAborts.get(epoch);
  if (!set) {
    set = new Set();
    epochAborts.set(epoch, set);
  }
  set.add(ac);

  try {
    for (let attempt = 0; ; attempt++) {
      const res = await fetch(url, { signal: ac.signal });
      if (res.status !== 429 || attempt >= RETRY_DELAYS_MS.length) {
        return res;
      }
      await waitAbortable(RETRY_DELAYS_MS[attempt]!, ac.signal);
    }
  } finally {
    set.delete(ac);
    if (set.size === 0) epochAborts.delete(epoch);
  }
}

function touchRawTile(key: string): Uint8Array | null | undefined {
  const hit = rawTileCache.get(key);
  if (hit === undefined) return undefined;
  rawTileCache.delete(key);
  rawTileCache.set(key, hit);
  return hit;
}

function storeRawTile(key: string, bytes: Uint8Array | null): void {
  if (rawTileCache.has(key)) rawTileCache.delete(key);
  rawTileCache.set(key, bytes);
  while (rawTileCache.size > MAX_RAW_TILE_CACHE) {
    const oldest = rawTileCache.keys().next().value;
    if (oldest === undefined) break;
    rawTileCache.delete(oldest);
  }
}

function extractMeshBuffers(mesh: ChunkMeshResult): {
  vertices: Float32Array;
  indices: Uint32Array;
  opaqueIndexCount: number;
  cutoutIndexCount: number;
  bounds: Float32Array;
} {
  const vertices = new Float32Array(mesh.vertices);
  const indices = new Uint32Array(mesh.indices);
  const opaqueIndexCount = mesh.opaque_index_count ?? indices.length;
  const cutoutIndexCount = mesh.cutout_index_count ?? 0;
  const bounds = new Float32Array(mesh.bounds);
  mesh.free?.();
  return { vertices, indices, opaqueIndexCount, cutoutIndexCount, bounds };
}

function emptyBuffers() {
  return {
    vertices: new Float32Array(0),
    indices: new Uint32Array(0),
    opaqueIndexCount: 0,
    cutoutIndexCount: 0,
    bounds: new Float32Array([0, 0, 0, -1, -1, -1]),
  };
}

function postTileMesh(
  msg: Extract<WorkerReq, { type: 'tile' }>,
  buffers: ReturnType<typeof extractMeshBuffers>,
): void {
  self.postMessage(
    {
      type: 'tile_mesh',
      key: msg.key,
      epoch: msg.epoch,
      tx: msg.tx,
      tz: msg.tz,
      clipSig: msg.clipSig,
      ...buffers,
    },
    [buffers.vertices.buffer, buffers.indices.buffer, buffers.bounds.buffer],
  );
}

function postLodMesh(
  msg: {
    key: string;
    epoch: number;
    level: number;
    sx: number;
    sz: number;
    quadMask: number;
    clipSig?: string;
  },
  empty: boolean,
  buffers: ReturnType<typeof extractMeshBuffers>,
): void {
  self.postMessage(
    {
      type: 'lod_mesh',
      key: msg.key,
      epoch: msg.epoch,
      level: msg.level,
      sx: msg.sx,
      sz: msg.sz,
      quadMask: msg.quadMask,
      clipSig: msg.clipSig ?? '',
      empty,
      ...buffers,
    },
    [buffers.vertices.buffer, buffers.indices.buffer, buffers.bounds.buffer],
  );
}

function postLodError(
  msg: { key: string; epoch: number; dim?: string; level: number; sx: number; sz: number; quadMask: number },
  err: unknown,
): void {
  if (msg.dim) {
    cachedLodKeys.delete(`${msg.dim}:${msg.level}:${msg.sx}:${msg.sz}`);
  } else {
    const suffix = `:${msg.level}:${msg.sx}:${msg.sz}`;
    for (const k of cachedLodKeys) {
      if (k.endsWith(suffix)) cachedLodKeys.delete(k);
    }
  }
  self.postMessage({
    type: 'lod_error',
    key: msg.key,
    epoch: msg.epoch,
    level: msg.level,
    sx: msg.sx,
    sz: msg.sz,
    quadMask: msg.quadMask,
    message: err instanceof Error ? err.message : String(err),
  });
}

function meshLodBuffers(
  inst: MeshEngineInstance,
  level: number,
  sx: number,
  sz: number,
  clipBounds: ClipRect | undefined,
  quadMask: number,
) {
  return extractMeshBuffers(
    inst.mesh_cached_lod(
      level,
      sx,
      sz,
      clipBounds?.[0] ?? 0,
      clipBounds?.[1] ?? 0,
      clipBounds?.[2] ?? 0,
      clipBounds?.[3] ?? 0,
      quadMask,
    ),
  );
}

self.onmessage = async (ev: MessageEvent<WorkerReq>) => {
  const msg = ev.data;
  if (msg.type === 'init') {
    base = msg.base;
    try {
      const vQuery = msg.buildVer ? `?v=${encodeURIComponent(msg.buildVer)}` : '';
      const revQuery = msg.assetsRev ? `?rev=${encodeURIComponent(msg.assetsRev)}` : '';
      const wasmUrl = `${base}/wasm/wasm_3d.js${vQuery}`;
      const wasm = (await import(/* @vite-ignore */ wasmUrl)) as Wasm3dModule;
      if (typeof wasm.default === 'function') {
        await wasm.default({ module_or_path: `${base}/wasm/wasm_3d_bg.wasm${vQuery}` });
      }
      const modelsRes = await fetch(`${base}/api/v1/assets/models.bin${revQuery}`);
      if (!modelsRes.ok) throw new Error(`models.bin HTTP ${modelsRes.status}`);
      const modelsBin = new Uint8Array(await modelsRes.arrayBuffer());
      engine = new wasm.MeshEngine(modelsBin);

      self.postMessage({
        type: 'ready',
        wgsl: wasm.wgsl_shader(),
        glslVert: wasm.glsl_vertex_shader(),
        glslFrag: wasm.glsl_fragment_shader(),
      });
    } catch (err) {
      self.postMessage({
        type: 'error',
        message: err instanceof Error ? err.message : 'Failed to initialize 3D WASM worker',
      });
    }
    return;
  }

  if (msg.type === 'abort_epoch') {
    abortEpochsUpTo(msg.epoch);
    return;
  }

  if (msg.type === 'clear_lod') {
    lodEpochGen++;
    abortEpochsUpTo(Number.MAX_SAFE_INTEGER);
    engine?.clear_lod_cache();
    cachedLodKeys.clear();
    emptyLodKeys.clear();
    rawTileCache.clear();
    return;
  }

  if (!engine) return;

  if (msg.type === 'tile') {
    try {
      const tileKey = `${msg.dim}:${msg.tx}:${msg.tz}`;
      let bytes = touchRawTile(tileKey);
      if (bytes === undefined) {
        const gen = lodEpochGen;
        const url = `${base}/api/v1/chunk3d-tile/${encodeURIComponent(msg.dim)}/${msg.tx}/${msg.tz}`;
        const res = await fetchWithRetry(url, msg.epoch);
        if (gen !== lodEpochGen) return;
        if (res.status === 204) {
          storeRawTile(tileKey, null);
          postTileMesh(msg, emptyBuffers());
          return;
        }
        if (!res.ok) throw new Error(`chunk3d-tile HTTP ${res.status}`);
        bytes = new Uint8Array(await res.arrayBuffer());
        if (gen !== lodEpochGen) return;
        storeRawTile(tileKey, bytes);
      }

      if (bytes === null) {
        postTileMesh(msg, emptyBuffers());
        return;
      }
      const buffers = extractMeshBuffers(
        engine.mesh_chunk_tile_zst(bytes, msg.minCx, msg.maxCx, msg.minCz, msg.maxCz),
      );
      postTileMesh(msg, buffers);
    } catch (err) {
      if (isAbortError(err)) return;
      self.postMessage({
        type: 'tile_error',
        key: msg.key,
        epoch: msg.epoch,
        tx: msg.tx,
        tz: msg.tz,
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === 'lod_fetch') {
    try {
      const lodKey = `${msg.dim}:${msg.level}:${msg.sx}:${msg.sz}`;
      let isEmpty = emptyLodKeys.has(lodKey);
      if (!isEmpty && !cachedLodKeys.has(lodKey)) {
        const gen = lodEpochGen;
        const url = `${base}/api/v1/lod3d/${encodeURIComponent(msg.dim)}/${msg.level}/${msg.sx}/${msg.sz}`;
        const res = await fetchWithRetry(url, msg.epoch);
        if (gen !== lodEpochGen) return;
        if (res.status === 204) {
          emptyLodKeys.add(lodKey);
          isEmpty = true;
        } else {
          if (!res.ok) throw new Error(`lod3d HTTP ${res.status}`);
          const bytes = new Uint8Array(await res.arrayBuffer());
          if (gen !== lodEpochGen) return;
          engine.put_lod_zst(bytes);
          cachedLodKeys.add(lodKey);
        }
      }

      if (msg.prefetchOnly) {
        self.postMessage({
          type: 'lod_prefetched',
          key: msg.key,
          epoch: msg.epoch,
          level: msg.level,
          sx: msg.sx,
          sz: msg.sz,
          empty: isEmpty,
        });
        return;
      }
      if (isEmpty) {
        postLodMesh(msg, true, emptyBuffers());
        return;
      }
      postLodMesh(msg, false, meshLodBuffers(engine, msg.level, msg.sx, msg.sz, msg.clipBounds, msg.quadMask));
    } catch (err) {
      if (isAbortError(err)) return;
      postLodError(msg, err);
    }
    return;
  }

  if (msg.type === 'lod_remesh') {
    try {
      postLodMesh(msg, false, meshLodBuffers(engine, msg.level, msg.sx, msg.sz, msg.clipBounds, msg.quadMask));
    } catch (err) {
      postLodError(msg, err);
    }
  }
};
