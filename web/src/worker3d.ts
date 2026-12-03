/// <reference lib="webworker" />

interface ChunkMeshResult {
  vertices: Float32Array;
  indices: Uint32Array;
  opaque_index_count?: number | (() => number);
  cutout_index_count?: number | (() => number);
  free?: () => void;
}

interface MeshEngineInstance {
  mesh_chunk_zst(bytes: Uint8Array): ChunkMeshResult;
  mesh_lod_zst?(
    bytes: Uint8Array,
    clipMinX: number,
    clipMaxX: number,
    clipMinZ: number,
    clipMaxZ: number,
  ): ChunkMeshResult;
  free?: () => void;
}

interface Wasm3dModule {
  default?: (input?: string | { module_or_path: string }) => Promise<unknown>;
  MeshEngine: new (modelsBin: Uint8Array) => MeshEngineInstance;
  wgsl_shader?: () => string;
  glsl_vertex_shader?: () => string;
  glsl_fragment_shader?: () => string;
}

type WorkerReq =
  | { type: 'init'; base: string; assetsRev?: string; buildVer?: string }
  | { type: 'mesh'; key: string; areaKey?: string; epoch?: number; dim: string; cx: number; cz: number; r: number }
  | {
      type: 'lod';
      key: string;
      clipKey?: string;
      epoch?: number;
      dim: string;
      level: number;
      sx: number;
      sz: number;
      clipMinX: number;
      clipMaxX: number;
      clipMinZ: number;
      clipMaxZ: number;
    };

const HLOD_CACHE_MAX = 64;
const hlodCache = new Map<string, Uint8Array>();
let base = '';
let engine: MeshEngineInstance | null = null;

function getCachedHlod(key: string): Uint8Array | undefined {
  const hit = hlodCache.get(key);
  if (hit) {
    hlodCache.delete(key);
    hlodCache.set(key, hit);
  }
  return hit;
}

function setCachedHlod(key: string, bytes: Uint8Array): void {
  if (hlodCache.has(key)) hlodCache.delete(key);
  while (hlodCache.size >= HLOD_CACHE_MAX) {
    const oldest = hlodCache.keys().next().value;
    if (oldest === undefined) break;
    hlodCache.delete(oldest);
  }
  hlodCache.set(key, bytes);
}

function extractMeshBuffers(mesh: ChunkMeshResult): {
  vertices: Float32Array;
  indices: Uint32Array;
  opaqueIndexCount: number;
  cutoutIndexCount: number;
} {
  const vertices = new Float32Array(mesh.vertices);
  const indices = new Uint32Array(mesh.indices);
  const rawOpaque = mesh.opaque_index_count;
  const opaqueIndexCount =
    typeof rawOpaque === 'function' ? rawOpaque.call(mesh) : (rawOpaque ?? indices.length);
  const rawCutout = mesh.cutout_index_count;
  const cutoutIndexCount =
    typeof rawCutout === 'function' ? rawCutout.call(mesh) : (rawCutout ?? 0);
  mesh.free?.();
  return { vertices, indices, opaqueIndexCount, cutoutIndexCount };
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
        wgsl: wasm.wgsl_shader?.(),
        glslVert: wasm.glsl_vertex_shader?.(),
        glslFrag: wasm.glsl_fragment_shader?.(),
      });
    } catch (err) {
      self.postMessage({
        type: 'error',
        message: err instanceof Error ? err.message : 'Failed to initialize 3D WASM worker',
      });
    }
    return;
  }

  if (msg.type === 'mesh') {
    if (!engine) return;
    try {
      const url = `${base}/api/v1/chunk3d/${encodeURIComponent(msg.dim)}/${msg.cx}/${msg.cz}?r=${msg.r}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`chunk3d HTTP ${res.status}`);
      const compressed = new Uint8Array(await res.arrayBuffer());
      const { vertices, indices, opaqueIndexCount, cutoutIndexCount } = extractMeshBuffers(
        engine.mesh_chunk_zst(compressed),
      );

      self.postMessage(
        {
          type: 'chunk',
          key: msg.key,
          areaKey: msg.areaKey,
          epoch: msg.epoch,
          cx: msg.cx,
          cz: msg.cz,
          vertices,
          indices,
          opaqueIndexCount,
          cutoutIndexCount,
        },
        [vertices.buffer, indices.buffer],
      );
    } catch (err) {
      self.postMessage({
        type: 'chunk_error',
        key: msg.key,
        epoch: msg.epoch,
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === 'lod') {
    if (!engine) return;
    try {
      if (typeof engine.mesh_lod_zst !== 'function') {
        throw new Error('WASM MeshEngine.mesh_lod_zst unavailable');
      }
      const cacheKey = `${msg.dim}:${msg.level}:${msg.sx}:${msg.sz}`;
      let compressed = getCachedHlod(cacheKey);
      if (!compressed) {
        const url = `${base}/api/v1/lod3d/${encodeURIComponent(msg.dim)}/${msg.level}/${msg.sx}/${msg.sz}`;
        const res = await fetch(url);
        if (res.status === 204) {
          compressed = new Uint8Array(0);
        } else if (!res.ok) {
          throw new Error(`lod3d HTTP ${res.status}`);
        } else {
          compressed = new Uint8Array(await res.arrayBuffer());
        }
        setCachedHlod(cacheKey, compressed);
      }

      if (compressed.byteLength === 0) {
        self.postMessage({
          type: 'lod_chunk',
          key: msg.key,
          clipKey: msg.clipKey,
          epoch: msg.epoch,
          vertices: new Float32Array(0),
          indices: new Uint32Array(0),
          opaqueIndexCount: 0,
          cutoutIndexCount: 0,
        });
        return;
      }

      const { vertices, indices, opaqueIndexCount, cutoutIndexCount } = extractMeshBuffers(
        engine.mesh_lod_zst(compressed, msg.clipMinX, msg.clipMaxX, msg.clipMinZ, msg.clipMaxZ),
      );
      self.postMessage(
        {
          type: 'lod_chunk',
          key: msg.key,
          clipKey: msg.clipKey,
          epoch: msg.epoch,
          vertices,
          indices,
          opaqueIndexCount,
          cutoutIndexCount,
        },
        [vertices.buffer, indices.buffer],
      );
    } catch (err) {
      self.postMessage({
        type: 'lod_error',
        key: msg.key,
        clipKey: msg.clipKey,
        epoch: msg.epoch,
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
