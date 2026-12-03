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
  mesh_chunk_tile_zst?(
    bytes: Uint8Array,
    minCx: number,
    maxCx: number,
    minCz: number,
    maxCz: number,
  ): ChunkMeshResult;
  put_lod_zst?(bytes: Uint8Array): void;
  mesh_cached_lod?(level: number, sx: number, sz: number, quadMask: number): ChunkMeshResult;
  clear_lod_cache?(): void;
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
  | { type: 'clear_lod' }
  | { type: 'mesh'; key: string; areaKey?: string; epoch?: number; dim: string; cx: number; cz: number; r: number }
  | { type: 'tile'; key: string; epoch: number; dim: string; tx: number; tz: number }
  | { type: 'lod_fetch'; key: string; epoch: number; dim: string; level: number; sx: number; sz: number; quadMask: number }
  | { type: 'lod_remesh'; key: string; epoch: number; dim?: string; level: number; sx: number; sz: number; quadMask: number };

const cachedLodKeys = new Set<string>();
const emptyLodKeys = new Set<string>();
let base = '';
let engine: MeshEngineInstance | null = null;
let lodEpochGen = 0;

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

function emptyBuffers() {
  return {
    vertices: new Float32Array(0),
    indices: new Uint32Array(0),
    opaqueIndexCount: 0,
    cutoutIndexCount: 0,
  };
}

function postLodMesh(
  msg: { key: string; epoch: number; level: number; sx: number; sz: number; quadMask: number },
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
      empty,
      ...buffers,
    },
    [buffers.vertices.buffer, buffers.indices.buffer],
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

  if (msg.type === 'clear_lod') {
    lodEpochGen++;
    engine?.clear_lod_cache?.();
    cachedLodKeys.clear();
    emptyLodKeys.clear();
    return;
  }

  if (!engine) return;

  if (msg.type === 'tile') {
    try {
      const url = `${base}/api/v1/chunk3d-tile/${encodeURIComponent(msg.dim)}/${msg.tx}/${msg.tz}`;
      const res = await fetch(url);
      if (res.status === 204) {
        const buffers = emptyBuffers();
        self.postMessage(
          {
            type: 'tile_mesh',
            key: msg.key,
            epoch: msg.epoch,
            tx: msg.tx,
            tz: msg.tz,
            ...buffers,
          },
          [buffers.vertices.buffer, buffers.indices.buffer],
        );
        return;
      }
      if (!res.ok) throw new Error(`chunk3d-tile HTTP ${res.status}`);
      if (typeof engine.mesh_chunk_tile_zst !== 'function') {
        throw new Error('WASM MeshEngine.mesh_chunk_tile_zst unavailable');
      }
      const bytes = new Uint8Array(await res.arrayBuffer());
      const buffers = extractMeshBuffers(
        engine.mesh_chunk_tile_zst(bytes, msg.tx * 4, msg.tx * 4 + 3, msg.tz * 4, msg.tz * 4 + 3),
      );
      self.postMessage(
        {
          type: 'tile_mesh',
          key: msg.key,
          epoch: msg.epoch,
          tx: msg.tx,
          tz: msg.tz,
          ...buffers,
        },
        [buffers.vertices.buffer, buffers.indices.buffer],
      );
    } catch (err) {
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
      if (emptyLodKeys.has(lodKey)) {
        postLodMesh(msg, true, emptyBuffers());
        return;
      }
      if (!cachedLodKeys.has(lodKey)) {
        if (typeof engine.put_lod_zst !== 'function') {
          throw new Error('WASM MeshEngine.put_lod_zst unavailable');
        }
        const gen = lodEpochGen;
        const url = `${base}/api/v1/lod3d/${encodeURIComponent(msg.dim)}/${msg.level}/${msg.sx}/${msg.sz}`;
        const res = await fetch(url);
        if (gen !== lodEpochGen) return;
        if (res.status === 204) {
          emptyLodKeys.add(lodKey);
          postLodMesh(msg, true, emptyBuffers());
          return;
        }
        if (!res.ok) throw new Error(`lod3d HTTP ${res.status}`);
        const bytes = new Uint8Array(await res.arrayBuffer());
        if (gen !== lodEpochGen) return;
        engine.put_lod_zst(bytes);
        cachedLodKeys.add(lodKey);
      }
      if (typeof engine.mesh_cached_lod !== 'function') {
        throw new Error('WASM MeshEngine.mesh_cached_lod unavailable');
      }
      postLodMesh(
        msg,
        false,
        extractMeshBuffers(engine.mesh_cached_lod(msg.level, msg.sx, msg.sz, msg.quadMask)),
      );
    } catch (err) {
      postLodError(msg, err);
    }
    return;
  }

  if (msg.type === 'lod_remesh') {
    try {
      if (typeof engine.mesh_cached_lod !== 'function') {
        throw new Error('WASM MeshEngine.mesh_cached_lod unavailable');
      }
      postLodMesh(
        msg,
        false,
        extractMeshBuffers(engine.mesh_cached_lod(msg.level, msg.sx, msg.sz, msg.quadMask)),
      );
    } catch (err) {
      postLodError(msg, err);
    }
    return;
  }

  if (msg.type === 'mesh') {
    try {
      const url = `${base}/api/v1/chunk3d/${encodeURIComponent(msg.dim)}/${msg.cx}/${msg.cz}?r=${msg.r}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`chunk3d HTTP ${res.status}`);
      const compressed = new Uint8Array(await res.arrayBuffer());
      const buffers = extractMeshBuffers(engine.mesh_chunk_zst(compressed));
      self.postMessage(
        {
          type: 'chunk',
          key: msg.key,
          areaKey: msg.areaKey,
          epoch: msg.epoch,
          cx: msg.cx,
          cz: msg.cz,
          ...buffers,
        },
        [buffers.vertices.buffer, buffers.indices.buffer],
      );
    } catch (err) {
      self.postMessage({
        type: 'chunk_error',
        key: msg.key,
        epoch: msg.epoch,
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
