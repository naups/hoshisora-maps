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
  | { type: 'mesh'; key: string; areaKey?: string; epoch?: number; dim: string; cx: number; cz: number; r: number };

let base = '';
let engine: MeshEngineInstance | null = null;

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
      const mesh = engine.mesh_chunk_zst(compressed);

      const vertices = new Float32Array(mesh.vertices);
      const indices = new Uint32Array(mesh.indices);
      const rawOpaque = mesh.opaque_index_count;
      const opaqueIndexCount =
        typeof rawOpaque === 'function' ? rawOpaque.call(mesh) : (rawOpaque ?? indices.length);
      const rawCutout = mesh.cutout_index_count;
      const cutoutIndexCount =
        typeof rawCutout === 'function' ? rawCutout.call(mesh) : (rawCutout ?? 0);
      mesh.free?.();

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
  }
};
