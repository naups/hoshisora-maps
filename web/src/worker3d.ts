/// <reference lib="webworker" />

import { extractMeshBuffers, meshTransferList, type ChunkMeshResult, type MeshPayload } from './render/packing';

export interface WorkerProfile {
  sentAt: number;
  values: Record<string, number>;
}

interface MeshEngineInstance {
  mesh_chunk_tile_zst(
    bytes: Uint8Array,
    minCx: number,
    maxCx: number,
    minCz: number,
    maxCz: number,
  ): ChunkMeshResult;
  mesh_lod_zst(bytes: Uint8Array): ChunkMeshResult;
  put_lod_zst(bytes: Uint8Array): void;
  mesh_cached_lod(level: number, sx: number, sz: number): ChunkMeshResult;
  mesh_cached_lod_masked(level: number, sx: number, sz: number, neighborMask: number): ChunkMeshResult;
  has_lod(level: number, sx: number, sz: number): boolean;
  set_profiling?(enabled: boolean): void;
  last_timings_ms?(): Float64Array;
  memory_bytes?(): number;
  clear_lod_cache(): void;
  free?: () => void;
}

interface Wasm3dModule {
  default?: (input?: string | { module_or_path: string }) => Promise<unknown>;
  memory?: WebAssembly.Memory;
  MeshEngine: new (modelsBin: Uint8Array) => MeshEngineInstance;
}

type WorkerReq =
  | { type: 'init'; base: string; assetsRev?: string; buildVer?: string; profile?: boolean }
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
    }
  | {
      type: 'lod_fetch';
      key: string;
      epoch: number;
      dim: string;
      level: number;
      sx: number;
      sz: number;
      neighborMask?: number;
      prefetchOnly?: boolean;
    }
  | { type: 'lod_remesh'; key: string; epoch: number; dim?: string; level: number; sx: number; sz: number; neighborMask?: number };

type EnsureState = 'cached' | 'empty' | 'stale';
type MeshOutcome = { kind: 'stale' } | { kind: 'empty' } | { kind: 'mesh'; mesh: ChunkMeshResult };

const MAX_RAW_TILE_CACHE = 48;
const MAX_LOD_METADATA = 384;
const RETRY_DELAYS_MS = [300, 700, 1400] as const;

const cachedLodKeys = new Set<string>();
const emptyLodKeys = new Set<string>();

function rememberLod(set: Set<string>, key: string): void {
  cachedLodKeys.delete(key);
  emptyLodKeys.delete(key);
  set.add(key);
  while (cachedLodKeys.size + emptyLodKeys.size > MAX_LOD_METADATA) {
    const evict = cachedLodKeys.values().next().value ?? emptyLodKeys.values().next().value;
    if (evict === undefined) break;
    cachedLodKeys.delete(evict);
    emptyLodKeys.delete(evict);
  }
}
const rawTileCache = new Map<string, Uint8Array | null>();
const epochAborts = new Map<number, Set<AbortController>>();
let base = '';
let revQuery = '';
let engine: MeshEngineInstance | null = null;
let lodEpochGen = 0;
let profiling = false;
let wasmMemoryBytes: number | undefined;
let latestEpoch = -1;
type ProfileValues = Record<string, number>;

function profileValues(): ProfileValues | undefined {
  if (!profiling) return undefined;
  const values: ProfileValues = {};
  if (wasmMemoryBytes !== undefined) values.wasm_memory_bytes = wasmMemoryBytes;
  return values;
}

function record(values: ProfileValues | undefined, name: string, value: number): void {
  if (!values || !Number.isFinite(value)) return;
  values[name] = (values[name] ?? 0) + value;
}

function profileFor(values: ProfileValues | undefined): WorkerProfile | undefined {
  return values && {
    sentAt: performance.timeOrigin + performance.now(),
    values,
  };
}

function readWasmTimings(values: ProfileValues | undefined, wallMs: number): void {
  record(values, 'wasm_ms', wallMs);
  const timings = engine?.last_timings_ms?.();
  if (!timings) return;
  for (const [name, index] of [['decompress_ms', 0], ['decode_ms', 1], ['mesh_ms', 2]] as const) {
    const value = timings[index];
    if (value !== undefined && value >= 0) record(values, name, value);
  }
}

function recordMemory(values: ProfileValues | undefined): void {
  const bytes = engine?.memory_bytes?.() ?? wasmMemoryBytes;
  if (bytes !== undefined) record(values, 'wasm_memory_bytes', bytes);
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === 'AbortError';
}

function isLodNotCached(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /not in cache|lodnotcached/i.test(msg);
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

async function fetchWithRetry(url: string, epoch: number, values?: ProfileValues): Promise<Response> {
  const ac = new AbortController();
  let set = epochAborts.get(epoch);
  if (!set) {
    set = new Set();
    epochAborts.set(epoch, set);
  }
  set.add(ac);

  try {
    for (let attempt = 0; ; attempt++) {
      const started = values ? performance.now() : 0;
      const res = await fetch(url, { signal: ac.signal });
      if (values) record(values, 'fetch_ms', performance.now() - started);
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

function extractPackedMesh(mesh: ChunkMeshResult, values?: ProfileValues): MeshPayload {
  const started = values ? performance.now() : 0;
  const buffers = extractMeshBuffers(mesh);
  record(values, 'extract_ms', performance.now() - started);
  record(values, 'position_count', buffers.positions.length / 3);
  record(values, 'index_count', buffers.indices.length);
  return buffers;
}

function emptyBuffers(): MeshPayload {
  return {
    positions: new Float32Array(0),
    uvs: new Uint16Array(0),
    rects: new Uint16Array(0),
    tints: new Uint8Array(0),
    flags: new Float32Array(0),
    indices: new Uint32Array(0),
    opaqueIndexCount: 0,
    cutoutIndexCount: 0,
    bounds: new Float32Array([0, 0, 0, -1, -1, -1]),
  };
}

function postTileMesh(
  msg: Extract<WorkerReq, { type: 'tile' }>,
  buffers: MeshPayload,
  values?: ProfileValues,
): void {
  const profile = profileFor(values);
  self.postMessage(
    {
      type: 'tile_mesh',
      key: msg.key,
      epoch: msg.epoch,
      tx: msg.tx,
      tz: msg.tz,
      ...buffers,
      ...(profile ? { profile } : {}),
    },
    meshTransferList(buffers),
  );
}

function postLodMesh(
  msg: { key: string; epoch: number; level: number; sx: number; sz: number; neighborMask?: number },
  empty: boolean,
  buffers: MeshPayload,
  values?: ProfileValues,
): void {
  const profile = profileFor(values);
  self.postMessage(
    {
      type: 'lod_mesh',
      key: msg.key,
      epoch: msg.epoch,
      level: msg.level,
      sx: msg.sx,
      sz: msg.sz,
      empty,
      neighborMask: msg.neighborMask,
      ...buffers,
      ...(profile ? { profile } : {}),
    },
    meshTransferList(buffers),
  );
}

function postLodError(
  msg: { key: string; epoch: number; level: number; sx: number; sz: number },
  err: unknown,
): void {
  self.postMessage({
    type: 'lod_error',
    key: msg.key,
    epoch: msg.epoch,
    level: msg.level,
    sx: msg.sx,
    sz: msg.sz,
    message: err instanceof Error ? err.message : String(err),
  });
}

async function fetchLodBytes(
  dim: string,
  level: number,
  sx: number,
  sz: number,
  epoch: number,
  values?: ProfileValues,
): Promise<Uint8Array | null | 'stale'> {
  const gen = lodEpochGen;
  const url = `${base}/api/v1/lod3d/${encodeURIComponent(dim)}/${level}/${sx}/${sz}${revQuery}`;
  const res = await fetchWithRetry(url, epoch, values);
  if (gen !== lodEpochGen || epoch < latestEpoch) return 'stale';
  if (res.status === 204) return null;
  if (!res.ok) throw new Error(`lod3d HTTP ${res.status}`);
  const bodyAt = values ? performance.now() : 0;
  const bytes = new Uint8Array(await res.arrayBuffer());
  record(values, 'body_ms', performance.now() - bodyAt);
  record(values, 'compressed_bytes', bytes.byteLength);
  if (gen !== lodEpochGen || epoch < latestEpoch) return 'stale';
  return bytes;
}

async function ensureLodCached(
  dim: string,
  level: number,
  sx: number,
  sz: number,
  epoch: number,
  force = false,
  values?: ProfileValues,
): Promise<EnsureState> {
  const key = `${dim}:${level}:${sx}:${sz}`;
  if (!force && emptyLodKeys.has(key)) {
    record(values, 'cache_hit', 1);
    rememberLod(emptyLodKeys, key);
    return 'empty';
  }
  if (!force && cachedLodKeys.has(key) && engine?.has_lod(level, sx, sz)) {
    record(values, 'cache_hit', 1);
    rememberLod(cachedLodKeys, key);
    return 'cached';
  }
  record(values, 'cache_miss', 1);

  cachedLodKeys.delete(key);
  emptyLodKeys.delete(key);
  const bytes = await fetchLodBytes(dim, level, sx, sz, epoch, values);
  if (bytes === 'stale') return 'stale';
  if (bytes === null) {
    rememberLod(emptyLodKeys, key);
    return 'empty';
  }
  const wasmAt = values ? performance.now() : 0;
  engine!.put_lod_zst(bytes);
  readWasmTimings(values, performance.now() - wasmAt);
  recordMemory(values);
  rememberLod(cachedLodKeys, key);
  return 'cached';
}

async function meshCachedOrRefetch(
  dim: string,
  level: number,
  sx: number,
  sz: number,
  epoch: number,
  neighborMask = 0,
  values?: ProfileValues,
): Promise<MeshOutcome> {
  const key = `${dim}:${level}:${sx}:${sz}`;
  let state = await ensureLodCached(dim, level, sx, sz, epoch, false, values);
  if (state !== 'cached') return { kind: state };
  try {
    const wasmAt = values ? performance.now() : 0;
    const mesh = level === 1
      ? engine!.mesh_cached_lod_masked(level, sx, sz, neighborMask)
      : engine!.mesh_cached_lod(level, sx, sz);
    readWasmTimings(values, performance.now() - wasmAt);
    recordMemory(values);
    return { kind: 'mesh', mesh };
  } catch (err) {
    if (!isLodNotCached(err)) throw err;
    cachedLodKeys.delete(key);
    state = await ensureLodCached(dim, level, sx, sz, epoch, true, values);
    if (state !== 'cached') return { kind: state };
    const wasmAt = values ? performance.now() : 0;
    const mesh = level === 1
      ? engine!.mesh_cached_lod_masked(level, sx, sz, neighborMask)
      : engine!.mesh_cached_lod(level, sx, sz);
    readWasmTimings(values, performance.now() - wasmAt);
    recordMemory(values);
    return { kind: 'mesh', mesh };
  }
}

self.onmessage = async (ev: MessageEvent<WorkerReq>) => {
  const msg = ev.data;
  if (msg.type === 'init') {
    base = msg.base;
    try {
      profiling = msg.profile === true;
      const vQuery = msg.buildVer ? `?v=${encodeURIComponent(msg.buildVer)}` : '';
      revQuery = msg.assetsRev ? `?rev=${encodeURIComponent(msg.assetsRev)}` : '';
      const wasmUrl = `${base}/wasm/wasm_3d.js${vQuery}`;
      const wasm = (await import(/* @vite-ignore */ wasmUrl)) as Wasm3dModule;
      if (typeof wasm.default === 'function') {
        const initOutput = await wasm.default({ module_or_path: `${base}/wasm/wasm_3d_bg.wasm${vQuery}` });
        const memory = (initOutput as { memory?: WebAssembly.Memory } | undefined)?.memory ?? wasm.memory;
        wasmMemoryBytes = memory?.buffer.byteLength;
      }
      const modelsRes = await fetch(`${base}/api/v1/assets/models.bin${revQuery}`);
      if (!modelsRes.ok) throw new Error(`models.bin HTTP ${modelsRes.status}`);
      const modelsBin = new Uint8Array(await modelsRes.arrayBuffer());
      engine = new wasm.MeshEngine(modelsBin);
      engine.set_profiling?.(profiling);
      self.postMessage({ type: 'ready' });
    } catch (err) {
      self.postMessage({
        type: 'error',
        message: err instanceof Error ? err.message : 'Failed to initialize 3D WASM worker',
      });
    }
    return;
  }

  if (msg.type === 'abort_epoch') {
    latestEpoch = Math.max(latestEpoch, msg.epoch + 1);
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
      const values = profileValues();
      const tileKey = `${msg.dim}:${msg.tx}:${msg.tz}`;
      let bytes = touchRawTile(tileKey);
      if (bytes === undefined) {
        record(values, 'cache_miss', 1);
        const gen = lodEpochGen;
        const url = `${base}/api/v1/chunk3d-tile/${encodeURIComponent(msg.dim)}/${msg.tx}/${msg.tz}${revQuery}`;
        const res = await fetchWithRetry(url, msg.epoch, values);
        if (gen !== lodEpochGen || msg.epoch < latestEpoch) return;
        if (res.status === 204) {
          storeRawTile(tileKey, null);
          postTileMesh(msg, emptyBuffers(), values);
          return;
        }
        if (!res.ok) throw new Error(`chunk3d-tile HTTP ${res.status}`);
        const bodyAt = values ? performance.now() : 0;
        bytes = new Uint8Array(await res.arrayBuffer());
        record(values, 'body_ms', performance.now() - bodyAt);
        record(values, 'compressed_bytes', bytes.byteLength);
        if (gen !== lodEpochGen || msg.epoch < latestEpoch) return;
        storeRawTile(tileKey, bytes);
      } else {
        record(values, 'cache_hit', 1);
      }

      if (bytes === null) {
        postTileMesh(msg, emptyBuffers(), values);
        return;
      }
      const wasmAt = values ? performance.now() : 0;
      const mesh = engine.mesh_chunk_tile_zst(bytes, msg.minCx, msg.maxCx, msg.minCz, msg.maxCz);
      readWasmTimings(values, performance.now() - wasmAt);
      recordMemory(values);
      const buffers = extractPackedMesh(mesh, values);
      postTileMesh(msg, buffers, values);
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
      const values = profileValues();
      if (msg.prefetchOnly) {
        const state = await ensureLodCached(msg.dim, msg.level, msg.sx, msg.sz, msg.epoch, false, values);
        if (state === 'stale') return;
        const profile = profileFor(values);
        self.postMessage({
          type: 'lod_prefetched',
          key: msg.key,
          epoch: msg.epoch,
          level: msg.level,
          sx: msg.sx,
          sz: msg.sz,
          empty: state === 'empty',
          ...(profile ? { profile } : {}),
        });
        return;
      }
      const out = await meshCachedOrRefetch(msg.dim, msg.level, msg.sx, msg.sz, msg.epoch, msg.neighborMask ?? 0, values);
      if (out.kind === 'stale') return;
      if (out.kind === 'empty') {
        postLodMesh(msg, true, emptyBuffers(), values);
        return;
      }
      postLodMesh(msg, false, extractPackedMesh(out.mesh, values), values);
    } catch (err) {
      if (isAbortError(err)) return;
      postLodError(msg, err);
    }
    return;
  }

  if (msg.type === 'lod_remesh') {
    try {
      const values = profileValues();
      const dim = msg.dim ?? '';
      const out = await meshCachedOrRefetch(dim, msg.level, msg.sx, msg.sz, msg.epoch, msg.neighborMask ?? 0, values);
      if (out.kind === 'stale') return;
      if (out.kind === 'empty') {
        postLodMesh(msg, true, emptyBuffers(), values);
        return;
      }
      postLodMesh(msg, false, extractPackedMesh(out.mesh, values), values);
    } catch (err) {
      if (isAbortError(err)) return;
      postLodError(msg, err);
    }
  }
};
