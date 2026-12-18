import type { LodSectionCoord, QuadtreePlan, TileCoord } from './plan';

export interface MeshPayload {
  vertices: Float32Array;
  indices: Uint32Array;
  opaqueIndexCount: number;
  cutoutIndexCount: number;
  bounds: Float32Array;
}

export type WorkerRequest =
  | { type: 'abort_epoch'; epoch: number }
  | { type: 'clear_lod' }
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
      prefetchOnly?: boolean;
    }
  | { type: 'lod_remesh'; key: string; epoch: number; dim: string; level: number; sx: number; sz: number };

export type WorkerResponse =
  | ({ type: 'tile_mesh'; key: string; epoch: number; tx: number; tz: number } & MeshPayload)
  | { type: 'tile_error'; key: string; epoch: number; tx: number; tz: number; message: string }
  | ({ type: 'lod_mesh'; key: string; epoch: number; level: number; sx: number; sz: number; empty: boolean } & MeshPayload)
  | { type: 'lod_prefetched'; key: string; epoch: number; level: number; sx: number; sz: number; empty: boolean }
  | { type: 'lod_error'; key: string; epoch: number; level: number; sx: number; sz: number; message: string };

export interface StreamHandlers {
  onMesh(key: string, mesh: MeshPayload): void;
  onRemove(key: string): void;
}

export interface WorkerLike {
  postMessage(msg: WorkerRequest): void;
}

const MAX_IN_FLIGHT_L0 = 4;
const MAX_IN_FLIGHT_LOD = 6;

const tileKey = (tx: number, tz: number): string => `${tx},${tz}`;
const tileMeshKey = (tk: string): string => {
  const i = tk.indexOf(',');
  return `l0:${tk.slice(0, i)}:${tk.slice(i + 1)}`;
};
const lodKey = (level: number, sx: number, sz: number): string => `${level}:${sx}:${sz}`;

function payloadOf(msg: MeshPayload): MeshPayload {
  return {
    vertices: msg.vertices,
    indices: msg.indices,
    opaqueIndexCount: msg.opaqueIndexCount,
    cutoutIndexCount: msg.cutoutIndexCount,
    bounds: msg.bounds,
  };
}

export class LodStream {
  private epoch = 0;
  private dim = '';
  private desiredL0 = new Set<string>();
  private desiredLod = new Map<string, LodSectionCoord>();
  private readyL0 = new Set<string>();
  private uploadedLod = new Set<string>();
  private cachedLod = new Set<string>();
  private emptyLod = new Set<string>();
  private l0InFlight = new Set<string>();
  private lodInFlight = new Set<string>();
  private prefetchInFlight = new Set<string>();
  private remeshInFlight = new Set<string>();
  private l0Queue: TileCoord[] = [];
  private lodQueue: Array<{ sec: LodSectionCoord; prefetchOnly: boolean }> = [];

  constructor(
    private worker: WorkerLike,
    private handlers: StreamHandlers,
  ) {}

  get currentEpoch(): number {
    return this.epoch;
  }

  setDimension(dim: string): void {
    this.dim = dim;
  }

  bumpEpoch(): void {
    const prev = this.epoch;
    this.epoch++;
    this.worker.postMessage({ type: 'abort_epoch', epoch: prev });
  }

  clear(clearWorkerCache: boolean): void {
    this.bumpEpoch();
    for (const tk of this.readyL0) this.handlers.onRemove(tileMeshKey(tk));
    for (const sec of this.uploadedLod) this.handlers.onRemove(`lod:${sec}`);
    this.desiredL0.clear();
    this.desiredLod.clear();
    this.readyL0.clear();
    this.uploadedLod.clear();
    this.l0InFlight.clear();
    this.lodInFlight.clear();
    this.prefetchInFlight.clear();
    this.remeshInFlight.clear();
    this.l0Queue = [];
    this.lodQueue = [];
    if (clearWorkerCache) {
      this.worker.postMessage({ type: 'clear_lod' });
      this.cachedLod.clear();
      this.emptyLod.clear();
    }
  }

  setPlan(plan: QuadtreePlan): void {
    const nextL0 = new Set<string>();
    for (const t of plan.l0) nextL0.add(tileKey(t.tx, t.tz));
    const nextLod = new Map<string, LodSectionCoord>();
    for (const sec of [...plan.l1, ...plan.l2, ...plan.l3]) {
      nextLod.set(lodKey(sec.level, sec.sx, sec.sz), sec);
    }

    for (const tk of [...this.readyL0]) {
      if (!nextL0.has(tk)) {
        this.handlers.onRemove(tileMeshKey(tk));
        this.readyL0.delete(tk);
      }
    }
    for (const sec of [...this.uploadedLod]) {
      if (!nextLod.has(sec)) {
        this.handlers.onRemove(`lod:${sec}`);
        this.uploadedLod.delete(sec);
      }
    }

    this.desiredL0 = nextL0;
    this.desiredLod = nextLod;

    this.l0Queue = plan.l0.filter((t) => {
      const tk = tileKey(t.tx, t.tz);
      return !this.readyL0.has(tk) && !this.l0InFlight.has(tk);
    });

    const q: Array<{ sec: LodSectionCoord; prefetchOnly: boolean }> = [];
    const seen = new Set<string>();
    for (const sec of [...plan.l1, ...plan.l2, ...plan.l3]) {
      const key = lodKey(sec.level, sec.sx, sec.sz);
      if (seen.has(key)) continue;
      seen.add(key);
      if (
        this.emptyLod.has(key) ||
        this.uploadedLod.has(key) ||
        this.lodInFlight.has(key) ||
        this.prefetchInFlight.has(key)
      ) {
        continue;
      }
      q.push({ sec, prefetchOnly: false });
    }
    for (const sec of plan.l1Prefetch) {
      const key = lodKey(sec.level, sec.sx, sec.sz);
      if (
        this.desiredLod.has(key) ||
        this.cachedLod.has(key) ||
        this.emptyLod.has(key) ||
        this.lodInFlight.has(key) ||
        this.prefetchInFlight.has(key) ||
        this.uploadedLod.has(key)
      ) {
        continue;
      }
      q.push({ sec, prefetchOnly: true });
    }
    this.lodQueue = q;
    this.pumpL0();
    this.pumpLod();
  }

  private pumpL0(): void {
    while (this.l0InFlight.size < MAX_IN_FLIGHT_L0 && this.l0Queue.length > 0) {
      const next = this.l0Queue.shift()!;
      const tk = tileKey(next.tx, next.tz);
      if (!this.desiredL0.has(tk) || this.readyL0.has(tk) || this.l0InFlight.has(tk)) continue;
      this.l0InFlight.add(tk);
      this.worker.postMessage({
        type: 'tile',
        key: next.key,
        epoch: this.epoch,
        dim: this.dim,
        tx: next.tx,
        tz: next.tz,
        minCx: next.minCx,
        maxCx: next.maxCx,
        minCz: next.minCz,
        maxCz: next.maxCz,
      });
    }
  }

  private pumpLod(): void {
    while (this.lodInFlight.size + this.prefetchInFlight.size < MAX_IN_FLIGHT_LOD && this.lodQueue.length > 0) {
      const item = this.lodQueue.shift()!;
      const sec = item.sec;
      const key = lodKey(sec.level, sec.sx, sec.sz);
      if (item.prefetchOnly) {
        if (
          this.cachedLod.has(key) ||
          this.emptyLod.has(key) ||
          this.lodInFlight.has(key) ||
          this.prefetchInFlight.has(key) ||
          this.uploadedLod.has(key)
        ) {
          continue;
        }
        this.prefetchInFlight.add(key);
        this.worker.postMessage({
          type: 'lod_fetch',
          key: sec.key,
          epoch: this.epoch,
          dim: this.dim,
          level: sec.level,
          sx: sec.sx,
          sz: sec.sz,
          prefetchOnly: true,
        });
        continue;
      }
      if (
        this.emptyLod.has(key) ||
        this.uploadedLod.has(key) ||
        this.lodInFlight.has(key) ||
        this.prefetchInFlight.has(key)
      ) {
        continue;
      }
      this.lodInFlight.add(key);
      this.worker.postMessage({
        type: 'lod_fetch',
        key: sec.key,
        epoch: this.epoch,
        dim: this.dim,
        level: sec.level,
        sx: sec.sx,
        sz: sec.sz,
      });
    }
  }

  private remeshNeighbors(level: number, sx: number, sz: number): void {
    for (const [nx, nz] of [
      [sx - 1, sz],
      [sx + 1, sz],
      [sx, sz - 1],
      [sx, sz + 1],
    ] as const) {
      const key = lodKey(level, nx, nz);
      if (!this.desiredLod.has(key) || !this.uploadedLod.has(key) || this.remeshInFlight.has(key)) continue;
      this.remeshInFlight.add(key);
      this.worker.postMessage({
        type: 'lod_remesh',
        key: `lod:${key}`,
        epoch: this.epoch,
        dim: this.dim,
        level,
        sx: nx,
        sz: nz,
      });
    }
  }

  onMessage(msg: WorkerResponse): void {
    if (msg.epoch !== this.epoch) return;
    switch (msg.type) {
      case 'tile_mesh': {
        const tk = tileKey(msg.tx, msg.tz);
        this.l0InFlight.delete(tk);
        if (this.desiredL0.has(tk)) {
          if (msg.indices.length === 0) {
            if (this.readyL0.has(tk)) this.handlers.onRemove(tileMeshKey(tk));
            this.readyL0.add(tk);
          } else {
            this.handlers.onMesh(msg.key, payloadOf(msg));
            this.readyL0.add(tk);
          }
        }
        this.pumpL0();
        return;
      }
      case 'tile_error': {
        this.l0InFlight.delete(tileKey(msg.tx, msg.tz));
        console.warn('[L0]', msg.key, msg.message);
        this.pumpL0();
        return;
      }
      case 'lod_prefetched': {
        const key = lodKey(msg.level, msg.sx, msg.sz);
        this.prefetchInFlight.delete(key);
        if (msg.empty) {
          this.emptyLod.add(key);
          this.cachedLod.delete(key);
        } else {
          this.cachedLod.add(key);
          this.emptyLod.delete(key);
          this.remeshNeighbors(msg.level, msg.sx, msg.sz);
        }
        const desired = this.desiredLod.get(key);
        if (desired && !this.uploadedLod.has(key) && !this.lodInFlight.has(key)) {
          this.lodQueue.unshift({ sec: desired, prefetchOnly: false });
        }
        this.pumpLod();
        return;
      }
      case 'lod_mesh': {
        const level = msg.level;
        const key = lodKey(level, msg.sx, msg.sz);
        const wasRemesh = this.remeshInFlight.delete(key);
        this.lodInFlight.delete(key);
        this.prefetchInFlight.delete(key);
        if (msg.empty) {
          this.emptyLod.add(key);
          this.cachedLod.delete(key);
          if (this.uploadedLod.has(key)) {
            this.handlers.onRemove(msg.key);
            this.uploadedLod.delete(key);
          }
        } else {
          this.cachedLod.add(key);
          this.emptyLod.delete(key);
          if (this.desiredLod.has(key)) {
            this.handlers.onMesh(msg.key, payloadOf(msg));
            this.uploadedLod.add(key);
          } else if (this.uploadedLod.has(key)) {
            this.handlers.onRemove(msg.key);
            this.uploadedLod.delete(key);
          }
          if (!wasRemesh) this.remeshNeighbors(level, msg.sx, msg.sz);
        }
        this.pumpLod();
        return;
      }
      case 'lod_error': {
        const key = lodKey(msg.level, msg.sx, msg.sz);
        this.lodInFlight.delete(key);
        this.prefetchInFlight.delete(key);
        this.remeshInFlight.delete(key);
        this.cachedLod.delete(key);
        console.warn('[LOD]', msg.key, msg.message);
        this.pumpLod();
        return;
      }
    }
  }
}
