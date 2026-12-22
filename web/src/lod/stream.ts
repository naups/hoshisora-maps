import type { LodSectionCoord, QuadtreePlan, TileCoord } from './plan';

import type { MeshPayload } from '../render/packing';

export type { MeshPayload } from '../render/packing';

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
      neighborMask?: number;
      prefetchOnly?: boolean;
    }
  | { type: 'lod_remesh'; key: string; epoch: number; dim: string; level: number; sx: number; sz: number; neighborMask?: number };

export type WorkerResponse =
  | ({ type: 'tile_mesh'; key: string; epoch: number; tx: number; tz: number } & MeshPayload)
  | { type: 'tile_error'; key: string; epoch: number; tx: number; tz: number; message: string }
  | ({ type: 'lod_mesh'; key: string; epoch: number; level: number; sx: number; sz: number; empty: boolean; neighborMask?: number } & MeshPayload)
  | { type: 'lod_prefetched'; key: string; epoch: number; level: number; sx: number; sz: number; empty: boolean }
  | { type: 'lod_error'; key: string; epoch: number; level: number; sx: number; sz: number; message: string };

export interface StreamHandlers {
  onMesh(key: string, mesh: MeshPayload): void;
  onRemove(key: string, immediate?: boolean): void;
}

export interface WorkerLike {
  postMessage(msg: WorkerRequest): void;
}

const MAX_IN_FLIGHT_L0 = 4;
const MAX_IN_FLIGHT_LOD = 6;
const MAX_LOD_METADATA = 384;
const MAX_REQUEST_RETRIES = 3;

const tileKey = (tx: number, tz: number): string => `${tx},${tz}`;
const tileMeshKey = (tk: string): string => {
  const i = tk.indexOf(',');
  return `l0:${tk.slice(0, i)}:${tk.slice(i + 1)}`;
};
const lodKey = (level: number, sx: number, sz: number): string => `${level}:${sx}:${sz}`;
const l1ForTile = (tk: string): string => {
  const i = tk.indexOf(',');
  return lodKey(1, Number(tk.slice(0, i)), Number(tk.slice(i + 1)));
};
const tileForL1 = (key: string): string => {
  const [, sx, sz] = key.split(':');
  return tileKey(Number(sx), Number(sz));
};

export class LodStream {
  private epoch = 0;
  private dim = '';
  private desiredL0 = new Set<string>();
  private desiredLod = new Map<string, LodSectionCoord>();
  private fallbackLod = new Set<string>();
  private readyL0 = new Set<string>();
  private emptyTiles = new Set<string>();
  private uploadedLod = new Set<string>();
  private retainedL0 = new Set<string>();
  private retainedLod = new Set<string>();
  private removingL0 = new Set<string>();
  private removingLod = new Set<string>();
  private cachedLod = new Set<string>();
  private emptyLod = new Set<string>();
  private l0InFlight = new Set<string>();
  private lodInFlight = new Set<string>();
  private prefetchInFlight = new Set<string>();
  private remeshInFlight = new Set<string>();
  private pendingMeshMasks = new Map<string, number>();
  private installedLodMasks = new Map<string, number>();
  private resetting = false;
  private planning = false;
  private l0Retries = new Map<string, number>();
  private lodRetries = new Map<string, number>();
  private l0Coords = new Map<string, TileCoord>();
  private lodCoords = new Map<string, LodSectionCoord>();
  private lodEnabled = false;
  private l0Queue: TileCoord[] = [];
  private lodQueue: Array<{ sec: LodSectionCoord; prefetchOnly: boolean }> = [];
  private rememberLod(set: Set<string>, key: string): void {
    this.cachedLod.delete(key);
    this.emptyLod.delete(key);
    set.add(key);
    while (this.cachedLod.size + this.emptyLod.size > MAX_LOD_METADATA) {
      const evict = this.cachedLod.values().next().value ?? this.emptyLod.values().next().value;
      if (evict === undefined) break;
      this.cachedLod.delete(evict);
      this.emptyLod.delete(evict);
    }
  }

  constructor(
    private worker: WorkerLike,
    private handlers: StreamHandlers,
  ) {}

  get currentEpoch(): number {
    return this.epoch;
  }

  setDimension(dim: string): void {
    if (dim === this.dim) return;
    if (this.dim) this.clear(true);
    this.dim = dim;
  }

  bumpEpoch(): void {
    const prev = this.epoch;
    this.epoch++;
    this.worker.postMessage({ type: 'abort_epoch', epoch: prev });
  }

  private resetState(clearCache: boolean): void {
    this.desiredL0.clear();
    this.desiredLod.clear();
    this.fallbackLod.clear();
    this.readyL0.clear();
    this.emptyTiles.clear();
    this.uploadedLod.clear();
    this.retainedL0.clear();
    this.retainedLod.clear();
    this.removingL0.clear();
    this.removingLod.clear();
    this.l0InFlight.clear();
    this.lodInFlight.clear();
    this.prefetchInFlight.clear();
    this.remeshInFlight.clear();
    this.pendingMeshMasks.clear();
    this.installedLodMasks.clear();
    this.l0Retries.clear();
    this.lodRetries.clear();
    this.l0Coords.clear();
    this.lodCoords.clear();
    this.lodEnabled = false;
    this.l0Queue = [];
    this.lodQueue = [];
    if (clearCache) {
      this.cachedLod.clear();
      this.emptyLod.clear();
    }
  }

  clear(clearWorkerCache: boolean): void {
    this.bumpEpoch();
    this.resetting = true;
    for (const tk of this.readyL0) this.retireL0(tk);
    for (const sec of this.uploadedLod) this.retireLod(sec);
    this.resetState(clearWorkerCache);
    this.resetting = false;
    if (clearWorkerCache) this.worker.postMessage({ type: 'clear_lod' });
  }

  private retireL0(tk: string, immediate = false): void {
    this.retainedL0.delete(tk);
    if (this.readyL0.has(tk) && (!this.removingL0.has(tk) || immediate)) {
      this.removingL0.add(tk);
      this.handlers.onRemove(tileMeshKey(tk), immediate);
    }
  }

  private retireLod(key: string, immediate = false): void {
    this.retainedLod.delete(key);
    if (this.uploadedLod.has(key) && (!this.removingLod.has(key) || immediate)) {
      const wasActive = !this.removingLod.has(key);
      this.removingLod.add(key);
      // A queued removal supersedes a pending add even if re-entry cancels the removal.
      this.pendingMeshMasks.delete(key);
      if (!this.resetting && !this.planning && wasActive && key.startsWith('1:')) {
        const [, sx, sz] = key.split(':').map(Number);
        this.remeshNeighbors(1, sx!, sz!);
      }
      this.handlers.onRemove(`lod:${key}`, immediate);
    }
  }

  markRemoved(key: string): void {
    if (key.startsWith('l0:')) {
      const [, tx, tz] = key.split(':');
      const tk = tileKey(Number(tx), Number(tz));
      this.readyL0.delete(tk);
      this.removingL0.delete(tk);
    } else if (key.startsWith('lod:')) {
      const section = key.slice(4);
      this.uploadedLod.delete(section);
      this.removingLod.delete(section);
      this.pendingMeshMasks.delete(section);
      this.installedLodMasks.delete(section);
      this.pumpL0();
    }
  }

  private wantsLod(key: string): boolean {
    return this.desiredLod.has(key) || this.fallbackLod.has(key);
  }

  private activeLod(key: string): boolean {
    return this.uploadedLod.has(key) && !this.removingLod.has(key);
  }

  private neighborMask(level: number, sx: number, sz: number): number {
    if (level !== 1) return 0;
    let mask = 0;
    for (const [bit, nx, nz] of [
      [1, sx - 1, sz], [2, sx + 1, sz], [4, sx, sz - 1], [8, sx, sz + 1],
    ] as const) {
      const peer = lodKey(level, nx, nz);
      const peerL0 = tileKey(nx, nz);
      if (this.activeLod(peer) && !this.desiredL0.has(peerL0) && !this.readyL0.has(peerL0)) mask |= bit;
    }
    return mask;
  }

  private handoffReady(tk: string): boolean {
    const [, sx, sz] = l1ForTile(tk).split(':').map(Number);
    for (const [key, bit] of [
      [lodKey(1, sx! - 1, sz!), 2], [lodKey(1, sx! + 1, sz!), 1],
      [lodKey(1, sx!, sz! - 1), 8], [lodKey(1, sx!, sz! + 1), 4],
    ] as const) {
      if (!this.activeLod(key) && !this.retainedLod.has(key)) continue;
      const installed = this.installedLodMasks.get(key);
      if (installed !== undefined && (installed & bit) !== 0) return false;
    }
    return true;
  }

  isMeshCurrent(key: string): boolean {
    if (!key.startsWith('lod:1:')) return true;
    const section = key.slice(4);
    const [, sx, sz] = section.split(':');
    return this.pendingMeshMasks.get(section) === this.neighborMask(1, Number(sx), Number(sz));
  }

  private requestRemesh(key: string, sec: LodSectionCoord): void {
    if (!this.wantsLod(key) && !this.activeLod(key)) return;
    const neighborMask = this.neighborMask(sec.level, sec.sx, sec.sz);
    if (sec.level === 1 && (this.installedLodMasks.get(key) === neighborMask || this.pendingMeshMasks.get(key) === neighborMask)) return;
    if (this.remeshInFlight.has(key)) return;
    this.remeshInFlight.add(key);
    this.worker.postMessage({
      type: 'lod_remesh', key: `lod:${key}`, epoch: this.epoch, dim: this.dim,
      level: sec.level, sx: sec.sx, sz: sec.sz, neighborMask,
    });
  }

  isMeshNeeded(key: string): boolean {
    if (key.startsWith('l0:')) {
      const [, tx, tz] = key.split(':');
      const tk = tileKey(Number(tx), Number(tz));
      return !this.emptyTiles.has(tk) && (this.desiredL0.has(tk) || this.retainedL0.has(tk));
    }
    if (key.startsWith('lod:')) {
      const section = key.slice(4);
      return !this.emptyLod.has(section) && (this.wantsLod(section) || this.retainedLod.has(section));
    }
    return false;
  }

  setPlan(plan: QuadtreePlan): void {
    this.planning = true;
    const nextL0 = new Set<string>();
    for (const t of plan.l0) nextL0.add(tileKey(t.tx, t.tz));
    const nextLod = new Map<string, LodSectionCoord>();
    for (const sec of [...plan.l1, ...plan.l2, ...plan.l3]) nextLod.set(lodKey(sec.level, sec.sx, sec.sz), sec);
    const nextPrefetch = new Set(plan.l1Prefetch.map((sec) => lodKey(sec.level, sec.sx, sec.sz)));
    const previousLodCoords = this.lodCoords;
    this.desiredL0 = nextL0;
    this.desiredLod = nextLod;
    this.lodEnabled = nextLod.size > 0 || nextPrefetch.size > 0;

    for (const key of [...this.fallbackLod]) {
      const sec = previousLodCoords.get(key);
      const tk = sec?.level === 1 ? tileKey(sec.sx, sec.sz) : '';
      const needed = nextLod.has(key) || (this.lodEnabled && !!tk && nextL0.has(tk) && (this.l0Retries.get(tk) ?? 0) >= MAX_REQUEST_RETRIES);
      if (!needed || this.emptyLod.has(key)) this.fallbackLod.delete(key);
    }
    for (const tk of [...this.readyL0]) {
      if (nextL0.has(tk)) {
        this.retainedL0.delete(tk);
        this.removingL0.delete(tk);
        continue;
      }
      const replacement = l1ForTile(tk);
      const replacementInstalled = this.uploadedLod.has(replacement) && !this.retainedLod.has(replacement);
      const exhausted = (this.l0Retries.get(tk) ?? 0) >= MAX_REQUEST_RETRIES;
      if (!replacementInstalled && !this.emptyTiles.has(tk) && !this.emptyLod.has(replacement) && (nextLod.has(replacement) || nextPrefetch.has(replacement) || this.fallbackLod.has(replacement) || (exhausted && this.lodEnabled))) {
        this.retainedL0.add(tk);
        this.removingL0.delete(tk);
        continue;
      }
      this.retireL0(tk);
      this.emptyTiles.delete(tk);
    }
    for (const sec of [...this.uploadedLod]) {
      const isL1 = sec.startsWith('1:');
      const tk = isL1 ? tileForL1(sec) : '';
      if (nextLod.has(sec)) {
        if (isL1 && nextL0.has(tk) && this.readyL0.has(tk) && !this.retainedL0.has(tk)) this.retireLod(sec, true);
        else {
          this.retainedLod.delete(sec);
          this.removingLod.delete(sec);
        }
        continue;
      }
      const replacementInstalled = isL1 && this.readyL0.has(tk) && !this.retainedL0.has(tk);
      if (isL1 && !replacementInstalled && !this.emptyTiles.has(tk) && this.lodEnabled && (nextPrefetch.has(sec) || nextL0.has(tk) || this.fallbackLod.has(sec))) {
        this.retainedLod.add(sec);
        this.removingLod.delete(sec);
        continue;
      }
      this.retireLod(sec);
    }
    for (const tk of [...this.retainedL0]) if (!this.readyL0.has(tk)) this.retainedL0.delete(tk);
    for (const sec of [...this.retainedLod]) if (!this.uploadedLod.has(sec)) this.retainedLod.delete(sec);
    for (const tk of [...this.emptyTiles]) if (!nextL0.has(tk)) this.emptyTiles.delete(tk);

    this.l0Coords = new Map(plan.l0.map((t) => [tileKey(t.tx, t.tz), t]));
    this.lodCoords = new Map([...plan.l1, ...plan.l2, ...plan.l3, ...plan.l1Prefetch].map((sec) => [lodKey(sec.level, sec.sx, sec.sz), sec]));
    for (const key of this.fallbackLod) {
      const sec = previousLodCoords.get(key);
      if (sec && !this.lodCoords.has(key)) this.lodCoords.set(key, sec);
    }
    for (const key of this.l0Retries.keys()) if (!nextL0.has(key)) this.l0Retries.delete(key);
    const activeLod = new Set([...nextLod.keys(), ...nextPrefetch, ...this.fallbackLod]);
    for (const key of this.lodRetries.keys()) if (!activeLod.has(key)) this.lodRetries.delete(key);

    const addFallback = (tk: string, tx: number, tz: number): void => {
      const key = l1ForTile(tk);
      if (this.uploadedLod.has(key) || this.emptyLod.has(key)) return;
      this.fallbackLod.add(key);
      const sec = this.lodCoords.get(key) ?? { key: `lod:${key}`, level: 1 as const, sx: tx, sz: tz };
      this.lodCoords.set(key, sec);
    };
    for (const tk of nextL0) {
      if ((this.l0Retries.get(tk) ?? 0) >= MAX_REQUEST_RETRIES && this.lodEnabled) {
        const tx = Number(tk.slice(0, tk.indexOf(',')));
        const tz = Number(tk.slice(tk.indexOf(',') + 1));
        addFallback(tk, tx, tz);
      }
    }

    this.l0Queue = plan.l0.filter((t) => {
      const tk = tileKey(t.tx, t.tz);
      return !this.readyL0.has(tk) && !this.emptyTiles.has(tk) && !this.retainedL0.has(tk) && !this.l0InFlight.has(tk) && (this.l0Retries.get(tk) ?? 0) < MAX_REQUEST_RETRIES;
    });

    const q: Array<{ sec: LodSectionCoord; prefetchOnly: boolean }> = [];
    const seen = new Set<string>();
    const addActual = (sec: LodSectionCoord): void => {
      const key = lodKey(sec.level, sec.sx, sec.sz);
      if (seen.has(key)) return;
      seen.add(key);
      if (
        this.emptyLod.has(key) ||
        this.uploadedLod.has(key) ||
        this.lodInFlight.has(key) ||
        this.prefetchInFlight.has(key) ||
        (this.lodRetries.get(key) ?? 0) >= MAX_REQUEST_RETRIES
      ) return;
      q.push({ sec, prefetchOnly: false });
    };
    for (const key of this.fallbackLod) {
      const sec = this.lodCoords.get(key);
      if (sec) addActual(sec);
    }
    // Keep distance priority across bands, separating adjacent L1 requests within each band.
    const band = MAX_IN_FLIGHT_LOD * 4;
    const parity = (s: LodSectionCoord): number => (s.sx + s.sz) & 1;
    for (const sec of plan.l1.slice(0, MAX_IN_FLIGHT_LOD)) addActual(sec);
    for (let i = MAX_IN_FLIGHT_LOD; i < plan.l1.length; i += band) {
      const group = plan.l1.slice(i, i + band);
      for (const sec of group.sort((a, b) => parity(a) - parity(b))) addActual(sec);
    }
    for (const sec of plan.l2) addActual(sec);
    for (const sec of plan.l3) addActual(sec);
    for (const sec of plan.l1Prefetch) {
      const key = lodKey(sec.level, sec.sx, sec.sz);
      if (
        this.desiredLod.has(key) ||
        this.fallbackLod.has(key) ||
        this.cachedLod.has(key) ||
        this.emptyLod.has(key) ||
        this.lodInFlight.has(key) ||
        this.prefetchInFlight.has(key) ||
        this.uploadedLod.has(key) ||
        seen.has(key)
      ) continue;
      seen.add(key);
      q.push({ sec, prefetchOnly: true });
    }
    this.lodQueue = q;
    this.planning = false;
    this.reconcileL1();
    this.pumpL0();
    this.pumpLod();
  }

  private pumpL0(): void {
    let scanned = this.l0Queue.length;
    while (this.l0InFlight.size < MAX_IN_FLIGHT_L0 && this.l0Queue.length > 0 && scanned-- > 0) {
      const next = this.l0Queue.shift()!;
      const tk = tileKey(next.tx, next.tz);
      if (!this.desiredL0.has(tk) || this.readyL0.has(tk) || this.emptyTiles.has(tk) || this.retainedL0.has(tk) || this.l0InFlight.has(tk)) continue;
      if (!this.handoffReady(tk)) {
        this.l0Queue.push(next);
        continue;
      }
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
      if (item.prefetchOnly && this.wantsLod(key)) item.prefetchOnly = false;
      if (item.prefetchOnly) {
        if (
          this.cachedLod.has(key) ||
          this.emptyLod.has(key) ||
          this.lodInFlight.has(key) ||
          this.prefetchInFlight.has(key) ||
          this.uploadedLod.has(key)
        ) continue;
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
        this.prefetchInFlight.has(key) ||
        (this.lodRetries.get(key) ?? 0) >= MAX_REQUEST_RETRIES
      ) continue;
      this.lodInFlight.add(key);
      this.worker.postMessage({
        type: 'lod_fetch',
        key: sec.key,
        epoch: this.epoch,
        dim: this.dim,
        level: sec.level,
        sx: sec.sx,
        sz: sec.sz,
        ...(sec.level === 1 ? { neighborMask: this.neighborMask(sec.level, sec.sx, sec.sz) } : {}),
      });
    }
  }

  private reconcileL1(): void {
    for (const key of this.uploadedLod) {
      if (!key.startsWith('1:') || this.removingLod.has(key)) continue;
      const sec = this.lodCoords.get(key);
      if (sec) this.requestRemesh(key, sec);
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
      const sec = this.lodCoords.get(key);
      if (!sec || !this.activeLod(key)) continue;
      this.requestRemesh(key, sec);
    }
  }

  public markInstalled(key: string): void {
    if (key.startsWith('l0:')) {
      const [, tx, tz] = key.split(':');
      const tk = tileKey(Number(tx), Number(tz));
      this.l0InFlight.delete(tk);
      if (this.desiredL0.has(tk)) {
        this.readyL0.add(tk);
        this.removingL0.delete(tk);
        this.emptyTiles.delete(tk);
        this.retainedL0.delete(tk);
        const lod = l1ForTile(tk);
        this.fallbackLod.delete(lod);
        this.retireLod(lod, true);
      }
      this.pumpL0();
      return;
    }
    if (key.startsWith('lod:')) {
      const section = key.slice(4);
      this.lodInFlight.delete(section);
      this.remeshInFlight.delete(section);
      const installedMask = this.pendingMeshMasks.get(section);
      this.pendingMeshMasks.delete(section);
      if (this.wantsLod(section) || this.retainedLod.has(section) || this.uploadedLod.has(section)) {
        const wasUploaded = this.uploadedLod.has(section);
        this.uploadedLod.add(section);
        if (installedMask !== undefined) this.installedLodMasks.set(section, installedMask);
        this.removingLod.delete(section);
        if (this.wantsLod(section)) this.fallbackLod.delete(section);
        if (section.startsWith('1:')) {
          const tk = tileForL1(section);
          if (!this.desiredL0.has(tk)) {
            this.retireL0(tk, true);
            this.emptyTiles.delete(tk);
          }
          // readyL0 excludes this peer until the old tile has actually retired.
          if (!wasUploaded && this.wantsLod(section)) {
            const [, sx, sz] = section.split(':').map(Number);
            this.remeshNeighbors(1, sx!, sz!);
          }
        }
      }
      this.pumpL0();
      this.pumpLod();
    }
  }

  reconcileMesh(key: string): void {
    if (!key.startsWith('lod:')) return;
    const section = key.slice(4);
    const sec = this.lodCoords.get(section);
    if (sec && (this.wantsLod(section) || this.uploadedLod.has(section))) {
      this.pendingMeshMasks.delete(section);
      this.requestRemesh(section, sec);
    }
  }

  discardMesh(key: string): void {
    if (key.startsWith('l0:')) {
      const [, tx, tz] = key.split(':');
      this.l0InFlight.delete(tileKey(Number(tx), Number(tz)));
    } else if (key.startsWith('lod:')) {
      const [, level, sx, sz] = key.split(':');
      const section = lodKey(Number(level), Number(sx), Number(sz));
      this.lodInFlight.delete(section);
      this.remeshInFlight.delete(section);
      this.pendingMeshMasks.delete(section);
      if (this.wantsLod(section)) {
        const sec = this.lodCoords.get(section);
        if (sec && this.uploadedLod.has(section)) this.requestRemesh(section, sec);
      }
    }
    this.pumpL0();
    this.pumpLod();
  }

  onMessage(msg: WorkerResponse): void {
    if (msg.epoch !== this.epoch) return;
    switch (msg.type) {
      case 'tile_mesh': {
        const tk = tileKey(msg.tx, msg.tz);
        this.l0Retries.delete(tk);
        if (this.desiredL0.has(tk)) {
          const lod = l1ForTile(tk);
          this.fallbackLod.delete(lod);
          if (msg.indices.length === 0) {
            this.l0InFlight.delete(tk);
            this.retireL0(tk);
            this.emptyTiles.add(tk);
            if (this.retainedLod.has(lod)) this.retireLod(lod);
          } else {
            this.emptyTiles.delete(tk);
            if (!this.handoffReady(tk)) {
              this.l0InFlight.delete(tk);
              const tile = this.l0Coords.get(tk);
              if (tile) this.l0Queue.unshift(tile);
              this.pumpL0();
              return;
            }
            this.handlers.onMesh(msg.key, msg);
          }
        } else {
          this.l0InFlight.delete(tk);
          this.pumpL0();
        }
        if (msg.indices.length === 0) this.pumpL0();
        return;
      }
      case 'tile_error': {
        const tk = tileKey(msg.tx, msg.tz);
        this.l0InFlight.delete(tk);
        const retries = (this.l0Retries.get(tk) ?? 0) + 1;
        this.l0Retries.set(tk, retries);
        if (retries < MAX_REQUEST_RETRIES) {
          const tile = this.l0Coords.get(tk);
          if (tile) this.l0Queue.unshift(tile);
        } else if (this.desiredL0.has(tk) && this.lodEnabled) {
          const key = l1ForTile(tk);
          if (!this.uploadedLod.has(key) && !this.emptyLod.has(key)) {
            this.fallbackLod.add(key);
            const sec = this.lodCoords.get(key) ?? { key: `lod:${key}`, level: 1 as const, sx: msg.tx, sz: msg.tz };
            this.lodCoords.set(key, sec);
            if (!this.lodInFlight.has(key) && !this.prefetchInFlight.has(key)) {
              this.lodQueue.unshift({ sec, prefetchOnly: false });
              this.pumpLod();
            }
          }
        }
        console.warn('[L0]', msg.key, msg.message);
        this.pumpL0();
        return;
      }
      case 'lod_prefetched': {
        const key = lodKey(msg.level, msg.sx, msg.sz);
        if (this.lodInFlight.has(key)) return;
        this.prefetchInFlight.delete(key);
        this.lodRetries.delete(key);
        const sec = this.desiredLod.get(key) ?? (this.fallbackLod.has(key) ? this.lodCoords.get(key) : undefined);
        if (sec && this.wantsLod(key)) {
          if (!this.uploadedLod.has(key) && !this.lodInFlight.has(key)) {
            this.lodQueue.unshift({ sec, prefetchOnly: false });
          }
        } else if (msg.empty) {
          this.rememberLod(this.emptyLod, key);
        } else {
          this.rememberLod(this.cachedLod, key);
        }
        this.pumpLod();
        return;
      }
      case 'lod_mesh': {
        const level = msg.level;
        const key = lodKey(level, msg.sx, msg.sz);
        const wanted = this.wantsLod(key);
        const wasRemesh = this.remeshInFlight.delete(key);
        this.prefetchInFlight.delete(key);
        this.lodRetries.delete(key);
        if (msg.empty) {
          this.lodInFlight.delete(key);
          this.rememberLod(this.emptyLod, key);
          this.fallbackLod.delete(key);
          this.retireLod(key);
          if (level === 1 && !this.desiredL0.has(tileKey(msg.sx, msg.sz))) {
            const tk = tileKey(msg.sx, msg.sz);
            this.retireL0(tk, true);
            this.emptyTiles.delete(tk);
          }
        } else {
          this.rememberLod(this.cachedLod, key);
          const responseMask = msg.neighborMask;
          const safeMask = level === 1 ? this.neighborMask(level, msg.sx, msg.sz) : 0;
          if (level === 1 && responseMask !== undefined && responseMask !== safeMask) {
            this.lodInFlight.delete(key);
            const sec = this.lodCoords.get(key) ?? { key: `lod:${key}`, level: 1 as const, sx: msg.sx, sz: msg.sz };
            if (wanted || this.retainedLod.has(key) || this.activeLod(key)) this.requestRemesh(key, sec);
            this.pumpLod();
            return;
          }
          if (wanted || this.retainedLod.has(key)) {
            if (level === 1) this.pendingMeshMasks.set(key, responseMask ?? safeMask);
            this.handlers.onMesh(msg.key, msg);
          } else {
            this.lodInFlight.delete(key);
            this.retireLod(key);
          }
          if (!wasRemesh && level !== 1) this.remeshNeighbors(level, msg.sx, msg.sz);
        }
        if (msg.empty) this.pumpL0();
        if (msg.empty || !wanted) this.pumpLod();
        return;
      }
      case 'lod_error': {
        const key = lodKey(msg.level, msg.sx, msg.sz);
        this.lodInFlight.delete(key);
        this.prefetchInFlight.delete(key);
        this.remeshInFlight.delete(key);
        const retries = (this.lodRetries.get(key) ?? 0) + 1;
        this.lodRetries.set(key, retries);
        if (retries < MAX_REQUEST_RETRIES) {
          const sec = this.lodCoords.get(key);
          if (sec && this.uploadedLod.has(key)) {
            this.requestRemesh(key, sec);
          } else if (sec) {
            this.lodQueue.unshift({ sec, prefetchOnly: false });
          }
        }
        console.warn('[LOD]', msg.key, msg.message);
        this.pumpLod();
        return;
      }
    }
  }
}
