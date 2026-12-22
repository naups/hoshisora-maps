import { describe, expect, test } from 'bun:test';
import { LodStream, type MeshPayload, type WorkerRequest, type WorkerResponse } from '../src/lod/stream';
import { planQuadtreeView, type LodSectionCoord, type QuadtreePlan, type TileCoord } from '../src/lod/plan';
import { FrameAdmission } from '../src/render/frame';

const plan = (l0: QuadtreePlan['l0'], l1Prefetch: QuadtreePlan['l1Prefetch'] = []): QuadtreePlan => ({
  l0,
  l1: [],
  l2: [],
  l3: [],
  l1Prefetch,
  chunkBounds: { minX: 0, maxX: 0, minZ: 0, maxZ: 0 },
  anchor: [0, 0],
  bounds: { l0: { minX: 0, maxX: 0, minZ: 0, maxZ: 0 }, l1: null, l2: null, l3: null },
});

const tile = (tx: number, tz = 0): TileCoord => ({
  key: `l0:${tx}:${tz}`, tx, tz, minCx: tx * 4, maxCx: tx * 4 + 3, minCz: tz * 4, maxCz: tz * 4 + 3,
});
const section = (sx: number, sz = 0): LodSectionCoord => ({ key: `lod:1:${sx}:${sz}`, level: 1, sx, sz });
const coveragePlan = (l0: TileCoord[] = [], l1: LodSectionCoord[] = [], prefetch = l1): QuadtreePlan => ({
  ...plan(l0, prefetch), l1,
});
const payload = (empty = false): MeshPayload => ({
  positions: new Float32Array(), uvs: new Uint16Array(), rects: new Uint16Array(), tints: new Uint8Array(),
  flags: new Float32Array(), indices: empty ? new Uint32Array() : new Uint32Array([0, 1, 2]),
  opaqueIndexCount: empty ? 0 : 3, cutoutIndexCount: 0, bounds: new Float32Array([0, 0, 0, 1, 1, 1]),
});
const tileMessage = (stream: LodStream, t: TileCoord, empty = false): WorkerResponse => ({
  type: 'tile_mesh', key: t.key, epoch: stream.currentEpoch, tx: t.tx, tz: t.tz, ...payload(empty),
});
const lodMessage = (stream: LodStream, s: LodSectionCoord, empty = false, neighborMask?: number): WorkerResponse => ({
  type: 'lod_mesh', key: s.key, epoch: stream.currentEpoch, level: 1, sx: s.sx, sz: s.sz, empty, ...(neighborMask === undefined ? {} : { neighborMask }), ...payload(empty),
});
const requests = <T extends WorkerRequest['type']>(posted: WorkerRequest[], type: T) => posted.filter(
  (msg): msg is Extract<WorkerRequest, { type: T }> => msg.type === type,
);
function harness() {
  const posted: WorkerRequest[] = [];
  const events: string[] = [];
  const stream = new LodStream({ postMessage: (msg) => posted.push(msg) }, {
    onMesh: (key) => events.push(`+${key}`),
    onRemove: (key) => events.push(`-${key}`),
  });
  stream.setDimension('overworld');
  return { posted, events, stream };
}

describe('LodStream', () => {
  test('bounds metadata and stops retrying a failed tile after three attempts', () => {
    const posted: WorkerRequest[] = [];
    const stream = new LodStream({ postMessage: (msg) => posted.push(msg) }, { onMesh: () => {}, onRemove: () => {} });
    stream.setDimension('overworld');
    stream.setPlan(plan([{ key: 'tile', tx: 0, tz: 0, minCx: 0, maxCx: 1, minCz: 0, maxCz: 1 }]));
    const tile = () => posted.filter((msg): msg is Extract<WorkerRequest, { type: 'tile' }> => msg.type === 'tile').at(-1)!;
    for (let attempt = 0; attempt < 3; attempt++) {
      const msg = tile();
      stream.onMessage({ type: 'tile_error', key: msg.key, epoch: stream.currentEpoch, tx: 0, tz: 0, message: 'retryable' });
    }
    expect(posted.filter((msg) => msg.type === 'tile')).toHaveLength(3);

    const sections = Array.from({ length: 400 }, (_, i) => ({ key: `lod:${i}`, level: 1 as const, sx: i, sz: 0 }));
    stream.setPlan(plan([], sections));
    for (let i = 0; i < sections.length; i++) {
      const msg = posted.findLast((entry): entry is Extract<WorkerRequest, { type: 'lod_fetch' }> => entry.type === 'lod_fetch' && entry.sx === i)!;
      stream.onMessage({ type: 'lod_prefetched', key: msg.key, epoch: stream.currentEpoch, level: 1, sx: i, sz: 0, empty: false });
    }
    const state = stream as unknown as { cachedLod: Set<string>; emptyLod: Set<string> };
    expect(state.cachedLod.size + state.emptyLod.size).toBeLessThanOrEqual(384);
  });

  test('ignores completion from an aborted dimension epoch', () => {
    const posted: WorkerRequest[] = [];
    const added: string[] = [];
    const stream = new LodStream({ postMessage: (msg) => posted.push(msg) }, { onMesh: (key) => added.push(key), onRemove: () => {} });
    stream.setDimension('overworld');
    stream.setPlan(plan([{ key: 'tile', tx: 0, tz: 0, minCx: 0, maxCx: 1, minCz: 0, maxCz: 1 }]));
    const old = posted.find((msg): msg is Extract<WorkerRequest, { type: 'tile' }> => msg.type === 'tile')!;
    stream.setDimension('the_nether');
    stream.onMessage({
      type: 'tile_mesh', key: old.key, epoch: old.epoch, tx: 0, tz: 0,
      positions: new Float32Array(), uvs: new Uint16Array(), rects: new Uint16Array(), tints: new Uint8Array(),
      flags: new Float32Array(), indices: new Uint32Array([0, 1, 2]), opaqueIndexCount: 3, cutoutIndexCount: 0,
      bounds: new Float32Array([0, 0, 0, 1, 1, 1]),
    });
    expect(added).toEqual([]);
  });

  test('prunes stale queued tiles and releases stale in-flight work before installing the new plan', () => {
    const posted: WorkerRequest[] = [];
    const added: string[] = [];
    let stream!: LodStream;
    stream = new LodStream({ postMessage: (msg) => posted.push(msg) }, {
      onMesh: (key) => {
        added.push(key);
        stream.markInstalled(key);
      },
      onRemove: () => {},
    });
    stream.setDimension('overworld');
    const oldPlan = Array.from({ length: 6 }, (_, tx) => ({ key: `old-${tx}`, tx, tz: 0, minCx: tx, maxCx: tx, minCz: 0, maxCz: 1 }));
    stream.setPlan(plan(oldPlan));
    const old = posted.filter((msg): msg is Extract<WorkerRequest, { type: 'tile' }> => msg.type === 'tile');
    stream.setPlan(plan([{ key: 'new', tx: 10, tz: 0, minCx: 10, maxCx: 10, minCz: 0, maxCz: 1 }]));
    for (const msg of old) {
      stream.onMessage({
        type: 'tile_mesh', key: msg.key, epoch: msg.epoch, tx: msg.tx, tz: msg.tz,
        positions: new Float32Array(), uvs: new Uint16Array(), rects: new Uint16Array(), tints: new Uint8Array(),
        flags: new Float32Array(), indices: new Uint32Array([0, 1, 2]), opaqueIndexCount: 3, cutoutIndexCount: 0,
        bounds: new Float32Array([0, 0, 0, 1, 1, 1]),
      });
    }
    const tileKeys = posted.filter((msg): msg is Extract<WorkerRequest, { type: 'tile' }> => msg.type === 'tile').map((msg) => msg.key);
    expect(tileKeys).toEqual([...old.map((msg) => msg.key), 'new']);
    expect(added).toEqual([]);
    stream.onMessage({
      type: 'tile_mesh', key: 'l0:10:0', epoch: stream.currentEpoch, tx: 10, tz: 0,
      positions: new Float32Array(), uvs: new Uint16Array(), rects: new Uint16Array(), tints: new Uint8Array(),
      flags: new Float32Array(), indices: new Uint32Array([0, 1, 2]), opaqueIndexCount: 3, cutoutIndexCount: 0,
      bounds: new Float32Array([0, 0, 0, 1, 1, 1]),
    });
    expect(added).toEqual(['l0:10:0']);
    expect((stream as unknown as { l0InFlight: Set<string> }).l0InFlight.size).toBe(0);
  });

  test('holds L0 until delayed L1 installation, then retires it', () => {
    const { events, stream } = harness();
    const t = tile(-2);
    const s = section(-2);
    stream.setPlan(coveragePlan([t]));
    stream.onMessage(tileMessage(stream, t));
    stream.markInstalled(t.key);
    events.length = 0;

    stream.setPlan(coveragePlan([], [s]));
    expect(events).toEqual([]);
    stream.onMessage(lodMessage(stream, s));
    expect(events).toEqual([`+${s.key}`]);
    stream.markInstalled(s.key);
    expect(events).toEqual([`+${s.key}`, `-${t.key}`]);
  });

  test('holds L1 until delayed L0 installation for both signed directions', () => {
    for (const tx of [-3, 4]) {
      const { events, stream } = harness();
      const t = tile(tx);
      const s = section(tx);
      stream.setPlan(coveragePlan([], [s]));
      stream.onMessage(lodMessage(stream, s));
      stream.markInstalled(s.key);
      events.length = 0;

      stream.setPlan(coveragePlan([t], [], [s]));
      expect(events).toEqual([]);
      stream.onMessage(tileMessage(stream, t));
      expect(events).toEqual([`+${t.key}`]);
      stream.markInstalled(t.key);
      expect(events).toEqual([`+${t.key}`, `-${s.key}`]);
    }
  });

  test('requests real L1 after retry exhaustion despite an in-flight empty prefetch', () => {
    const { posted, stream } = harness();
    const t = tile(2);
    const s = section(2);
    stream.setPlan(coveragePlan([t], [], [s]));
    const prefetch = requests(posted, 'lod_fetch').at(-1)!;
    expect(prefetch.prefetchOnly).toBe(true);
    for (let attempt = 0; attempt < 3; attempt++) {
      const request = requests(posted, 'tile').at(-1)!;
      stream.onMessage({ type: 'tile_error', key: request.key, epoch: stream.currentEpoch, tx: t.tx, tz: t.tz, message: 'retryable' });
    }
    expect(requests(posted, 'lod_fetch')).toHaveLength(1);
    stream.onMessage({ type: 'lod_prefetched', key: prefetch.key, epoch: stream.currentEpoch, level: 1, sx: s.sx, sz: s.sz, empty: true });
    const actual = requests(posted, 'lod_fetch').at(-1)!;
    expect(actual.prefetchOnly).toBeUndefined();
    expect(requests(posted, 'lod_fetch')).toHaveLength(2);
  });

  test('keeps valid installed L1 when L0 retries are exhausted', () => {
    const { posted, events, stream } = harness();
    const t = tile(3);
    const s = section(3);
    stream.setPlan(coveragePlan([], [s]));
    stream.onMessage(lodMessage(stream, s));
    stream.markInstalled(s.key);
    events.length = 0;

    stream.setPlan(coveragePlan([t], [], [s]));
    for (let attempt = 0; attempt < 3; attempt++) {
      const request = requests(posted, 'tile').at(-1)!;
      stream.onMessage({ type: 'tile_error', key: request.key, epoch: stream.currentEpoch, tx: t.tx, tz: t.tz, message: 'retryable' });
    }
    expect(events).toEqual([]);
    expect(requests(posted, 'lod_fetch')).toHaveLength(1);
  });

  test('authoritative empty retires old coverage and empty L0 is not stale-ready', () => {
    const { events, stream } = harness();
    const t = tile(-1);
    const s = section(-1);
    stream.setPlan(coveragePlan([t]));
    stream.onMessage(tileMessage(stream, t));
    stream.markInstalled(t.key);
    events.length = 0;
    stream.setPlan(coveragePlan([], [s]));
    expect(events).toEqual([]);
    stream.onMessage(lodMessage(stream, s, true));
    expect(events).toEqual([`-${t.key}`]);

    const emptyTile = tile(8);
    stream.setPlan(coveragePlan([emptyTile]));
    stream.onMessage(tileMessage(stream, emptyTile, true));
    expect((stream as unknown as { readyL0: Set<string> }).readyL0.has('8,0')).toBe(false);
  });

  test('LOD off and reset retire coverage and ignore stale callbacks', () => {
    const { events, stream } = harness();
    const t = tile(0);
    const s = section(0);
    stream.setPlan(coveragePlan([], [s]));
    stream.onMessage(lodMessage(stream, s));
    stream.markInstalled(s.key);
    events.length = 0;
    stream.setPlan(coveragePlan([t], [], []));
    expect(events).toEqual([`-${s.key}`]);

    stream.setPlan(coveragePlan([t]));
    const stale = tileMessage(stream, t);
    stream.onMessage(stale);
    stream.markInstalled(t.key);
    events.length = 0;
    stream.clear(true);
    expect(events).toEqual([`-${t.key}`]);
    stream.onMessage(stale);
    expect(events).toEqual([`-${t.key}`]);
  });

  const handoffHarness = () => {
    const posted: WorkerRequest[] = [];
    const visible = new Set<string>();
    const masks = new Map<string, number>();
    let stream!: LodStream;
    const makeAdmission = () => new FrameAdmission<MeshPayload>({
      clock: () => 0,
      wake: () => {},
      apply: (op) => {
        if (op.kind === 'add') {
          if (!stream.isMeshCurrent(op.key)) {
            stream.reconcileMesh(op.key);
            return;
          }
          visible.add(op.key);
          if ('neighborMask' in op.value && typeof op.value.neighborMask === 'number') masks.set(op.key, op.value.neighborMask);
          stream.markInstalled(op.key);
        } else {
          visible.delete(op.key);
          masks.delete(op.key);
          stream.markRemoved(op.key);
        }
      },
      onDiscard: (op) => {
        if (op.kind === 'add') stream.discardMesh(op.key);
      },
    });
    const l0Admission = makeAdmission();
    const lodAdmission = makeAdmission();
    const admission = (key: string): FrameAdmission<MeshPayload> => key.startsWith('l0:') ? l0Admission : lodAdmission;
    const sync = (next: QuadtreePlan): void => {
      stream.setPlan(next);
      l0Admission.retainNeeded((key) => stream.isMeshNeeded(key));
      lodAdmission.retainNeeded((key) => stream.isMeshNeeded(key));
    };
    stream = new LodStream({ postMessage: (msg) => posted.push(msg) }, {
      onMesh: (key, mesh) => {
        if (!stream.isMeshCurrent(key)) {
          stream.reconcileMesh(key);
          return;
        }
        admission(key).enqueueAdd(key, mesh);
      },
      onRemove: (key, immediate = false) => {
        const value = admission(key);
        if (immediate) value.removeNow(key);
        else value.enqueueRemove(key);
      },
    });
    stream.setDimension('overworld');
    const flush = (): void => {
      l0Admission.flush();
      lodAdmission.flush();
    };
    const settle = (from = 0): number => {
      for (let i = from; i < posted.length; i++) {
        const request = posted[i]!;
        if (request.type === 'tile') {
          stream.onMessage(tileMessage(stream, tile(request.tx, request.tz)));
        } else if (request.type === 'lod_fetch') {
          if (request.prefetchOnly) {
            stream.onMessage({ type: 'lod_prefetched', key: request.key, epoch: request.epoch, level: request.level, sx: request.sx, sz: request.sz, empty: false });
          } else {
            stream.onMessage({ ...lodMessage(stream, section(request.sx, request.sz), false, request.neighborMask), key: request.key });
          }
        } else if (request.type === 'lod_remesh') {
          stream.onMessage({ ...lodMessage(stream, section(request.sx, request.sz), false, request.neighborMask), key: request.key });
        }
        flush();
      }
      return posted.length;
    };
    return { flush, posted, settle, stream, sync, visible, masks };
  };

  test('discards a stale add before either frame queue flushes', () => {
    const { flush, posted, stream, sync, visible } = handoffHarness();
    const a = planQuadtreeView(4 * -1, 0, 1, 'off', 1, [-1, 0]);
    const b = planQuadtreeView(4, 0, 1, 'off', 1, [1, 0]);
    sync(a);
    const request = posted.find((msg): msg is Extract<WorkerRequest, { type: 'tile' }> => msg.type === 'tile' && msg.tx === -1)!;
    stream.onMessage(tileMessage(stream, tile(request.tx, request.tz)));
    sync(b);
    flush();
    expect(visible).toEqual(new Set());
    expect(stream.isMeshNeeded('l0:-1:0')).toBe(false);
  });

  test('installs L1 and retires its L0 counterpart before the next draw', () => {
    const { flush, posted, stream, sync, visible } = handoffHarness();
    const a = planQuadtreeView(-4, 0, 1, 'off', 1, [-1, 0]);
    const c = planQuadtreeView(0, 0, 1, 'near', 1, [0, 0]);
    sync(a);
    const tRequest = posted.find((msg): msg is Extract<WorkerRequest, { type: 'tile' }> => msg.type === 'tile' && msg.tx === -1)!;
    stream.onMessage(tileMessage(stream, tile(tRequest.tx, tRequest.tz)));
    flush();
    sync(c);
    const s = section(-1);
    stream.onMessage(lodMessage(stream, s));
    flush();
    expect(visible).toEqual(new Set([s.key]));
    expect(stream.isMeshNeeded('l0:-1:0')).toBe(false);
  });

  test('re-entry cancels pending removals for both L0 and L1', () => {
    const { flush, posted, stream, sync, visible } = handoffHarness();
    const a = planQuadtreeView(-4, 0, 1, 'off', 1, [-1, 0]);
    const b = planQuadtreeView(4, 0, 1, 'off', 1, [1, 0]);
    const c = planQuadtreeView(0, 0, 1, 'near', 1, [0, 0]);
    sync(a);
    const tRequest = posted.find((msg): msg is Extract<WorkerRequest, { type: 'tile' }> => msg.type === 'tile' && msg.tx === -1)!;
    stream.onMessage(tileMessage(stream, tile(tRequest.tx, tRequest.tz)));
    flush();
    sync(b);
    sync(a);
    flush();
    expect(visible).toEqual(new Set([tRequest.key]));

    sync(c);
    const s = section(-1);
    stream.onMessage(lodMessage(stream, s));
    flush();
    sync(a);
    sync(c);
    flush();
    expect(visible).toEqual(new Set([s.key]));
  });

  test('toggle away retires queued replacement and keeps the new L0 visible', () => {
    const { flush, posted, settle, stream, sync, visible } = handoffHarness();
    const near = planQuadtreeView(0, 0, 1, 'near', 1, [0, 0]);
    const off = planQuadtreeView(20, 20, 1, 'off', 1, [5, 5]);
    sync(near);
    const cursor = settle();
    sync(off);
    expect(requests(posted.slice(cursor), 'lod_remesh')).toHaveLength(0);
    const request = posted.findLast((msg): msg is Extract<WorkerRequest, { type: 'tile' }> => msg.type === 'tile' && msg.tx === 5 && msg.tz === 5)!;
    stream.onMessage(tileMessage(stream, tile(request.tx, request.tz)));
    flush();
    expect(visible.has(request.key)).toBe(true);
    expect(visible.has('lod:1:5:5')).toBe(false);
  });

  test('retry exhaustion on setPlan requests the actual L1 fallback', () => {
    const { flush, posted, settle, stream, sync, visible } = handoffHarness();
    const off = planQuadtreeView(-4, 0, 1, 'off', 1, [-1, 0]);
    const near = planQuadtreeView(-4, 0, 1, 'near', 1, [-1, 0]);
    sync(off);
    const first = posted.find((msg): msg is Extract<WorkerRequest, { type: 'tile' }> => msg.type === 'tile')!;
    for (let i = 0; i < 3; i++) {
      stream.onMessage({ type: 'tile_error', key: first.key, epoch: first.epoch, tx: first.tx, tz: first.tz, message: 'retry' });
    }
    sync(near);
    const fallback = posted.find((msg): msg is Extract<WorkerRequest, { type: 'lod_fetch' }> => msg.type === 'lod_fetch' && msg.sx === -1 && msg.sz === 0 && !msg.prefetchOnly)!;
    expect(fallback).toBeDefined();
    stream.onMessage({ ...lodMessage(stream, section(-1)), key: fallback.key });
    flush();
    expect(visible.has('lod:1:-1:0')).toBe(true);
  });

  test('empty L0 blocks retained stale L1 after radius expansion', () => {
    const { flush, posted, stream, sync, visible } = handoffHarness();
    const near = planQuadtreeView(0, 0, 1, 'near', 1, [0, 0]);
    const empty = planQuadtreeView(-4, 0, 1, 'near', 1, [-1, 0]);
    const expanded = planQuadtreeView(-4, 0, 2, 'near', 1, [-1, 0]);
    sync(near);
    const sectionRequest = posted.find((msg): msg is Extract<WorkerRequest, { type: 'lod_fetch' }> => msg.type === 'lod_fetch' && msg.sx === -1 && msg.sz === 0 && !msg.prefetchOnly)!;
    stream.onMessage(lodMessage(stream, section(-1)));
    flush();
    sync(empty);
    const tileRequest = posted.findLast((msg): msg is Extract<WorkerRequest, { type: 'tile' }> => msg.type === 'tile' && msg.tx === -1 && msg.tz === 0)!;
    stream.onMessage(tileMessage(stream, tile(-1), true));
    sync(expanded);
    flush();
    expect(visible.has(sectionRequest.key)).toBe(false);
  });
  test('authoritative empty L1 does not retain a later L0 fallback', () => {
    const { flush, posted, stream, sync, visible } = handoffHarness();
    const a = planQuadtreeView(-4, 0, 1, 'off', 1, [-1, 0]);
    const c = planQuadtreeView(0, 0, 1, 'near', 1, [0, 0]);
    sync(c);
    const s = section(-1);
    stream.onMessage(lodMessage(stream, s, true));
    flush();
    sync(a);
    const tRequest = posted.find((msg): msg is Extract<WorkerRequest, { type: 'tile' }> => msg.type === 'tile' && msg.tx === -1)!;
    stream.onMessage(tileMessage(stream, tile(tRequest.tx, tRequest.tz)));
    flush();
    sync(c);
    flush();
    expect(visible).toEqual(new Set());
  });

  test('a queued L1 mesh keeps its own mask when a newer remesh is in flight', () => {
    const { sync, settle, posted, stream, flush, visible, masks } = handoffHarness();
    const a = section(0), b = section(1), c = section(2);
    sync(coveragePlan([], [b]));
    settle();
    sync(coveragePlan([], [a, b, c]));
    for (const peer of [a, c]) {
      const fetch = requests(posted, 'lod_fetch').find((r) => r.key === peer.key)!;
      stream.onMessage(lodMessage(stream, peer, false, fetch.neighborMask));
      flush();
    }
    const first = requests(posted, 'lod_remesh').find((r) => r.key === b.key)!;
    stream.onMessage(lodMessage(stream, b, false, first.neighborMask));
    const queued = requests(posted, 'lod_remesh').at(-1)!;
    expect(queued.neighborMask).toBe(3);
    stream.onMessage(lodMessage(stream, b, false, queued.neighborMask));
    sync(coveragePlan([tile(0)], [b, c], [a]));
    const replacement = requests(posted, 'lod_remesh').at(-1)!;
    expect(replacement.neighborMask).toBe(2);
    expect(requests(posted, 'tile').at(-1)?.key).toBe(tile(0).key);
    stream.onMessage(tileMessage(stream, tile(0)));
    flush();
    expect(visible.has(tile(0).key)).toBe(true);
    expect(masks.get(b.key)).toBe(0);
    stream.onMessage(lodMessage(stream, b, false, replacement.neighborMask));
    flush();
    expect(masks.get(b.key)).toBe(2);
  });

  test('re-entry reschedules a remesh replaced by removal before flush', () => {
    const { sync, settle, posted, stream, visible, masks } = handoffHarness();
    const a = section(0), b = section(1);
    sync(coveragePlan([], [a, b]));
    const cursor = settle();
    expect(masks.get(b.key)).toBe(1);
    const next = coveragePlan([tile(0)], [b], [a]);
    sync(next);
    const remesh = requests(posted.slice(cursor), 'lod_remesh').find((r) => r.key === b.key)!;
    stream.onMessage(lodMessage(stream, b, false, remesh.neighborMask));
    const restart = posted.length;
    sync(coveragePlan());
    sync(next);
    settle(restart);
    expect(visible).toEqual(new Set([tile(0).key, b.key]));
    expect(masks.get(b.key)).toBe(0);
  });

  test('a new L2 or L3 neighbor still invalidates the installed mesh', () => {
    for (const level of [2, 3] as const) {
      const { stream, posted } = harness();
      const peers = [0, 1].map((sx) => ({ ...section(sx), level, key: `lod:${level}:${sx}:0` }));
      stream.setPlan({ ...plan([]), [level === 2 ? 'l2' : 'l3']: peers });
      for (const peer of peers) {
        stream.onMessage({ type: 'lod_mesh', ...peer, epoch: stream.currentEpoch, empty: false, ...payload() });
        stream.markInstalled(peer.key);
      }
      expect(requests(posted, 'lod_remesh').map((r) => r.key)).toEqual([peers[0]!.key]);
    }
  });

  test('settles multi-tile handoff without missing desired coverage', () => {
    for (const radius of [2, 4, 8]) {
      const { flush, posted, settle, stream, sync, visible } = handoffHarness();
      const first = planQuadtreeView(-8, -4, radius, 'near', 1, [-2, -1]);
      const second = planQuadtreeView(-4, -4, radius, 'near', 1, [-1, -1]);
      sync(first);
      const next = settle();
      sync(second);
      settle(next);
      flush();
      const state = stream as unknown as { desiredL0: Set<string>; desiredLod: Map<string, unknown>; l0InFlight: Set<string>; lodInFlight: Set<string>; prefetchInFlight: Set<string>; remeshInFlight: Set<string>; l0Queue?: unknown[]; lodQueue?: unknown[] };
      expect(state.desiredL0.size).toBe(second.l0.length);
      expect(state.desiredLod.size).toBe(second.l1.length + second.l2.length + second.l3.length);
      expect(state.l0InFlight.size + state.lodInFlight.size + state.prefetchInFlight.size + state.remeshInFlight.size).toBe(0);
      expect(visible).toEqual(new Set([...second.l0, ...second.l1, ...second.l2, ...second.l3].map((t) => t.key)));
      expect(state.l0Queue?.length ?? 0).toBe(0);
      expect(state.lodQueue?.length ?? 0).toBe(0);
      expect(stream.currentEpoch).toBe(0);
    }
  });

  test('admits L0 after a late peer with the unified mask', () => {
    const { flush, posted, stream, sync, visible } = handoffHarness();
    const a = section(0);
    const b = section(1);
    sync(coveragePlan([], [a]));
    const aFetch = requests(posted, 'lod_fetch').findLast((msg) => msg.sx === 0 && !msg.prefetchOnly)!;
    stream.onMessage(lodMessage(stream, a, false, aFetch.neighborMask));
    flush();
    sync(coveragePlan([tile(0)], [b], [a]));
    const bFetch = requests(posted, 'lod_fetch').findLast((msg) => msg.sx === 1 && !msg.prefetchOnly)!;
    expect(bFetch.neighborMask).toBe(0);
    stream.onMessage(lodMessage(stream, b, false, bFetch.neighborMask));
    flush();
    expect(visible.has(b.key)).toBe(true);
    expect(requests(posted, 'lod_remesh').findLast((msg) => msg.sx === 1)).toBeUndefined();
    const l0 = requests(posted, 'tile').findLast((msg) => msg.tx === 0)!;
    stream.onMessage(tileMessage(stream, tile(l0.tx, l0.tz)));
    flush();
    expect(visible).toEqual(new Set(['l0:0:0', b.key]));
  });

  test('gates L0 handoff until the disappearing L1 peer is remeshed', () => {
    const { flush, posted, stream, sync, visible } = handoffHarness();
    const target = section(0);
    const neighbor = section(1);
    sync(coveragePlan([], [target]));
    const targetFetch = requests(posted, 'lod_fetch').findLast((msg) => msg.sx === 0 && !msg.prefetchOnly)!;
    stream.onMessage(lodMessage(stream, target, false, targetFetch.neighborMask));
    flush();
    sync(coveragePlan([], [target, neighbor]));
    const neighborFetch = requests(posted, 'lod_fetch').findLast((msg) => msg.sx === 1 && !msg.prefetchOnly)!;
    stream.onMessage(lodMessage(stream, neighbor, false, neighborFetch.neighborMask));
    flush();

    sync(coveragePlan([tile(0)], [neighbor]));
    expect(requests(posted, 'tile').findLast((msg) => msg.tx === 0)).toBeUndefined();
    const remesh = requests(posted, 'lod_remesh').findLast((msg) => msg.sx === 1)!;
    expect(remesh.neighborMask).toBe(0);
    stream.onMessage(lodMessage(stream, neighbor, false, remesh.neighborMask));
    flush();
    const l0 = requests(posted, 'tile').findLast((msg) => msg.tx === 0)!;
    stream.onMessage(tileMessage(stream, tile(l0.tx, l0.tz)));
    flush();
    expect(visible).toEqual(new Set(['l0:0:0', neighbor.key]));
  });

  test('cleans response and discarded-add mask metadata', () => {
    const { stream, sync } = handoffHarness();
    for (let i = 0; i < 800; i++) {
      const sec = section(i);
      sync(coveragePlan([], [sec]));
      stream.onMessage({ type: 'lod_mesh', key: sec.key, epoch: stream.currentEpoch, level: 1, sx: i, sz: 0, empty: true, ...payload(true) });
    }
    const state = stream as unknown as { pendingMeshMasks: Map<string, number>; installedLodMasks: Map<string, number> };
    expect(state.pendingMeshMasks.size).toBe(0);
    expect(state.installedLodMasks.size).toBe(0);
    const queued = Array.from({ length: 800 }, (_, i) => section(1000 + i));
    sync(coveragePlan([], queued));
    for (const sec of queued) stream.onMessage(lodMessage(stream, sec, false, 0));
    sync(coveragePlan());
    expect(state.pendingMeshMasks.size).toBe(0);
    expect(state.installedLodMasks.size).toBe(0);
  });

  test('sends installed-peer masks and remeshes only active L1 neighbors', () => {
    const { posted, stream } = harness();
    const left = section(0);
    const right = section(1);
    stream.setPlan(coveragePlan([], [left]));
    const leftFetch = requests(posted, 'lod_fetch').at(-1)!;
    expect(leftFetch.neighborMask).toBe(0);
    stream.onMessage(lodMessage(stream, left, false, 0));
    stream.markInstalled(left.key);
    stream.setPlan(coveragePlan([], [left, right]));
    const rightFetch = requests(posted, 'lod_fetch').findLast((msg) => msg.sx === 1 && !msg.prefetchOnly)!;
    expect(rightFetch.neighborMask).toBe(1);
    stream.onMessage(lodMessage(stream, right, false, 1));
    stream.markInstalled(right.key);
    const remesh = requests(posted, 'lod_remesh').findLast((msg) => msg.sx === 0 && msg.sz === 0)!;
    expect(remesh.neighborMask).toBe(2);
  });

  test('maps all signed neighbor directions in request order', () => {
    for (const [neighbor, bit] of [
      [section(-1, 4), 2], [section(1, 4), 1], [section(0, 3), 8], [section(0, 5), 4],
    ] as const) {
      const { posted, stream } = harness();
      const center = section(0, 4);
      stream.setPlan(coveragePlan([], [center]));
      stream.onMessage(lodMessage(stream, center, false, 0));
      stream.markInstalled(center.key);
      stream.setPlan(coveragePlan([], [center, neighbor]));
      const request = requests(posted, 'lod_fetch').findLast((msg) => msg.sx === neighbor.sx && msg.sz === neighbor.sz && !msg.prefetchOnly)!;
      expect(request.neighborMask).toBe(bit);
    }
  });
  test('prefetch has no culling mask and stale same-epoch geometry is not admitted', () => {
    const { events, posted, stream } = harness();
    const left = section(0);
    const right = section(1);
    stream.setPlan(coveragePlan([], [], [left]));
    const prefetch = requests(posted, 'lod_fetch').at(-1)!;
    expect(prefetch.prefetchOnly).toBe(true);
    expect(prefetch.neighborMask).toBeUndefined();
    stream.onMessage({ type: 'lod_prefetched', key: prefetch.key, epoch: stream.currentEpoch, level: 1, sx: 0, sz: 0, empty: false });
    stream.setPlan(coveragePlan([], [left, right]));
    expect(requests(posted, 'lod_fetch').findLast((msg) => msg.sx === 0 && !msg.prefetchOnly)!.neighborMask).toBe(0);
    stream.onMessage(lodMessage(stream, right, false, 0));
    stream.markInstalled(right.key);
    stream.onMessage(lodMessage(stream, left, false, 0));
    expect(events).toEqual([`+${right.key}`]);
    expect(requests(posted, 'lod_remesh').findLast((msg) => msg.sx === 0 && msg.sz === 0)!.neighborMask).toBe(2);
  });

  test('settles the radius-2 square with deterministic exact L1 masks', () => {
    const { flush, posted, settle, sync, visible, masks } = handoffHarness();
    let cursor = 0;
    const poses = [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]] as const;
    for (const [cx, cz] of poses) {
      const next = planQuadtreeView(cx, cz, 2, 'near', 1);
      expect(next.l1).toHaveLength(96);
      sync(next);
      cursor = settle(cursor);
      flush();
      expect(posted).toHaveLength(cursor);
      expect(visible).toEqual(new Set([...next.l0, ...next.l1].map((coord) => coord.key)));
      for (const sec of next.l1) {
        let expected = 0;
        for (const [bit, dx, dz] of [[1, -1, 0], [2, 1, 0], [4, 0, -1], [8, 0, 1]] as const) {
          if (visible.has(`lod:1:${sec.sx + dx}:${sec.sz + dz}`)
            && !visible.has(`l0:${sec.sx + dx}:${sec.sz + dz}`)) expected |= bit;
        }
        expect(masks.get(sec.key), sec.key).toBe(expected);
      }
    }
    // Before grouping, this FIFO walk needed 213 cold remeshes plus 48 handoffs.
    expect(requests(posted, 'lod_remesh').length).toBeLessThan(240);
  });
});
