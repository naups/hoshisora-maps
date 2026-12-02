import type { BrowserLiveEvent, BrowserPlayer, ConnectionMode } from './types';
import { normalizeDimSlug } from './types';

const WS_OPCODE_SNAPSHOT = 0x01;
const WS_CONNECT_TIMEOUT_MS = 2500;
const INTERP_DURATION_MS = 1000;
const decoder = new TextDecoder();

const WIRE_DIMS = ['overworld', 'the_nether', 'the_end'] as const;

function formatUuid(bytes: Uint8Array, offset: number): string {
  let hex = '';
  for (let i = 0; i < 16; i++) {
    hex += bytes[offset + i]!.toString(16).padStart(2, '0');
  }
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

export function decodeLiveBinary(buf: ArrayBuffer): BrowserLiveEvent {
  if (buf.byteLength < 19) throw new Error('Live binary frame too short');
  const bytes = new Uint8Array(buf);
  const view = new DataView(buf);
  const opcode = bytes[0]!;
  if (opcode !== WS_OPCODE_SNAPSHOT) throw new Error(`Unknown live opcode: ${opcode}`);

  const tick = Number(view.getBigUint64(1, true));
  const markers_revision = Number(view.getBigUint64(9, true));
  const count = view.getUint16(17, true);
  const players: BrowserPlayer[] = [];

  let pos = 19;
  for (let i = 0; i < count; i++) {
    if (pos + 35 > bytes.length) throw new Error('Truncated live player entry');
    const uuid = formatUuid(bytes, pos);
    const dim = WIRE_DIMS[bytes[pos + 16]!] ?? 'overworld';
    const x = view.getFloat32(pos + 17, true);
    const y = view.getFloat32(pos + 21, true);
    const z = view.getFloat32(pos + 25, true);
    const yawQ = view.getInt16(pos + 29, true);
    const pitchQ = view.getInt16(pos + 31, true);
    pos += 33;

    const nlen = bytes[pos++]!;
    if (pos + nlen + 1 > bytes.length) throw new Error('Truncated player name');
    const name = decoder.decode(bytes.subarray(pos, pos + nlen));
    pos += nlen;

    const hlen = bytes[pos++]!;
    if (pos + hlen > bytes.length) throw new Error('Truncated skin hash');
    const skin_hash = hlen > 0 ? decoder.decode(bytes.subarray(pos, pos + hlen)) : null;
    pos += hlen;

    players.push({
      uuid,
      name,
      dimension: dim,
      x,
      y,
      z,
      yaw: (yawQ / 32767) * 360,
      pitch: (pitchQ / 32767) * 90,
      skin_hash,
    });
  }

  return { tick, markers_revision, players };
}

interface TrackedPlayer {
  prev: BrowserPlayer;
  target: BrowserPlayer;
  updatedAt: number;
}

function lerpAngle(a: number, b: number, t: number): number {
  const diff = ((((b - a) % 360) + 540) % 360) - 180;
  return a + diff * t;
}

export class LiveClient {
  private ws: WebSocket | null = null;
  private sse: EventSource | null = null;
  private wsTimer: number | null = null;
  private reconnectTimer: number | null = null;
  private closed = false;
  private tracked = new Map<string, TrackedPlayer>();
  private avatars = new Map<string, HTMLImageElement | 'failed'>();
  private lastMarkersRevision = -1;
  private mode: ConnectionMode = 'offline';

  constructor(
    private readonly base: string,
    private readonly callbacks: {
      onStatus: (mode: ConnectionMode) => void;
      onUpdate: (players: BrowserPlayer[]) => void;
      onMarkersRevision?: (rev: number) => void;
    },
  ) {}

  start(): void {
    this.closed = false;
    this.connectWs();
  }

  destroy(): void {
    this.closed = true;
    this.clearTimers();
    this.ws?.close(1000);
    this.sse?.close();
    this.ws = null;
    this.sse = null;
  }

  getAvatar(skinHash: string | null): HTMLImageElement | null {
    if (!skinHash) return null;
    const cached = this.avatars.get(skinHash);
    if (cached === 'failed') return null;
    if (cached) return cached.complete && cached.naturalWidth > 0 ? cached : null;

    const img = new Image();
    img.decoding = 'async';
    img.src = `${this.base}/api/v1/avatar/${encodeURIComponent(skinHash)}.webp`;
    img.onerror = () => this.avatars.set(skinHash, 'failed');
    this.avatars.set(skinHash, img);
    return null;
  }

  getInterpolatedPlayers(now = performance.now()): BrowserPlayer[] {
    const out: BrowserPlayer[] = [];
    for (const entry of this.tracked.values()) {
      const t = Math.min(1, Math.max(0, (now - entry.updatedAt) / INTERP_DURATION_MS));
      const { prev, target } = entry;
      if (prev.dimension !== target.dimension) {
        out.push(target);
        continue;
      }
      out.push({
        ...target,
        x: prev.x + (target.x - prev.x) * t,
        y: prev.y + (target.y - prev.y) * t,
        z: prev.z + (target.z - prev.z) * t,
        yaw: lerpAngle(prev.yaw, target.yaw, t),
        pitch: prev.pitch + (target.pitch - prev.pitch) * t,
      });
    }
    return out;
  }

  private setStatus(mode: ConnectionMode): void {
    if (this.mode === mode) return;
    this.mode = mode;
    this.callbacks.onStatus(mode);
  }

  private clearTimers(): void {
    if (this.wsTimer !== null) {
      clearTimeout(this.wsTimer);
      this.wsTimer = null;
    }
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private connectWs(): void {
    if (this.closed) return;
    this.clearTimers();
    this.sse?.close();
    this.sse = null;

    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${proto}//${location.host}${this.base}/api/v1/live/ws`;
    let opened = false;

    try {
      const ws = new WebSocket(url);
      ws.binaryType = 'arraybuffer';
      this.ws = ws;

      this.wsTimer = window.setTimeout(() => {
        if (!opened && !this.closed) {
          ws.close();
          this.fallbackSse();
        }
      }, WS_CONNECT_TIMEOUT_MS);

      ws.onopen = () => {
        opened = true;
        this.clearTimers();
        this.setStatus('ws');
      };

      ws.onmessage = (ev) => {
        if (ev.data instanceof ArrayBuffer) {
          this.ingest(decodeLiveBinary(ev.data));
        } else if (typeof ev.data === 'string') {
          this.ingest(JSON.parse(ev.data) as BrowserLiveEvent);
        }
      };

      ws.onclose = (ev) => {
        if (this.closed || this.ws !== ws) return;
        this.clearTimers();
        if (!opened || (!ev.wasClean && ev.code !== 1000)) {
          this.fallbackSse();
        } else {
          this.setStatus('offline');
          this.reconnectTimer = window.setTimeout(() => this.connectWs(), 3000);
        }
      };
    } catch {
      this.fallbackSse();
    }
  }

  private fallbackSse(): void {
    if (this.closed || this.sse) return;
    this.clearTimers();
    this.ws = null;

    const es = new EventSource(`${this.base}/api/v1/live/sse`);
    this.sse = es;

    es.onopen = () => this.setStatus('sse');
    es.onmessage = (ev) => {
      this.setStatus('sse');
      try {
        this.ingest(JSON.parse(ev.data) as BrowserLiveEvent);
      } catch {
        // Ignore malformed SSE keepalive/comments
      }
    };
    es.onerror = () => {
      if (this.closed) return;
      this.setStatus('offline');
    };
  }

  private ingest(ev: BrowserLiveEvent): void {
    const now = performance.now();
    const current = new Set<string>();
    const normalized: BrowserPlayer[] = [];

    for (const raw of ev.players) {
      const p: BrowserPlayer = { ...raw, dimension: normalizeDimSlug(raw.dimension) };
      current.add(p.uuid);
      normalized.push(p);

      const prevTracked = this.tracked.get(p.uuid);
      if (prevTracked) {
        const t = Math.min(1, (now - prevTracked.updatedAt) / INTERP_DURATION_MS);
        const snap: BrowserPlayer = {
          ...prevTracked.target,
          x: prevTracked.prev.x + (prevTracked.target.x - prevTracked.prev.x) * t,
          y: prevTracked.prev.y + (prevTracked.target.y - prevTracked.prev.y) * t,
          z: prevTracked.prev.z + (prevTracked.target.z - prevTracked.prev.z) * t,
          yaw: lerpAngle(prevTracked.prev.yaw, prevTracked.target.yaw, t),
        };
        this.tracked.set(p.uuid, { prev: snap, target: p, updatedAt: now });
      } else {
        this.tracked.set(p.uuid, { prev: p, target: p, updatedAt: now });
      }
    }

    for (const uuid of this.tracked.keys()) {
      if (!current.has(uuid)) this.tracked.delete(uuid);
    }

    if (this.lastMarkersRevision !== -1 && ev.markers_revision !== this.lastMarkersRevision) {
      this.callbacks.onMarkersRevision?.(ev.markers_revision);
    }
    this.lastMarkersRevision = ev.markers_revision;
    this.callbacks.onUpdate(normalized);
  }
}
