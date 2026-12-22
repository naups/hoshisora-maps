import type { BrowserPlayer, LayerId, PublicMarker, RulerPoint, WorldBorderInfo } from './types';
import type { LiveClient } from './live';
import { normalizeDimSlug, sanitizeHexColor } from './types';

export const TILE_PX = 512;
const CACHE_LIMIT = 256;
const MAX_CONCURRENT = 6;
const FADE_MS = 160;

interface TileEntry {
  status: 'loading' | 'ready' | 'missing';
  bitmap: ImageBitmap | null;
  loadedAt: number;
}

export class LruTileCache {
  private map = new Map<string, TileEntry>();

  constructor(private readonly maxEntries = CACHE_LIMIT) {}

  get size(): number {
    return this.map.size;
  }

  get(key: string): TileEntry | undefined {
    const entry = this.map.get(key);
    if (!entry) return undefined;
    this.map.delete(key);
    this.map.set(key, entry);
    return entry;
  }

  set(key: string, entry: TileEntry): void {
    const existing = this.map.get(key);
    if (existing) {
      if (existing.bitmap && existing.bitmap !== entry.bitmap) existing.bitmap.close();
      this.map.delete(key);
    }
    this.map.set(key, entry);
    while (this.map.size > this.maxEntries) {
      const oldestKey = this.map.keys().next().value;
      if (oldestKey === undefined) break;
      const oldest = this.map.get(oldestKey);
      oldest?.bitmap?.close();
      this.map.delete(oldestKey);
    }
  }

  clear(): void {
    for (const entry of this.map.values()) entry.bitmap?.close();
    this.map.clear();
  }
}

export function blocksPerTile(z: number): number {
  return TILE_PX * 2 ** (-z);
}

export function snapDeviceRect(
  x0Css: number,
  y0Css: number,
  x1Css: number,
  y1Css: number,
  dpr: number,
): { x: number; y: number; w: number; h: number } {
  const x0 = Math.floor(x0Css * dpr);
  const y0 = Math.floor(y0Css * dpr);
  const x1 = Math.floor(x1Css * dpr);
  const y1 = Math.floor(y1Css * dpr);
  return { x: x0, y: y0, w: Math.max(1, x1 - x0), h: Math.max(1, y1 - y0) };
}

export class Map2D {
  private ctx: CanvasRenderingContext2D;
  private cache = new LruTileCache(CACHE_LIMIT);
  private pending = new Set<string>();
  private queue: Array<{ key: string; url: string; priority: number }> = [];
  private activeFetches = 0;

  private dim = 'overworld';
  private layer: LayerId = 0;
  private minZoom = -6;
  private maxZoom = 0;
  private camX = 0;
  private camZ = 0;
  private zoom = 0;
  private width = 1;
  private height = 1;
  private dpr = 1;

  private pointers = new Map<number, { x: number; y: number }>();
  private dragStart: { x: number; y: number; moved: boolean } | null = null;
  private pinchDist = 0;
  private rafId = 0;
  private dirty = true;
  private reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

  private markers: PublicMarker[] = [];
  private hiddenCategories = new Set<string>();
  private border: WorldBorderInfo | null = null;
  private rulerPoints: RulerPoint[] = [];
  private picked: { dim: string; x: number; z: number } | null = null;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly base: string,
    private readonly live: LiveClient,
    private readonly hooks: {
      onViewChange: (x: number, z: number, zoom: number) => void;
      onHoverCoord: (x: number, z: number) => void;
      onClickWorld: (x: number, z: number) => void;
      onContextMenu?: (x: number, z: number) => boolean | void;
      onUserInteract: () => void;
    },
  ) {
    const ctx = canvas.getContext('2d', { alpha: false });
    if (!ctx) throw new Error('2D canvas context unavailable');
    this.ctx = ctx;

    const ro = new ResizeObserver(() => this.resize());
    ro.observe(canvas);
    this.resize();
    this.bindInput();
    this.loop();
  }

  setLimits(minZoom: number, maxZoom: number, border: WorldBorderInfo | null): void {
    this.minZoom = minZoom;
    this.maxZoom = maxZoom;
    this.border = border;
    this.dirty = true;
  }

  setView(dim: string, x: number, z: number, zoom: number, layer: LayerId): void {
    const changedSource = this.dim !== dim || this.layer !== layer;
    this.dim = dim;
    this.camX = x;
    this.camZ = z;
    this.zoom = Math.max(this.minZoom, Math.min(this.maxZoom + 3, zoom));
    this.layer = layer;
    if (changedSource) this.queue.length = 0;
    this.dirty = true;
    this.hooks.onViewChange(this.camX, this.camZ, this.zoom);
  }

  setMarkers(markers: PublicMarker[]): void {
    this.markers = markers;
    this.dirty = true;
  }

  setHiddenCategories(hidden: ReadonlySet<string>): void {
    this.hiddenCategories = new Set(hidden);
    this.dirty = true;
  }

  setRuler(points: RulerPoint[]): void {
    this.rulerPoints = points;
    this.dirty = true;
  }

  setPickedLocation(loc: { dim: string; x: number; z: number } | null): void {
    this.picked = loc ? { dim: normalizeDimSlug(loc.dim), x: loc.x, z: loc.z } : null;
    this.dirty = true;
  }

  requestDraw(): void {
    this.dirty = true;
  }

  getState(): { dim: string; x: number; z: number; zoom: number; layer: LayerId } {
    return { dim: this.dim, x: this.camX, z: this.camZ, zoom: this.zoom, layer: this.layer };
  }

  private resize(): void {
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = Math.max(1, this.canvas.clientWidth);
    this.height = Math.max(1, this.canvas.clientHeight);
    this.canvas.width = Math.round(this.width * this.dpr);
    this.canvas.height = Math.round(this.height * this.dpr);
    this.dirty = true;
  }

  private screenToWorld(sx: number, sy: number): { x: number; z: number } {
    const scale = 2 ** this.zoom;
    return {
      x: this.camX + (sx - this.width / 2) / scale,
      z: this.camZ + (sy - this.height / 2) / scale,
    };
  }

  private worldToScreen(wx: number, wz: number): { x: number; y: number } {
    const scale = 2 ** this.zoom;
    return {
      x: this.width / 2 + (wx - this.camX) * scale,
      y: this.height / 2 + (wz - this.camZ) * scale,
    };
  }

  private zoomAt(delta: number, sx: number, sy: number): void {
    const before = this.screenToWorld(sx, sy);
    this.zoom = Math.max(this.minZoom, Math.min(this.maxZoom + 3, this.zoom + delta));
    const after = this.screenToWorld(sx, sy);
    this.camX += before.x - after.x;
    this.camZ += before.z - after.z;
    this.dirty = true;
    this.hooks.onViewChange(this.camX, this.camZ, this.zoom);
  }

  private bindInput(): void {
    const c = this.canvas;
    c.addEventListener('pointerdown', (e) => {
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      c.setPointerCapture(e.pointerId);
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (this.pointers.size === 1) {
        this.dragStart = { x: e.clientX, y: e.clientY, moved: false };
      } else if (this.pointers.size === 2) {
        if (this.dragStart) this.dragStart.moved = true;
        const pts = [...this.pointers.values()];
        this.pinchDist = Math.hypot(pts[0]!.x - pts[1]!.x, pts[0]!.y - pts[1]!.y);
      }
    });

    c.addEventListener('pointermove', (e) => {
      const rect = c.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const world = this.screenToWorld(sx, sy);
      this.hooks.onHoverCoord(world.x, world.z);

      const prev = this.pointers.get(e.pointerId);
      if (!prev) return;
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (this.pointers.size === 1) {
        if (this.dragStart && Math.hypot(e.clientX - this.dragStart.x, e.clientY - this.dragStart.y) > 4) {
          this.dragStart.moved = true;
          this.hooks.onUserInteract();
        }
        const scale = 2 ** this.zoom;
        this.camX -= dx / scale;
        this.camZ -= dy / scale;
        this.dirty = true;
        this.hooks.onViewChange(this.camX, this.camZ, this.zoom);
      } else if (this.pointers.size === 2) {
        this.hooks.onUserInteract();
        const pts = [...this.pointers.values()];
        const dist = Math.hypot(pts[0]!.x - pts[1]!.x, pts[0]!.y - pts[1]!.y);
        if (this.pinchDist > 0 && dist > 0) {
          const midX = (pts[0]!.x + pts[1]!.x) / 2 - rect.left;
          const midY = (pts[0]!.y + pts[1]!.y) / 2 - rect.top;
          this.zoomAt(Math.log2(dist / this.pinchDist), midX, midY);
        }
        this.pinchDist = dist;
      }
    });

    const release = (e: PointerEvent) => {
      if (this.pointers.size === 1 && this.dragStart && !this.dragStart.moved && e.type === 'pointerup') {
        const rect = c.getBoundingClientRect();
        const w = this.screenToWorld(e.clientX - rect.left, e.clientY - rect.top);
        this.hooks.onClickWorld(w.x, w.z);
      }
      this.pointers.delete(e.pointerId);
      if (this.pointers.size < 2) this.pinchDist = 0;
      if (this.pointers.size === 0) this.dragStart = null;
    };
    c.addEventListener('pointerup', release);
    c.addEventListener('pointercancel', release);
    c.addEventListener('contextmenu', (e) => {
      const rect = c.getBoundingClientRect();
      const w = this.screenToWorld(e.clientX - rect.left, e.clientY - rect.top);
      if (this.hooks.onContextMenu?.(w.x, w.z)) {
        e.preventDefault();
      }
    });

    c.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const rect = c.getBoundingClientRect();
        this.zoomAt(-e.deltaY * 0.0022, e.clientX - rect.left, e.clientY - rect.top);
      },
      { passive: false },
    );
  }

  private tileRevision = -1;

  private tileKey(z: number, tx: number, tz: number): string {
    return `${this.tileRevision}:${this.dim}:${this.layer}:${z}:${tx}:${tz}`;
  }

  private ensureTile(z: number, tx: number, tz: number, priority: number): TileEntry | undefined {
    const key = this.tileKey(z, tx, tz);
    const hit = this.cache.get(key);
    if (hit) return hit;

    if (!this.pending.has(key)) {
      this.pending.add(key);
      const url = `${this.base}/api/v1/tiles/${this.dim}/${this.layer}/${z}/${tx}/${tz}.webp?v=${this.tileRevision}`;
      this.queue.push({ key, url, priority });
    }
    return undefined;
  }

  private pumpQueue(): void {
    if (this.queue.length === 0 || this.activeFetches >= MAX_CONCURRENT) return;
    this.queue.sort((a, b) => a.priority - b.priority);
    while (this.activeFetches < MAX_CONCURRENT && this.queue.length > 0) {
      const job = this.queue.shift()!;
      this.activeFetches++;
      fetch(job.url)
        .then((res) => (res.ok ? res.blob() : null))
        .then((blob) => (blob ? createImageBitmap(blob) : null))
        .then((bitmap) => {
          this.cache.set(job.key, {
            status: bitmap ? 'ready' : 'missing',
            bitmap,
            loadedAt: performance.now(),
          });
          this.dirty = true;
        })
        .catch(() => {
          this.cache.set(job.key, { status: 'missing', bitmap: null, loadedAt: performance.now() });
        })
        .finally(() => {
          this.pending.delete(job.key);
          this.activeFetches--;
          this.pumpQueue();
        });
    }
  }

  private loop = (): void => {
    this.rafId = requestAnimationFrame(this.loop);
    if (this.canvas.hidden) return;
    // Retire both memory and CDN entries, even when the camera is stationary.
    const revision = Math.floor(Date.now() / 300_000);
    if (revision !== this.tileRevision) {
      this.tileRevision = revision;
      this.queue.length = 0;
      this.pending.clear();
      this.dirty = true;
    }
    const players = this.live.getInterpolatedPlayers();
    if (this.dirty || players.length > 0) {
      this.draw(players);
    }
  };

  private draw(players: ReturnType<LiveClient['getInterpolatedPlayers']>): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (dpr !== this.dpr) this.resize();

    const ctx = this.ctx;
    const now = performance.now();
    let animatingFade = false;

    // Snap tiles to exact physical device pixels so adjacent tiles share identical integer edges.
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = this.dim === 'the_nether' ? '#120709' : this.dim === 'the_end' ? '#0b0816' : '#070b14';
    ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);

    const scale = 2 ** this.zoom;
    ctx.imageSmoothingEnabled = scale < 1;

    const targetZ = Math.max(this.minZoom, Math.min(this.maxZoom, Math.ceil(this.zoom)));
    const bpt = blocksPerTile(targetZ);
    const tl = this.screenToWorld(0, 0);
    const br = this.screenToWorld(this.width, this.height);
    const minTx = Math.floor(tl.x / bpt);
    const maxTx = Math.floor(br.x / bpt);
    const minTz = Math.floor(tl.z / bpt);
    const maxTz = Math.floor(br.z / bpt);

    for (let tz = minTz; tz <= maxTz; tz++) {
      const sy0 = this.height / 2 + (tz * bpt - this.camZ) * scale;
      const sy1 = this.height / 2 + ((tz + 1) * bpt - this.camZ) * scale;
      for (let tx = minTx; tx <= maxTx; tx++) {
        const entry = this.ensureTile(targetZ, tx, tz, 0);
        const sx0 = this.width / 2 + (tx * bpt - this.camX) * scale;
        const sx1 = this.width / 2 + ((tx + 1) * bpt - this.camX) * scale;
        const rect = snapDeviceRect(sx0, sy0, sx1, sy1, this.dpr);

        let alpha = 1;
        if (entry?.status === 'ready' && entry.bitmap) {
          if (!this.reducedMotion) {
            const elapsed = now - entry.loadedAt;
            if (elapsed < FADE_MS) {
              alpha = elapsed / FADE_MS;
              animatingFade = true;
            }
          }
        } else {
          alpha = 0;
        }

        // Draw parent fallback while loading or fading in
        if (alpha < 1) {
          this.drawParentFallback(targetZ, tx, tz, rect.x, rect.y, rect.w, rect.h);
        }

        if (entry?.status === 'ready' && entry.bitmap) {
          ctx.globalAlpha = alpha;
          ctx.drawImage(entry.bitmap, rect.x, rect.y, rect.w, rect.h);
          ctx.globalAlpha = 1;
        }
      }
    }

    // Speculative 1-tile ring prefetch around viewport
    for (let tz = minTz - 1; tz <= maxTz + 1; tz++) {
      for (let tx = minTx - 1; tx <= maxTx + 1; tx++) {
        if (tx >= minTx && tx <= maxTx && tz >= minTz && tz <= maxTz) continue;
        this.ensureTile(targetZ, tx, tz, 10);
      }
    }
    if (targetZ > this.minZoom) {
      this.ensureTile(targetZ - 1, Math.floor(this.camX / blocksPerTile(targetZ - 1)), Math.floor(this.camZ / blocksPerTile(targetZ - 1)), 20);
    }
    this.pumpQueue();

    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.drawBorder(ctx);
    this.drawRuler(ctx);
    this.drawPickedPin(ctx);
    this.drawMarkers(ctx);
    this.drawPlayers(ctx, players);

    this.dirty = animatingFade;
  }

  private drawParentFallback(z: number, tx: number, tz: number, dx: number, dy: number, dw: number, dh: number): void {
    for (let pz = z - 1; pz >= this.minZoom; pz--) {
      const shift = z - pz;
      const ptx = Math.floor(tx / 2 ** shift);
      const ptz = Math.floor(tz / 2 ** shift);
      const parent = this.cache.get(this.tileKey(pz, ptx, ptz));
      if (parent?.status === 'ready' && parent.bitmap) {
        const sub = TILE_PX / 2 ** shift;
        const sx = (tx - ptx * 2 ** shift) * sub;
        const sy = (tz - ptz * 2 ** shift) * sub;
        this.ctx.drawImage(parent.bitmap, sx, sy, sub, sub, dx, dy, dw, dh);
        return;
      }
    }
  }

  private drawBorder(ctx: CanvasRenderingContext2D): void {
    if (!this.border || this.border.size <= 0) return;
    const half = this.border.size / 2;
    const tl = this.worldToScreen(this.border.center_x - half, this.border.center_z - half);
    const br = this.worldToScreen(this.border.center_x + half, this.border.center_z + half);
    ctx.strokeStyle = 'rgba(248, 113, 113, 0.55)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(tl.x, tl.y, br.x - tl.x, br.y - tl.y);
    ctx.setLineDash([]);
  }

  private drawRuler(ctx: CanvasRenderingContext2D): void {
    if (this.rulerPoints.length === 0) return;
    const screenPts = this.rulerPoints.map((p) => this.worldToScreen(p.x, p.z));

    ctx.save();
    ctx.beginPath();
    screenPts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    if (screenPts.length >= 3) {
      ctx.closePath();
      ctx.fillStyle = 'rgba(56, 189, 248, 0.16)';
      ctx.fill();
    }
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2.5;
    ctx.stroke();

    for (const p of screenPts) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, 5, 0, Math.PI * 2);
      ctx.fillStyle = '#e0f2fe';
      ctx.fill();
      ctx.strokeStyle = '#0284c7';
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (let i = 1; i < screenPts.length; i++) {
      const sa = screenPts[i - 1]!;
      const sb = screenPts[i]!;
      if (Math.hypot(sb.x - sa.x, sb.y - sa.y) < 28) continue;
      const a = this.rulerPoints[i - 1]!;
      const b = this.rulerPoints[i]!;
      const label = `${Math.hypot(b.x - a.x, b.z - a.z).toFixed(1)} b`;
      const mx = (sa.x + sb.x) / 2;
      const my = (sa.y + sb.y) / 2;
      const w = ctx.measureText(label).width + 10;
      ctx.fillStyle = 'rgba(13, 19, 33, 0.88)';
      ctx.beginPath();
      ctx.roundRect(mx - w / 2, my - 9, w, 18, 5);
      ctx.fill();
      ctx.fillStyle = '#bae6fd';
      ctx.fillText(label, mx, my);
    }
    ctx.restore();
  }

  private drawPickedPin(ctx: CanvasRenderingContext2D): void {
    if (!this.picked || this.picked.dim !== this.dim) return;
    const p = this.worldToScreen(this.picked.x, this.picked.z);
    if (p.x < -40 || p.y < -40 || p.x > this.width + 40 || p.y > this.height + 40) return;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(p.x, p.y);
    ctx.bezierCurveTo(p.x - 10, p.y - 12, p.x - 10, p.y - 24, p.x, p.y - 24);
    ctx.bezierCurveTo(p.x + 10, p.y - 24, p.x + 10, p.y - 12, p.x, p.y);
    ctx.closePath();
    ctx.fillStyle = '#38bdf8';
    ctx.fill();
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(p.x, p.y - 15, 3.2, 0, Math.PI * 2);
    ctx.fillStyle = '#f8fafc';
    ctx.fill();
    ctx.restore();
  }

  private drawMarkers(ctx: CanvasRenderingContext2D): void {
    ctx.save();
    ctx.font = '600 12px system-ui, sans-serif';
    ctx.textBaseline = 'middle';

    for (const m of this.markers) {
      if (normalizeDimSlug(m.dimension) !== this.dim) continue;
      if (this.hiddenCategories.has(m.category?.trim() || 'general')) continue;
      const p = this.worldToScreen(m.x, m.z);
      if (p.x < -80 || p.y < -40 || p.x > this.width + 80 || p.y > this.height + 40) continue;

      ctx.beginPath();
      ctx.arc(p.x, p.y, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = sanitizeHexColor(m.color) ?? '#fbbf24';
      ctx.fill();
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 2;
      ctx.stroke();

      const w = ctx.measureText(m.label).width + 12;
      ctx.fillStyle = 'rgba(13, 19, 33, 0.85)';
      ctx.beginPath();
      ctx.roundRect(p.x + 9, p.y - 11, w, 22, 6);
      ctx.fill();
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(m.label, p.x + 15, p.y);
    }
    ctx.restore();
  }

  private drawPlayers(ctx: CanvasRenderingContext2D, players: BrowserPlayer[]): void {
    ctx.save();
    ctx.font = '600 12px system-ui, sans-serif';
    ctx.textBaseline = 'middle';

    for (const pl of players) {
      if (pl.dimension !== this.dim) continue;
      const p = this.worldToScreen(pl.x, pl.z);
      if (p.x < -80 || p.y < -40 || p.x > this.width + 80 || p.y > this.height + 40) continue;

      // Facing direction chevron
      const rad = ((pl.yaw + 90) * Math.PI) / 180;
      ctx.save();
      ctx.translate(p.x, p.y);
      ctx.rotate(rad);
      ctx.beginPath();
      ctx.moveTo(15, 0);
      ctx.lineTo(8, -5);
      ctx.lineTo(8, 5);
      ctx.closePath();
      ctx.fillStyle = '#38bdf8';
      ctx.fill();
      ctx.restore();

      const avatar = this.live.getAvatar(pl.skin_hash);
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(p.x - 10, p.y - 10, 20, 20);
      if (avatar) {
        ctx.drawImage(avatar, p.x - 9, p.y - 9, 18, 18);
      } else {
        ctx.fillStyle = '#0284c7';
        ctx.fillRect(p.x - 9, p.y - 9, 18, 18);
        ctx.fillStyle = '#f8fafc';
        ctx.textAlign = 'center';
        ctx.fillText(pl.name.slice(0, 2).toUpperCase(), p.x, p.y + 0.5);
        ctx.textAlign = 'start';
      }

      const tw = ctx.measureText(pl.name).width + 12;
      ctx.fillStyle = 'rgba(13, 19, 33, 0.88)';
      ctx.beginPath();
      ctx.roundRect(p.x - tw / 2, p.y + 13, tw, 20, 6);
      ctx.fill();
      ctx.fillStyle = '#e0f2fe';
      ctx.fillText(pl.name, p.x - tw / 2 + 6, p.y + 23);
    }
    ctx.restore();
  }
}
