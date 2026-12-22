import { LiveClient } from './live';
import { Map2D } from './map2d';
import { initTools } from './tools';
import { l0TileSpan } from './lod/plan';
import type {
  BrowserPlayer,
  CameraState,
  ControlMode,
  DimensionMeta,
  FullbrightMode,
  LayerId,
  LodPreset,
  MapMetaResponse,
  PublicMarker,
  QualityPreset,
  Settings3D,
  ViewMode,
} from './types';
import {
  clamp3dSettingRadius,
  clampFlySpeed,
  clampLodPreset,
  formatHash,
  getBasePath,
  lodPresetLevel,
  normalizeDimSlug,
  normalizeViewMode,
  parse3dSettings,
  parseHash,
  parseSavedView,
  sanitizeHexColor,
} from './types';

interface Bridge3DController {
  setState(opts: {
    dim: string;
    x: number;
    y: number;
    z: number;
    night: boolean;
    radius?: number;
    controlMode?: ControlMode;
    fullbright?: FullbrightMode;
    lodPreset?: LodPreset;
    quality?: QualityPreset;
    flySpeed?: number;
    cutY?: number | null;
  }): void;
  setYawPitch(yaw: number, pitch?: number): void;
  requestRender(): void;
  destroy(): void;
}

type ProjectScreenFn = (
  vp: Float32Array,
  wx: number,
  wy: number,
  wz: number,
  w: number,
  h: number,
  zeroToOne: boolean,
) => { x: number; y: number; depth: number } | null;

const VIEW_STORAGE_KEY = 'hoshisora-maps:view:v1';
const SETTINGS_3D_KEY = 'hoshisora-maps:3d-settings:v1';

const DEFAULT_META: MapMetaResponse = {
  version: '0.1.0',
  base_path: '',
  dimensions: [
    { id: 'minecraft:overworld', slug: 'overworld', name: 'Overworld', has_nether_roof: false, min_zoom: -6, max_zoom: 0 },
    { id: 'minecraft:the_nether', slug: 'the_nether', name: 'The Nether', has_nether_roof: true, min_zoom: -6, max_zoom: 0 },
    { id: 'minecraft:the_end', slug: 'the_end', name: 'The End', has_nether_roof: false, min_zoom: -6, max_zoom: 0 },
  ],
  spawn: { x: 0, y: 64, z: 0 },
  world_border: { center_x: 0, center_z: 0, size: 0 },
  assets_revision: '0',
  max_3d_chunk_radius: 8,
  enable_3d_lod: false,
  max_3d_lod_level: 0,
};

const base = getBasePath();
const buildVer = document.querySelector<HTMLMetaElement>('meta[name="hoshisora-build"]')?.content.trim() ?? '';
const canvas2d = document.getElementById('map-2d') as HTMLCanvasElement;
let canvas3d = document.getElementById('map-3d') as HTMLCanvasElement;
const overlay3d = document.getElementById('overlay-3d') as HTMLCanvasElement;
const overlay3dCtx = overlay3d.getContext('2d');
const brandTitle = document.getElementById('brand-title') as HTMLElement;
const dimLabel = document.getElementById('dim-label') as HTMLElement;
const dimList = document.getElementById('dim-list') as HTMLElement;
const dimMenu = document.getElementById('dim-menu') as HTMLElement;
const layerDayBtn = document.getElementById('layer-day') as HTMLButtonElement;
const layerNightBtn = document.getElementById('layer-night') as HTMLButtonElement;
const layerFullbrightBtn = document.getElementById('layer-fullbright') as HTMLButtonElement;
const netherRoofRow = document.getElementById('nether-roof-row') as HTMLElement;
const netherRoofToggle = document.getElementById('nether-roof-toggle') as HTMLInputElement;
const markerCatsBlock = document.getElementById('marker-cats-block') as HTMLElement;
const markerCatsList = document.getElementById('marker-cats-list') as HTMLElement;
const viewModeBtn = document.getElementById('view-mode-btn') as HTMLButtonElement;
const coordsReadout = document.getElementById('coords-readout') as HTMLOutputElement;
const connBadge = document.getElementById('conn-badge') as HTMLElement;
const playersCount = document.getElementById('players-count') as HTMLElement;
const playersList = document.getElementById('players-list') as HTMLUListElement;
const playersPanel = document.getElementById('players-panel') as HTMLElement;
const followPill = document.getElementById('follow-pill') as HTMLElement;
const followName = document.getElementById('follow-name') as HTMLElement;
const followStop = document.getElementById('follow-stop') as HTMLButtonElement;
const pickPill = document.getElementById('pick-pill') as HTMLElement;
const pickCoords = document.getElementById('pick-coords') as HTMLElement;
const pick3dBtn = document.getElementById('pick-3d-btn') as HTMLButtonElement;
const pickClose = document.getElementById('pick-close') as HTMLButtonElement;
const touch3dPad = document.getElementById('touch-3d-pad') as HTMLElement;
const controls3dHint = document.getElementById('controls-3d-hint') as HTMLElement;
const compass3dBtn = document.getElementById('compass-3d') as HTMLButtonElement;
const compassDial = document.getElementById('compass-dial') as HTMLElement;
const settings3dBtn = document.getElementById('settings-3d-btn') as HTMLButtonElement;
const settings3dPanel = document.getElementById('settings-3d-panel') as HTMLElement;
const radius3dInput = document.getElementById('settings-3d-radius') as HTMLInputElement;
const radius3dVal = document.getElementById('settings-3d-radius-val') as HTMLOutputElement;
const camModeBtns = [...settings3dPanel.querySelectorAll<HTMLButtonElement>('[data-cam-mode]')];
const lod3dBlock = document.getElementById('settings-3d-lod-block') as HTMLElement;
const lodPresetBtns = [...settings3dPanel.querySelectorAll<HTMLButtonElement>('[data-lod-preset]')];
const qualityBtns = [...settings3dPanel.querySelectorAll<HTMLButtonElement>('[data-quality]')];
const flySpeedInput = document.getElementById('settings-3d-fly-speed') as HTMLInputElement;
const flySpeedVal = document.getElementById('settings-3d-fly-speed-val') as HTMLOutputElement;
const cutToggle = document.getElementById('settings-3d-cut-toggle') as HTMLInputElement;
const cutRangeWrap = document.getElementById('settings-3d-cut-range-wrap') as HTMLElement;
const cutYInput = document.getElementById('settings-3d-cut-y') as HTMLInputElement;
const cutYVal = document.getElementById('settings-3d-cut-y-val') as HTMLOutputElement;
const toastEl = document.getElementById('toast') as HTMLElement;

let meta: MapMetaResponse = DEFAULT_META;
let markers: PublicMarker[] = [];
const hiddenMarkerCategories = new Set<string>();
let players: BrowserPlayer[] = [];
let followUuid: string | null = null;
let pickedLoc: { dim: string; x: number; y?: number; z: number } | null = null;
let bridge3d: Bridge3DController | null = null;
let projectWorld3d: ProjectScreenFn | null = null;
let lastCam3d: {
  vp: Float32Array;
  eye: readonly [number, number, number];
  w: number;
  h: number;
  yaw: number;
  zeroToOne: boolean;
} | null = null;
let followRafId = 0;
let followLastMs = 0;
let viewModeSeq = 0;
let netherCutSeq = 0;
let hashTimer: number | null = null;
let viewSaveTimer: number | null = null;
let toastTimer: number | null = null;
let viewYaw = 0.7;
let viewPitch = 0.55;
let manualCutEnabled = false;
let manualCutY = 122;
let netherAutoCutY: number | null = null;
let lastAutoCutPos: { dim: string; x: number; z: number } | null = null;
let settings3d: Settings3D = {
  radius: 2,
  controlMode: 'orbit',
  fullbright: 'auto',
  lodPreset: 'med',
  quality: 'balanced',
  flySpeed: 1.0,
};

const state: CameraState = {
  dim: 'overworld',
  x: 0,
  y: 64,
  z: 0,
  zoom: 0,
  mode: '2d',
  layer: 0,
};

function showToast(msg: string): void {
  toastEl.textContent = msg;
  toastEl.hidden = false;
  if (toastTimer !== null) clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => { toastEl.hidden = true; }, 2400);
}

function withViewTransition(update: () => void, focusTarget?: HTMLElement): void {
  if (document.startViewTransition) {
    const tr = document.startViewTransition(update);
    if (focusTarget) tr.finished.finally(() => focusTarget.focus());
  } else {
    update();
    focusTarget?.focus();
  }
}

function scheduleHashSync(): void {
  if (hashTimer !== null) return;
  hashTimer = window.setTimeout(() => {
    hashTimer = null;
    history.replaceState(null, '', formatHash({ ...state, yaw: viewYaw, pitch: viewPitch }));
  }, 220);
}

function persistView(): void {
  try {
    localStorage.setItem(
      VIEW_STORAGE_KEY,
      JSON.stringify({
        dim: state.dim,
        mode: state.mode,
        x: Math.round(state.x * 100) / 100,
        y: Math.round(state.y * 100) / 100,
        z: Math.round(state.z * 100) / 100,
        zoom: Math.round(state.zoom * 100) / 100,
        yaw: Math.round(viewYaw * 1000) / 1000,
        pitch: Math.round(viewPitch * 1000) / 1000,
      }),
    );
  } catch {
    // Ignore storage quota / privacy errors
  }
}

function scheduleViewPersist(): void {
  if (viewSaveTimer !== null) clearTimeout(viewSaveTimer);
  viewSaveTimer = window.setTimeout(() => {
    viewSaveTimer = null;
    persistView();
  }, 250);
}

function clearPicked(): void {
  pickedLoc = null;
  pickPill.hidden = true;
  map2d.setPickedLocation(null);
}

function setPicked(x: number, z: number, y?: number): void {
  const bx = Math.round(x);
  const bz = Math.round(z);
  const by = y !== undefined ? Math.round(y) : undefined;
  pickedLoc = { dim: state.dim, x: bx, y: by, z: bz };
  pickCoords.textContent = by !== undefined ? `X ${bx}, Y ${by}, Z ${bz}` : `X ${bx}, Z ${bz}`;
  pick3dBtn.hidden = state.mode === '3d';
  pickPill.hidden = false;
  map2d.setPickedLocation(pickedLoc);
}

function updateCoordsReadout(x: number, z: number): void {
  const bx = Math.floor(x);
  const bz = Math.floor(z);
  const cx = Math.floor(bx / 16);
  const cz = Math.floor(bz / 16);
  const rx = Math.floor(bx / 512);
  const rz = Math.floor(bz / 512);
  coordsReadout.textContent = `X ${bx} · Z ${bz} · Chunk ${cx}, ${cz} · r.${rx}.${rz}`;
}

function currentDimMeta(): DimensionMeta {
  return meta.dimensions.find((d) => d.slug === state.dim) ?? meta.dimensions[0]!;
}

function effectiveMaxLodLevel(): number {
  return meta.enable_3d_lod ? Math.max(0, Math.trunc(meta.max_3d_lod_level ?? 0)) : 0;
}

function effectiveLodPreset(): LodPreset {
  return clampLodPreset(settings3d.lodPreset, effectiveMaxLodLevel());
}

function effectiveCutY(): number | null {
  if (manualCutEnabled) return manualCutY;
  if (state.dim === 'the_nether' && state.layer !== 2) {
    // shortcut: single flat plane per view, not per-column like 2D; upgrade to a per-column cut texture if users report wrong cuts across large views.
    return netherAutoCutY ?? 122;
  }
  return null;
}

async function fetchSurfaceY(dim: string, x: number, z: number, includeRoof: boolean): Promise<number | null> {
  try {
    const q = includeRoof ? '?roof=1' : '';
    const res = await fetch(`${base}/api/v1/surface/${encodeURIComponent(dim)}/${Math.round(x)}/${Math.round(z)}${q}`);
    if (res.status !== 200) return null;
    const data = (await res.json()) as { y?: number };
    return typeof data.y === 'number' && Number.isFinite(data.y) ? data.y : null;
  } catch {
    return null;
  }
}

function syncNetherAutoCut(force: boolean): void {
  if (state.mode !== '3d' || manualCutEnabled || state.dim !== 'the_nether' || state.layer === 2) return;
  if (
    !force &&
    lastAutoCutPos &&
    lastAutoCutPos.dim === state.dim &&
    Math.hypot(state.x - lastAutoCutPos.x, state.z - lastAutoCutPos.z) <= 64
  ) {
    return;
  }
  const reqDim = state.dim;
  const reqX = state.x;
  const reqZ = state.z;
  lastAutoCutPos = { dim: reqDim, x: reqX, z: reqZ };
  const seq = ++netherCutSeq;
  void fetchSurfaceY('the_nether', reqX, reqZ, false).then((y) => {
    if (seq !== netherCutSeq || state.mode !== '3d' || manualCutEnabled || state.dim !== 'the_nether' || state.layer === 2) {
      return;
    }
    netherAutoCutY = y !== null ? Math.min(126, y + 24) : 122;
    bridge3d?.setState({
      dim: state.dim,
      x: state.x,
      y: state.y,
      z: state.z,
      night: state.layer === 1,
      cutY: effectiveCutY(),
    });
  });
}

function drawPillLabel(
  ctx: CanvasRenderingContext2D,
  text: string,
  cx: number,
  topY: number,
  fg: string,
): void {
  const w = ctx.measureText(text).width + 10;
  ctx.fillStyle = 'rgba(13, 19, 33, 0.86)';
  ctx.beginPath();
  ctx.roundRect(cx - w / 2, topY, w, 18, 5);
  ctx.fill();
  ctx.fillStyle = fg;
  ctx.textAlign = 'center';
  ctx.fillText(text, cx, topY + 9);
  ctx.textAlign = 'start';
}

function drawOverlay3D(): void {
  if (!overlay3dCtx || !projectWorld3d || !lastCam3d || state.mode !== '3d') return;
  const { vp, eye, w, h, yaw, zeroToOne } = lastCam3d;
  compassDial.style.transform = `rotate(${yaw}rad)`;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const bw = Math.max(1, Math.round(w * dpr));
  const bh = Math.max(1, Math.round(h * dpr));
  if (overlay3d.width !== bw || overlay3d.height !== bh) {
    overlay3d.width = bw;
    overlay3d.height = bh;
  }

  const ctx = overlay3dCtx;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.save();
  ctx.font = '600 11px system-ui, sans-serif';
  ctx.textBaseline = 'middle';

  // 1. Ruler polyline + distances
  const rPts = tools.getRulerPoints();
  if (rPts.length > 0) {
    const projected = rPts.map((pt) => projectWorld3d!(vp, pt.x, pt.y ?? state.y, pt.z, w, h, zeroToOne));
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2.5;
    for (let i = 1; i < projected.length; i++) {
      const sa = projected[i - 1];
      const sb = projected[i];
      if (!sa || !sb) continue;
      ctx.beginPath();
      ctx.moveTo(sa.x, sa.y);
      ctx.lineTo(sb.x, sb.y);
      ctx.stroke();
      if (Math.hypot(sb.x - sa.x, sb.y - sa.y) >= 32) {
        const a = rPts[i - 1]!;
        const b = rPts[i]!;
        drawPillLabel(ctx, `${Math.hypot(b.x - a.x, b.z - a.z).toFixed(1)} b`, (sa.x + sb.x) / 2, (sa.y + sb.y) / 2 - 9, '#bae6fd');
      }
    }
    for (const sp of projected) {
      if (!sp) continue;
      ctx.beginPath();
      ctx.arc(sp.x, sp.y, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = '#e0f2fe';
      ctx.fill();
      ctx.strokeStyle = '#0284c7';
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }

  // 2. Bookmarks
  for (const b of tools.getBookmarks()) {
    if (b.dim !== state.dim) continue;
    const sp = projectWorld3d(vp, b.x, b.y + 1.5, b.z, w, h, zeroToOne);
    if (!sp || sp.x < -80 || sp.y < -40 || sp.x > w + 80 || sp.y > h + 40) continue;
    ctx.beginPath();
    ctx.moveTo(sp.x, sp.y - 6);
    ctx.lineTo(sp.x + 6, sp.y);
    ctx.lineTo(sp.x, sp.y + 6);
    ctx.lineTo(sp.x - 6, sp.y);
    ctx.closePath();
    ctx.fillStyle = '#38bdf8';
    ctx.fill();
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    drawPillLabel(ctx, b.label, sp.x, sp.y - 24, '#bae6fd');
  }

  // 3. Public Markers
  for (const m of markers) {
    if (normalizeDimSlug(m.dimension) !== state.dim) continue;
    if (hiddenMarkerCategories.has(m.category?.trim() || 'general')) continue;
    const sp = projectWorld3d(vp, m.x, m.y + 1.5, m.z, w, h, zeroToOne);
    if (!sp || sp.x < -80 || sp.y < -40 || sp.x > w + 80 || sp.y > h + 40) continue;
    ctx.beginPath();
    ctx.arc(sp.x, sp.y, 5, 0, Math.PI * 2);
    ctx.fillStyle = sanitizeHexColor(m.color) ?? '#fbbf24';
    ctx.fill();
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 1.8;
    ctx.stroke();
    drawPillLabel(ctx, m.label, sp.x, sp.y - 24, '#f8fafc');
  }

  // 4. Live Players (skin avatar + name + distance)
  for (const pl of live.getInterpolatedPlayers()) {
    if (pl.dimension !== state.dim) continue;
    const sp = projectWorld3d(vp, pl.x, pl.y + 2.3, pl.z, w, h, zeroToOne);
    if (!sp || sp.x < -80 || sp.y < -40 || sp.x > w + 80 || sp.y > h + 40) continue;
    const avatar = live.getAvatar(pl.skin_hash);
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(sp.x - 10, sp.y - 10, 20, 20);
    if (avatar) {
      ctx.drawImage(avatar, sp.x - 9, sp.y - 9, 18, 18);
    } else {
      ctx.fillStyle = '#0284c7';
      ctx.fillRect(sp.x - 9, sp.y - 9, 18, 18);
    }
    const dist = Math.round(Math.hypot(pl.x - eye[0], pl.y - eye[1], pl.z - eye[2]));
    drawPillLabel(ctx, `${pl.name} · ${dist}m`, sp.x, sp.y - 30, '#e0f2fe');
  }

  ctx.restore();
}

function stopFollowing(): void {
  followUuid = null;
  followName.textContent = '';
  followPill.hidden = true;
  if (followRafId !== 0) {
    cancelAnimationFrame(followRafId);
    followRafId = 0;
  }
}

function pumpFollow3d(now: number): void {
  followRafId = 0;
  if (state.mode !== '3d' || !followUuid || !bridge3d) return;
  const dt = followLastMs > 0 ? Math.min(0.1, (now - followLastMs) / 1000) : 0.016;
  followLastMs = now;
  const target = live.getInterpolatedPlayers().find((p) => p.uuid === followUuid);
  if (target) {
    const dimChanged = target.dimension !== state.dim;
    if (dimChanged) {
      state.dim = target.dimension;
      state.x = target.x;
      state.y = target.y + 1.5;
      state.z = target.z;
    } else {
      const alpha = 1 - Math.exp(-8 * dt);
      state.x += (target.x - state.x) * alpha;
      state.y += (target.y + 1.5 - state.y) * alpha;
      state.z += (target.z - state.z) * alpha;
    }
    applyStateToActiveView();
  }
  followRafId = requestAnimationFrame(pumpFollow3d);
}

function syncLayerControls(): void {
  const dm = currentDimMeta();
  const isNether = dm.slug === 'the_nether' && dm.has_nether_roof;
  netherRoofRow.hidden = !isNether;
  if (!isNether && state.layer === 2) state.layer = 0;

  const is3d = state.mode === '3d';
  const isFullbright = is3d && settings3d.fullbright === 'on';
  layerFullbrightBtn.hidden = !is3d;
  netherRoofToggle.checked = state.layer === 2;
  layerDayBtn.setAttribute('aria-pressed', String(!isFullbright && (is3d ? state.layer !== 1 : state.layer === 0)));
  layerNightBtn.setAttribute('aria-pressed', String(!isFullbright && state.layer === 1));
  layerFullbrightBtn.setAttribute('aria-pressed', String(isFullbright));
}

function renderMarkerCategories(): void {
  const counts = new Map<string, { count: number; color: string }>();
  for (const m of markers) {
    const cat = m.category?.trim() || 'general';
    const existing = counts.get(cat);
    const col = sanitizeHexColor(m.color) ?? '#fbbf24';
    if (existing) {
      existing.count++;
    } else {
      counts.set(cat, { count: 1, color: col });
    }
  }
  if (counts.size === 0) {
    markerCatsBlock.hidden = true;
    markerCatsList.replaceChildren();
    return;
  }
  markerCatsBlock.hidden = false;
  const sorted = [...counts.entries()].sort((a, b) => a[0].localeCompare(b[0]));
  markerCatsList.replaceChildren(
    ...sorted.map(([cat, info]) => {
      const label = document.createElement('label');
      label.className = 'cat-row';
      const left = document.createElement('span');
      left.className = 'cat-row-left';
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.checked = !hiddenMarkerCategories.has(cat);
      cb.addEventListener('change', () => {
        if (cb.checked) hiddenMarkerCategories.delete(cat);
        else hiddenMarkerCategories.add(cat);
        map2d.setHiddenCategories(hiddenMarkerCategories);
        if (state.mode === '3d') drawOverlay3D();
      });
      const swatch = document.createElement('span');
      swatch.className = 'cat-swatch';
      swatch.style.background = info.color;
      const name = document.createElement('span');
      name.textContent = cat;
      left.append(cb, swatch, name);
      const count = document.createElement('span');
      count.className = 'muted';
      count.textContent = String(info.count);
      label.append(left, count);
      return label;
    }),
  );
}

function renderDimMenu(): void {
  dimLabel.textContent = currentDimMeta().name;
  dimList.replaceChildren(
    ...meta.dimensions.map((d) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'list-btn';
      btn.textContent = d.name;
      if (d.slug === state.dim) btn.setAttribute('aria-current', 'true');
      btn.addEventListener('click', () => {
        dimMenu.hidePopover?.();
        switchDimension(d.slug);
      });
      return btn;
    }),
  );
}

function renderPlayersList(): void {
  playersCount.textContent = String(players.length);
  if (players.length === 0) {
    const li = document.createElement('li');
    li.className = 'muted';
    li.textContent = 'No visible players online.';
    playersList.replaceChildren(li);
    return;
  }
  playersList.replaceChildren(
    ...players.map((p) => {
      const li = document.createElement('li');
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'list-btn';
      const left = document.createElement('span');
      left.className = 'item-row';
      if (p.skin_hash) {
        const img = document.createElement('img');
        img.className = 'avatar-img';
        img.width = 20;
        img.height = 20;
        img.alt = '';
        img.src = `${base}/api/v1/avatar/${encodeURIComponent(p.skin_hash)}.webp`;
        left.append(img);
      }
      const name = document.createElement('span');
      name.textContent = p.name;
      left.append(name);

      const coord = document.createElement('span');
      coord.className = 'muted';
      coord.textContent = `${Math.round(p.x)}, ${Math.round(p.z)}`;
      btn.append(left, coord);
      btn.addEventListener('click', () => {
        playersPanel.hidePopover?.();
        followUuid = p.uuid;
        followName.textContent = p.name;
        followPill.hidden = false;
        jumpTo({ dim: p.dimension, x: p.x, y: p.y + 1.5, z: p.z }, true);
        if (state.mode === '3d' && followRafId === 0) {
          followLastMs = performance.now();
          followRafId = requestAnimationFrame(pumpFollow3d);
        }
      });
      li.append(btn);
      return li;
    }),
  );
}

const live = new LiveClient(base, {
  onStatus: (m) => {
    connBadge.dataset.state = m;
    connBadge.textContent = m === 'ws' ? 'WS' : m === 'sse' ? 'SSE' : 'Offline';
  },
  onUpdate: (list) => {
    players = list;
    renderPlayersList();
    if (followUuid) {
      const target = list.find((p) => p.uuid === followUuid);
      if (!target) {
        stopFollowing();
      } else if (state.mode === '2d') {
        jumpTo({ dim: target.dimension, x: target.x, y: target.y, z: target.z }, true);
      }
    }
    if (state.mode === '3d') drawOverlay3D();
    map2d.requestDraw();
  },
  onMarkersRevision: () => void fetchMarkers(),
});

const tools = initTools({
  getState: () => ({ dim: state.dim, x: state.x, y: state.y, z: state.z, zoom: state.zoom }),
  is3dMode: () => state.mode === '3d',
  focusActiveMap: () => (state.mode === '3d' ? canvas3d : canvas2d).focus(),
  onRulerActivate: () => clearPicked(),
  onBookmarksChange: () => { if (state.mode === '3d') drawOverlay3D(); },
  getMarkers: () => markers,
  getPlayers: () => players,
  jumpTo: (t) => {
    if (t.followUuid) {
      const p = players.find((pl) => pl.uuid === t.followUuid);
      if (p) {
        followUuid = t.followUuid;
        followName.textContent = p.name;
        followPill.hidden = false;
        jumpTo(t, true);
        if (state.mode === '3d' && followRafId === 0) {
          followLastMs = performance.now();
          followRafId = requestAnimationFrame(pumpFollow3d);
        }
        return;
      }
    }
    stopFollowing();
    jumpTo(t);
  },
  onRulerChange: (pts) => {
    map2d.setRuler(pts);
    if (state.mode === '3d') drawOverlay3D();
  },
  showToast,
});

const map2d = new Map2D(canvas2d, base, live, {
  onViewChange: (x, z, zoom) => {
    state.x = x;
    state.z = z;
    state.zoom = zoom;
    scheduleHashSync();
    scheduleViewPersist();
  },
  onHoverCoord: (x, z) => {
    if (state.mode === '2d') updateCoordsReadout(x, z);
  },
  onClickWorld: (x, z) => {
    if (tools.isRulerActive()) {
      tools.addRulerPoint(x, z);
    } else {
      setPicked(x, z);
    }
  },
  onContextMenu: () => {
    if (!tools.isRulerActive()) return false;
    tools.undoRulerPoint();
    return true;
  },
  onUserInteract: () => stopFollowing(),
});

followStop.addEventListener('click', stopFollowing);
pickClose.addEventListener('click', clearPicked);
pick3dBtn.addEventListener('click', () => {
  if (!pickedLoc) return;
  const target = pickedLoc;
  clearPicked();
  state.dim = target.dim;
  state.x = target.x;
  state.z = target.z;
  void setViewMode('3d', true);
});
compass3dBtn.addEventListener('click', () => {
  viewYaw = 0;
  bridge3d?.setYawPitch(0);
  compassDial.style.transform = 'rotate(0rad)';
});

function saveSettings3d(): void {
  try {
    localStorage.setItem(SETTINGS_3D_KEY, JSON.stringify(settings3d));
  } catch {
    // Ignore storage quota / privacy errors
  }
}

function updateRadiusReadout(r: number): void {
  const side = l0TileSpan(r) * 4;
  radius3dVal.textContent = `${r} ${r === 1 ? 'chunk' : 'chunks'} (${side}×${side} chunks)`;
  radius3dInput.setAttribute('aria-valuetext', `${r} ${r === 1 ? 'chunk' : 'chunks'}, ${side} by ${side} chunk high-detail window`);
}

function updateFlySpeedReadout(speed: number): void {
  const s = clampFlySpeed(speed);
  flySpeedVal.textContent = `${s.toFixed(1)}×`;
  flySpeedInput.setAttribute('aria-valuetext', `${s.toFixed(1)} times speed`);
}

function updateCutYReadout(y: number): void {
  const iy = Math.round(y);
  cutYVal.textContent = `Y ${iy}`;
  cutYInput.setAttribute('aria-valuetext', `Cut below Y ${iy}`);
}

function max3dRadius(): number {
  return Math.max(1, meta.max_3d_chunk_radius ?? 8);
}

function syncSettings3dUi(): void {
  const maxR = max3dRadius();
  settings3d.radius = clamp3dSettingRadius(settings3d.radius, maxR);
  settings3d.flySpeed = clampFlySpeed(settings3d.flySpeed);
  radius3dInput.min = '1';
  radius3dInput.max = String(maxR);
  radius3dInput.disabled = maxR <= 1;
  radius3dInput.value = String(settings3d.radius);
  updateRadiusReadout(settings3d.radius);

  flySpeedInput.value = settings3d.flySpeed.toFixed(1);
  updateFlySpeedReadout(settings3d.flySpeed);

  cutToggle.checked = manualCutEnabled;
  cutRangeWrap.hidden = !manualCutEnabled;
  cutYInput.value = String(manualCutY);
  updateCutYReadout(manualCutY);

  for (const btn of camModeBtns) {
    btn.setAttribute('aria-pressed', String(btn.dataset.camMode === settings3d.controlMode));
  }
  const maxLod = effectiveMaxLodLevel();
  const activeLod = effectiveLodPreset();
  lod3dBlock.hidden = !meta.enable_3d_lod;
  for (const btn of lodPresetBtns) {
    const preset = btn.dataset.lodPreset as LodPreset | undefined;
    const need = preset ? lodPresetLevel(preset) : 0;
    btn.disabled = need > maxLod;
    btn.setAttribute('aria-pressed', String(preset === activeLod));
  }
  for (const btn of qualityBtns) {
    btn.setAttribute('aria-pressed', String(btn.dataset.quality === settings3d.quality));
  }
  controls3dHint.textContent =
    settings3d.controlMode === 'spectate'
      ? 'Drag: look · WASD: fly · Space/Shift: up/down · Scroll: move'
      : 'Drag: orbit · Right-drag: pan · WASD: fly · Scroll: zoom';
}

function applyStateToActiveView(): void {
  syncLayerControls();
  renderDimMenu();
  updateCoordsReadout(state.x, state.z);
  scheduleHashSync();
  scheduleViewPersist();

  if (state.mode === '2d') {
    map2d.setView(state.dim, state.x, state.z, state.zoom, state.layer);
  } else {
    bridge3d?.setState({
      dim: state.dim,
      x: state.x,
      y: state.y,
      z: state.z,
      night: state.layer === 1,
      radius: settings3d.radius,
      controlMode: settings3d.controlMode,
      fullbright: settings3d.fullbright,
      lodPreset: effectiveLodPreset(),
      quality: settings3d.quality,
      flySpeed: settings3d.flySpeed,
      cutY: effectiveCutY(),
    });
    syncNetherAutoCut(false);
  }
}

function jumpTo(
  t: { dim?: string; x: number; y?: number; z: number; zoom?: number },
  keepFollow = false,
): void {
  if (!keepFollow) stopFollowing();
  if (t.dim) state.dim = normalizeDimSlug(t.dim);
  state.x = t.x;
  if (t.y !== undefined) state.y = t.y;
  state.z = t.z;
  if (t.zoom !== undefined) state.zoom = t.zoom;
  if (!keepFollow) netherAutoCutY = null;
  applyStateToActiveView();
  if (!keepFollow && state.mode === '3d') syncNetherAutoCut(true);
}

function switchDimension(slug: string): void {
  if (slug === state.dim) return;
  stopFollowing();
  clearPicked();
  netherAutoCutY = null;
  lastAutoCutPos = null;
  const apply = () => {
    state.dim = slug;
    tools.refreshRuler();
    applyStateToActiveView();
  };
  if (state.mode === '2d') {
    withViewTransition(apply, canvas2d);
  } else {
    apply();
    syncNetherAutoCut(true);
    canvas3d.focus();
  }
}

function set3dUiVisible(visible: boolean): void {
  canvas2d.hidden = visible;
  canvas3d.hidden = !visible;
  overlay3d.hidden = !visible;
  controls3dHint.hidden = !visible;
  touch3dPad.hidden = !visible;
  compass3dBtn.hidden = !visible;
  settings3dBtn.hidden = !visible || meta.max_3d_chunk_radius === 0;
  pick3dBtn.hidden = visible;
  if (!visible) settings3dPanel.hidePopover?.();
}

async function setViewMode(mode: ViewMode, syncSurfaceOnEnter = true): Promise<void> {
  mode = normalizeViewMode(mode, meta.max_3d_chunk_radius);
  if (mode === state.mode) return;
  state.mode = mode;
  const seq = ++viewModeSeq;

  if (mode === '3d') {
    clearPicked();
    syncLayerControls();
    renderDimMenu();
    updateCoordsReadout(state.x, state.z);
    syncSettings3dUi();
    viewModeBtn.disabled = true;
    viewModeBtn.textContent = 'Loading 3D…';
    try {
      const surfacePromise =
        syncSurfaceOnEnter || (state.dim === 'the_nether' && state.layer !== 2)
          ? fetchSurfaceY(state.dim, state.x, state.z, state.dim === 'the_nether' && state.layer === 2)
          : Promise.resolve(null);
      const bridgePath = buildVer ? `./bridge3d.js?v=${encodeURIComponent(buildVer)}` : './bridge3d.js';
      const bridgeUrl = new URL(bridgePath, import.meta.url).href;
      const [mod, surfaceY] = await Promise.all([
        import(/* @vite-ignore */ bridgeUrl) as Promise<typeof import('./bridge3d')>,
        surfacePromise,
      ]);
      if (seq !== viewModeSeq || state.mode !== '3d') return;

      if (syncSurfaceOnEnter && surfaceY !== null) {
        state.y = Math.max(-64, Math.min(320, surfaceY + 4));
      }
      if (state.dim === 'the_nether' && state.layer !== 2) {
        netherAutoCutY = surfaceY !== null ? Math.min(126, surfaceY + 24) : 122;
        lastAutoCutPos = { dim: state.dim, x: state.x, z: state.z };
      }

      projectWorld3d = mod.projectWorldToScreen;
      set3dUiVisible(true);
      tools.refreshRuler();
      viewModeBtn.textContent = '2D View';
      viewModeBtn.disabled = false;
      compassDial.style.transform = `rotate(${viewYaw}rad)`;
      canvas3d.focus();

      const activeLod = effectiveLodPreset();
      const maxLod = effectiveMaxLodLevel();
      const mountSnap = `${state.dim}:${state.x}:${state.y}:${state.z}:${state.layer}:${settings3d.radius}:${settings3d.controlMode}:${settings3d.fullbright}:${activeLod}:${settings3d.quality}:${settings3d.flySpeed}:${effectiveCutY()}`;
      const ctrl = await mod.mountBridge3D({
        canvas: canvas3d,
        base,
        assetsRev: meta.assets_revision,
        buildVer,
        atlasMeta: meta.atlas_meta,
        dim: state.dim,
        x: state.x,
        y: state.y,
        z: state.z,
        yaw: viewYaw,
        pitch: viewPitch,
        night: state.layer === 1,
        maxRadius: max3dRadius(),
        radius: settings3d.radius,
        controlMode: settings3d.controlMode,
        fullbright: settings3d.fullbright,
        lodPreset: activeLod,
        maxLodLevel: maxLod,
        quality: settings3d.quality,
        flySpeed: settings3d.flySpeed,
        cutY: effectiveCutY(),
        isRulerActive: () => tools.isRulerActive(),
        onRulerClick3D: (x, y, z) => {
          tools.addRulerPoint(x, z, y);
          drawOverlay3D();
        },
        onRulerUndo3D: () => {
          tools.undoRulerPoint();
          drawOverlay3D();
        },
        onPick3D: (x, y, z) => setPicked(x, z, y),
        onUserInteract: () => stopFollowing(),
        onFrameCamera: (vp, eye, w, h, yaw, zeroToOne) => {
          lastCam3d = { vp, eye, w, h, yaw, zeroToOne };
          drawOverlay3D();
        },
        onCanvasReplaced: (next) => {
          canvas3d = next;
        },
        onPositionChange: (x, y, z, yaw, pitch) => {
          state.x = x;
          state.y = y;
          state.z = z;
          if (yaw !== undefined) viewYaw = yaw;
          if (pitch !== undefined) viewPitch = pitch;
          updateCoordsReadout(x, z);
          syncNetherAutoCut(false);
          scheduleHashSync();
          scheduleViewPersist();
        },
        onError: (err) => {
          showToast(err);
          void setViewMode('2d');
        },
      });
      if (seq !== viewModeSeq || state.mode !== '3d') {
        ctrl.destroy();
        return;
      }
      bridge3d = ctrl;
      if (followUuid && followRafId === 0) {
        followLastMs = performance.now();
        followRafId = requestAnimationFrame(pumpFollow3d);
      }
      if (mountSnap !== `${state.dim}:${state.x}:${state.y}:${state.z}:${state.layer}:${settings3d.radius}:${settings3d.controlMode}:${settings3d.fullbright}:${effectiveLodPreset()}:${settings3d.quality}:${settings3d.flySpeed}:${effectiveCutY()}`) {
        applyStateToActiveView();
      }
    } catch (err) {
      if (seq !== viewModeSeq) return;
      viewModeBtn.disabled = false;
      viewModeBtn.textContent = '3D View';
      set3dUiVisible(false);
      state.mode = '2d';
      showToast(err instanceof Error ? err.message : 'Failed to initialize 3D view');
    }
  } else {
    bridge3d?.destroy();
    bridge3d = null;
    projectWorld3d = null;
    lastCam3d = null;
    if (followRafId !== 0) {
      cancelAnimationFrame(followRafId);
      followRafId = 0;
    }
    overlay3dCtx?.clearRect(0, 0, overlay3d.width, overlay3d.height);
    set3dUiVisible(false);
    tools.refreshRuler();
    viewModeBtn.textContent = '3D View';
    viewModeBtn.disabled = false;
    canvas2d.focus();
    applyStateToActiveView();
  }
  scheduleHashSync();
  scheduleViewPersist();
}

viewModeBtn.addEventListener('click', () => {
  void setViewMode(state.mode === '2d' ? '3d' : '2d', true);
});

radius3dInput.addEventListener('input', () => {
  updateRadiusReadout(clamp3dSettingRadius(Number(radius3dInput.value), max3dRadius()));
});
radius3dInput.addEventListener('change', () => {
  settings3d.radius = clamp3dSettingRadius(Number(radius3dInput.value), max3dRadius());
  syncSettings3dUi();
  saveSettings3d();
  applyStateToActiveView();
});
flySpeedInput.addEventListener('input', () => {
  const s = clampFlySpeed(Number(flySpeedInput.value));
  settings3d.flySpeed = s;
  updateFlySpeedReadout(s);
  applyStateToActiveView();
});
flySpeedInput.addEventListener('change', () => {
  settings3d.flySpeed = clampFlySpeed(Number(flySpeedInput.value));
  syncSettings3dUi();
  saveSettings3d();
  applyStateToActiveView();
});
cutToggle.addEventListener('change', () => {
  manualCutEnabled = cutToggle.checked;
  if (manualCutEnabled) {
    manualCutY = Math.round(Number(cutYInput.value)) || 122;
  }
  syncSettings3dUi();
  applyStateToActiveView();
  if (!manualCutEnabled) syncNetherAutoCut(true);
});
cutYInput.addEventListener('input', () => {
  manualCutY = Math.round(Number(cutYInput.value));
  updateCutYReadout(manualCutY);
  applyStateToActiveView();
});
for (const btn of camModeBtns) {
  btn.addEventListener('click', () => {
    const mode = btn.dataset.camMode as ControlMode | undefined;
    if (!mode || mode === settings3d.controlMode) return;
    settings3d.controlMode = mode;
    syncSettings3dUi();
    saveSettings3d();
    applyStateToActiveView();
  });
}
for (const btn of lodPresetBtns) {
  btn.addEventListener('click', () => {
    if (btn.disabled) return;
    const preset = btn.dataset.lodPreset as LodPreset | undefined;
    if (!preset || preset === settings3d.lodPreset) return;
    settings3d.lodPreset = preset;
    syncSettings3dUi();
    saveSettings3d();
    applyStateToActiveView();
  });
}
for (const btn of qualityBtns) {
  btn.addEventListener('click', () => {
    const q = btn.dataset.quality as QualityPreset | undefined;
    if (!q || q === settings3d.quality) return;
    settings3d.quality = q;
    syncSettings3dUi();
    saveSettings3d();
    applyStateToActiveView();
  });
}

layerDayBtn.addEventListener('click', () => {
  state.layer = 0;
  if (state.mode === '3d') {
    settings3d.fullbright = 'auto';
    saveSettings3d();
  }
  applyStateToActiveView();
  if (state.mode === '3d') syncNetherAutoCut(true);
});
layerNightBtn.addEventListener('click', () => {
  state.layer = 1;
  if (state.mode === '3d') {
    settings3d.fullbright = 'off';
    saveSettings3d();
  }
  applyStateToActiveView();
  if (state.mode === '3d') syncNetherAutoCut(true);
});
layerFullbrightBtn.addEventListener('click', () => {
  if (state.mode !== '3d') return;
  settings3d.fullbright = 'on';
  saveSettings3d();
  applyStateToActiveView();
});
netherRoofToggle.addEventListener('change', () => {
  state.layer = netherRoofToggle.checked ? 2 : 0;
  applyStateToActiveView();
  if (state.mode === '3d') syncNetherAutoCut(true);
});

async function fetchMarkers(): Promise<void> {
  try {
    const res = await fetch(`${base}/api/v1/markers`);
    if (!res.ok) return;
    const data = await res.json();
    markers = Array.isArray(data) ? data : (data.markers ?? []);
    map2d.setMarkers(markers);
    renderMarkerCategories();
    if (state.mode === '3d') drawOverlay3D();
  } catch {
    // Offline or not served yet
  }
}

function applyHash(rawHash: string): void {
  const next = parseHash(rawHash);
  if (!next) return;
  if (hashTimer !== null) {
    clearTimeout(hashTimer);
    hashTimer = null;
  }
  stopFollowing();
  clearPicked();
  netherAutoCutY = null;
  lastAutoCutPos = null;
  const prevDim = state.dim;
  if (next.dim && meta.dimensions.some((d) => d.slug === next.dim)) {
    state.dim = next.dim;
  }
  if (next.x !== undefined) state.x = next.x;
  if (next.y !== undefined) state.y = next.y;
  if (next.z !== undefined) state.z = next.z;
  if (next.zoom !== undefined) state.zoom = next.zoom;
  if (next.yaw !== undefined) viewYaw = next.yaw;
  if (next.pitch !== undefined) viewPitch = next.pitch;
  if (state.dim !== prevDim) tools.refreshRuler();

  const mode = next.mode && normalizeViewMode(next.mode, meta.max_3d_chunk_radius);
  if (mode && mode !== state.mode) {
    void setViewMode(mode, next.y === undefined);
  } else {
    if (next.mode && mode !== next.mode) {
      history.replaceState(null, '', formatHash({ ...state, yaw: viewYaw, pitch: viewPitch }));
      if (viewSaveTimer !== null) {
        clearTimeout(viewSaveTimer);
        viewSaveTimer = null;
      }
      persistView();
    }
    // setYawPitch reports the bridge's current target back to state.
    applyStateToActiveView();
    if (state.mode === '3d' && (next.yaw !== undefined || next.pitch !== undefined)) {
      bridge3d?.setYawPitch(viewYaw, viewPitch);
    }
  }
}

async function boot(): Promise<void> {
  viewModeBtn.disabled = true;
  viewModeBtn.hidden = true;
  set3dUiVisible(false);
  const initialHash = parseHash(location.hash);
  let savedView: ReturnType<typeof parseSavedView> = null;
  if (!initialHash) {
    try {
      savedView = parseSavedView(localStorage.getItem(VIEW_STORAGE_KEY));
    } catch {
      savedView = null;
    }
  }

  if (initialHash) {
    if (initialHash.dim) state.dim = initialHash.dim;
    if (initialHash.x !== undefined) state.x = initialHash.x;
    if (initialHash.y !== undefined) state.y = initialHash.y;
    if (initialHash.z !== undefined) state.z = initialHash.z;
    if (initialHash.zoom !== undefined) state.zoom = initialHash.zoom;
    if (initialHash.yaw !== undefined) viewYaw = initialHash.yaw;
    if (initialHash.pitch !== undefined) viewPitch = initialHash.pitch;
  } else if (savedView) {
    state.dim = savedView.dim;
    state.x = savedView.x;
    state.y = savedView.y;
    state.z = savedView.z;
    state.zoom = savedView.zoom;
    viewYaw = savedView.yaw;
    viewPitch = savedView.pitch;
  }

  try {
    const res = await fetch(`${base}/api/v1/meta`);
    if (res.ok) {
      meta = (await res.json()) as MapMetaResponse;
      if (!meta.dimensions.some((d) => d.slug === state.dim)) {
        state.dim = meta.dimensions[0]!.slug;
      }
      if (!initialHash && !savedView) {
        state.x = meta.spawn.x;
        state.y = meta.spawn.y;
        state.z = meta.spawn.z;
      }
      if (meta.ui?.title?.trim()) {
        const title = meta.ui.title.trim();
        brandTitle.textContent = title;
        document.title = `${title} Maps`;
      }
    }
  } catch {
    // Fallback to DEFAULT_META if server offline
  }

  viewModeBtn.disabled = meta.max_3d_chunk_radius === 0;
  viewModeBtn.hidden = meta.max_3d_chunk_radius === 0;

  try {
    settings3d = parse3dSettings(localStorage.getItem(SETTINGS_3D_KEY), max3dRadius(), meta.ui);
  } catch {
    settings3d = parse3dSettings(null, max3dRadius(), meta.ui);
  }
  syncSettings3dUi();

  const dm = currentDimMeta();
  map2d.setLimits(dm.min_zoom, dm.max_zoom, meta.world_border);
  renderDimMenu();
  renderPlayersList();
  syncLayerControls();
  map2d.setView(state.dim, state.x, state.z, state.zoom, state.layer);
  updateCoordsReadout(state.x, state.z);

  window.addEventListener('hashchange', () => applyHash(location.hash));
  live.start();
  void fetchMarkers();

  const requestedMode = initialHash?.mode ?? savedView?.mode ?? '2d';
  const initialMode = normalizeViewMode(requestedMode, meta.max_3d_chunk_radius);
  if (initialMode === '3d') {
    await setViewMode('3d', initialHash?.y === undefined && savedView === null);
  } else if (requestedMode === '3d') {
    scheduleHashSync();
    scheduleViewPersist();
  }
}

void boot();
