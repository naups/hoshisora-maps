import { LiveClient } from './live';
import { Map2D } from './map2d';
import { initTools } from './tools';
import type {
  BrowserPlayer,
  CameraState,
  DimensionMeta,
  LayerId,
  MapMetaResponse,
  PublicMarker,
  ViewMode,
} from './types';
import { formatHash, getBasePath, normalizeDimSlug, parseHash, parseSavedView } from './types';

interface Bridge3DController {
  setState(opts: { dim: string; x: number; y: number; z: number; night: boolean }): void;
  destroy(): void;
}

const VIEW_STORAGE_KEY = 'hoshisora-maps:view:v1';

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
  max_3d_chunk_radius: 2,
};

const base = getBasePath();
const buildVer = document.querySelector<HTMLMetaElement>('meta[name="hoshisora-build"]')?.content.trim() ?? '';
const canvas2d = document.getElementById('map-2d') as HTMLCanvasElement;
let canvas3d = document.getElementById('map-3d') as HTMLCanvasElement;
const dimLabel = document.getElementById('dim-label') as HTMLElement;
const dimList = document.getElementById('dim-list') as HTMLElement;
const dimMenu = document.getElementById('dim-menu') as HTMLElement;
const layerDayBtn = document.getElementById('layer-day') as HTMLButtonElement;
const layerNightBtn = document.getElementById('layer-night') as HTMLButtonElement;
const netherRoofRow = document.getElementById('nether-roof-row') as HTMLElement;
const netherRoofToggle = document.getElementById('nether-roof-toggle') as HTMLInputElement;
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
const toastEl = document.getElementById('toast') as HTMLElement;

let meta: MapMetaResponse = DEFAULT_META;
let markers: PublicMarker[] = [];
let players: BrowserPlayer[] = [];
let followUuid: string | null = null;
let pickedLoc: { dim: string; x: number; z: number } | null = null;
let bridge3d: Bridge3DController | null = null;
let viewModeSeq = 0;
let hashTimer: number | null = null;
let viewSaveTimer: number | null = null;
let toastTimer: number | null = null;
let viewYaw = 0.7;
let viewPitch = 0.55;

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
    history.replaceState(null, '', formatHash(state));
  }, 220);
}

function scheduleViewPersist(): void {
  if (viewSaveTimer !== null) clearTimeout(viewSaveTimer);
  viewSaveTimer = window.setTimeout(() => {
    viewSaveTimer = null;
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
  }, 250);
}

function clearPicked(): void {
  pickedLoc = null;
  pickPill.hidden = true;
  map2d.setPickedLocation(null);
}

function setPicked(x: number, z: number): void {
  const bx = Math.round(x);
  const bz = Math.round(z);
  pickedLoc = { dim: state.dim, x: bx, z: bz };
  pickCoords.textContent = `X ${bx}, Z ${bz}`;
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

function syncLayerControls(): void {
  const dm = currentDimMeta();
  const isNether = dm.slug === 'the_nether' && dm.has_nether_roof;
  netherRoofRow.hidden = !isNether;
  if (!isNether && state.layer === 2) state.layer = 0;

  netherRoofToggle.checked = state.layer === 2;
  layerDayBtn.setAttribute('aria-pressed', String(state.layer === 0));
  layerNightBtn.setAttribute('aria-pressed', String(state.layer === 1));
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
        jumpTo({ dim: p.dimension, x: p.x, y: p.y, z: p.z }, true);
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
      if (target) {
        jumpTo({ dim: target.dimension, x: target.x, y: target.y, z: target.z }, true);
      } else {
        stopFollowing();
      }
    }
    map2d.requestDraw();
  },
  onMarkersRevision: () => void fetchMarkers(),
});

const tools = initTools({
  getState: () => ({ dim: state.dim, x: state.x, y: state.y, z: state.z, zoom: state.zoom }),
  is3dMode: () => state.mode === '3d',
  exit3dMode: () => { void setViewMode('2d'); },
  focusActiveMap: () => (state.mode === '3d' ? canvas3d : canvas2d).focus(),
  onRulerActivate: () => clearPicked(),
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
        return;
      }
    }
    stopFollowing();
    jumpTo(t);
  },
  onRulerChange: (pts) => map2d.setRuler(pts),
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

function stopFollowing(): void {
  followUuid = null;
  followName.textContent = '';
  followPill.hidden = true;
}
followStop.addEventListener('click', stopFollowing);
pickClose.addEventListener('click', clearPicked);
pick3dBtn.addEventListener('click', () => {
  if (!pickedLoc) return;
  const target = pickedLoc;
  clearPicked();
  state.dim = target.dim;
  state.x = target.x;
  state.z = target.z;
  void setViewMode('3d');
});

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
    });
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
  applyStateToActiveView();
}

function switchDimension(slug: string): void {
  if (slug === state.dim) return;
  stopFollowing();
  clearPicked();
  withViewTransition(() => {
    state.dim = slug;
    tools.refreshRuler();
    applyStateToActiveView();
  }, state.mode === '2d' ? canvas2d : canvas3d);
}

async function setViewMode(mode: ViewMode): Promise<void> {
  if (mode === state.mode) return;
  state.mode = mode;
  const seq = ++viewModeSeq;

  if (mode === '3d') {
    clearPicked();
    viewModeBtn.disabled = true;
    viewModeBtn.textContent = 'Loading 3D…';
    try {
      const bridgePath = buildVer ? `./bridge3d.js?v=${encodeURIComponent(buildVer)}` : './bridge3d.js';
      const bridgeUrl = new URL(bridgePath, import.meta.url).href;
      const mod = (await import(/* @vite-ignore */ bridgeUrl)) as typeof import('./bridge3d');
      if (seq !== viewModeSeq || state.mode !== '3d') return;

      canvas2d.hidden = true;
      canvas3d.hidden = false;
      controls3dHint.hidden = false;
      touch3dPad.hidden = false;
      viewModeBtn.textContent = '2D View';
      viewModeBtn.disabled = false;
      canvas3d.focus();

      const ctrl = await mod.mountBridge3D({
        canvas: canvas3d,
        base,
        assetsRev: meta.assets_revision,
        buildVer,
        dim: state.dim,
        x: state.x,
        y: state.y,
        z: state.z,
        yaw: viewYaw,
        pitch: viewPitch,
        night: state.layer === 1,
        maxRadius: Math.min(2, meta.max_3d_chunk_radius || 2),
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
    } catch (err) {
      if (seq !== viewModeSeq) return;
      viewModeBtn.disabled = false;
      viewModeBtn.textContent = '3D View';
      canvas3d.hidden = true;
      canvas2d.hidden = false;
      controls3dHint.hidden = true;
      touch3dPad.hidden = true;
      state.mode = '2d';
      showToast(err instanceof Error ? err.message : 'Failed to initialize 3D view');
    }
  } else {
    bridge3d?.destroy();
    bridge3d = null;
    canvas3d.hidden = true;
    canvas2d.hidden = false;
    controls3dHint.hidden = true;
    touch3dPad.hidden = true;
    viewModeBtn.textContent = '3D View';
    viewModeBtn.disabled = false;
    canvas2d.focus();
    applyStateToActiveView();
  }
  scheduleHashSync();
  scheduleViewPersist();
}

viewModeBtn.addEventListener('click', () => {
  void setViewMode(state.mode === '2d' ? '3d' : '2d');
});

layerDayBtn.addEventListener('click', () => {
  state.layer = 0;
  applyStateToActiveView();
});
layerNightBtn.addEventListener('click', () => {
  state.layer = 1;
  applyStateToActiveView();
});
netherRoofToggle.addEventListener('change', () => {
  state.layer = netherRoofToggle.checked ? 2 : 0;
  applyStateToActiveView();
});

async function fetchMarkers(): Promise<void> {
  try {
    const res = await fetch(`${base}/api/v1/markers`);
    if (!res.ok) return;
    const data = await res.json();
    markers = Array.isArray(data) ? data : (data.markers ?? []);
    map2d.setMarkers(markers);
  } catch {
    // Offline or not served yet
  }
}

async function boot(): Promise<void> {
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
    }
  } catch {
    // Fallback to DEFAULT_META if server offline
  }

  const dm = currentDimMeta();
  map2d.setLimits(dm.min_zoom, dm.max_zoom, meta.world_border);
  renderDimMenu();
  renderPlayersList();
  syncLayerControls();
  map2d.setView(state.dim, state.x, state.z, state.zoom, state.layer);
  updateCoordsReadout(state.x, state.z);

  live.start();
  void fetchMarkers();

  const initialMode = initialHash?.mode ?? savedView?.mode ?? '2d';
  if (initialMode === '3d') {
    await setViewMode('3d');
  }
}

void boot();
