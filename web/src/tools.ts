import type { Bookmark, BrowserPlayer, PublicMarker, RulerPoint } from './types';
import { normalizeDimSlug } from './types';

const BOOKMARKS_KEY = 'hoshisora-maps:bookmarks:v1';

export interface RulerMetrics {
  points: number;
  euclidean: number;
  manhattan: number;
  areaBlocks: number;
  areaChunks: number;
  portalLabel: string | null;
  portalX: number;
  portalZ: number;
}

export function calcRulerMetrics(points: RulerPoint[], dimSlug: string): RulerMetrics {
  let euclidean = 0;
  let manhattan = 0;
  for (let i = 1; i < points.length; i++) {
    const dx = points[i]!.x - points[i - 1]!.x;
    const dz = points[i]!.z - points[i - 1]!.z;
    euclidean += Math.hypot(dx, dz);
    manhattan += Math.abs(dx) + Math.abs(dz);
  }

  let area2 = 0;
  if (points.length >= 3) {
    for (let i = 0; i < points.length; i++) {
      const a = points[i]!;
      const b = points[(i + 1) % points.length]!;
      area2 += a.x * b.z - b.x * a.z;
    }
  }
  const areaBlocks = Math.abs(area2) / 2;

  const last = points[points.length - 1];
  let portalLabel: string | null = null;
  let portalX = 0;
  let portalZ = 0;
  if (last) {
    if (dimSlug === 'overworld') {
      portalLabel = 'Nether (÷8)';
      portalX = Math.round(last.x / 8);
      portalZ = Math.round(last.z / 8);
    } else if (dimSlug === 'the_nether') {
      portalLabel = 'Overworld (×8)';
      portalX = Math.round(last.x * 8);
      portalZ = Math.round(last.z * 8);
    }
  }

  return {
    points: points.length,
    euclidean,
    manhattan,
    areaBlocks,
    areaChunks: areaBlocks / 256,
    portalLabel,
    portalX,
    portalZ,
  };
}

export function parseCoordQuery(q: string): { x: number; y?: number; z: number } | null {
  const nums = q
    .trim()
    .split(/[\s,]+/)
    .filter(Boolean)
    .map(Number);
  if (nums.length === 2 && nums.every(Number.isFinite)) {
    return { x: nums[0]!, z: nums[1]! };
  }
  if (nums.length === 3 && nums.every(Number.isFinite)) {
    return { x: nums[0]!, y: nums[1]!, z: nums[2]! };
  }
  return null;
}

export function loadBookmarks(): Bookmark[] {
  try {
    const raw = localStorage.getItem(BOOKMARKS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveBookmarks(items: Bookmark[]): void {
  try {
    localStorage.setItem(BOOKMARKS_KEY, JSON.stringify(items));
  } catch {
    // Ignore storage quota errors
  }
}

export interface ToolsDeps {
  getState: () => { dim: string; x: number; y: number; z: number; zoom: number };
  is3dMode: () => boolean;
  focusActiveMap: () => void;
  onRulerActivate?: () => void;
  onBookmarksChange?: () => void;
  getMarkers: () => PublicMarker[];
  getPlayers: () => BrowserPlayer[];
  jumpTo: (target: { dim?: string; x: number; y?: number; z: number; zoom?: number; followUuid?: string }) => void;
  onRulerChange: (points: RulerPoint[]) => void;
  showToast: (msg: string) => void;
}

export function initTools(deps: ToolsDeps): {
  isRulerActive: () => boolean;
  addRulerPoint: (x: number, z: number, y?: number) => void;
  undoRulerPoint: () => void;
  refreshRuler: () => void;
  getRulerPoints: () => readonly RulerPoint[];
  getBookmarks: () => readonly Bookmark[];
} {
  let rulerActive = false;
  let rulerPoints: RulerPoint[] = [];
  let bookmarks = loadBookmarks();

  const rulerBtn = document.getElementById('ruler-btn') as HTMLButtonElement;
  const rulerCard = document.getElementById('ruler-card') as HTMLElement;
  const rulerHelp = rulerCard.querySelector<HTMLElement>('.ruler-help');
  const rulerStats = document.getElementById('ruler-stats') as HTMLElement;
  const rulerUndo = document.getElementById('ruler-undo') as HTMLButtonElement;
  const rulerClear = document.getElementById('ruler-clear') as HTMLButtonElement;
  const rulerDone = document.getElementById('ruler-done') as HTMLButtonElement;

  const renderRuler = () => {
    deps.onRulerChange(rulerPoints);
    if (!rulerActive) {
      rulerCard.hidden = true;
      return;
    }
    rulerCard.hidden = false;
    if (rulerHelp) {
      rulerHelp.textContent = deps.is3dMode()
        ? 'Click terrain to add points · Right-click to undo · Esc or Done to finish'
        : 'Click map to add points · Right-click to undo · Esc or Done to finish';
    }
    const m = calcRulerMetrics(rulerPoints, deps.getState().dim);
    const rows: Array<[string, string]> = [
      ['Points', String(m.points)],
      ['Euclidean', `${m.euclidean.toFixed(1)} b`],
      ['Manhattan', `${Math.round(m.manhattan)} b`],
      ['Area', `${Math.round(m.areaBlocks)} b² (${m.areaChunks.toFixed(1)} ch²)`],
    ];
    if (m.portalLabel) rows.push([m.portalLabel, `${m.portalX}, ${m.portalZ}`]);
    rulerStats.replaceChildren(
      ...rows.flatMap(([k, v]) => {
        const dt = document.createElement('dt');
        dt.textContent = k;
        const dd = document.createElement('dd');
        dd.textContent = v;
        return [dt, dd];
      }),
    );
  };

  const setRulerActive = (active: boolean) => {
    if (rulerActive === active) return;
    rulerActive = active;
    rulerBtn.setAttribute('aria-pressed', String(rulerActive));
    if (rulerActive) {
      deps.onRulerActivate?.();
    }
    renderRuler();
  };

  const undoRulerPoint = () => {
    if (rulerPoints.length === 0) return;
    rulerPoints.pop();
    renderRuler();
  };

  rulerBtn.addEventListener('click', () => {
    setRulerActive(!rulerActive);
  });
  rulerUndo.addEventListener('click', undoRulerPoint);
  rulerClear.addEventListener('click', () => {
    rulerPoints = [];
    renderRuler();
  });
  rulerDone.addEventListener('click', () => {
    setRulerActive(false);
    deps.focusActiveMap();
  });

  // Bookmarks
  const bmForm = document.getElementById('bookmark-form') as HTMLFormElement;
  const bmInput = document.getElementById('bookmark-name') as HTMLInputElement;
  const bmList = document.getElementById('bookmarks-list') as HTMLUListElement;
  const bmPanel = document.getElementById('bookmarks-panel') as HTMLElement;

  const renderBookmarks = () => {
    if (bookmarks.length === 0) {
      const li = document.createElement('li');
      li.className = 'muted';
      li.textContent = 'No bookmarks saved yet.';
      bmList.replaceChildren(li);
      return;
    }
    bmList.replaceChildren(
      ...bookmarks.map((b) => {
        const li = document.createElement('li');
        li.className = 'item-row';
        const go = document.createElement('button');
        go.type = 'button';
        go.className = 'list-btn';
        go.textContent = `${b.label} (${b.dim} ${Math.round(b.x)}, ${Math.round(b.z)})`;
        go.addEventListener('click', () => {
          deps.jumpTo({ dim: b.dim, x: b.x, y: b.y, z: b.z, zoom: b.zoom });
          bmPanel.hidePopover?.();
        });
        const del = document.createElement('button');
        del.type = 'button';
        del.className = 'mini-btn';
        del.setAttribute('aria-label', `Delete bookmark ${b.label}`);
        del.textContent = '✕';
        del.addEventListener('click', () => {
          bookmarks = bookmarks.filter((x) => x.id !== b.id);
          saveBookmarks(bookmarks);
          renderBookmarks();
          deps.onBookmarksChange?.();
        });
        li.append(go, del);
        return li;
      }),
    );
  };
  renderBookmarks();

  bmForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const label = bmInput.value.trim();
    if (!label) return;
    const s = deps.getState();
    bookmarks.unshift({
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      label,
      dim: s.dim,
      x: Math.round(s.x),
      y: Math.round(s.y),
      z: Math.round(s.z),
      zoom: s.zoom,
    });
    saveBookmarks(bookmarks);
    bmInput.value = '';
    renderBookmarks();
    deps.onBookmarksChange?.();
    deps.showToast(`Saved "${label}"`);
  });

  // Share button
  document.getElementById('share-btn')?.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(location.href);
      deps.showToast('Shareable URL copied');
    } catch {
      deps.showToast(location.hash || '#overworld:0:64:0:0:2d');
    }
  });

  // Search modal (<dialog closedby="any">)
  const dialog = document.getElementById('search-dialog') as HTMLDialogElement;
  const searchBtn = document.getElementById('search-btn') as HTMLButtonElement;
  const searchInput = document.getElementById('search-input') as HTMLInputElement;
  const searchResults = document.getElementById('search-results') as HTMLUListElement;

  if (!('closedBy' in HTMLDialogElement.prototype)) {
    let outsideDown = false;
    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    dialog.addEventListener('pointerdown', (e) => { outsideDown = isOutside(e); });
    dialog.addEventListener('pointerup', (e) => {
      if (outsideDown && isOutside(e)) dialog.close();
    });
  }
  const releaseSearchFocus = () => {
    searchInput.blur();
    searchBtn.blur();
    if (document.activeElement instanceof HTMLElement && document.activeElement !== document.body) {
      document.activeElement.blur();
    }
    deps.focusActiveMap();
  };

  dialog.addEventListener('close', () => {
    dialog.returnValue = '';
    releaseSearchFocus();
    queueMicrotask(() => {
      if (!dialog.open) releaseSearchFocus();
    });
  });

  let topSearchAction: (() => void) | null = null;

  const renderSearch = () => {
    const q = searchInput.value.trim().toLowerCase();
    const items: Array<{ title: string; meta: string; run: () => void }> = [];

    const coords = parseCoordQuery(q);
    if (coords) {
      items.push({
        title: `Jump to ${coords.x}, ${coords.y !== undefined ? `${coords.y}, ` : ''}${coords.z}`,
        meta: deps.getState().dim,
        run: () => deps.jumpTo(coords),
      });
    }

    for (const p of deps.getPlayers()) {
      if (!q || p.name.toLowerCase().includes(q)) {
        items.push({
          title: p.name,
          meta: `Player · ${p.dimension} (${Math.round(p.x)}, ${Math.round(p.z)})`,
          run: () => deps.jumpTo({ dim: p.dimension, x: p.x, y: p.y, z: p.z, followUuid: p.uuid }),
        });
      }
    }

    for (const m of deps.getMarkers()) {
      if (!q || m.label.toLowerCase().includes(q)) {
        const dim = normalizeDimSlug(m.dimension);
        items.push({
          title: m.label,
          meta: `Marker · ${dim} (${Math.round(m.x)}, ${Math.round(m.z)})`,
          run: () => deps.jumpTo({ dim, x: m.x, y: m.y, z: m.z }),
        });
      }
    }

    for (const b of bookmarks) {
      if (!q || b.label.toLowerCase().includes(q)) {
        items.push({
          title: b.label,
          meta: `Bookmark · ${b.dim} (${b.x}, ${b.z})`,
          run: () => deps.jumpTo({ dim: b.dim, x: b.x, y: b.y, z: b.z, zoom: b.zoom }),
        });
      }
    }

    topSearchAction = items[0]?.run ?? null;

    if (items.length === 0) {
      const li = document.createElement('li');
      li.className = 'muted';
      li.textContent = 'Type X Z coordinates, a player name, or a marker.';
      searchResults.replaceChildren(li);
      return;
    }

    searchResults.replaceChildren(
      ...items.slice(0, 20).map((item) => {
        const li = document.createElement('li');
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'list-btn';
        const s = document.createElement('span');
        s.textContent = item.title;
        const m = document.createElement('span');
        m.className = 'muted';
        m.textContent = item.meta;
        btn.append(s, m);
        btn.addEventListener('click', () => {
          dialog.close();
          item.run();
        });
        li.append(btn);
        return li;
      }),
    );
  };

  const openSearch = () => {
    if (!dialog.open) dialog.showModal();
    renderSearch();
    searchInput.focus();
    searchInput.select();
  };

  searchBtn.addEventListener('click', openSearch);
  searchInput.addEventListener('input', renderSearch);
  searchInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.isComposing && topSearchAction) {
      e.preventDefault();
      const action = topSearchAction;
      dialog.close();
      action();
    }
  });
  window.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      openSearch();
      return;
    }
    if (e.key === 'Escape' && rulerActive && !dialog.open) {
      let hasPopover = false;
      try {
        hasPopover = document.querySelector('[popover]:popover-open') !== null;
      } catch {
        hasPopover = false;
      }
      if (!hasPopover) {
        e.preventDefault();
        setRulerActive(false);
        deps.focusActiveMap();
      }
    }
  });

  return {
    isRulerActive: () => rulerActive,
    addRulerPoint: (x, z, y) => {
      rulerPoints.push({
        x: Math.round(x),
        z: Math.round(z),
        ...(y !== undefined && Number.isFinite(y) ? { y: Math.round(y * 10) / 10 } : {}),
      });
      renderRuler();
    },
    undoRulerPoint,
    refreshRuler: renderRuler,
    getRulerPoints: () => rulerPoints,
    getBookmarks: () => bookmarks,
  };
}
