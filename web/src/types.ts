export type LayerId = 0 | 1 | 2;
export type ViewMode = '2d' | '3d';
export type ConnectionMode = 'ws' | 'sse' | 'offline';
export type ControlMode = 'orbit' | 'invert' | 'spectate';
export type FullbrightMode = 'auto' | 'on' | 'off';
export type LodPreset = 'off' | 'near' | 'med' | 'far';

export interface Settings3D {
  radius: number;
  controlMode: ControlMode;
  fullbright: FullbrightMode;
  lodPreset: LodPreset;
}

export interface DimensionMeta {
  id: string;
  slug: string;
  name: string;
  has_nether_roof: boolean;
  min_zoom: number;
  max_zoom: number;
}

export interface SpawnPos {
  x: number;
  y: number;
  z: number;
}

export interface WorldBorderInfo {
  center_x: number;
  center_z: number;
  size: number;
}

export interface MapMetaResponse {
  version: string;
  base_path: string;
  dimensions: DimensionMeta[];
  spawn: SpawnPos;
  world_border: WorldBorderInfo;
  assets_revision: string;
  max_3d_chunk_radius: number;
  enable_3d_lod?: boolean;
  max_3d_lod_level?: number;
}

export interface PublicMarker {
  id: string;
  label: string;
  dimension: string;
  x: number;
  y: number;
  z: number;
  kind: string;
}

export interface BrowserPlayer {
  uuid: string;
  name: string;
  dimension: string;
  x: number;
  y: number;
  z: number;
  yaw: number;
  pitch: number;
  skin_hash: string | null;
}

export interface BrowserLiveEvent {
  tick: number;
  markers_revision: number;
  players: BrowserPlayer[];
}

export interface Bookmark {
  id: string;
  label: string;
  dim: string;
  x: number;
  y: number;
  z: number;
  zoom: number;
}

export interface RulerPoint {
  x: number;
  z: number;
}

export interface CameraState {
  dim: string;
  x: number;
  y: number;
  z: number;
  zoom: number;
  mode: ViewMode;
  layer: LayerId;
}

export interface SavedView {
  dim: string;
  mode: ViewMode;
  x: number;
  y: number;
  z: number;
  zoom: number;
  yaw: number;
  pitch: number;
}

export function clamp3dSettingRadius(radius: number, maxRadius: number): number {
  const cap = Number.isFinite(maxRadius) ? Math.max(1, Math.trunc(maxRadius)) : 8;
  if (!Number.isFinite(radius)) return Math.min(2, cap);
  return Math.min(cap, Math.max(1, Math.trunc(radius)));
}

export function lodPresetLevel(preset: LodPreset): number {
  return preset === 'near' ? 1 : preset === 'med' ? 2 : preset === 'far' ? 3 : 0;
}

export function clampLodPreset(preset: LodPreset, maxLodLevel: number): LodPreset {
  const maxL = Number.isFinite(maxLodLevel) ? Math.max(0, Math.trunc(maxLodLevel)) : 0;
  const need = lodPresetLevel(preset);
  if (need === 0 || maxL <= 0) return 'off';
  if (need <= maxL) return preset;
  return maxL >= 3 ? 'far' : maxL === 2 ? 'med' : 'near';
}

export function parse3dSettings(raw: string | null, maxRadius: number): Settings3D {
  const cap = Number.isFinite(maxRadius) ? Math.max(1, Math.trunc(maxRadius)) : 8;
  const defaults: Settings3D = {
    radius: Math.min(2, cap),
    controlMode: 'orbit',
    fullbright: 'auto',
    lodPreset: 'med',
  };
  if (!raw) return defaults;
  try {
    const v = JSON.parse(raw) as Partial<Settings3D>;
    if (!v || typeof v !== 'object') return defaults;
    const controlMode: ControlMode =
      v.controlMode === 'orbit' || v.controlMode === 'invert' || v.controlMode === 'spectate'
        ? v.controlMode
        : defaults.controlMode;
    const fullbright: FullbrightMode =
      v.fullbright === 'auto' || v.fullbright === 'on' || v.fullbright === 'off'
        ? v.fullbright
        : defaults.fullbright;
    const lodPreset: LodPreset =
      v.lodPreset === 'off' || v.lodPreset === 'near' || v.lodPreset === 'med' || v.lodPreset === 'far'
        ? v.lodPreset
        : defaults.lodPreset;
    const radius =
      typeof v.radius === 'number' && Number.isFinite(v.radius)
        ? clamp3dSettingRadius(v.radius, cap)
        : defaults.radius;
    return { radius, controlMode, fullbright, lodPreset };
  } catch {
    return defaults;
  }
}

export function parseSavedView(raw: string | null): SavedView | null {
  if (!raw) return null;
  try {
    const v = JSON.parse(raw) as Partial<SavedView>;
    if (!v || typeof v !== 'object') return null;
    if (typeof v.dim !== 'string' || !v.dim.trim()) return null;
    if (v.mode !== '2d' && v.mode !== '3d') return null;
    const nums = [v.x, v.y, v.z, v.zoom, v.yaw, v.pitch];
    if (!nums.every((n) => typeof n === 'number' && Number.isFinite(n))) return null;
    return {
      dim: normalizeDimSlug(v.dim),
      mode: v.mode,
      x: v.x!,
      y: v.y!,
      z: v.z!,
      zoom: v.zoom!,
      yaw: v.yaw!,
      pitch: v.pitch!,
    };
  } catch {
    return null;
  }
}

export function getBasePath(doc: Document = document): string {
  const meta = doc.querySelector<HTMLMetaElement>('meta[name="hoshisora-base"]');
  const raw = meta?.content.trim() ?? '';
  if (!raw || raw === '/') return '';
  return raw.endsWith('/') ? raw.slice(0, -1) : raw;
}

export function normalizeDimSlug(raw: string): string {
  const s = raw.trim();
  switch (s) {
    case 'minecraft:overworld':
    case 'overworld':
      return 'overworld';
    case 'minecraft:the_nether':
    case 'the_nether':
    case 'nether':
    case 'DIM-1':
      return 'the_nether';
    case 'minecraft:the_end':
    case 'the_end':
    case 'end':
    case 'DIM1':
      return 'the_end';
    default:
      return s.replace(/[:/]/g, '_');
  }
}

export function parseHash(hash: string): Partial<CameraState> | null {
  const clean = hash.startsWith('#') ? hash.slice(1) : hash;
  if (!clean) return null;
  const parts = clean.split(':');
  if (parts.length < 3 || !parts[0]) return null;

  const out: Partial<CameraState> = { dim: normalizeDimSlug(parts[0]) };
  const nums = parts.slice(1, 5).map(Number);

  // Support #dim:x:y:z:zoom:mode as well as short #dim:x:z
  if (parts.length >= 4 && Number.isFinite(nums[0]) && Number.isFinite(nums[1]) && Number.isFinite(nums[2])) {
    out.x = nums[0];
    out.y = nums[1];
    out.z = nums[2];
    if (Number.isFinite(nums[3])) out.zoom = nums[3];
    if (parts[5] === '3d' || parts[5] === '2d') out.mode = parts[5];
  } else if (Number.isFinite(nums[0]) && Number.isFinite(nums[1])) {
    out.x = nums[0];
    out.z = nums[1];
  }
  return out;
}

export function formatHash(s: Pick<CameraState, 'dim' | 'x' | 'y' | 'z' | 'zoom' | 'mode'>): string {
  const zoom = Math.round(s.zoom * 100) / 100;
  return `#${s.dim}:${Math.round(s.x)}:${Math.round(s.y)}:${Math.round(s.z)}:${zoom}:${s.mode}`;
}
