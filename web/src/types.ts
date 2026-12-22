export type LayerId = 0 | 1 | 2;
export type ViewMode = '2d' | '3d';

export function normalizeViewMode(mode: ViewMode, max3dRadius?: number): ViewMode {
  return mode === '3d' && max3dRadius === 0 ? '2d' : mode;
}

export type ConnectionMode = 'ws' | 'sse' | 'offline';
export type ControlMode = 'orbit' | 'invert' | 'spectate';
export type FullbrightMode = 'auto' | 'on' | 'off';
export type LodPreset = 'off' | 'near' | 'med' | 'far';
export type QualityPreset = 'low' | 'balanced' | 'ultra';

export interface UiConfig {
  title: string;
  default_3d_radius: number;
  default_3d_lod: LodPreset;
  default_3d_quality: QualityPreset;
  default_3d_camera: ControlMode;
  default_fly_speed: number;
}

export interface Settings3D {
  radius: number;
  controlMode: ControlMode;
  fullbright: FullbrightMode;
  lodPreset: LodPreset;
  quality: QualityPreset;
  flySpeed: number;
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

export interface AtlasMeta {
  atlas_width: number;
  atlas_height: number;
  tile_size: number;
  cell_size: number;
  gutter: number;
  grid_cols: number;
  grid_rows: number;
  tile_count: number;
  model_count: number;
  state_count: number;
  resolved_states: number;
  resolved_percent: number;
}

export const DEFAULT_ATLAS_META: AtlasMeta = {
  atlas_width: 0,
  atlas_height: 0,
  tile_size: 16,
  cell_size: 32,
  gutter: 8,
  grid_cols: 0,
  grid_rows: 0,
  tile_count: 0,
  model_count: 0,
  state_count: 0,
  resolved_states: 0,
  resolved_percent: 0,
};

export function normalizeAtlasMeta(meta?: Partial<AtlasMeta> | null): AtlasMeta {
  const out: AtlasMeta = { ...DEFAULT_ATLAS_META, ...(meta ?? {}) };
  if (!Number.isFinite(out.tile_size) || out.tile_size <= 0) out.tile_size = 16;
  if (!Number.isFinite(out.cell_size) || out.cell_size <= 0) out.cell_size = 32;
  if (!Number.isFinite(out.gutter) || out.gutter < 0) out.gutter = 8;
  if (!Number.isFinite(out.atlas_width) || out.atlas_width <= 0) out.atlas_width = 0;
  if (!Number.isFinite(out.atlas_height) || out.atlas_height <= 0) out.atlas_height = 0;
  if (!Number.isFinite(out.grid_cols) || out.grid_cols <= 0) {
    out.grid_cols = out.atlas_width > 0 ? Math.floor(out.atlas_width / out.cell_size) : 0;
  }
  if (!Number.isFinite(out.grid_rows) || out.grid_rows <= 0) {
    out.grid_rows = out.atlas_height > 0 ? Math.floor(out.atlas_height / out.cell_size) : 0;
  }
  return out;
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
  ui?: UiConfig;
  atlas_meta?: AtlasMeta;
}

export interface PublicMarker {
  id: string;
  label: string;
  dimension: string;
  x: number;
  y: number;
  z: number;
  kind: string;
  category?: string;
  color?: string | null;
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
  y?: number;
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

const isControlMode = (v: unknown): v is ControlMode =>
  v === 'orbit' || v === 'invert' || v === 'spectate';
const isFullbrightMode = (v: unknown): v is FullbrightMode =>
  v === 'auto' || v === 'on' || v === 'off';
const isLodPreset = (v: unknown): v is LodPreset =>
  v === 'off' || v === 'near' || v === 'med' || v === 'far';
const isQualityPreset = (v: unknown): v is QualityPreset =>
  v === 'low' || v === 'balanced' || v === 'ultra';

export function sanitizeHexColor(raw: string | null | undefined): string | null {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  return /^#[0-9a-fA-F]{6}$/.test(trimmed) ? trimmed.toLowerCase() : null;
}

export function clampFlySpeed(speed: number): number {
  if (!Number.isFinite(speed)) return 1.0;
  const clamped = Math.min(3.0, Math.max(0.5, speed));
  return Math.round(clamped * 10) / 10;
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

export function parse3dSettings(
  raw: string | null,
  maxRadius: number,
  serverUi?: Partial<UiConfig>,
): Settings3D {
  const cap = Number.isFinite(maxRadius) ? Math.max(1, Math.trunc(maxRadius)) : 8;
  const defaults: Settings3D = {
    radius:
      typeof serverUi?.default_3d_radius === 'number'
        ? clamp3dSettingRadius(serverUi.default_3d_radius, cap)
        : Math.min(2, cap),
    controlMode: isControlMode(serverUi?.default_3d_camera) ? serverUi.default_3d_camera : 'orbit',
    fullbright: 'auto',
    lodPreset: isLodPreset(serverUi?.default_3d_lod) ? serverUi.default_3d_lod : 'med',
    quality: isQualityPreset(serverUi?.default_3d_quality) ? serverUi.default_3d_quality : 'balanced',
    flySpeed: typeof serverUi?.default_fly_speed === 'number' ? clampFlySpeed(serverUi.default_fly_speed) : 1.0,
  };
  if (!raw) return defaults;
  try {
    const v = JSON.parse(raw) as Partial<Settings3D>;
    if (!v || typeof v !== 'object') return defaults;
    return {
      radius:
        typeof v.radius === 'number' && Number.isFinite(v.radius)
          ? clamp3dSettingRadius(v.radius, cap)
          : defaults.radius,
      controlMode: isControlMode(v.controlMode) ? v.controlMode : defaults.controlMode,
      fullbright: isFullbrightMode(v.fullbright) ? v.fullbright : defaults.fullbright,
      lodPreset: isLodPreset(v.lodPreset) ? v.lodPreset : defaults.lodPreset,
      quality: isQualityPreset(v.quality) ? v.quality : defaults.quality,
      flySpeed: typeof v.flySpeed === 'number' && Number.isFinite(v.flySpeed) ? clampFlySpeed(v.flySpeed) : defaults.flySpeed,
    };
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

export function parseHash(hash: string): Partial<CameraState & { yaw: number; pitch: number }> | null {
  const clean = hash.startsWith('#') ? hash.slice(1) : hash;
  if (!clean) return null;
  const parts = clean.split(':');
  if (parts.length < 3 || !parts[0]) return null;

  const out: Partial<CameraState & { yaw: number; pitch: number }> = { dim: normalizeDimSlug(parts[0]) };
  const nums = parts.slice(1, 5).map(Number);

  // Support #dim:x:y:z:zoom:3d[:yaw:pitch] as well as short #dim:x:z
  if (parts.length >= 4 && Number.isFinite(nums[0]) && Number.isFinite(nums[1]) && Number.isFinite(nums[2])) {
    out.x = nums[0];
    out.y = nums[1];
    out.z = nums[2];
    if (Number.isFinite(nums[3])) out.zoom = nums[3];
    if (parts[5] === '3d' || parts[5] === '2d') out.mode = parts[5];
    if (parts[5] === '3d' && parts.length >= 8) {
      const yaw = Number(parts[6]);
      const pitch = Number(parts[7]);
      if (Number.isFinite(yaw)) out.yaw = yaw;
      if (Number.isFinite(pitch)) out.pitch = pitch;
    }
  } else if (Number.isFinite(nums[0]) && Number.isFinite(nums[1])) {
    out.x = nums[0];
    out.z = nums[1];
  }
  return out;
}

export function formatHash(
  s: Pick<CameraState, 'dim' | 'x' | 'y' | 'z' | 'zoom' | 'mode'> & { yaw?: number; pitch?: number },
): string {
  const zoom = Math.round(s.zoom * 100) / 100;
  const head = `#${s.dim}:${Math.round(s.x)}:${Math.round(s.y)}:${Math.round(s.z)}:${zoom}:${s.mode}`;
  if (s.mode === '3d' && s.yaw !== undefined && s.pitch !== undefined && Number.isFinite(s.yaw) && Number.isFinite(s.pitch)) {
    return `${head}:${Math.round(s.yaw * 100) / 100}:${Math.round(s.pitch * 100) / 100}`;
  }
  return head;
}
