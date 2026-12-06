pub mod cache;
pub mod lod;

pub use cache::ByteLruCache;
pub use lod::LodBuilder;

use hoshisora_protocol::{
    AIR_MODEL_ID, DimensionId, FilteredChunkShell, FilteredSection, HIDDEN_SOLID_MODEL_ID,
    HiddenZone, ProtocolError, TintKind,
};
use mc_anvil::{AnvilError, ChunkData, ChunkSection, RegionFile};
use polymer_assets::AssetRegistry;
use std::collections::{BTreeMap, HashMap};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;
use thiserror::Error;

pub const H3DB_MAGIC: [u8; 4] = *b"H3DB";
pub const DEFAULT_MAX_CACHE_BYTES: usize = 64 * 1024 * 1024;
const VOXELS_PER_SECTION: usize = 4096;
const LIGHT_BYTES_PER_SECTION: usize = 2048;
const BIOMES_PER_SECTION: usize = 64;
const ZSTD_LEVEL: i32 = 3;
const NETHER_CUT_START_Y: i32 = 122;
pub(crate) const OVERWORLD_SURFACE_DEPTH: i32 = 16;

#[inline]
pub(crate) fn read_nibble(buf: &[u8], idx: usize) -> u8 {
    let byte = buf[idx >> 1];
    if idx & 1 == 0 {
        byte & 0x0F
    } else {
        (byte >> 4) & 0x0F
    }
}

pub(crate) fn compute_overworld_surface_y(chunk: &ChunkData, assets: &AssetRegistry) -> [i32; 256] {
    let mut order: Vec<usize> = (0..chunk.sections.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(chunk.sections[i].y));

    let has_sky = chunk.sections.iter().any(|s| s.sky_light.is_some());
    let max_sky_sec = chunk
        .sections
        .iter()
        .filter(|s| s.sky_light.is_some())
        .map(|s| s.y)
        .max()
        .or_else(|| chunk.sections.iter().map(|s| s.y).max());

    let mut open_to_sky = [true; 256];
    let mut consecutive_non_opaque = [0u16; 256];
    let mut surface_y = [i32::MIN; 256];

    for idx_sec in order {
        let sec = &chunk.sections[idx_sec];
        let sec_bot = i32::from(sec.y) * 16;
        let default_sky = if has_sky && max_sky_sec.is_some_and(|m| sec.y > m) {
            15u8
        } else {
            0u8
        };

        if sec.block_indices.is_empty() || sec.block_palette.is_empty() {
            for col in 0..256usize {
                consecutive_non_opaque[col] = consecutive_non_opaque[col].saturating_add(16);
                if sec_bot >= 62 && consecutive_non_opaque[col] >= 16 {
                    open_to_sky[col] = true;
                }
            }
            if has_sky && (sec.sky_light.is_some() || default_sky > 0) {
                for lz in 0..16usize {
                    for lx in 0..16usize {
                        let col = (lz << 4) | lx;
                        let sky = sec
                            .sky_light
                            .as_deref()
                            .and_then(|arr| (col < arr.len() * 2).then(|| read_nibble(arr, col)))
                            .unwrap_or(default_sky);
                        if sky > 0 {
                            open_to_sky[col] = true;
                        }
                    }
                }
            }
            continue;
        }

        let palette_flags: Vec<(bool, bool)> = sec
            .block_palette
            .iter()
            .map(|bs| {
                let id = if bs.properties.is_empty() {
                    assets.lookup_id(&bs.name)
                } else {
                    assets.lookup_id(&bs.canonical_key())
                };
                let lut = assets.lut_by_id(id);
                (lut.is_opaque, lut.is_water)
            })
            .collect();

        for ly in (0..16usize).rev() {
            let wy = sec_bot + ly as i32;
            for lz in 0..16usize {
                for lx in 0..16usize {
                    let col = (lz << 4) | lx;
                    let idx = (ly << 8) | col;
                    let (opaque, is_water) = sec
                        .block_indices
                        .get(idx)
                        .and_then(|&pi| palette_flags.get(usize::from(pi)).copied())
                        .unwrap_or((false, false));
                    if !opaque {
                        consecutive_non_opaque[col] = consecutive_non_opaque[col].saturating_add(1);
                        let sky = if has_sky {
                            sec.sky_light
                                .as_deref()
                                .and_then(|arr| {
                                    (idx < arr.len() * 2).then(|| read_nibble(arr, idx))
                                })
                                .unwrap_or(default_sky)
                        } else {
                            0
                        };
                        if (has_sky && sky > 0)
                            || (is_water && wy >= 40)
                            || (wy >= 62 && consecutive_non_opaque[col] >= 16)
                        {
                            open_to_sky[col] = true;
                        }
                    } else {
                        consecutive_non_opaque[col] = 0;
                        if open_to_sky[col] {
                            surface_y[col] = wy;
                            open_to_sky[col] = false;
                        }
                    }
                }
            }
        }
    }

    surface_y
}

pub(crate) fn region_range_max_mtime(
    world_dir: &Path,
    dim: &DimensionId,
    min_cx: i64,
    max_cx: i64,
    min_cz: i64,
    max_cz: i64,
) -> Result<Option<i64>, SlicerError> {
    let min_rx = min_cx.div_euclid(32);
    let max_rx = max_cx.div_euclid(32);
    let min_rz = min_cz.div_euclid(32);
    let max_rz = max_cz.div_euclid(32);

    let region_dir = dim.region_dir(world_dir);
    let mut max_mtime: Option<i64> = None;
    for rz in min_rz..=max_rz {
        for rx in min_rx..=max_rx {
            let path = region_dir.join(format!("r.{rx}.{rz}.mca"));
            match std::fs::metadata(&path) {
                Ok(meta) if meta.is_file() => {
                    let mt = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map_or(0, |d| d.as_nanos().min(i64::MAX as u128) as i64);
                    max_mtime = Some(max_mtime.map_or(mt, |prev| prev.max(mt)));
                }
                Ok(_) => {}
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(SlicerError::Io(e)),
            }
        }
    }
    Ok(max_mtime)
}

fn cache_entry_with_mtime(mtime: i64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&mtime.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn cache_entry_matches(entry: &[u8], expected_mtime: i64) -> Option<&[u8]> {
    (entry.len() >= 8 && i64::from_le_bytes(entry[..8].try_into().ok()?) == expected_mtime)
        .then(|| &entry[8..])
}

#[derive(Debug, Error)]
pub enum SlicerError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("anvil error: {0}")]
    Anvil(#[from] AnvilError),
    #[error("protocol error: {0}")]
    Protocol(#[from] ProtocolError),
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("invalid 3D chunk radius")]
    InvalidRadius,
    #[error("invalid LOD level: {0}")]
    InvalidLevel(u8),
    #[error("zstd compression error: {0}")]
    Zstd(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum SliceCacheKey {
    Area { dim: String, cx: i32, cz: i32, r: u8 },
    Tile { dim: String, tx: i32, tz: i32 },
}

/// On-demand 3D chunk extractor with server-side Anti-X-Ray surface exposure filtering,
/// `HiddenZone` column masking, `zstd` compression, and a byte-bounded RAM LRU cache.
pub struct ChunkSlicer {
    world_dir: PathBuf,
    assets: Arc<AssetRegistry>,
    hidden_zones: Vec<HiddenZone>,
    max_radius: u8,
    cache: Mutex<ByteLruCache<SliceCacheKey>>,
}

impl ChunkSlicer {
    #[must_use]
    pub fn new(
        world_dir: impl Into<PathBuf>,
        assets: Arc<AssetRegistry>,
        hidden_zones: Vec<HiddenZone>,
        max_radius: u8,
    ) -> Self {
        Self::with_max_cache_bytes(
            world_dir,
            assets,
            hidden_zones,
            max_radius,
            DEFAULT_MAX_CACHE_BYTES,
        )
    }

    #[must_use]
    pub fn with_max_cache_bytes(
        world_dir: impl Into<PathBuf>,
        assets: Arc<AssetRegistry>,
        hidden_zones: Vec<HiddenZone>,
        max_radius: u8,
        max_cache_bytes: usize,
    ) -> Self {
        Self {
            world_dir: world_dir.into(),
            assets,
            hidden_zones,
            max_radius,
            cache: Mutex::new(ByteLruCache::new(max_cache_bytes)),
        }
    }

    #[must_use]
    pub fn max_radius(&self) -> u8 {
        self.max_radius
    }

    #[must_use]
    pub fn cache_len(&self) -> usize {
        self.cache.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    #[must_use]
    pub fn cache_bytes(&self) -> usize {
        self.cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .total_bytes()
    }

    pub fn clear_cache(&self) {
        self.cache.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }

    pub fn slice_area(
        &self,
        dim: &DimensionId,
        center_cx: i32,
        center_cz: i32,
        radius: u8,
    ) -> Result<Vec<u8>, SlicerError> {
        let r = radius.min(self.max_radius);
        let side = usize::from(r) * 2 + 1;
        if side.saturating_mul(side) > usize::from(u16::MAX) {
            return Err(SlicerError::InvalidRadius);
        }

        let border_r = i64::from(r) + 1;
        let mtime_tag = region_range_max_mtime(
            &self.world_dir,
            dim,
            i64::from(center_cx) - border_r,
            i64::from(center_cx) + border_r,
            i64::from(center_cz) - border_r,
            i64::from(center_cz) + border_r,
        )?
        .unwrap_or(i64::MIN);

        let cache_key = SliceCacheKey::Area {
            dim: dim.as_id().to_string(),
            cx: center_cx,
            cz: center_cz,
            r,
        };
        if let Some(hit) = self
            .cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&cache_key)
            .and_then(|entry| cache_entry_matches(&entry, mtime_tag).map(ToOwned::to_owned))
        {
            return Ok(hit);
        }

        let grid = ChunkGrid::load(&self.world_dir, dim, &self.assets, center_cx, center_cz, r)?;

        let payload = if r == 0 {
            let shell = self
                .filter_chunk(&grid, dim, center_cx, center_cz)
                .unwrap_or(FilteredChunkShell {
                    cx: center_cx,
                    cz: center_cz,
                    min_section: 0,
                    sections: Vec::new(),
                });
            shell.encode()?
        } else {
            let r_i32 = i32::from(r);
            let mut shells = Vec::new();
            for dz in -r_i32..=r_i32 {
                let Some(cz) = center_cz.checked_add(dz) else {
                    continue;
                };
                for dx in -r_i32..=r_i32 {
                    let Some(cx) = center_cx.checked_add(dx) else {
                        continue;
                    };
                    if let Some(shell) = self.filter_chunk(&grid, dim, cx, cz) {
                        shells.push(shell);
                    }
                }
            }
            encode_h3db(&shells)?
        };

        let compressed =
            zstd::bulk::compress(&payload, ZSTD_LEVEL).map_err(|e| SlicerError::Zstd(e.to_string()))?;

        self.cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(cache_key, cache_entry_with_mtime(mtime_tag, &compressed));

        Ok(compressed)
    }

    pub fn slice_tile(
        &self,
        dim: &DimensionId,
        tx: i32,
        tz: i32,
    ) -> Result<Option<Vec<u8>>, SlicerError> {
        let core_min_cx = i64::from(tx) * 4;
        let core_max_cx = core_min_cx + 3;
        let core_min_cz = i64::from(tz) * 4;
        let core_max_cz = core_min_cz + 3;

        let mtime_tag = region_range_max_mtime(
            &self.world_dir,
            dim,
            core_min_cx - 2,
            core_max_cx + 2,
            core_min_cz - 2,
            core_max_cz + 2,
        )?
        .unwrap_or(i64::MIN);

        let cache_key = SliceCacheKey::Tile {
            dim: dim.as_id().to_string(),
            tx,
            tz,
        };
        if let Some(hit) = self
            .cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&cache_key)
            && let Some(payload) = cache_entry_matches(&hit, mtime_tag)
        {
            return Ok((!payload.is_empty()).then(|| payload.to_vec()));
        }

        // 1-chunk halo for cross-tile meshing plus 1 outer border chunk for Anti-X-Ray neighbor checks.
        let grid = ChunkGrid::load_rect(
            &self.world_dir,
            dim,
            &self.assets,
            core_min_cx - 2,
            core_max_cx + 2,
            core_min_cz - 2,
            core_max_cz + 2,
        )?;

        let has_core = (core_min_cz..=core_max_cz)
            .any(|cz| (core_min_cx..=core_max_cx).any(|cx| grid.get(cx, cz).is_some()));
        if !has_core {
            self.cache
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(cache_key, cache_entry_with_mtime(mtime_tag, &[]));
            return Ok(None);
        }

        let mut shells = Vec::new();
        for cz64 in (core_min_cz - 1)..=(core_max_cz + 1) {
            let Ok(cz) = i32::try_from(cz64) else {
                continue;
            };
            for cx64 in (core_min_cx - 1)..=(core_max_cx + 1) {
                let Ok(cx) = i32::try_from(cx64) else {
                    continue;
                };
                if let Some(shell) = self.filter_chunk(&grid, dim, cx, cz) {
                    shells.push(shell);
                }
            }
        }

        let payload = encode_h3db(&shells)?;
        let compressed =
            zstd::bulk::compress(&payload, ZSTD_LEVEL).map_err(|e| SlicerError::Zstd(e.to_string()))?;

        self.cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(cache_key, cache_entry_with_mtime(mtime_tag, &compressed));

        Ok(Some(compressed))
    }

    pub fn sample_surface_y(
        &self,
        dim: &DimensionId,
        wx: i32,
        wz: i32,
        cut_nether_roof: bool,
    ) -> Result<Option<i32>, SlicerError> {
        if self.hidden_zones.iter().any(|z| z.contains(dim, wx, wz)) {
            return Ok(None);
        }

        let cx = wx.div_euclid(16);
        let cz = wz.div_euclid(16);
        let lx = wx.rem_euclid(16) as usize;
        let lz = wz.rem_euclid(16) as usize;
        let rx = cx.div_euclid(32);
        let rz = cz.div_euclid(32);

        let mca_path = dim
            .region_dir(&self.world_dir)
            .join(format!("r.{rx}.{rz}.mca"));
        let region = match RegionFile::open(&mca_path) {
            Ok(rf) => rf,
            Err(AnvilError::Io(e)) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(AnvilError::InvalidHeader) => return Ok(None),
            Err(e) => return Err(SlicerError::Anvil(e)),
        };

        let Some(chunk) = region.read_chunk(cx.rem_euclid(32) as u8, cz.rem_euclid(32) as u8)? else {
            return Ok(None);
        };
        if !chunk.is_full() {
            return Ok(None);
        }

        let mut order: Vec<usize> = (0..chunk.sections.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(chunk.sections[i].y));

        let is_nether_cut = *dim == DimensionId::TheNether && cut_nether_roof;
        let mut seen_cavity = false;
        let mut prev_sec_bot = NETHER_CUT_START_Y + 1;

        let section_air = |sec: &mc_anvil::ChunkSection| -> Vec<bool> {
            sec.block_palette
                .iter()
                .map(|bs| {
                    self.assets
                        .lut_by_id(self.assets.lookup_id(&bs.canonical_key()))
                        .is_air
                })
                .collect()
        };

        for idx in order {
            let sec = &chunk.sections[idx];
            let sec_bot = i32::from(sec.y) * 16;
            if is_nether_cut {
                if sec_bot > NETHER_CUT_START_Y {
                    continue;
                }
                let clamped_top = (sec_bot + 15).min(NETHER_CUT_START_Y);
                if clamped_top < prev_sec_bot - 1 {
                    seen_cavity = true;
                }
                prev_sec_bot = sec_bot;
                if sec.block_indices.is_empty() || sec.block_palette.is_empty() {
                    seen_cavity = true;
                    continue;
                }
                let is_air = section_air(sec);
                let ly_hi = (clamped_top - sec_bot) as usize;
                for ly in (0..=ly_hi).rev() {
                    let pal_idx = sec.block_indices[(ly << 8) | (lz << 4) | lx] as usize;
                    if is_air.get(pal_idx).copied().unwrap_or(true) {
                        seen_cavity = true;
                    } else if seen_cavity {
                        return Ok(Some(sec_bot + ly as i32 + 1));
                    }
                }
            } else {
                if sec.block_indices.is_empty() || sec.block_palette.is_empty() {
                    continue;
                }
                let is_air = section_air(sec);
                if is_air.iter().all(|&a| a) {
                    continue;
                }
                for ly in (0..16usize).rev() {
                    let pal_idx = sec.block_indices[(ly << 8) | (lz << 4) | lx] as usize;
                    if !is_air.get(pal_idx).copied().unwrap_or(true) {
                        return Ok(Some(sec_bot + ly as i32 + 1));
                    }
                }
            }
        }

        Ok(None)
    }

    fn filter_chunk(
        &self,
        grid: &ChunkGrid,
        dim: &DimensionId,
        cx: i32,
        cz: i32,
    ) -> Option<FilteredChunkShell> {
        let chunk = grid.get(i64::from(cx), i64::from(cz))?;
        let hidden_cols = compute_hidden_columns(&self.hidden_zones, dim, cx, cz);
        if hidden_cols.iter().all(|&h| h) {
            return None;
        }

        let colormaps = self.assets.colormaps();
        let default_biome_rgb = rgb_to_u32(colormaps.sample_tint("minecraft:plains", TintKind::Grass));
        let col_min_y = (*dim == DimensionId::Overworld)
            .then(|| grid.overworld_col_min_y(cx, cz))
            .flatten();
        let chunk_min_cut =
            col_min_y.and_then(|mins| mins.into_iter().filter(|&v| v != i32::MIN).min());
        let no_hidden_cols = hidden_cols.iter().all(|&h| !h);

        let mut filtered_sections = Vec::with_capacity(chunk.sections.len());
        for &(sy, raw_idx, ref resolved_palette) in &chunk.sections {
            let sec = &chunk.raw.sections[raw_idx];
            if resolved_palette.is_empty() || sec.block_indices.is_empty() {
                continue;
            }

            let sec_top_y = i32::from(sy) * 16 + 15;
            if chunk_min_cut.is_some_and(|m| sec_top_y < m - 1)
                && no_hidden_cols
                && sec
                    .sky_light
                    .as_deref()
                    .is_none_or(|arr| arr.iter().all(|&b| b == 0))
            {
                filtered_sections.push(FilteredSection {
                    y: sy,
                    palette: vec![HIDDEN_SOLID_MODEL_ID],
                    block_indices: Vec::new(),
                    skylight: Vec::new(),
                    blocklight: Vec::new(),
                    biome_tints: Vec::new(),
                });
                continue;
            }

            let mut out_palette = Vec::new();
            let mut palette_map: HashMap<u16, u16> = HashMap::new();
            let mut out_indices = vec![0u16; VOXELS_PER_SECTION];

            let mut sky = vec![0u8; LIGHT_BYTES_PER_SECTION];
            if let Some(src) = &sec.sky_light {
                let n = src.len().min(LIGHT_BYTES_PER_SECTION);
                sky[..n].copy_from_slice(&src[..n]);
            } else if chunk.max_sky_section.is_some_and(|max_y| sy > max_y) {
                sky.fill(0xFF);
            }

            let mut blk = vec![0u8; LIGHT_BYTES_PER_SECTION];
            if let Some(src) = &sec.block_light {
                let n = src.len().min(LIGHT_BYTES_PER_SECTION);
                blk[..n].copy_from_slice(&src[..n]);
            }

            let sec_bot_y = i32::from(sy) * 16;
            for ly in 0..16usize {
                let wy = sec_bot_y + ly as i32;
                for lz in 0..16usize {
                    for lx in 0..16usize {
                        let col = (lz << 4) | lx;
                        let idx = (ly << 8) | col;
                        let col_hidden = hidden_cols[col];
                        let filtered_id = if col_hidden {
                            clear_nibble(&mut sky, idx);
                            clear_nibble(&mut blk, idx);
                            AIR_MODEL_ID
                        } else if col_min_y
                            .is_some_and(|mins| mins[col] != i32::MIN && wy < mins[col])
                            && !grid.has_skylit_neighbor(cx, lx, wy, cz, lz)
                        {
                            clear_nibble(&mut sky, idx);
                            clear_nibble(&mut blk, idx);
                            HIDDEN_SOLID_MODEL_ID
                        } else {
                            let (orig_id, _) =
                                LoadedChunk::voxel_at(sec, resolved_palette, idx);
                            if orig_id != AIR_MODEL_ID
                                && all_neighbors_opaque(
                                    grid,
                                    sec,
                                    resolved_palette,
                                    cx,
                                    cz,
                                    sy,
                                    lx,
                                    ly,
                                    lz,
                                )
                            {
                                clear_nibble(&mut sky, idx);
                                clear_nibble(&mut blk, idx);
                                HIDDEN_SOLID_MODEL_ID
                            } else {
                                orig_id
                            }
                        };

                        let pal_idx = *palette_map.entry(filtered_id).or_insert_with(|| {
                            let pi = out_palette.len() as u16;
                            out_palette.push(filtered_id);
                            pi
                        });
                        out_indices[idx] = pal_idx;
                    }
                }
            }

            if out_palette.len() == 1 && out_palette[0] == AIR_MODEL_ID {
                continue;
            }
            if out_palette.len() == 1 && out_palette[0] == HIDDEN_SOLID_MODEL_ID {
                filtered_sections.push(FilteredSection {
                    y: sy,
                    palette: out_palette,
                    block_indices: Vec::new(),
                    skylight: Vec::new(),
                    blocklight: Vec::new(),
                    biome_tints: Vec::new(),
                });
                continue;
            }

            if sky.iter().all(|&b| b == 0) {
                sky.clear();
            }
            if blk.iter().all(|&b| b == 0) {
                blk.clear();
            }

            let biome_tints = if !sec.biome_palette.is_empty()
                && sec.biome_indices.len() >= BIOMES_PER_SECTION
            {
                let biome_rgbs: Vec<u32> = sec
                    .biome_palette
                    .iter()
                    .map(|b| rgb_to_u32(colormaps.sample_tint(b, TintKind::Grass)))
                    .collect();
                let mut tints = Vec::with_capacity(BIOMES_PER_SECTION);
                for cell in 0..BIOMES_PER_SECTION {
                    let bx = cell & 3;
                    let bz = (cell >> 2) & 3;
                    let cell_fully_hidden = (0..4usize).all(|dz| {
                        (0..4usize).all(|dx| hidden_cols[((bz * 4 + dz) << 4) | (bx * 4 + dx)])
                    });
                    let rgb = if cell_fully_hidden {
                        default_biome_rgb
                    } else {
                        sec.biome_indices
                            .get(cell)
                            .and_then(|&bi| biome_rgbs.get(usize::from(bi)).copied())
                            .unwrap_or(default_biome_rgb)
                    };
                    tints.push(rgb);
                }
                tints
            } else {
                Vec::new()
            };

            filtered_sections.push(FilteredSection {
                y: sy,
                palette: out_palette,
                block_indices: out_indices,
                skylight: sky,
                blocklight: blk,
                biome_tints,
            });
        }

        if filtered_sections.is_empty() {
            return None;
        }
        Some(FilteredChunkShell {
            cx,
            cz,
            min_section: filtered_sections[0].y,
            sections: filtered_sections,
        })
    }
}

fn encode_h3db(shells: &[FilteredChunkShell]) -> Result<Vec<u8>, SlicerError> {
    let count = u16::try_from(shells.len()).map_err(|_| SlicerError::InvalidRadius)?;
    let mut out = Vec::with_capacity(6 + shells.len() * 1024);
    out.extend_from_slice(&H3DB_MAGIC);
    out.extend_from_slice(&count.to_le_bytes());
    for shell in shells {
        let encoded = shell.encode()?;
        let len =
            u32::try_from(encoded.len()).map_err(|_| ProtocolError::TooLarge(encoded.len()))?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&encoded);
    }
    Ok(out)
}

type LoadedSectionEntry = (i8, usize, Vec<(u16, bool)>);

struct LoadedChunk {
    raw: ChunkData,
    /// Sorted ascending by section `y`: `(y, raw_section_idx, resolved (model_id, is_opaque))`.
    sections: Vec<LoadedSectionEntry>,
    max_sky_section: Option<i8>,
    surface_y: Option<[i32; 256]>,
}

impl LoadedChunk {
    fn from_chunk_data(raw: ChunkData, assets: &AssetRegistry, is_overworld: bool) -> Self {
        let max_sky_section = raw
            .sections
            .iter()
            .filter(|s| s.sky_light.is_some())
            .map(|s| s.y)
            .max()
            .or_else(|| raw.sections.iter().map(|s| s.y).max());

        let mut sections: Vec<LoadedSectionEntry> = raw
            .sections
            .iter()
            .enumerate()
            .map(|(idx, sec)| {
                let palette = sec
                    .block_palette
                    .iter()
                    .map(|state| {
                        let id = assets.lookup_id(&state.canonical_key());
                        let is_opaque = assets.lut_by_id(id).is_opaque;
                        (id, is_opaque)
                    })
                    .collect();
                (sec.y, idx, palette)
            })
            .collect();
        sections.sort_by_key(|(y, _, _)| *y);
        sections.dedup_by_key(|(y, _, _)| *y);
        let surface_y = is_overworld.then(|| compute_overworld_surface_y(&raw, assets));

        Self {
            raw,
            sections,
            max_sky_section,
            surface_y,
        }
    }

    #[inline]
    fn section(&self, sy: i8) -> Option<(&ChunkSection, &[(u16, bool)])> {
        let pos = self.sections.binary_search_by_key(&sy, |(y, _, _)| *y).ok()?;
        let (_, raw_idx, ref palette) = self.sections[pos];
        Some((&self.raw.sections[raw_idx], palette.as_slice()))
    }

    #[inline]
    fn voxel_at(sec: &ChunkSection, palette: &[(u16, bool)], idx: usize) -> (u16, bool) {
        if palette.is_empty() || sec.block_indices.is_empty() {
            return (AIR_MODEL_ID, false);
        }
        sec.block_indices
            .get(idx)
            .and_then(|&pi| palette.get(usize::from(pi)).copied())
            .unwrap_or((AIR_MODEL_ID, false))
    }
}

struct ChunkGrid {
    min_cx: i64,
    min_cz: i64,
    width: usize,
    height: usize,
    chunks: Vec<Option<LoadedChunk>>,
}

impl ChunkGrid {
    fn load(
        world_dir: &Path,
        dim: &DimensionId,
        assets: &AssetRegistry,
        center_cx: i32,
        center_cz: i32,
        radius: u8,
    ) -> Result<Self, SlicerError> {
        let border_r = i64::from(radius) + 1;
        let min_cx = i64::from(center_cx) - border_r;
        let max_cx = i64::from(center_cx) + border_r;
        let min_cz = i64::from(center_cz) - border_r;
        let max_cz = i64::from(center_cz) + border_r;
        Self::load_rect(world_dir, dim, assets, min_cx, max_cx, min_cz, max_cz)
    }

    fn load_rect(
        world_dir: &Path,
        dim: &DimensionId,
        assets: &AssetRegistry,
        min_cx: i64,
        max_cx: i64,
        min_cz: i64,
        max_cz: i64,
    ) -> Result<Self, SlicerError> {
        let width = max_cx
            .checked_sub(min_cx)
            .and_then(|d| d.checked_add(1))
            .and_then(|w| usize::try_from(w).ok())
            .ok_or(SlicerError::InvalidRadius)?;
        let height = max_cz
            .checked_sub(min_cz)
            .and_then(|d| d.checked_add(1))
            .and_then(|h| usize::try_from(h).ok())
            .ok_or(SlicerError::InvalidRadius)?;
        let total = width.checked_mul(height).ok_or(SlicerError::InvalidRadius)?;

        let mut by_region: BTreeMap<(i32, i32), Vec<(i32, i32)>> = BTreeMap::new();
        for cz64 in min_cz..=max_cz {
            let Ok(cz) = i32::try_from(cz64) else {
                continue;
            };
            for cx64 in min_cx..=max_cx {
                let Ok(cx) = i32::try_from(cx64) else {
                    continue;
                };
                let region_key = (cx.div_euclid(32), cz.div_euclid(32));
                by_region.entry(region_key).or_default().push((cx, cz));
            }
        }

        let mut chunks: Vec<Option<LoadedChunk>> = (0..total).map(|_| None).collect();
        let region_dir = dim.region_dir(world_dir);

        let is_overworld = *dim == DimensionId::Overworld;
        for ((rx, rz), coords) in by_region {
            let mca_path = region_dir.join(format!("r.{rx}.{rz}.mca"));
            let region = match RegionFile::open(&mca_path) {
                Ok(rf) => rf,
                Err(AnvilError::Io(e)) if e.kind() == ErrorKind::NotFound => continue,
                Err(AnvilError::InvalidHeader) => continue,
                Err(e) => return Err(SlicerError::Anvil(e)),
            };

            for (cx, cz) in coords {
                let lx = cx.rem_euclid(32) as u8;
                let lz = cz.rem_euclid(32) as u8;
                let Some(chunk) = region.read_chunk(lx, lz)? else {
                    continue;
                };
                if !chunk.is_full() {
                    continue;
                }
                let gx = usize::try_from(i64::from(cx) - min_cx).unwrap();
                let gz = usize::try_from(i64::from(cz) - min_cz).unwrap();
                chunks[gz * width + gx] =
                    Some(LoadedChunk::from_chunk_data(chunk, assets, is_overworld));
            }
        }

        Ok(Self {
            min_cx,
            min_cz,
            width,
            height,
            chunks,
        })
    }

    #[inline]
    fn get(&self, cx: i64, cz: i64) -> Option<&LoadedChunk> {
        let gx = cx
            .checked_sub(self.min_cx)
            .and_then(|v| usize::try_from(v).ok())?;
        let gz = cz
            .checked_sub(self.min_cz)
            .and_then(|v| usize::try_from(v).ok())?;
        if gx >= self.width || gz >= self.height {
            return None;
        }
        self.chunks[gz * self.width + gx].as_ref()
    }

    #[inline]
    fn is_opaque(&self, cx: i64, lx: usize, wy: i32, cz: i64, lz: usize) -> bool {
        let Some(chunk) = self.get(cx, cz) else {
            // Conservatively treat missing/unloaded neighbor chunks as opaque so buried blocks at borders never leak.
            return true;
        };
        let Ok(sy) = i8::try_from(wy.div_euclid(16)) else {
            return false;
        };
        let Some((sec, palette)) = chunk.section(sy) else {
            // Missing section inside a loaded full chunk represents air.
            return false;
        };
        let ly = wy.rem_euclid(16) as usize;
        let idx = (ly << 8) | (lz << 4) | lx;
        LoadedChunk::voxel_at(sec, palette, idx).1
    }

    fn overworld_col_min_y(&self, cx: i32, cz: i32) -> Option<[i32; 256]> {
        let cx64 = i64::from(cx);
        let cz64 = i64::from(cz);
        self.get(cx64, cz64)?.surface_y?;

        let mut mins = [i32::MIN; 256];
        for lz in 0..16usize {
            for lx in 0..16usize {
                let mut local_min = i32::MAX;
                for dz in -1i32..=1 {
                    let nz_raw = lz as i32 + dz;
                    let (ncz, nlz) = if nz_raw < 0 {
                        (cz64 - 1, 15usize)
                    } else if nz_raw >= 16 {
                        (cz64 + 1, 0usize)
                    } else {
                        (cz64, nz_raw as usize)
                    };
                    for dx in -1i32..=1 {
                        let nx_raw = lx as i32 + dx;
                        let (ncx, nlx) = if nx_raw < 0 {
                            (cx64 - 1, 15usize)
                        } else if nx_raw >= 16 {
                            (cx64 + 1, 0usize)
                        } else {
                            (cx64, nx_raw as usize)
                        };
                        let Some(sy_arr) = self.get(ncx, ncz).and_then(|c| c.surface_y.as_ref())
                        else {
                            continue;
                        };
                        let sy = sy_arr[(nlz << 4) | nlx];
                        if sy != i32::MIN {
                            local_min = local_min.min(sy);
                        }
                    }
                }
                if local_min != i32::MAX {
                    mins[(lz << 4) | lx] = local_min.saturating_sub(OVERWORLD_SURFACE_DEPTH);
                }
            }
        }
        Some(mins)
    }

    #[inline]
    fn sky_light_at(&self, cx: i64, lx: usize, wy: i32, cz: i64, lz: usize) -> u8 {
        let Some(chunk) = self.get(cx, cz) else {
            return 0;
        };
        let Ok(sy) = i8::try_from(wy.div_euclid(16)) else {
            return 0;
        };
        let default_sky = if chunk.max_sky_section.is_some_and(|m| sy > m) {
            15
        } else {
            0
        };
        let Some((sec, _)) = chunk.section(sy) else {
            return default_sky;
        };
        let ly = wy.rem_euclid(16) as usize;
        let idx = (ly << 8) | (lz << 4) | lx;
        sec.sky_light
            .as_deref()
            .and_then(|arr| (idx < arr.len() * 2).then(|| read_nibble(arr, idx)))
            .unwrap_or(default_sky)
    }

    #[inline]
    fn has_skylit_neighbor(&self, cx: i32, lx: usize, wy: i32, cz: i32, lz: usize) -> bool {
        let cx64 = i64::from(cx);
        let cz64 = i64::from(cz);
        let (nx_m, cx_m) = if lx > 0 { (lx - 1, cx64) } else { (15, cx64 - 1) };
        let (nx_p, cx_p) = if lx < 15 { (lx + 1, cx64) } else { (0, cx64 + 1) };
        let (nz_m, cz_m) = if lz > 0 { (lz - 1, cz64) } else { (15, cz64 - 1) };
        let (nz_p, cz_p) = if lz < 15 { (lz + 1, cz64) } else { (0, cz64 + 1) };

        self.sky_light_at(cx64, lx, wy, cz64, lz) > 0
            || self.sky_light_at(cx_m, nx_m, wy, cz64, lz) > 0
            || self.sky_light_at(cx_p, nx_p, wy, cz64, lz) > 0
            || self.sky_light_at(cx64, lx, wy, cz_m, nz_m) > 0
            || self.sky_light_at(cx64, lx, wy, cz_p, nz_p) > 0
            || self.sky_light_at(cx64, lx, wy - 1, cz64, lz) > 0
            || self.sky_light_at(cx64, lx, wy + 1, cz64, lz) > 0
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn all_neighbors_opaque(
    grid: &ChunkGrid,
    sec: &ChunkSection,
    palette: &[(u16, bool)],
    cx: i32,
    cz: i32,
    sy: i8,
    lx: usize,
    ly: usize,
    lz: usize,
) -> bool {
    if (1..15).contains(&lx) && (1..15).contains(&ly) && (1..15).contains(&lz) {
        let idx = (ly << 8) | (lz << 4) | lx;
        return LoadedChunk::voxel_at(sec, palette, idx - 1).1
            && LoadedChunk::voxel_at(sec, palette, idx + 1).1
            && LoadedChunk::voxel_at(sec, palette, idx - 16).1
            && LoadedChunk::voxel_at(sec, palette, idx + 16).1
            && LoadedChunk::voxel_at(sec, palette, idx - 256).1
            && LoadedChunk::voxel_at(sec, palette, idx + 256).1;
    }

    let cx_i64 = i64::from(cx);
    let cz_i64 = i64::from(cz);
    let wy = i32::from(sy) * 16 + i32::try_from(ly).unwrap();

    let (nx_m, cx_m) = if lx > 0 { (lx - 1, cx_i64) } else { (15, cx_i64 - 1) };
    let (nx_p, cx_p) = if lx < 15 { (lx + 1, cx_i64) } else { (0, cx_i64 + 1) };
    let (nz_m, cz_m) = if lz > 0 { (lz - 1, cz_i64) } else { (15, cz_i64 - 1) };
    let (nz_p, cz_p) = if lz < 15 { (lz + 1, cz_i64) } else { (0, cz_i64 + 1) };

    grid.is_opaque(cx_m, nx_m, wy, cz_i64, lz)
        && grid.is_opaque(cx_p, nx_p, wy, cz_i64, lz)
        && grid.is_opaque(cx_i64, lx, wy, cz_m, nz_m)
        && grid.is_opaque(cx_i64, lx, wy, cz_p, nz_p)
        && grid.is_opaque(cx_i64, lx, wy - 1, cz_i64, lz)
        && grid.is_opaque(cx_i64, lx, wy + 1, cz_i64, lz)
}

pub(crate) fn compute_hidden_columns(
    hidden_zones: &[HiddenZone],
    dim: &DimensionId,
    cx: i32,
    cz: i32,
) -> [bool; 256] {
    let mut hidden = [false; 256];
    let zones: Vec<&HiddenZone> = hidden_zones
        .iter()
        .filter(|z| z.intersects_chunk(dim, cx, cz))
        .collect();
    if zones.is_empty() {
        return hidden;
    }

    let base_x = cx.saturating_mul(16);
    let base_z = cz.saturating_mul(16);
    for lz in 0..16usize {
        let wz = base_z.saturating_add(lz as i32);
        for lx in 0..16usize {
            let wx = base_x.saturating_add(lx as i32);
            if zones.iter().any(|z| z.contains(dim, wx, wz)) {
                hidden[(lz << 4) | lx] = true;
            }
        }
    }
    hidden
}

#[inline]
fn clear_nibble(buf: &mut [u8], idx: usize) {
    let shift = (idx & 1) * 4;
    buf[idx / 2] &= !(0x0F << shift);
}

#[inline]
fn rgb_to_u32(rgb: [u8; 3]) -> u32 {
    (u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2])
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastnbt::{ByteArray, LongArray};
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use hoshisora_protocol::{BlockAppearanceEntry, BlockAppearanceManifest, VisualKind};
    use serde::Serialize;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "hoshisora_chunk_slicer_{prefix}_{}_{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Serialize)]
    struct TestChunk<'a> {
        #[serde(rename = "DataVersion")]
        data_version: i32,
        #[serde(rename = "xPos")]
        x_pos: i32,
        #[serde(rename = "yPos")]
        y_pos: i32,
        #[serde(rename = "zPos")]
        z_pos: i32,
        #[serde(rename = "Status")]
        status: &'a str,
        sections: Vec<TestSection<'a>>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        block_entities: Vec<TestBlockEntity<'a>>,
    }

    #[derive(Serialize)]
    struct TestBlockEntity<'a> {
        id: &'a str,
        x: i32,
        y: i32,
        z: i32,
        secret_note: &'a str,
    }

    #[derive(Serialize)]
    struct TestSection<'a> {
        #[serde(rename = "Y")]
        y: i8,
        block_states: TestBlockStates<'a>,
        biomes: TestBiomes<'a>,
        #[serde(rename = "SkyLight")]
        sky_light: ByteArray,
        #[serde(rename = "BlockLight")]
        block_light: ByteArray,
    }

    #[derive(Serialize)]
    struct TestBlockStates<'a> {
        palette: Vec<TestBlockEntry<'a>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        data: Option<LongArray>,
    }

    #[derive(Clone, Serialize)]
    struct TestBlockEntry<'a> {
        #[serde(rename = "Name")]
        name: &'a str,
    }

    #[derive(Serialize)]
    struct TestBiomes<'a> {
        palette: Vec<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        data: Option<LongArray>,
    }

    fn pack_non_spanning(values: &[u16], bits: usize) -> Vec<i64> {
        let per_long = 64 / bits;
        let mut longs = vec![0u64; values.len().div_ceil(per_long)];
        let mask = (1u64 << bits) - 1;
        for (i, &val) in values.iter().enumerate() {
            let shift = (i % per_long) * bits;
            longs[i / per_long] |= (u64::from(val) & mask) << shift;
        }
        longs.into_iter().map(|w| w as i64).collect()
    }

    fn build_mca(chunks: &[(u8, u8, Vec<u8>)]) -> Vec<u8> {
        let mut buf = vec![0u8; 8192];
        for (lx, lz, nbt) in chunks {
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(nbt).unwrap();
            let payload = enc.finish().unwrap();

            let idx = usize::from(*lx) + usize::from(*lz) * 32;
            let sector_offset = (buf.len() / 4096) as u32;
            let length = (1 + payload.len()) as u32;
            let total_bytes = 4 + 1 + payload.len();
            let sector_count = total_bytes.div_ceil(4096) as u8;

            buf.extend_from_slice(&length.to_be_bytes());
            buf.push(2); // zlib
            buf.extend_from_slice(&payload);
            let rem = buf.len() % 4096;
            if rem != 0 {
                buf.resize(buf.len() + (4096 - rem), 0);
            }

            let loc = (sector_offset << 8) | u32::from(sector_count);
            buf[idx * 4..idx * 4 + 4].copy_from_slice(&loc.to_be_bytes());
        }
        buf
    }

    fn decode_h3db(buf: &[u8]) -> Vec<FilteredChunkShell> {
        assert!(buf.len() >= 6);
        assert_eq!(&buf[0..4], &H3DB_MAGIC);
        let count = u16::from_le_bytes(buf[4..6].try_into().unwrap()) as usize;
        let mut pos = 6usize;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let shell = FilteredChunkShell::decode(&buf[pos..pos + len]).unwrap();
            pos += len;
            out.push(shell);
        }
        assert_eq!(pos, buf.len());
        out
    }

    fn nibble_at(buf: &[u8], idx: usize) -> u8 {
        if buf.is_empty() {
            return 0;
        }
        (buf[idx / 2] >> ((idx & 1) * 4)) & 0x0F
    }

    fn shell_voxel_at(shell: &FilteredChunkShell, sy: i8, lx: usize, ly: usize, lz: usize) -> u16 {
        let sec = shell.sections.iter().find(|s| s.y == sy).unwrap();
        let idx = (ly << 8) | (lz << 4) | lx;
        let pal_idx = sec.block_indices[idx] as usize;
        sec.palette[pal_idx]
    }

    fn build_test_assets() -> Arc<AssetRegistry> {
        let mut blocks = BTreeMap::new();
        blocks.insert(
            "minecraft:chest".into(),
            BlockAppearanceEntry {
                visual_kind: VisualKind::Vanilla,
                client_blockstate: None,
                model_id: None,
                textures: BTreeMap::from([("all".into(), "minecraft:block/oak_planks".into())]),
                tint: TintKind::None,
                light_emission: 0,
                opaque: false,
                waterlogged: false,
            },
        );
        blocks.insert(
            "minecraft:diamond_block".into(),
            BlockAppearanceEntry {
                visual_kind: VisualKind::Vanilla,
                client_blockstate: None,
                model_id: None,
                textures: BTreeMap::from([("all".into(), "minecraft:block/diamond_block".into())]),
                tint: TintKind::None,
                light_emission: 0,
                opaque: true,
                waterlogged: false,
            },
        );
        let manifest = BlockAppearanceManifest {
            schema_version: 1,
            mc_version: "26.2".into(),
            generated_at: 1_796_130_000,
            blocks,
        };
        Arc::new(AssetRegistry::build(None, None, Some(&manifest)).unwrap())
    }

    #[test]
    fn anti_xray_and_hidden_zone_strip_buried_and_secret_blocks() {
        let assets = build_test_assets();
        let stone_id = assets.lookup_id("minecraft:stone");
        let grass_id = assets.lookup_id("minecraft:grass_block");
        let diamond_ore_id = assets.lookup_id("minecraft:diamond_ore");
        let ancient_debris_id = assets.lookup_id("minecraft:ancient_debris");
        let chest_id = assets.lookup_id("minecraft:chest");
        let diamond_block_id = assets.lookup_id("minecraft:diamond_block");

        // Ensure every tested block has a distinct model ID and chest is genuinely non-opaque.
        assert_ne!(stone_id, grass_id);
        assert_ne!(diamond_ore_id, stone_id);
        assert_ne!(ancient_debris_id, stone_id);
        assert_ne!(chest_id, stone_id);
        assert_ne!(diamond_block_id, stone_id);
        assert!(!assets.lut_by_id(chest_id).is_opaque);

        // Palette: 0=stone, 1=grass_block, 2=diamond_ore, 3=ancient_debris, 4=chest, 5=diamond_block
        let palette = vec![
            TestBlockEntry { name: "minecraft:stone" },
            TestBlockEntry { name: "minecraft:grass_block" },
            TestBlockEntry { name: "minecraft:diamond_ore" },
            TestBlockEntry { name: "minecraft:ancient_debris" },
            TestBlockEntry { name: "minecraft:chest" },
            TestBlockEntry { name: "minecraft:diamond_block" },
        ];
        let mut indices = vec![0u16; VOXELS_PER_SECTION];
        for lz in 0..16usize {
            for lx in 0..16usize {
                indices[(15 << 8) | (lz << 4) | lx] = 1; // top surface grass_block
            }
        }
        // Buried ores and chest completely enclosed by stone (including chunk-border ore at (0, 5, 0))
        indices[(5 << 8) | (4 << 4) | 4] = 2; // diamond_ore
        indices[5 << 8] = 2; // diamond_ore on chunk edge adjacent to missing chunks
        indices[(5 << 8) | (6 << 4) | 6] = 3; // ancient_debris
        indices[(5 << 8) | (8 << 4) | 8] = 4; // chest (non-opaque!)
        // Exposed diamond_block inside HiddenZone column (12, 12)
        indices[(15 << 8) | (12 << 4) | 12] = 5;
        indices[(14 << 8) | (12 << 4) | 12] = 5;

        let sky_bytes = vec![0x77i8; LIGHT_BYTES_PER_SECTION];
        let blk_bytes = vec![0x99u8 as i8; LIGHT_BYTES_PER_SECTION];

        let nbt_c00 = fastnbt::to_bytes(&TestChunk {
            data_version: 4903,
            x_pos: 0,
            y_pos: 0,
            z_pos: 0,
            status: "minecraft:full",
            sections: vec![TestSection {
                y: 0,
                block_states: TestBlockStates {
                    palette: palette.clone(),
                    data: Some(LongArray::new(pack_non_spanning(&indices, 4))),
                },
                biomes: TestBiomes {
                    palette: vec!["minecraft:forest"],
                    data: None,
                },
                sky_light: ByteArray::new(sky_bytes.clone()),
                block_light: ByteArray::new(blk_bytes.clone()),
            }],
            block_entities: vec![TestBlockEntity {
                id: "minecraft:chest",
                x: 8,
                y: 5,
                z: 8,
                secret_note: "top_secret_loot",
            }],
        })
        .unwrap();

        // Adjacent neighbor chunk (1, 0) with stone below and grass on top
        let mut n_indices = vec![0u16; VOXELS_PER_SECTION];
        for lz in 0..16usize {
            for lx in 0..16usize {
                n_indices[(15 << 8) | (lz << 4) | lx] = 1;
            }
        }
        let nbt_c10 = fastnbt::to_bytes(&TestChunk {
            data_version: 4903,
            x_pos: 1,
            y_pos: 0,
            z_pos: 0,
            status: "minecraft:full",
            sections: vec![TestSection {
                y: 0,
                block_states: TestBlockStates {
                    palette: vec![
                        TestBlockEntry { name: "minecraft:stone" },
                        TestBlockEntry { name: "minecraft:grass_block" },
                    ],
                    data: Some(LongArray::new(pack_non_spanning(&n_indices, 4))),
                },
                biomes: TestBiomes {
                    palette: vec!["minecraft:plains"],
                    data: None,
                },
                sky_light: ByteArray::new(sky_bytes),
                block_light: ByteArray::new(blk_bytes),
            }],
            block_entities: Vec::new(),
        })
        .unwrap();

        let dir = TempDir::new("security");
        let region_dir = dir.0.join("dimensions/minecraft/overworld/region");
        std::fs::create_dir_all(&region_dir).unwrap();
        std::fs::write(
            region_dir.join("r.0.0.mca"),
            build_mca(&[(0, 0, nbt_c00), (1, 0, nbt_c10)]),
        )
        .unwrap();
        // 0-byte .mca file for negative coords must be skipped gracefully instead of failing.
        std::fs::write(region_dir.join("r.-1.-1.mca"), []).unwrap();

        let hidden_zones = vec![HiddenZone {
            dimension: DimensionId::Overworld,
            min_x: 12,
            max_x: 12,
            min_z: 12,
            max_z: 12,
        }];
        let slicer = ChunkSlicer::new(&dir.0, Arc::clone(&assets), hidden_zones, 4);

        let verify_shell = |shell: &FilteredChunkShell| {
            for sec in &shell.sections {
                assert!(!sec.palette.contains(&diamond_ore_id));
                assert!(!sec.palette.contains(&ancient_debris_id));
                assert!(!sec.palette.contains(&chest_id));
                assert!(!sec.palette.contains(&diamond_block_id));
                for &pi in &sec.block_indices {
                    let mid = sec.palette[pi as usize];
                    assert_ne!(mid, diamond_ore_id);
                    assert_ne!(mid, ancient_debris_id);
                    assert_ne!(mid, chest_id);
                    assert_ne!(mid, diamond_block_id);
                }
            }
        };

        // r = 0 -> H3D1 single chunk
        let compressed_r0 = slicer.slice_area(&DimensionId::Overworld, 0, 0, 0).unwrap();
        let raw_r0 = zstd::bulk::decompress(&compressed_r0, 4 * 1024 * 1024).unwrap();
        let shell_r0 = FilteredChunkShell::decode(&raw_r0).unwrap();
        assert_eq!(shell_r0.cx, 0);
        assert_eq!(shell_r0.cz, 0);
        verify_shell(&shell_r0);

        // Buried blocks became HIDDEN_SOLID_MODEL_ID with zeroed light nibbles
        for (lx, ly, lz) in [(4, 5, 4), (0, 5, 0), (6, 5, 6), (8, 5, 8)] {
            assert_eq!(shell_voxel_at(&shell_r0, 0, lx, ly, lz), HIDDEN_SOLID_MODEL_ID);
            let idx = (ly << 8) | (lz << 4) | lx;
            assert_eq!(nibble_at(&shell_r0.sections[0].skylight, idx), 0);
            assert_eq!(nibble_at(&shell_r0.sections[0].blocklight, idx), 0);
        }

        // HiddenZone column masked to AIR_MODEL_ID with zeroed light
        assert_eq!(shell_voxel_at(&shell_r0, 0, 12, 15, 12), AIR_MODEL_ID);
        assert_eq!(shell_voxel_at(&shell_r0, 0, 12, 14, 12), AIR_MODEL_ID);
        let hz_idx = (15 << 8) | (12 << 4) | 12;
        assert_eq!(nibble_at(&shell_r0.sections[0].skylight, hz_idx), 0);
        assert_eq!(nibble_at(&shell_r0.sections[0].blocklight, hz_idx), 0);

        // Exposed grass_block preserved (even at chunk boundary (0, 15, 0)) along with exposed light
        assert_eq!(shell_voxel_at(&shell_r0, 0, 1, 15, 1), grass_id);
        assert_eq!(shell_voxel_at(&shell_r0, 0, 0, 15, 0), grass_id);
        let grass_idx = (15 << 8) | (1 << 4) | 1;
        assert_eq!(nibble_at(&shell_r0.sections[0].skylight, grass_idx), 7);
        assert_eq!(nibble_at(&shell_r0.sections[0].blocklight, grass_idx), 9);
        assert_eq!(shell_r0.sections[0].biome_tints.len(), 64);

        // r = 1 -> H3DB bundle
        let compressed_r1 = slicer.slice_area(&DimensionId::Overworld, 0, 0, 1).unwrap();
        let raw_r1 = zstd::bulk::decompress(&compressed_r1, 8 * 1024 * 1024).unwrap();
        let shells_r1 = decode_h3db(&raw_r1);
        assert_eq!(shells_r1.len(), 2);
        for shell in &shells_r1 {
            verify_shell(shell);
        }
        let s00 = shells_r1.iter().find(|s| s.cx == 0 && s.cz == 0).unwrap();
        assert_eq!(shell_voxel_at(s00, 0, 1, 15, 1), grass_id);
    }

    #[test]
    fn absent_chunks_and_radius_clamp_share_cache_entry() {
        let dir = TempDir::new("empty");
        let assets = build_test_assets();
        let slicer = ChunkSlicer::new(&dir.0, assets, Vec::new(), 2);

        // Missing chunk at r = 0 returns compressed empty H3D1 shell
        let z0 = slicer.slice_area(&DimensionId::TheEnd, 5, -3, 0).unwrap();
        let raw0 = zstd::bulk::decompress(&z0, 64 * 1024).unwrap();
        let shell0 = FilteredChunkShell::decode(&raw0).unwrap();
        assert_eq!(shell0.cx, 5);
        assert_eq!(shell0.cz, -3);
        assert!(shell0.sections.is_empty());

        // Radius 9 clamps to max_radius = 2 and shares cache entry with radius 2
        let z_clamped = slicer.slice_area(&DimensionId::TheEnd, 5, -3, 9).unwrap();
        let raw_b = zstd::bulk::decompress(&z_clamped, 64 * 1024).unwrap();
        assert!(decode_h3db(&raw_b).is_empty());
        assert_eq!(slicer.cache_len(), 2);

        let z_exact = slicer.slice_area(&DimensionId::TheEnd, 5, -3, 2).unwrap();
        assert_eq!(z_clamped, z_exact);
        assert_eq!(slicer.cache_len(), 2);
    }

    fn make_tile_test_chunk_nbt(
        cx: i32,
        cz: i32,
        mutate: impl FnOnce(&mut [u16]),
        block_entities: Vec<TestBlockEntity<'_>>,
    ) -> Vec<u8> {
        let palette = vec![
            TestBlockEntry { name: "minecraft:stone" },
            TestBlockEntry { name: "minecraft:grass_block" },
            TestBlockEntry { name: "minecraft:diamond_ore" },
            TestBlockEntry { name: "minecraft:ancient_debris" },
            TestBlockEntry { name: "minecraft:chest" },
            TestBlockEntry { name: "minecraft:diamond_block" },
        ];
        let mut indices = vec![0u16; VOXELS_PER_SECTION];
        for lz in 0..16usize {
            for lx in 0..16usize {
                indices[(15 << 8) | (lz << 4) | lx] = 1;
            }
        }
        mutate(&mut indices);
        fastnbt::to_bytes(&TestChunk {
            data_version: 4903,
            x_pos: cx,
            y_pos: 0,
            z_pos: cz,
            status: "minecraft:full",
            sections: vec![TestSection {
                y: 0,
                block_states: TestBlockStates {
                    palette,
                    data: Some(LongArray::new(pack_non_spanning(&indices, 4))),
                },
                biomes: TestBiomes {
                    palette: vec!["minecraft:plains"],
                    data: None,
                },
                sky_light: ByteArray::new(vec![0x77i8; LIGHT_BYTES_PER_SECTION]),
                block_light: ByteArray::new(vec![0x99u8 as i8; LIGHT_BYTES_PER_SECTION]),
            }],
            block_entities,
        })
        .unwrap()
    }

    #[test]
    fn slice_tile_packs_core_and_halo_respects_security_and_empty_tiles() {
        let assets = build_test_assets();
        let grass_id = assets.lookup_id("minecraft:grass_block");
        let diamond_ore_id = assets.lookup_id("minecraft:diamond_ore");
        let ancient_debris_id = assets.lookup_id("minecraft:ancient_debris");
        let chest_id = assets.lookup_id("minecraft:chest");
        let diamond_block_id = assets.lookup_id("minecraft:diamond_block");

        let nbt_c00 = make_tile_test_chunk_nbt(
            0,
            0,
            |idx| {
                idx[(5 << 8) | (4 << 4) | 4] = 2; // diamond_ore
                idx[(5 << 8) | (6 << 4) | 6] = 3; // ancient_debris
                idx[(5 << 8) | (8 << 4) | 8] = 4; // chest
                idx[(15 << 8) | (12 << 4) | 12] = 5; // HiddenZone diamond_block
                idx[(14 << 8) | (12 << 4) | 12] = 5;
            },
            vec![TestBlockEntity {
                id: "minecraft:chest",
                x: 8,
                y: 5,
                z: 8,
                secret_note: "top_secret",
            }],
        );
        let nbt_c33 = make_tile_test_chunk_nbt(3, 3, |_| {}, Vec::new());
        let nbt_cm1_0 = make_tile_test_chunk_nbt(
            -1,
            0,
            |idx| {
                idx[(5 << 8) | (4 << 4) | 4] = 2;
            },
            Vec::new(),
        );
        let nbt_c40 = make_tile_test_chunk_nbt(
            4,
            0,
            |idx| {
                idx[(5 << 8) | (5 << 4) | 15] = 2; // border ore adjacent to chunk (5, 0)
            },
            Vec::new(),
        );
        let nbt_c50 = make_tile_test_chunk_nbt(5, 0, |_| {}, Vec::new());

        let dir = TempDir::new("tile");
        let region_dir = dir.0.join("dimensions/minecraft/overworld/region");
        std::fs::create_dir_all(&region_dir).unwrap();
        std::fs::write(
            region_dir.join("r.0.0.mca"),
            build_mca(&[
                (0, 0, nbt_c00),
                (3, 3, nbt_c33),
                (4, 0, nbt_c40),
                (5, 0, nbt_c50),
            ]),
        )
        .unwrap();
        std::fs::write(
            region_dir.join("r.-1.0.mca"),
            build_mca(&[(31, 0, nbt_cm1_0)]),
        )
        .unwrap();

        let hidden_zones = vec![HiddenZone {
            dimension: DimensionId::Overworld,
            min_x: 12,
            max_x: 12,
            min_z: 12,
            max_z: 12,
        }];
        let slicer = ChunkSlicer::new(&dir.0, assets, hidden_zones, 4);

        let compressed = slicer
            .slice_tile(&DimensionId::Overworld, 0, 0)
            .unwrap()
            .expect("tile (0, 0) should produce H3DB payload");
        assert_eq!(slicer.cache_len(), 1);
        let cached = slicer
            .slice_tile(&DimensionId::Overworld, 0, 0)
            .unwrap()
            .unwrap();
        assert_eq!(cached, compressed);
        assert_eq!(slicer.cache_len(), 1);

        let raw = zstd::bulk::decompress(&compressed, 8 * 1024 * 1024).unwrap();
        let shells = decode_h3db(&raw);
        let coords: Vec<(i32, i32)> = shells.iter().map(|s| (s.cx, s.cz)).collect();
        assert_eq!(shells.len(), 4);
        assert!(coords.contains(&(0, 0)));
        assert!(coords.contains(&(3, 3)));
        assert!(coords.contains(&(-1, 0)));
        assert!(coords.contains(&(4, 0)));
        assert!(!coords.contains(&(5, 0)));

        for shell in &shells {
            for sec in &shell.sections {
                assert!(!sec.palette.contains(&diamond_ore_id));
                assert!(!sec.palette.contains(&ancient_debris_id));
                assert!(!sec.palette.contains(&chest_id));
                assert!(!sec.palette.contains(&diamond_block_id));
            }
        }

        let s00 = shells.iter().find(|s| s.cx == 0 && s.cz == 0).unwrap();
        assert_eq!(shell_voxel_at(s00, 0, 4, 5, 4), HIDDEN_SOLID_MODEL_ID);
        assert_eq!(shell_voxel_at(s00, 0, 6, 5, 6), HIDDEN_SOLID_MODEL_ID);
        assert_eq!(shell_voxel_at(s00, 0, 8, 5, 8), HIDDEN_SOLID_MODEL_ID);
        assert_eq!(shell_voxel_at(s00, 0, 12, 15, 12), AIR_MODEL_ID);
        assert_eq!(shell_voxel_at(s00, 0, 12, 14, 12), AIR_MODEL_ID);
        assert_eq!(shell_voxel_at(s00, 0, 1, 15, 1), grass_id);

        let s_m1_0 = shells.iter().find(|s| s.cx == -1 && s.cz == 0).unwrap();
        assert_eq!(shell_voxel_at(s_m1_0, 0, 4, 5, 4), HIDDEN_SOLID_MODEL_ID);
        assert_eq!(shell_voxel_at(s_m1_0, 0, 1, 15, 1), grass_id);

        let s40 = shells.iter().find(|s| s.cx == 4 && s.cz == 0).unwrap();
        assert_eq!(shell_voxel_at(s40, 0, 15, 5, 5), HIDDEN_SOLID_MODEL_ID);
        assert_eq!(shell_voxel_at(s40, 0, 1, 15, 1), grass_id);

        // Tile (0, 1) has (3, 3) in its halo but zero core chunks -> None + cached empty sentinel.
        assert!(
            slicer
                .slice_tile(&DimensionId::Overworld, 0, 1)
                .unwrap()
                .is_none()
        );
        assert_eq!(slicer.cache_len(), 2);
        assert!(
            slicer
                .slice_tile(&DimensionId::Overworld, 0, 1)
                .unwrap()
                .is_none()
        );
        assert_eq!(slicer.cache_len(), 2);
    }

    #[test]
    fn slicer_mtime_invalidates_l0_cache_and_samples_surface_y() {
        let assets = build_test_assets();
        let dir = TempDir::new("mtime_surface");
        let ow_dir = dir.0.join("dimensions/minecraft/overworld/region");
        let nether_dir = dir.0.join("dimensions/minecraft/the_nether/region");
        std::fs::create_dir_all(&ow_dir).unwrap();
        std::fs::create_dir_all(&nether_dir).unwrap();

        // Overworld chunk (0,0) with grass at y=15 -> surface Y = 16.
        let ow_a = make_tile_test_chunk_nbt(0, 0, |_| {}, Vec::new());
        std::fs::write(ow_dir.join("r.0.0.mca"), build_mca(&[(0, 0, ow_a)])).unwrap();

        // Nether chunk (0,0): bedrock ceiling at y=122..127, cavity y=70..121, netherrack floor at y=69 -> roof-cut Y = 70, roof-on Y = 128.
        let nether_nbt = {
            let palette = vec![
                TestBlockEntry { name: "minecraft:air" },
                TestBlockEntry { name: "minecraft:bedrock" },
                TestBlockEntry { name: "minecraft:stone" },
            ];
            let mut sec_floor = vec![0u16; VOXELS_PER_SECTION]; // y=4 (64..79)
            for ly in 0..=5usize {
                sec_floor[(ly << 8) | (2 << 4) | 2] = 2;
            }
            let mut sec_roof = vec![0u16; VOXELS_PER_SECTION]; // y=7 (112..127)
            for ly in 10..=15usize {
                sec_roof[(ly << 8) | (2 << 4) | 2] = 1;
            }
            fastnbt::to_bytes(&TestChunk {
                data_version: 4903,
                x_pos: 0,
                y_pos: -4,
                z_pos: 0,
                status: "minecraft:full",
                sections: vec![
                    TestSection {
                        y: 4,
                        block_states: TestBlockStates {
                            palette: palette.clone(),
                            data: Some(LongArray::new(pack_non_spanning(&sec_floor, 4))),
                        },
                        biomes: TestBiomes {
                            palette: vec!["minecraft:nether_wastes"],
                            data: None,
                        },
                        sky_light: ByteArray::new(vec![0; LIGHT_BYTES_PER_SECTION]),
                        block_light: ByteArray::new(vec![0; LIGHT_BYTES_PER_SECTION]),
                    },
                    TestSection {
                        y: 7,
                        block_states: TestBlockStates {
                            palette,
                            data: Some(LongArray::new(pack_non_spanning(&sec_roof, 4))),
                        },
                        biomes: TestBiomes {
                            palette: vec!["minecraft:nether_wastes"],
                            data: None,
                        },
                        sky_light: ByteArray::new(vec![0; LIGHT_BYTES_PER_SECTION]),
                        block_light: ByteArray::new(vec![0; LIGHT_BYTES_PER_SECTION]),
                    },
                ],
                block_entities: Vec::new(),
            })
            .unwrap()
        };
        std::fs::write(
            nether_dir.join("r.0.0.mca"),
            build_mca(&[(0, 0, nether_nbt)]),
        )
        .unwrap();

        let hidden_zones = vec![HiddenZone {
            dimension: DimensionId::Overworld,
            min_x: 12,
            max_x: 12,
            min_z: 12,
            max_z: 12,
        }];
        let slicer = ChunkSlicer::new(&dir.0, Arc::clone(&assets), hidden_zones, 4);

        // Surface Y queries
        assert_eq!(
            slicer
                .sample_surface_y(&DimensionId::Overworld, 1, 1, true)
                .unwrap(),
            Some(16)
        );
        assert_eq!(
            slicer
                .sample_surface_y(&DimensionId::Overworld, 12, 12, true)
                .unwrap(),
            None
        );
        assert_eq!(
            slicer
                .sample_surface_y(&DimensionId::TheNether, 2, 2, true)
                .unwrap(),
            Some(70)
        );
        assert_eq!(
            slicer
                .sample_surface_y(&DimensionId::TheNether, 2, 2, false)
                .unwrap(),
            Some(128)
        );

        // Cache hit before edit, then invalidation after .mca mtime changes.
        let first_area = slicer.slice_area(&DimensionId::Overworld, 0, 0, 0).unwrap();
        let first_tile = slicer
            .slice_tile(&DimensionId::Overworld, 0, 0)
            .unwrap()
            .unwrap();

        std::thread::sleep(std::time::Duration::from_millis(15));
        let ow_b = make_tile_test_chunk_nbt(
            0,
            0,
            |idx| {
                idx[(15 << 8) | (1 << 4) | 1] = 0; // change grass_block at (1,15,1) -> stone
            },
            Vec::new(),
        );
        std::fs::write(ow_dir.join("r.0.0.mca"), build_mca(&[(0, 0, ow_b)])).unwrap();

        let next_area = slicer.slice_area(&DimensionId::Overworld, 0, 0, 0).unwrap();
        let next_tile = slicer
            .slice_tile(&DimensionId::Overworld, 0, 0)
            .unwrap()
            .unwrap();
        assert_ne!(next_area, first_area);
        assert_ne!(next_tile, first_tile);
    }

    #[test]
    fn overworld_surface_depth_strips_deep_caves_preserves_ocean_sky_island_and_nether() {
        let assets = build_test_assets();
        let stone_id = assets.lookup_id("minecraft:stone");
        let grass_id = assets.lookup_id("minecraft:grass_block");
        let water_id = assets.lookup_id("minecraft:water");

        let palette = vec![
            TestBlockEntry { name: "minecraft:air" },
            TestBlockEntry { name: "minecraft:stone" },
            TestBlockEntry { name: "minecraft:grass_block" },
            TestBlockEntry { name: "minecraft:water" },
        ];

        // Build Overworld chunk (0, 0) across sections y=0 (0..15), y=2 (32..47), y=3 (48..63), y=4 (64..79), y=12 (192..207):
        // - x in 0..8: land surface at y=70 (sec 4 ly=6) with shallow cellar air at y=58 (sec 3 ly=10) & deep dark cave air at y=10 (sec 0 ly=10).
        // - x in 8..16: ocean water y=41..62, seabed stone y=40 (sec 2 ly=8), floating sky island stone y=192 (sec 12 ly=0)
        //   with shadowed air (sky=0) directly beneath it at (12, 6, 5)!
        // - Monument-like roof at x=14, z=10..12: opaque roof at y=58 (sec 3 ly=10) over dark (sky=0) water y=41..57 and seabed y=40!
        let mut s0 = vec![1u16; VOXELS_PER_SECTION]; // 0..15 solid stone
        let mut s2 = vec![1u16; VOXELS_PER_SECTION]; // 32..47
        let mut s3 = vec![0u16; VOXELS_PER_SECTION]; // 48..63
        let mut s4 = vec![0u16; VOXELS_PER_SECTION]; // 64..79
        let mut s12 = vec![0u16; VOXELS_PER_SECTION]; // 192..207
        let mut sky0 = vec![0i8; LIGHT_BYTES_PER_SECTION];
        let mut sky2 = vec![0i8; LIGHT_BYTES_PER_SECTION];
        let mut sky3 = vec![0i8; LIGHT_BYTES_PER_SECTION];
        let mut sky4 = vec![0xFFu8 as i8; LIGHT_BYTES_PER_SECTION];
        let mut sky12 = vec![0xFFu8 as i8; LIGHT_BYTES_PER_SECTION];
        let blk = vec![0i8; LIGHT_BYTES_PER_SECTION];

        let set_sky = |arr: &mut [i8], lx: usize, ly: usize, lz: usize, val: u8| {
            let idx = (ly << 8) | (lz << 4) | lx;
            let shift = (idx & 1) * 4;
            arr[idx >> 1] = ((arr[idx >> 1] as u8) & !(0x0F << shift) | (val << shift)) as i8;
        };

        for lz in 0..16usize {
            for lx in 0..16usize {
                if lx < 8 {
                    // Land column: stone 48..69, grass at 70, shallow cellar air at 58, deep dark cave at 10.
                    for ly in 0..16usize {
                        s3[(ly << 8) | (lz << 4) | lx] = if ly == 10 { 0 } else { 1 };
                    }
                    for ly in 0..=5usize {
                        s4[(ly << 8) | (lz << 4) | lx] = 1;
                    }
                    s4[(6 << 8) | (lz << 4) | lx] = 2; // grass at y=70
                    for ly in 7..16usize {
                        set_sky(&mut sky4, lx, ly, lz, 15);
                    }
                    if lx == 4 && lz == 4 {
                        s0[(10 << 8) | (lz << 4) | lx] = 0; // deep dark cave at y=10
                        let _ = &mut sky0;
                    }
                } else {
                    // Ocean column: seabed stone 32..40, water 41..62, sunlit air 63..191, sky island at y=192
                    for ly in 0..=8usize {
                        s2[(ly << 8) | (lz << 4) | lx] = 1;
                    }
                    for ly in 9..16usize {
                        s2[(ly << 8) | (lz << 4) | lx] = 3; // water
                        set_sky(&mut sky2, lx, ly, lz, 0); // deep ocean water decays sky to 0!
                    }
                    for ly in 0..=14usize {
                        s3[(ly << 8) | (lz << 4) | lx] = 3; // water 48..62
                        set_sky(&mut sky3, lx, ly, lz, 15u8.saturating_sub((14 - ly) as u8));
                    }
                    set_sky(&mut sky3, lx, 15, lz, 15); // air at y=63
                    if (10..=14).contains(&lx) && (4..=7).contains(&lz) {
                        s12[(lz << 4) | lx] = 1; // floating sky island at y=192
                        // Shadowed air/water directly below wide sky island (sky=0 at y=41..79)!
                        if lx == 12 && lz == 5 {
                            for ly in 0..16usize {
                                set_sky(&mut sky4, lx, ly, lz, 0);
                                set_sky(&mut sky3, lx, ly, lz, 0);
                            }
                            let _ = &mut sky12;
                        }
                    }
                    if lx == 14 && (10..=12).contains(&lz) {
                        // Ocean monument roof at y=58 (sec 3 ly=10) with dark water (sky=0) below
                        s3[(10 << 8) | (lz << 4) | lx] = 1;
                        for ly in 0..=10usize {
                            set_sky(&mut sky3, lx, ly, lz, 0);
                        }
                    }
                    if lx == 11 && lz == 5 {
                        s0[(10 << 8) | (lz << 4) | lx] = 0; // deep dark cave beneath seabed
                    }
                }
            }
        }

        let make_sec = |y: i8, data: Vec<u16>, sky: Vec<i8>| TestSection {
            y,
            block_states: TestBlockStates {
                palette: palette.clone(),
                data: Some(LongArray::new(pack_non_spanning(&data, 4))),
            },
            biomes: TestBiomes {
                palette: vec!["minecraft:plains"],
                data: None,
            },
            sky_light: ByteArray::new(sky),
            block_light: ByteArray::new(blk.clone()),
        };

        let ow_nbt = fastnbt::to_bytes(&TestChunk {
            data_version: 4903,
            x_pos: 0,
            y_pos: -4,
            z_pos: 0,
            status: "minecraft:full",
            sections: vec![
                make_sec(0, s0.clone(), sky0.clone()),
                make_sec(2, s2, sky2),
                make_sec(3, s3, sky3),
                make_sec(4, s4, sky4),
                make_sec(12, s12, sky12),
            ],
            block_entities: Vec::new(),
        })
        .unwrap();

        // Identical deep cave in Nether (y=0, ly=10) under y=70 floor -> must NOT be stripped!
        let nether_nbt = fastnbt::to_bytes(&TestChunk {
            data_version: 4903,
            x_pos: 0,
            y_pos: -4,
            z_pos: 0,
            status: "minecraft:full",
            sections: vec![
                make_sec(0, {
                    let mut n0 = vec![1u16; VOXELS_PER_SECTION];
                    n0[(10 << 8) | (4 << 4) | 4] = 0;
                    n0[(9 << 8) | (4 << 4) | 4] = 2; // exposed cavern floor
                    n0
                }, vec![0i8; LIGHT_BYTES_PER_SECTION]),
                make_sec(4, {
                    let mut n4 = vec![0u16; VOXELS_PER_SECTION];
                    for lz in 0..16usize {
                        for lx in 0..16usize {
                            n4[(6 << 8) | (lz << 4) | lx] = 1;
                        }
                    }
                    n4
                }, vec![0i8; LIGHT_BYTES_PER_SECTION]),
            ],
            block_entities: Vec::new(),
        })
        .unwrap();

        let dir = TempDir::new("ow_depth");
        let ow_dir = dir.0.join("dimensions/minecraft/overworld/region");
        let nether_dir = dir.0.join("dimensions/minecraft/the_nether/region");
        std::fs::create_dir_all(&ow_dir).unwrap();
        std::fs::create_dir_all(&nether_dir).unwrap();
        std::fs::write(ow_dir.join("r.0.0.mca"), build_mca(&[(0, 0, ow_nbt)])).unwrap();
        std::fs::write(nether_dir.join("r.0.0.mca"), build_mca(&[(0, 0, nether_nbt)])).unwrap();

        let slicer = ChunkSlicer::new(&dir.0, Arc::clone(&assets), Vec::new(), 4);

        let ow_z = slicer.slice_area(&DimensionId::Overworld, 0, 0, 0).unwrap();
        let ow_raw = zstd::bulk::decompress(&ow_z, 4 * 1024 * 1024).unwrap();
        let ow_shell = FilteredChunkShell::decode(&ow_raw).unwrap();

        // 1. Deep Overworld section y=0 is compacted to uniform [HIDDEN_SOLID_MODEL_ID] (no deep cave air!).
        let sec0 = ow_shell.sections.iter().find(|s| s.y == 0).unwrap();
        assert_eq!(sec0.palette, vec![HIDDEN_SOLID_MODEL_ID]);
        assert!(sec0.block_indices.iter().all(|&pi| pi == 0));

        // 2. Shallow cellar at y=58 (sec 3 ly=10, lx=4, lz=4) is preserved as AIR_MODEL_ID, and grass at y=70 is preserved.
        assert_eq!(shell_voxel_at(&ow_shell, 3, 4, 10, 4), AIR_MODEL_ID);
        assert_eq!(shell_voxel_at(&ow_shell, 4, 4, 6, 4), grass_id);

        // 3. Ocean water (y=41..62) + seabed (y=40) under sky island (y=192, even where sky=0!) and monument roof (y=58) are ALL preserved!
        assert_eq!(shell_voxel_at(&ow_shell, 12, 11, 0, 5), stone_id);
        assert_eq!(shell_voxel_at(&ow_shell, 3, 11, 5, 5), water_id);
        assert_eq!(shell_voxel_at(&ow_shell, 2, 11, 9, 5), water_id);
        assert_eq!(shell_voxel_at(&ow_shell, 2, 11, 8, 5), stone_id);
        // Shadowed sky-island seabed at (12, 40, 5)
        assert_eq!(shell_voxel_at(&ow_shell, 2, 12, 8, 5), stone_id);
        // Ocean monument roof at (14, 58, 11) + seabed below at (14, 40, 11)
        assert_eq!(shell_voxel_at(&ow_shell, 3, 14, 10, 11), stone_id);
        assert_eq!(shell_voxel_at(&ow_shell, 2, 14, 8, 11), stone_id);

        // 4. Steep cliff at x=7 bordering ocean x=8..15 keeps exposed cliff stone at y=50 (sec 3 ly=2).
        assert_eq!(shell_voxel_at(&ow_shell, 3, 7, 2, 5), stone_id);

        // 5. Nether cavern at y=0 (4, 9, 4) is NOT stripped!
        let n_z = slicer.slice_area(&DimensionId::TheNether, 0, 0, 0).unwrap();
        let n_raw = zstd::bulk::decompress(&n_z, 4 * 1024 * 1024).unwrap();
        let n_shell = FilteredChunkShell::decode(&n_raw).unwrap();
        assert_eq!(shell_voxel_at(&n_shell, 0, 4, 9, 4), grass_id);
        assert_eq!(shell_voxel_at(&n_shell, 0, 4, 10, 4), AIR_MODEL_ID);
    }
}
