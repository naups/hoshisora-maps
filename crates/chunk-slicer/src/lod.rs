use crate::{ByteLruCache, SlicerError, compute_hidden_columns};
use hoshisora_protocol::{
    DimensionId, HiddenZone, LOD_AIR_IDX, LOD_FLAG_CUTOUT, LOD_FLAG_EMISSIVE, LOD_FLAG_OPAQUE,
    LOD_FLAG_WATER, LOD_HIDDEN_IDX, LOD_SECTION_XZ, LOD_SLICE_Y, LodMaterial, LodSection,
    LodSlice, TintKind,
};
use mc_anvil::{AnvilError, ChunkData, RegionFile};
use polymer_assets::AssetRegistry;
use polymer_assets::lut2d::{BlockColorInfo, linear_to_srgb, srgb_to_linear};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::ErrorKind;
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

const DEFAULT_LOD_RAM_CACHE_BYTES: usize = 32 * 1024 * 1024;
const MAX_LOD_DECOMPRESSED_BYTES: usize = 32 * 1024 * 1024;
const MAX_LOD_MATERIALS_CAP: usize = 2046;
const SLICE_VOXELS: usize = LOD_SECTION_XZ * LOD_SECTION_XZ * LOD_SLICE_Y;
const ZSTD_LEVEL: i32 = 3;

const TIER_AIR: u8 = 0;
const TIER_WATER_TRANSLUCENT: u8 = 1;
const TIER_CUTOUT: u8 = 2;
const TIER_OPAQUE: u8 = 3;

static SRGB_LUT: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| srgb_to_linear(i as u8)));

type RamKey = (String, u8, i32, i32);

#[derive(Clone, Copy)]
struct GridCell {
    top_rgb: [u8; 3],
    side_rgb: [u8; 3],
    alpha: u8,
    flags: u8,
    tier: u8,
    hidden: bool,
    light: u8,
    top_dy: u8,
}

impl Default for GridCell {
    fn default() -> Self {
        Self {
            top_rgb: [0; 3],
            side_rgb: [0; 3],
            alpha: 0,
            flags: 0,
            tier: TIER_AIR,
            hidden: false,
            light: 0,
            top_dy: 0,
        }
    }
}

/// Voxy-style hierarchical 3D LOD builder (`L1..=L4`) with Anti-X-Ray surface occlusion,
/// `HiddenZone` column masking, RAM LRU cache, and per-dimension SQLite WAL disk cache.
pub struct LodBuilder {
    world_dir: PathBuf,
    data_dir: PathBuf,
    assets: Arc<AssetRegistry>,
    hidden_zones: Vec<HiddenZone>,
    max_level: u8,
    max_disk_bytes: u64,
    ram_cache: Mutex<ByteLruCache<RamKey>>,
    inflight: Mutex<HashMap<RamKey, Arc<Mutex<()>>>>,
    schema_ready: Mutex<HashSet<String>>,
    access_seq: AtomicI64,
    #[cfg(test)]
    build_count: std::sync::atomic::AtomicU64,
}

impl LodBuilder {
    #[must_use]
    pub fn new(
        world_dir: impl Into<PathBuf>,
        data_dir: impl Into<PathBuf>,
        assets: Arc<AssetRegistry>,
        hidden_zones: Vec<HiddenZone>,
        max_level: u8,
        cache_mb: usize,
    ) -> Self {
        let max_disk_bytes = (cache_mb as u64).saturating_mul(1024 * 1024);
        Self::with_limits(
            world_dir,
            data_dir,
            assets,
            hidden_zones,
            max_level,
            DEFAULT_LOD_RAM_CACHE_BYTES,
            max_disk_bytes,
        )
    }

    pub(crate) fn with_limits(
        world_dir: impl Into<PathBuf>,
        data_dir: impl Into<PathBuf>,
        assets: Arc<AssetRegistry>,
        hidden_zones: Vec<HiddenZone>,
        max_level: u8,
        ram_cache_bytes: usize,
        max_disk_bytes: u64,
    ) -> Self {
        let now_ns = unix_nanos_i64();
        Self {
            world_dir: world_dir.into(),
            data_dir: data_dir.into(),
            assets,
            hidden_zones,
            max_level: max_level.clamp(1, 4),
            max_disk_bytes,
            ram_cache: Mutex::new(ByteLruCache::new(ram_cache_bytes)),
            inflight: Mutex::new(HashMap::new()),
            schema_ready: Mutex::new(HashSet::new()),
            access_seq: AtomicI64::new(now_ns),
            #[cfg(test)]
            build_count: std::sync::atomic::AtomicU64::new(0),
        }
    }

    #[must_use]
    pub fn max_level(&self) -> u8 {
        self.max_level
    }

    #[must_use]
    pub fn max_disk_bytes(&self) -> u64 {
        self.max_disk_bytes
    }

    pub fn get_section(
        &self,
        dim: &DimensionId,
        level: u8,
        sx: i32,
        sz: i32,
    ) -> Result<Option<Vec<u8>>, SlicerError> {
        if level == 0 || level > self.max_level {
            return Err(SlicerError::InvalidLevel(level));
        }

        let Some(current_mtime) = self.overlapping_max_mtime(dim, level, sx, sz)? else {
            return Ok(None);
        };

        let dim_slug = dim.slug();
        if let Some(hit) = self.ram_get(&dim_slug, level, sx, sz, current_mtime) {
            return Ok(Some(hit));
        }

        let key = (dim_slug.clone(), level, sx, sz);
        let flight = {
            let mut map = self.inflight.lock().unwrap_or_else(|p| p.into_inner());
            Arc::clone(
                map.entry(key.clone())
                    .or_insert_with(|| Arc::new(Mutex::new(()))),
            )
        };
        let result = (|| -> Result<Option<Vec<u8>>, SlicerError> {
            let _guard = flight.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(hit) = self.ram_get(&dim_slug, level, sx, sz, current_mtime) {
                return Ok(Some(hit));
            }
            if let Some(hit) = self.sqlite_get(&dim_slug, level, sx, sz, current_mtime)? {
                self.ram_put(&dim_slug, level, sx, sz, current_mtime, &hit);
                return Ok(Some(hit));
            }
            let section = self.build_section(dim, &dim_slug, level, sx, sz, current_mtime)?;
            let encoded = section.encode()?;
            let compressed = zstd::bulk::compress(&encoded, ZSTD_LEVEL)
                .map_err(|e| SlicerError::Zstd(e.to_string()))?;
            self.sqlite_put(&dim_slug, level, sx, sz, current_mtime, &compressed)?;
            self.ram_put(&dim_slug, level, sx, sz, current_mtime, &compressed);
            Ok(Some(compressed))
        })();
        let mut map = self.inflight.lock().unwrap_or_else(|p| p.into_inner());
        if Arc::strong_count(&flight) == 2 {
            map.remove(&key);
        }
        drop(map);
        result
    }

    fn overlapping_max_mtime(
        &self,
        dim: &DimensionId,
        level: u8,
        sx: i32,
        sz: i32,
    ) -> Result<Option<i64>, SlicerError> {
        let chunks_per_side = 1i64 << (level + 1);
        let min_cx = i64::from(sx) * chunks_per_side;
        let max_cx = min_cx + chunks_per_side - 1;
        let min_cz = i64::from(sz) * chunks_per_side;
        let max_cz = min_cz + chunks_per_side - 1;
        crate::region_range_max_mtime(&self.world_dir, dim, min_cx, max_cx, min_cz, max_cz)
    }

    fn ram_get(
        &self,
        dim_slug: &str,
        level: u8,
        sx: i32,
        sz: i32,
        expected_mtime: i64,
    ) -> Option<Vec<u8>> {
        let key = (dim_slug.to_string(), level, sx, sz);
        let entry = self
            .ram_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key)?;
        if entry.len() < 8 {
            return None;
        }
        let stored_mtime = i64::from_le_bytes(entry[..8].try_into().unwrap());
        (stored_mtime == expected_mtime).then(|| entry[8..].to_vec())
    }

    fn ram_put(
        &self,
        dim_slug: &str,
        level: u8,
        sx: i32,
        sz: i32,
        mtime: i64,
        compressed: &[u8],
    ) {
        let mut val = Vec::with_capacity(8 + compressed.len());
        val.extend_from_slice(&mtime.to_le_bytes());
        val.extend_from_slice(compressed);
        self.ram_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert((dim_slug.to_string(), level, sx, sz), val);
    }

    fn open_conn(&self, dim_slug: &str) -> Result<Connection, SlicerError> {
        std::fs::create_dir_all(&self.data_dir)?;
        let db_path = self.data_dir.join(format!("lod_{dim_slug}.sqlite"));
        let conn = Connection::open(&db_path)?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA busy_timeout=5000;",
        )?;
        let mut ready = self.schema_ready.lock().unwrap_or_else(|p| p.into_inner());
        if !ready.contains(dim_slug) {
            conn.execute_batch(
                "DROP TABLE IF EXISTS lod_sections;
                 DROP TABLE IF EXISTS lod_sections_v2;
                 DROP TABLE IF EXISTS lod_sections_v3;
                 CREATE TABLE IF NOT EXISTS lod_sections_v4 (
                     level INTEGER NOT NULL,
                     sx INTEGER NOT NULL,
                     sz INTEGER NOT NULL,
                     mtime INTEGER NOT NULL,
                     payload BLOB NOT NULL,
                     last_access INTEGER NOT NULL,
                     PRIMARY KEY (level, sx, sz)
                 );
                 CREATE INDEX IF NOT EXISTS idx_lod_v4_last_access ON lod_sections_v4 (last_access);
                 CREATE TABLE IF NOT EXISTS lod_meta (
                     key TEXT PRIMARY KEY,
                     val INTEGER NOT NULL
                 );
                 INSERT OR IGNORE INTO lod_meta (key, val)
                 SELECT 'total_bytes', COALESCE(SUM(LENGTH(payload)), 0) FROM lod_sections_v4;",
            )?;
            ready.insert(dim_slug.to_string());
        }
        Ok(conn)
    }

    fn read_meta_total(conn: &Connection) -> Result<i64, SlicerError> {
        let stored: Option<i64> = conn
            .query_row(
                "SELECT val FROM lod_meta WHERE key = 'total_bytes'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(val) = stored {
            return Ok(val.max(0));
        }
        let sum: i64 = conn.query_row(
            "SELECT COALESCE(SUM(LENGTH(payload)), 0) FROM lod_sections_v4",
            [],
            |r| r.get(0),
        )?;
        conn.execute(
            "INSERT OR REPLACE INTO lod_meta (key, val) VALUES ('total_bytes', ?1)",
            params![sum.max(0)],
        )?;
        Ok(sum.max(0))
    }

    fn sqlite_get(
        &self,
        dim_slug: &str,
        level: u8,
        sx: i32,
        sz: i32,
        expected_mtime: i64,
    ) -> Result<Option<Vec<u8>>, SlicerError> {
        let conn = self.open_conn(dim_slug)?;
        let row: Option<(i64, Vec<u8>)> = {
            let mut stmt = conn.prepare_cached(
                "SELECT mtime, payload FROM lod_sections_v4 WHERE level = ?1 AND sx = ?2 AND sz = ?3",
            )?;
            stmt.query_row(params![level, sx, sz], |r| Ok((r.get(0)?, r.get(1)?)))
                .optional()?
        };
        let Some((stored_mtime, payload)) = row else {
            return Ok(None);
        };
        if stored_mtime != expected_mtime {
            return Ok(None);
        }
        let stamp = self.next_access_stamp();
        let mut upd = conn.prepare_cached(
            "UPDATE lod_sections_v4 SET last_access = ?1 WHERE level = ?2 AND sx = ?3 AND sz = ?4",
        )?;
        upd.execute(params![stamp, level, sx, sz])?;
        Ok(Some(payload))
    }

    fn sqlite_put(
        &self,
        dim_slug: &str,
        level: u8,
        sx: i32,
        sz: i32,
        mtime: i64,
        payload: &[u8],
    ) -> Result<(), SlicerError> {
        let stamp = self.next_access_stamp();
        let mut conn = self.open_conn(dim_slug)?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let old_len: i64 = tx
            .query_row(
                "SELECT LENGTH(payload) FROM lod_sections_v4 WHERE level = ?1 AND sx = ?2 AND sz = ?3",
                params![level, sx, sz],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0);
        {
            let mut ins = tx.prepare_cached(
                "INSERT OR REPLACE INTO lod_sections_v4 (level, sx, sz, mtime, payload, last_access)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )?;
            ins.execute(params![level, sx, sz, mtime, payload, stamp])?;
        }
        let new_len = payload.len() as i64;
        let mut total = Self::read_meta_total(&tx)?
            .saturating_sub(old_len.max(0))
            .saturating_add(new_len);
        if self.max_disk_bytes > 0 && (total.max(0) as u64) > self.max_disk_bytes {
            let mut excess = (total.max(0) as u64) - self.max_disk_bytes;
            let mut to_delete: Vec<(u8, i32, i32)> = Vec::new();
            {
                let mut stmt = tx.prepare_cached(
                    "SELECT level, sx, sz, LENGTH(payload) FROM lod_sections_v4 ORDER BY last_access ASC",
                )?;
                let mut rows = stmt.query([])?;
                while excess > 0 {
                    let Some(row) = rows.next()? else {
                        break;
                    };
                    let lvl: u8 = row.get(0)?;
                    let rsx: i32 = row.get(1)?;
                    let rsz: i32 = row.get(2)?;
                    let len: i64 = row.get(3)?;
                    to_delete.push((lvl, rsx, rsz));
                    excess = excess.saturating_sub(len.max(0) as u64);
                    total = total.saturating_sub(len.max(0));
                }
            }
            if !to_delete.is_empty() {
                let mut del = tx.prepare_cached(
                    "DELETE FROM lod_sections_v4 WHERE level = ?1 AND sx = ?2 AND sz = ?3",
                )?;
                for (lvl, rsx, rsz) in to_delete {
                    del.execute(params![lvl, rsx, rsz])?;
                }
            }
        }
        tx.execute(
            "INSERT OR REPLACE INTO lod_meta (key, val) VALUES ('total_bytes', ?1)",
            params![total.max(0)],
        )?;
        tx.commit()?;
        Ok(())
    }

    fn next_access_stamp(&self) -> i64 {
        let now_ns = unix_nanos_i64();
        let prev = self.access_seq.fetch_max(now_ns, Ordering::Relaxed);
        let base = prev.max(now_ns);
        self.access_seq
            .fetch_add(1, Ordering::Relaxed)
            .max(base.saturating_add(1))
    }

    fn get_cached_child_section(
        &self,
        dim: &DimensionId,
        dim_slug: &str,
        child_level: u8,
        csx: i32,
        csz: i32,
        parent_mtime: i64,
    ) -> Result<Option<LodSection>, SlicerError> {
        let expected_mtime = if child_level <= 4 {
            // L1..L4 sections lie inside a single 32x32 chunk region, matching parent_mtime when single-region.
            self.overlapping_max_mtime(dim, child_level, csx, csz)?
                .unwrap_or(parent_mtime)
        } else {
            parent_mtime
        };
        let compressed = if let Some(hit) = self.ram_get(dim_slug, child_level, csx, csz, expected_mtime) {
            hit
        } else if let Some(hit) =
            self.sqlite_get(dim_slug, child_level, csx, csz, expected_mtime)?
        {
            self.ram_put(dim_slug, child_level, csx, csz, expected_mtime, &hit);
            hit
        } else {
            return Ok(None);
        };

        let raw = zstd::bulk::decompress(&compressed, MAX_LOD_DECOMPRESSED_BYTES)
            .map_err(|e| SlicerError::Zstd(e.to_string()))?;
        Ok(Some(LodSection::decode(&raw)?))
    }

    fn build_section(
        &self,
        dim: &DimensionId,
        dim_slug: &str,
        level: u8,
        sx: i32,
        sz: i32,
        current_mtime: i64,
    ) -> Result<LodSection, SlicerError> {
        #[cfg(test)]
        self.build_count.fetch_add(1, Ordering::Relaxed);
        let mut slices_map: BTreeMap<i16, Vec<GridCell>> = BTreeMap::new();
        let mut quadrant_needed = [[true; 2]; 2];

        if level > 1 {
            let child_level = level - 1;
            for (oz, row) in quadrant_needed.iter_mut().enumerate() {
                for (ox, need) in row.iter_mut().enumerate() {
                    let Some(csx) = sx.checked_mul(2).and_then(|v| v.checked_add(ox as i32)) else {
                        continue;
                    };
                    let Some(csz) = sz.checked_mul(2).and_then(|v| v.checked_add(oz as i32)) else {
                        continue;
                    };
                    if let Some(child) = self.get_cached_child_section(
                        dim,
                        dim_slug,
                        child_level,
                        csx,
                        csz,
                        current_mtime,
                    )? {
                        cascade_child_quadrant(&child, ox, oz, &mut slices_map);
                        *need = false;
                    }
                }
            }
        }

        if quadrant_needed.iter().flatten().any(|&need| need) {
            self.populate_from_chunks(dim, level, sx, sz, &quadrant_needed, &mut slices_map)?;
        }

        if slices_map.is_empty() {
            return Ok(LodSection {
                level,
                sx,
                sz,
                materials: Vec::new(),
                slices: Vec::new(),
            });
        }

        let min_slice = *slices_map.keys().next().unwrap();
        let max_slice = *slices_map.keys().next_back().unwrap();
        let slice_count = (i32::from(max_slice) - i32::from(min_slice) + 1) as usize;
        let height = slice_count * LOD_SLICE_Y;

        let mut grid = vec![GridCell::default(); slice_count * SLICE_VOXELS];
        for (slice_y, cells) in slices_map {
            let off = (i32::from(slice_y) - i32::from(min_slice)) as usize * SLICE_VOXELS;
            grid[off..off + SLICE_VOXELS].copy_from_slice(&cells);
        }

        apply_anti_xray(&mut grid, height, 1usize << level);

        Ok(quantize_and_pack(level, sx, sz, min_slice, slice_count, &grid))
    }

    fn populate_from_chunks(
        &self,
        dim: &DimensionId,
        level: u8,
        sx: i32,
        sz: i32,
        quadrant_needed: &[[bool; 2]; 2],
        slices_map: &mut BTreeMap<i16, Vec<GridCell>>,
    ) -> Result<(), SlicerError> {
        let scale = 1usize << level;
        let chunks_per_side = 1i64 << (level + 1);
        let voxels_per_chunk = 16 / scale;
        let step_xz = scale / 2;

        let base_cx = i64::from(sx) * chunks_per_side;
        let base_cz = i64::from(sz) * chunks_per_side;

        type RegionChunkList = Vec<(i32, i32, usize, usize)>;
        let mut by_region: BTreeMap<(i32, i32), RegionChunkList> = BTreeMap::new();
        for cz_off in 0..chunks_per_side as usize {
            let oz = (cz_off * voxels_per_chunk) / 16;
            for cx_off in 0..chunks_per_side as usize {
                let ox = (cx_off * voxels_per_chunk) / 16;
                if !quadrant_needed[oz][ox] {
                    continue;
                }
                let Ok(cx) = i32::try_from(base_cx + cx_off as i64) else {
                    continue;
                };
                let Ok(cz) = i32::try_from(base_cz + cz_off as i64) else {
                    continue;
                };
                let rkey = (cx.div_euclid(32), cz.div_euclid(32));
                by_region
                    .entry(rkey)
                    .or_default()
                    .push((cx, cz, cx_off, cz_off));
            }
        }

        let region_dir = dim.region_dir(&self.world_dir);
        let colormaps = self.assets.colormaps();

        for ((rx, rz), coords) in by_region {
            let mca_path = region_dir.join(format!("r.{rx}.{rz}.mca"));
            let region = match RegionFile::open(&mca_path) {
                Ok(rf) => rf,
                Err(AnvilError::Io(e)) if e.kind() == ErrorKind::NotFound => continue,
                Err(AnvilError::InvalidHeader) => continue,
                Err(e) => return Err(SlicerError::Anvil(e)),
            };

            for (cx, cz, cx_off, cz_off) in coords {
                let lx = cx.rem_euclid(32) as u8;
                let lz = cz.rem_euclid(32) as u8;
                let Some(chunk) = region.read_chunk(lx, lz)? else {
                    continue;
                };
                if !chunk.is_full() {
                    continue;
                }
                self.sample_chunk_into_grid(
                    dim,
                    &chunk,
                    cx,
                    cz,
                    cx_off,
                    cz_off,
                    scale,
                    voxels_per_chunk,
                    step_xz,
                    colormaps,
                    slices_map,
                );
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_chunk_into_grid(
        &self,
        dim: &DimensionId,
        chunk: &ChunkData,
        cx: i32,
        cz: i32,
        cx_off: usize,
        cz_off: usize,
        scale: usize,
        voxels_per_chunk: usize,
        step_xz: usize,
        colormaps: &polymer_assets::BiomeColormaps,
        slices_map: &mut BTreeMap<i16, Vec<GridCell>>,
    ) {
        let hidden_cols = compute_hidden_columns(&self.hidden_zones, dim, cx, cz);
        if hidden_cols.iter().all(|&h| h) {
            return;
        }

        let has_sky = chunk.sections.iter().any(|s| s.sky_light.is_some());
        let max_sky_sec = chunk
            .sections
            .iter()
            .filter(|s| s.sky_light.is_some())
            .map(|s| s.y)
            .max()
            .or_else(|| chunk.sections.iter().map(|s| s.y).max());

        let base_vx = cx_off * voxels_per_chunk;
        let base_vz = cz_off * voxels_per_chunk;
        let sections_per_slice = scale as i32;
        let voxels_per_sec_y = 16 / scale;

        let col_min_y: Option<[i32; 256]> = (*dim == DimensionId::Overworld).then(|| {
            let raw_surface = crate::compute_overworld_surface_y(chunk, &self.assets);
            let depth = crate::OVERWORLD_SURFACE_DEPTH.max(scale as i32);
            let mut mins = [i32::MIN; 256];
            for lz in 0..16usize {
                for lx in 0..16usize {
                    let mut local_min = i32::MAX;
                    for dz in -1i32..=1 {
                        let nz = lz as i32 + dz;
                        if !(0..16).contains(&nz) {
                            continue;
                        }
                        for dx in -1i32..=1 {
                            let nx = lx as i32 + dx;
                            if !(0..16).contains(&nx) {
                                continue;
                            }
                            let sy = raw_surface[((nz as usize) << 4) | (nx as usize)];
                            if sy != i32::MIN {
                                local_min = local_min.min(sy);
                            }
                        }
                    }
                    if local_min != i32::MAX {
                        mins[(lz << 4) | lx] = local_min.saturating_sub(depth);
                    }
                }
            }
            mins
        });
        let chunk_min_cut =
            col_min_y.and_then(|mins| mins.into_iter().filter(|&v| v != i32::MIN).min());

        for sec in &chunk.sections {
            let sec_bot_y = i32::from(sec.y) * 16;
            let sec_top_y = sec_bot_y + 15;
            if let Some(m) = chunk_min_cut
                && sec_top_y < m
            {
                if sec_top_y < m - 16 {
                    continue;
                }
                let slice_y = i32::from(sec.y).div_euclid(sections_per_slice) as i16;
                let sec_in_slice = i32::from(sec.y).rem_euclid(sections_per_slice) as usize;
                let slice_vy_base = sec_in_slice * voxels_per_sec_y;
                let slice_buf = slices_map
                    .entry(slice_y)
                    .or_insert_with(|| vec![GridCell::default(); SLICE_VOXELS]);
                let full_top_dy = (scale.min(16) - 1) as u8;
                let solid_cell = GridCell {
                    top_rgb: [128; 3],
                    side_rgb: [128; 3],
                    alpha: 255,
                    flags: LOD_FLAG_OPAQUE,
                    tier: TIER_OPAQUE,
                    hidden: true,
                    light: 0,
                    top_dy: full_top_dy,
                };
                for vz_local in 0..voxels_per_chunk {
                    let vz = base_vz + vz_local;
                    let lz_base = vz_local * scale;
                    for vx_local in 0..voxels_per_chunk {
                        let vx = base_vx + vx_local;
                        let lx_base = vx_local * scale;
                        let mut any_visible = false;
                        'col_vis: for dz in (0..scale).step_by(step_xz) {
                            let lz = lz_base + dz;
                            for dx in (0..scale).step_by(step_xz) {
                                let lx = lx_base + dx;
                                if !hidden_cols[(lz << 4) | lx] {
                                    any_visible = true;
                                    break 'col_vis;
                                }
                            }
                        }
                        if !any_visible {
                            continue;
                        }
                        for vy_local in 0..voxels_per_sec_y {
                            let slice_vy = slice_vy_base + vy_local;
                            slice_buf[slice_vy * 1024 + vz * 32 + vx] = solid_cell;
                        }
                    }
                }
                continue;
            }

            let resolved_blocks: Vec<BlockColorInfo> = sec
                .block_palette
                .iter()
                .map(|bs| {
                    let id = if bs.properties.is_empty() {
                        self.assets.lookup_id(&bs.name)
                    } else {
                        self.assets.lookup_id(&bs.canonical_key())
                    };
                    *self.assets.lut_by_id(id)
                })
                .collect();

            let has_non_air_block =
                !sec.block_indices.is_empty() && resolved_blocks.iter().any(|info| !info.is_air);
            let default_sky = if has_sky && max_sky_sec.is_some_and(|m| sec.y > m) {
                15u8
            } else {
                0u8
            };
            let has_any_sky = sec.sky_light.is_some() || default_sky > 0;
            let has_any_blk = sec.block_light.is_some();

            if !has_non_air_block && !has_any_sky && !has_any_blk {
                continue;
            }

            let resolved_biomes: Vec<[[u8; 3]; 4]> = sec
                .biome_palette
                .iter()
                .map(|b| sample_biome_slots(colormaps, b))
                .collect();
            let default_biome = sample_biome_slots(colormaps, "minecraft:plains");
            let has_biomes = !resolved_biomes.is_empty() && sec.biome_indices.len() >= 64;

            let slice_y = i32::from(sec.y).div_euclid(sections_per_slice) as i16;
            let sec_in_slice = i32::from(sec.y).rem_euclid(sections_per_slice) as usize;
            let slice_vy_base = sec_in_slice * voxels_per_sec_y;

            let slice_buf = slices_map
                .entry(slice_y)
                .or_insert_with(|| vec![GridCell::default(); SLICE_VOXELS]);

            for vy_local in 0..voxels_per_sec_y {
                let slice_vy = slice_vy_base + vy_local;
                let ly_base = vy_local * scale;
                for vz_local in 0..voxels_per_chunk {
                    let vz = base_vz + vz_local;
                    let lz_base = vz_local * scale;
                    for vx_local in 0..voxels_per_chunk {
                        let vx = base_vx + vx_local;
                        let lx_base = vx_local * scale;

                        let mut acc = ClusterAccum::default();
                        for dy in 0..scale {
                            let ly = ly_base + dy;
                            let wy = sec_bot_y + ly as i32;
                            for dz in (0..scale).step_by(step_xz) {
                                let lz = lz_base + dz;
                                for dx in (0..scale).step_by(step_xz) {
                                    let lx = lx_base + dx;
                                    let col = (lz << 4) | lx;
                                    if hidden_cols[col] {
                                        continue;
                                    }
                                    let idx = (ly << 8) | col;
                                    let sky = sec
                                        .sky_light
                                        .as_deref()
                                        .map_or(default_sky, |arr| nibble_at(arr, idx));
                                    if col_min_y
                                        .is_some_and(|mins| mins[col] != i32::MIN && wy < mins[col])
                                        && sky == 0
                                    {
                                        acc.push_hidden_opaque(0, 0, dy.min(15) as u8);
                                        continue;
                                    }
                                    let mut blk = sec
                                        .block_light
                                        .as_deref()
                                        .map_or(0, |arr| nibble_at(arr, idx));

                                    let info = if has_non_air_block {
                                        sec.block_indices
                                            .get(idx)
                                            .and_then(|&pi| resolved_blocks.get(usize::from(pi)))
                                            .copied()
                                            .unwrap_or(BlockColorInfo::AIR)
                                    } else {
                                        BlockColorInfo::AIR
                                    };

                                    if !info.is_air && info.light_emission > 0 {
                                        blk = blk.max(info.light_emission.min(15));
                                    }

                                    let (tier, flags) = classify_block(&info);
                                    if tier == TIER_AIR {
                                        acc.push_air(sky, blk);
                                        continue;
                                    }

                                    let biome_slots = if has_biomes {
                                        let bcell = ((ly >> 2) << 4) | ((lz >> 2) << 2) | (lx >> 2);
                                        sec.biome_indices
                                            .get(bcell)
                                            .and_then(|&bi| resolved_biomes.get(usize::from(bi)))
                                            .copied()
                                            .unwrap_or(default_biome)
                                    } else {
                                        default_biome
                                    };
                                    let tint = resolve_tint(info.tint, &biome_slots);
                                    let top_rgb =
                                        tint_rgb([info.rgba[0], info.rgba[1], info.rgba[2]], tint);
                                    let side_rgb = tint_rgb(
                                        [info.side_rgba[0], info.side_rgba[1], info.side_rgba[2]],
                                        tint,
                                    );
                                    let alpha = if tier >= TIER_CUTOUT {
                                        255
                                    } else {
                                        info.rgba[3].max(1)
                                    };

                                    acc.push_material(
                                        tier, flags, top_rgb, side_rgb, alpha, sky, blk, dy as u8,
                                    );
                                }
                            }
                        }

                        slice_buf[slice_vy * 1024 + vz * 32 + vx] = acc.finish();
                    }
                }
            }
        }
    }
}

fn cascade_child_quadrant(
    child: &LodSection,
    ox: usize,
    oz: usize,
    slices_map: &mut BTreeMap<i16, Vec<GridCell>>,
) {
    let px_base = ox * 16;
    let pz_base = oz * 16;
    let child_scale = 1usize << child.level;
    let default_child_top = (child_scale - 1).min(15) as u8;

    for c_slice in &child.slices {
        if c_slice.voxel_indices.is_empty() && c_slice.light.is_empty() {
            continue;
        }
        let p_slice_y = c_slice.slice_y.div_euclid(2);
        let py_base = (c_slice.slice_y.rem_euclid(2) as usize) * 8;
        let p_buf = slices_map
            .entry(p_slice_y)
            .or_insert_with(|| vec![GridCell::default(); SLICE_VOXELS]);

        for ly in 0..8usize {
            let cy_base = ly * 2;
            let py = py_base + ly;
            for lz in 0..16usize {
                let cz_base = lz * 2;
                let pz = pz_base + lz;
                for lx in 0..16usize {
                    let cx_base = lx * 2;
                    let px = px_base + lx;

                    let mut acc = ClusterAccum::default();
                    for dy in 0..2usize {
                        let cy = cy_base + dy;
                        for dz in 0..2usize {
                            let cz = cz_base + dz;
                            for dx in 0..2usize {
                                let cx = cx_base + dx;
                                let cidx = cy * 1024 + cz * 32 + cx;
                                let light = c_slice.light.get(cidx).copied().unwrap_or(0);
                                let sky = light >> 4;
                                let blk = light & 0x0F;
                                let vidx = c_slice
                                    .voxel_indices
                                    .get(cidx)
                                    .copied()
                                    .unwrap_or(LOD_AIR_IDX);
                                let child_top = c_slice
                                    .top_heights
                                    .get(cidx)
                                    .copied()
                                    .unwrap_or(default_child_top)
                                    .min(default_child_top);
                                let parent_sub_dy = (dy * child_scale) + usize::from(child_top);
                                debug_assert!(parent_sub_dy <= 15);
                                let parent_sub_dy = parent_sub_dy.min(15) as u8;

                                match vidx {
                                    LOD_AIR_IDX => acc.push_air(sky, blk),
                                    LOD_HIDDEN_IDX => acc.push_hidden_opaque(sky, blk, parent_sub_dy),
                                    mat_i => {
                                        if let Some(mat) =
                                            child.materials.get(usize::from(mat_i - 2))
                                        {
                                            let tier = tier_from_flags(mat.flags);
                                            acc.push_material(
                                                tier,
                                                mat.flags,
                                                mat.top_rgb,
                                                mat.side_rgb,
                                                mat.alpha,
                                                sky,
                                                blk,
                                                parent_sub_dy,
                                            );
                                        } else {
                                            acc.push_air(sky, blk);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    p_buf[py * 1024 + pz * 32 + px] = acc.finish();
                }
            }
        }
    }
}

fn apply_anti_xray(grid: &mut [GridCell], height: usize, scale: usize) {
    let full_top_dy = (scale.min(16) - 1) as u8;
    let is_full_opaque = |c: &GridCell| c.tier == TIER_OPAQUE && c.top_dy >= full_top_dy;

    let mut hidden_mask = vec![false; grid.len()];
    for y in 0..height {
        let y_off = y * 1024;
        for z in 0..LOD_SECTION_XZ {
            let z_off = y_off + z * 32;
            for x in 0..LOD_SECTION_XZ {
                let idx = z_off + x;
                if grid[idx].hidden || !is_full_opaque(&grid[idx]) {
                    continue;
                }
                let enclosed = x > 0
                    && x + 1 < LOD_SECTION_XZ
                    && z > 0
                    && z + 1 < LOD_SECTION_XZ
                    && y > 0
                    && y + 1 < height
                    && is_full_opaque(&grid[idx - 1])
                    && is_full_opaque(&grid[idx + 1])
                    && is_full_opaque(&grid[idx - 32])
                    && is_full_opaque(&grid[idx + 32])
                    && is_full_opaque(&grid[idx - 1024])
                    && grid[idx + 1024].tier == TIER_OPAQUE;
                if enclosed {
                    hidden_mask[idx] = true;
                }
            }
        }
    }

    for (cell, is_hidden) in grid.iter_mut().zip(hidden_mask) {
        if is_hidden {
            cell.hidden = true;
        }
        if cell.hidden {
            cell.light = 0;
        }
    }
}

fn quantize_and_pack(
    level: u8,
    sx: i32,
    sz: i32,
    min_slice: i16,
    slice_count: usize,
    grid: &[GridCell],
) -> LodSection {
    let mut active_slices = Vec::with_capacity(slice_count);
    for (s, slice_cells) in grid.chunks_exact(SLICE_VOXELS).enumerate() {
        if slice_cells.iter().any(|c| c.tier != TIER_AIR) {
            active_slices.push((s, min_slice + s as i16));
        }
    }

    if active_slices.is_empty() {
        return LodSection {
            level,
            sx,
            sz,
            materials: Vec::new(),
            slices: Vec::new(),
        };
    }

    let mut chosen_bits = 3u8;
    for bits in [6u8, 5, 4, 3] {
        let mut unique = HashMap::<u64, ()>::new();
        let mut exceeded = false;
        for &(s, _) in &active_slices {
            let base = s * SLICE_VOXELS;
            for cell in &grid[base..base + SLICE_VOXELS] {
                if cell.tier == TIER_AIR || cell.hidden {
                    continue;
                }
                let mat = quantize_cell_material(cell, bits);
                unique.insert(mat_key(&mat), ());
                if unique.len() > MAX_LOD_MATERIALS_CAP {
                    exceeded = true;
                    break;
                }
            }
            if exceeded {
                break;
            }
        }
        if !exceeded {
            chosen_bits = bits;
            break;
        }
    }

    let mut materials: Vec<LodMaterial> = Vec::new();
    let mut key_to_idx: HashMap<u64, u16> = HashMap::new();
    let mut slices = Vec::with_capacity(active_slices.len());

    for (s, slice_y) in active_slices {
        let base = s * SLICE_VOXELS;
        let slice_cells = &grid[base..base + SLICE_VOXELS];
        let mut voxel_indices = Vec::with_capacity(SLICE_VOXELS);
        let mut light = Vec::with_capacity(SLICE_VOXELS);
        let mut top_heights = Vec::with_capacity(SLICE_VOXELS);
        let mut any_light = false;

        for cell in slice_cells {
            if cell.light != 0 {
                any_light = true;
            }
            light.push(cell.light);

            if cell.tier == TIER_AIR {
                voxel_indices.push(LOD_AIR_IDX);
                top_heights.push(0);
            } else if cell.hidden {
                voxel_indices.push(LOD_HIDDEN_IDX);
                top_heights.push(cell.top_dy.min(15));
            } else {
                let mat = quantize_cell_material(cell, chosen_bits);
                let key = mat_key(&mat);
                let idx = if let Some(&existing) = key_to_idx.get(&key) {
                    existing
                } else if materials.len() < MAX_LOD_MATERIALS_CAP {
                    let next = (materials.len() + 2) as u16;
                    materials.push(mat);
                    key_to_idx.insert(key, next);
                    next
                } else {
                    let nearest = nearest_material_idx(&materials, &mat);
                    key_to_idx.insert(key, nearest);
                    nearest
                };
                voxel_indices.push(idx);
                top_heights.push(cell.top_dy.min(15));
            }
        }

        if !any_light {
            light.clear();
        }

        slices.push(LodSlice {
            slice_y,
            voxel_indices,
            light,
            top_heights,
        });
    }

    LodSection {
        level,
        sx,
        sz,
        materials,
        slices,
    }
}

#[derive(Default)]
struct ClusterAccum {
    best_tier: u8,
    sum_top: [f32; 3],
    sum_side: [f32; 3],
    sum_alpha: u32,
    color_count: u32,
    flags: u8,
    max_sky: u8,
    max_blk: u8,
    top_dy: u8,
}

impl ClusterAccum {
    #[inline]
    fn push_air(&mut self, sky: u8, blk: u8) {
        self.max_sky = self.max_sky.max(sky);
        self.max_blk = self.max_blk.max(blk);
    }

    #[inline]
    fn push_hidden_opaque(&mut self, sky: u8, blk: u8, sub_top_dy: u8) {
        self.max_sky = self.max_sky.max(sky);
        self.max_blk = self.max_blk.max(blk);
        if TIER_OPAQUE > self.best_tier {
            self.best_tier = TIER_OPAQUE;
            self.sum_top = [0.0; 3];
            self.sum_side = [0.0; 3];
            self.sum_alpha = 0;
            self.color_count = 0;
            self.flags = LOD_FLAG_OPAQUE;
            self.top_dy = sub_top_dy;
        } else {
            self.top_dy = self.top_dy.max(sub_top_dy);
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_material(
        &mut self,
        tier: u8,
        flags: u8,
        top_rgb: [u8; 3],
        side_rgb: [u8; 3],
        alpha: u8,
        sky: u8,
        blk: u8,
        sub_top_dy: u8,
    ) {
        self.max_sky = self.max_sky.max(sky);
        self.max_blk = self.max_blk.max(blk);
        if tier < self.best_tier {
            return;
        }
        if tier > self.best_tier {
            self.best_tier = tier;
            self.sum_top = [0.0; 3];
            self.sum_side = [0.0; 3];
            self.sum_alpha = 0;
            self.color_count = 0;
            self.flags = base_flags_for_tier(tier);
            self.top_dy = sub_top_dy;
        } else {
            self.top_dy = self.top_dy.max(sub_top_dy);
        }
        self.sum_top[0] += SRGB_LUT[usize::from(top_rgb[0])];
        self.sum_top[1] += SRGB_LUT[usize::from(top_rgb[1])];
        self.sum_top[2] += SRGB_LUT[usize::from(top_rgb[2])];
        self.sum_side[0] += SRGB_LUT[usize::from(side_rgb[0])];
        self.sum_side[1] += SRGB_LUT[usize::from(side_rgb[1])];
        self.sum_side[2] += SRGB_LUT[usize::from(side_rgb[2])];
        self.sum_alpha += u32::from(alpha);
        self.color_count += 1;
        self.flags |= flags;
    }

    #[inline]
    fn finish(self) -> GridCell {
        let light = (self.max_sky.min(15) << 4) | self.max_blk.min(15);
        if self.best_tier == TIER_AIR {
            return GridCell {
                light,
                ..GridCell::default()
            };
        }
        if self.color_count == 0 {
            return GridCell {
                top_rgb: [128, 128, 128],
                side_rgb: [128, 128, 128],
                alpha: 255,
                flags: LOD_FLAG_OPAQUE,
                tier: TIER_OPAQUE,
                hidden: true,
                light,
                top_dy: self.top_dy.min(15),
            };
        }
        let inv = 1.0 / self.color_count as f32;
        let top_rgb = [
            linear_to_srgb(self.sum_top[0] * inv),
            linear_to_srgb(self.sum_top[1] * inv),
            linear_to_srgb(self.sum_top[2] * inv),
        ];
        let side_rgb = [
            linear_to_srgb(self.sum_side[0] * inv),
            linear_to_srgb(self.sum_side[1] * inv),
            linear_to_srgb(self.sum_side[2] * inv),
        ];
        let alpha = if self.best_tier >= TIER_CUTOUT {
            255
        } else {
            (self.sum_alpha / self.color_count).clamp(1, 255) as u8
        };
        GridCell {
            top_rgb,
            side_rgb,
            alpha,
            flags: self.flags,
            tier: self.best_tier,
            hidden: false,
            light,
            top_dy: self.top_dy.min(15),
        }
    }
}

#[inline]
fn base_flags_for_tier(tier: u8) -> u8 {
    match tier {
        TIER_OPAQUE => LOD_FLAG_OPAQUE,
        TIER_CUTOUT => LOD_FLAG_CUTOUT,
        _ => 0,
    }
}

#[inline]
fn classify_block(info: &BlockColorInfo) -> (u8, u8) {
    if info.is_air {
        return (TIER_AIR, 0);
    }
    let emissive = if info.light_emission > 0 {
        LOD_FLAG_EMISSIVE
    } else {
        0
    };
    if info.is_opaque {
        (TIER_OPAQUE, LOD_FLAG_OPAQUE | emissive)
    } else if info.is_foliage || (!info.is_translucent && !info.is_water) {
        (TIER_CUTOUT, LOD_FLAG_CUTOUT | emissive)
    } else if info.is_water {
        (TIER_WATER_TRANSLUCENT, LOD_FLAG_WATER | emissive)
    } else {
        (TIER_WATER_TRANSLUCENT, emissive)
    }
}

#[inline]
fn tier_from_flags(flags: u8) -> u8 {
    if flags & LOD_FLAG_OPAQUE != 0 {
        TIER_OPAQUE
    } else if flags & LOD_FLAG_CUTOUT != 0 {
        TIER_CUTOUT
    } else {
        TIER_WATER_TRANSLUCENT
    }
}

fn sample_biome_slots(colormaps: &polymer_assets::BiomeColormaps, biome: &str) -> [[u8; 3]; 4] {
    [
        colormaps.sample_tint(biome, TintKind::Grass),
        colormaps.sample_tint(biome, TintKind::Foliage),
        colormaps.sample_tint(biome, TintKind::DryFoliage),
        colormaps.sample_tint(biome, TintKind::Water),
    ]
}

#[inline]
fn resolve_tint(tint: TintKind, slots: &[[u8; 3]; 4]) -> [u8; 3] {
    match tint {
        TintKind::None => [255, 255, 255],
        TintKind::Grass => slots[0],
        TintKind::Foliage => slots[1],
        TintKind::DryFoliage => slots[2],
        TintKind::Water => slots[3],
        TintKind::Constant(rgb) => [
            ((rgb >> 16) & 0xFF) as u8,
            ((rgb >> 8) & 0xFF) as u8,
            (rgb & 0xFF) as u8,
        ],
    }
}

#[inline]
fn tint_rgb(rgb: [u8; 3], tint: [u8; 3]) -> [u8; 3] {
    [
        ((u16::from(rgb[0]) * u16::from(tint[0]) + 127) / 255) as u8,
        ((u16::from(rgb[1]) * u16::from(tint[1]) + 127) / 255) as u8,
        ((u16::from(rgb[2]) * u16::from(tint[2]) + 127) / 255) as u8,
    ]
}

#[inline]
fn quantize_channel(val: u8, bits: u8) -> u8 {
    let shift = 8 - bits;
    let q = val >> shift;
    match bits {
        6 => (q << 2) | (q >> 4),
        5 => (q << 3) | (q >> 2),
        4 => (q << 4) | q,
        3 => (q << 5) | (q << 2) | (q >> 1),
        _ => val,
    }
}

#[inline]
fn quantize_cell_material(cell: &GridCell, bits: u8) -> LodMaterial {
    let alpha = if cell.alpha == 255 {
        255
    } else {
        (cell.alpha & 0xF8).clamp(8, 248)
    };
    LodMaterial {
        top_rgb: [
            quantize_channel(cell.top_rgb[0], bits),
            quantize_channel(cell.top_rgb[1], bits),
            quantize_channel(cell.top_rgb[2], bits),
        ],
        side_rgb: [
            quantize_channel(cell.side_rgb[0], bits),
            quantize_channel(cell.side_rgb[1], bits),
            quantize_channel(cell.side_rgb[2], bits),
        ],
        alpha,
        flags: cell.flags,
    }
}

#[inline]
fn mat_key(m: &LodMaterial) -> u64 {
    u64::from_le_bytes([
        m.top_rgb[0],
        m.top_rgb[1],
        m.top_rgb[2],
        m.side_rgb[0],
        m.side_rgb[1],
        m.side_rgb[2],
        m.alpha,
        m.flags,
    ])
}

fn nearest_material_idx(materials: &[LodMaterial], target: &LodMaterial) -> u16 {
    let mut best_idx = 2u16;
    let mut best_dist = u32::MAX;
    let same_flag_exists = materials.iter().any(|m| m.flags == target.flags);
    for (i, m) in materials.iter().enumerate() {
        if same_flag_exists && m.flags != target.flags {
            continue;
        }
        let d = rgb_dist_sq(m.top_rgb, target.top_rgb)
            + rgb_dist_sq(m.side_rgb, target.side_rgb)
            + u32::from(m.alpha.abs_diff(target.alpha)).pow(2);
        if d < best_dist {
            best_dist = d;
            best_idx = (i + 2) as u16;
            if d == 0 {
                break;
            }
        }
    }
    best_idx
}

#[inline]
fn rgb_dist_sq(a: [u8; 3], b: [u8; 3]) -> u32 {
    let dr = u32::from(a[0].abs_diff(b[0]));
    let dg = u32::from(a[1].abs_diff(b[1]));
    let db = u32::from(a[2].abs_diff(b[2]));
    dr * dr + dg * dg + db * db
}

#[inline]
fn nibble_at(arr: &[u8], idx: usize) -> u8 {
    arr.get(idx / 2)
        .map_or(0, |&b| (b >> ((idx & 1) * 4)) & 0x0F)
}

#[inline]
fn unix_nanos_i64() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos().min(i64::MAX as u128) as i64)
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
    use std::path::Path;
    use std::sync::atomic::AtomicU64;

    static LOD_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let seq = LOD_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "hoshisora_lod_{prefix}_{}_{seq}",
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
            buf.push(2);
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

    fn open_test_db(data_dir: &Path, dim_slug: &str) -> Connection {
        Connection::open(data_dir.join(format!("lod_{dim_slug}.sqlite"))).unwrap()
    }

    fn decode_lod(compressed: &[u8]) -> LodSection {
        let raw = zstd::bulk::decompress(compressed, MAX_LOD_DECOMPRESSED_BYTES).unwrap();
        LodSection::decode(&raw).unwrap()
    }

    fn voxel_at(sec: &LodSection, slice_y: i16, vx: usize, vy: usize, vz: usize) -> (u16, u8) {
        let slice = sec.slices.iter().find(|s| s.slice_y == slice_y).unwrap();
        let idx = vy * 1024 + vz * 32 + vx;
        let v = slice.voxel_indices[idx];
        let light = slice.light.get(idx).copied().unwrap_or(0);
        (v, light)
    }

    fn build_test_assets() -> Arc<AssetRegistry> {
        let mut blocks = BTreeMap::new();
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
        blocks.insert(
            "demo:tinted_marker".into(),
            BlockAppearanceEntry {
                visual_kind: VisualKind::Vanilla,
                client_blockstate: None,
                model_id: None,
                textures: BTreeMap::from([("all".into(), "minecraft:block/white_wool".into())]),
                tint: TintKind::Constant(0xFF8040),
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

    fn write_test_chunk(
        region_dir: &Path,
        chunks: &[(u8, u8, Vec<u8>)],
    ) {
        std::fs::create_dir_all(region_dir).unwrap();
        std::fs::write(region_dir.join("r.0.0.mca"), build_mca(chunks)).unwrap();
    }

    fn make_chunk_nbt(
        cx: i32,
        cz: i32,
        palette: Vec<TestBlockEntry<'_>>,
        indices: &[u16],
        sky: &[i8],
        blk: &[i8],
    ) -> Vec<u8> {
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
                    data: Some(LongArray::new(pack_non_spanning(indices, 4))),
                },
                biomes: TestBiomes {
                    palette: vec!["minecraft:forest"],
                    data: None,
                },
                sky_light: ByteArray::new(sky.to_vec()),
                block_light: ByteArray::new(blk.to_vec()),
            }],
        })
        .unwrap()
    }

    #[test]
    fn priority_anti_xray_and_hidden_zone() {
        let tmp = TempDir::new("priority");
        let world_dir = tmp.0.join("world");
        let data_dir = tmp.0.join("data");
        let region_dir = world_dir.join("dimensions/minecraft/overworld/region");

        let palette = vec![
            TestBlockEntry { name: "minecraft:air" },          // 0
            TestBlockEntry { name: "minecraft:stone" },        // 1 (opaque)
            TestBlockEntry { name: "minecraft:short_grass" },  // 2 (cutout/foliage)
            TestBlockEntry { name: "minecraft:water" },        // 3 (water)
            TestBlockEntry { name: "minecraft:diamond_ore" },  // 4 (buried opaque)
            TestBlockEntry { name: "minecraft:diamond_block" },// 5 (in HiddenZone)
            TestBlockEntry { name: "minecraft:oak_leaves" },   // 6 (cutout/foliage)
        ];

        // Chunk (0, 0):
        // - Fill y=0..=9 solid stone across x=0..16, z=0..16 (so vy=0..=4 in LOD slice 0).
        // - Put buried diamond_ore at (4, 4, 4) -> LOD (2, 2, 2), completely surrounded by opaque LOD neighbors.
        // - Cluster at LOD (1, 5, 1) -> world (2..4, 10..12, 2..4): mix stone + short_grass + water + air -> opaque wins.
        // - Cluster at LOD (2, 5, 1) -> world (4..6, 10..12, 2..4): mix oak_leaves + water + air -> cutout wins.
        // - Cluster at LOD (3, 5, 1) -> world (6..8, 10..12, 2..4): mix water + air -> water wins.
        // - HiddenZone at world (12..13, 12..13): diamond_block at y=10..12 -> masked to air!
        let mut indices = vec![0u16; 4096];
        for ly in 0..=9usize {
            for lz in 0..16usize {
                for lx in 0..16usize {
                    indices[(ly << 8) | (lz << 4) | lx] = 1;
                }
            }
        }
        indices[(4 << 8) | (4 << 4) | 4] = 4;
        indices[(5 << 8) | (5 << 4) | 5] = 4;

        // Mixed opaque + cutout + water cluster at (2..4, 10..12, 2..4) -> LOD (1, 5, 1)
        indices[(10 << 8) | (2 << 4) | 2] = 1; // stone
        indices[(10 << 8) | (2 << 4) | 3] = 2; // short_grass
        indices[(11 << 8) | (2 << 4) | 2] = 3; // water

        // Mixed cutout + water cluster at (4..6, 10..12, 2..4) -> LOD (2, 5, 1)
        indices[(10 << 8) | (2 << 4) | 4] = 6; // oak_leaves
        indices[(10 << 8) | (2 << 4) | 5] = 3; // water

        // Water + air cluster at (6..8, 10..12, 2..4) -> LOD (3, 5, 1)
        indices[(10 << 8) | (2 << 4) | 6] = 3; // water

        // HiddenZone exposed diamond_block at (12..16, 0..12, 12..16) -> LOD (6..=7, 0..=5, 6..=7) -> L2 (3, 0..=2, 3)
        for ly in 0..12usize {
            for lz in 12..16usize {
                for lx in 12..16usize {
                    indices[(ly << 8) | (lz << 4) | lx] = 5;
                }
            }
        }

        let mut sky = vec![0i8; 2048];
        let mut blk = vec![0i8; 2048];
        // Give buried voxel (4, 4, 4) non-zero light to verify Anti-X-Ray clears it,
        // and give exposed cluster (2, 10, 2) sky=12, blk=9 (via nibble_at layout).
        let buried_idx = (4 << 8) | (4 << 4) | 4;
        sky[buried_idx / 2] = 0x55;
        blk[buried_idx / 2] = 0x77;
        let exp_idx = (10 << 8) | (2 << 4) | 2;
        sky[exp_idx / 2] |= if exp_idx & 1 == 0 { 0x0C } else { 0xC0u8 as i8 };
        blk[exp_idx / 2] |= if exp_idx & 1 == 0 { 0x09 } else { 0x90u8 as i8 };

        let nbt = make_chunk_nbt(0, 0, palette, &indices, &sky, &blk);
        write_test_chunk(&region_dir, &[(0, 0, nbt)]);

        let hidden_zones = vec![HiddenZone {
            dimension: DimensionId::Overworld,
            min_x: 12,
            max_x: 15,
            min_z: 12,
            max_z: 15,
        }];
        let assets = build_test_assets();
        let builder = LodBuilder::new(&world_dir, &data_dir, assets, hidden_zones, 3, 16);

        let compressed = builder
            .get_section(&DimensionId::Overworld, 1, 0, 0)
            .unwrap()
            .unwrap();
        let sec = decode_lod(&compressed);
        assert_eq!(sec.level, 1);
        assert!(sec.materials.len() <= MAX_LOD_MATERIALS_CAP);

        // Priority checks at vy = 5:
        let (v_op, l_op) = voxel_at(&sec, 0, 1, 5, 1);
        assert!(v_op >= 2);
        assert_ne!(sec.materials[usize::from(v_op - 2)].flags & LOD_FLAG_OPAQUE, 0);
        assert_eq!(l_op >> 4, 12);
        assert_eq!(l_op & 0x0F, 9);

        let (v_cut, _) = voxel_at(&sec, 0, 2, 5, 1);
        assert!(v_cut >= 2);
        assert_ne!(sec.materials[usize::from(v_cut - 2)].flags & LOD_FLAG_CUTOUT, 0);

        let (v_wat, _) = voxel_at(&sec, 0, 3, 5, 1);
        assert!(v_wat >= 2);
        assert_ne!(sec.materials[usize::from(v_wat - 2)].flags & LOD_FLAG_WATER, 0);

        // Anti-X-Ray: interior voxel (2, 2, 2) surrounded by opaque in 32xHx32 grid -> LOD_HIDDEN_IDX + light 0
        let (v_hidden, l_hidden) = voxel_at(&sec, 0, 2, 2, 2);
        assert_eq!(v_hidden, LOD_HIDDEN_IDX);
        assert_eq!(l_hidden, 0);

        // HiddenZone column (6..=7, *, 6..=7) -> masked to LOD_AIR_IDX + light 0
        for vy in 0..=5usize {
            let (v_hz, l_hz) = voxel_at(&sec, 0, 6, vy, 6);
            assert_eq!(v_hz, LOD_AIR_IDX);
            assert_eq!(l_hz, 0);
        }

        // L2 Voxy cascade from cached L1 child (0, 0) preserves surface & Anti-X-Ray!
        let compressed_l2 = builder
            .get_section(&DimensionId::Overworld, 2, 0, 0)
            .unwrap()
            .unwrap();
        let sec_l2 = decode_lod(&compressed_l2);
        assert_eq!(sec_l2.level, 2);
        let (v_l2_hidden, l_l2_hidden) = voxel_at(&sec_l2, 0, 1, 1, 1);
        assert_eq!(v_l2_hidden, LOD_HIDDEN_IDX);
        assert_eq!(l_l2_hidden, 0);
        let (v_l2_hz, _) = voxel_at(&sec_l2, 0, 3, 2, 3);
        assert_eq!(v_l2_hz, LOD_AIR_IDX);

        // Cold L3 direct downsampling without cached L2 children in a fresh builder
        let tmp_cold = TempDir::new("cold_l3");
        let cold_builder = LodBuilder::new(
            &world_dir,
            tmp_cold.0.join("data"),
            build_test_assets(),
            vec![HiddenZone {
                dimension: DimensionId::Overworld,
                min_x: 0,
                max_x: 15,
                min_z: 0,
                max_z: 15,
            }],
            3,
            16,
        );
        let compressed_l3 = cold_builder
            .get_section(&DimensionId::Overworld, 3, 0, 0)
            .unwrap()
            .unwrap();
        let sec_l3 = decode_lod(&compressed_l3);
        assert_eq!(sec_l3.level, 3);
        assert!(sec_l3.slices.is_empty());
    }

    #[test]
    fn sqlite_cache_hit_mtime_invalidation_and_disk_eviction() {
        let tmp = TempDir::new("sqlite");
        let world_dir = tmp.0.join("world");
        let data_dir = tmp.0.join("data");
        let region_dir = world_dir.join("dimensions/minecraft/overworld/region");

        let assets = build_test_assets();
        let builder = LodBuilder::new(&world_dir, &data_dir, Arc::clone(&assets), Vec::new(), 3, 16);

        // Absent region -> Ok(None)
        assert!(
            builder
                .get_section(&DimensionId::Overworld, 1, 5, 5)
                .unwrap()
                .is_none()
        );
        // Invalid level -> Err(InvalidLevel)
        assert!(matches!(
            builder.get_section(&DimensionId::Overworld, 0, 0, 0),
            Err(SlicerError::InvalidLevel(0))
        ));
        assert!(matches!(
            builder.get_section(&DimensionId::Overworld, 4, 0, 0),
            Err(SlicerError::InvalidLevel(4))
        ));

        let palette_a = vec![TestBlockEntry {
            name: "minecraft:stone",
        }];
        let indices_a = vec![0u16; 4096];
        let sky = vec![0xFFu8 as i8; 2048];
        let blk = vec![0i8; 2048];
        let nbt_a = make_chunk_nbt(0, 0, palette_a, &indices_a, &sky, &blk);
        write_test_chunk(&region_dir, &[(0, 0, nbt_a)]);

        let first = builder
            .get_section(&DimensionId::Overworld, 1, 0, 0)
            .unwrap()
            .unwrap();

        // Clear RAM cache so next call hits SQLite and updates last_access.
        builder
            .ram_cache
            .lock()
            .unwrap()
            .clear();
        let access_before: i64 = open_test_db(&data_dir, "overworld")
            .query_row(
                "SELECT last_access FROM lod_sections_v4 WHERE level = 1 AND sx = 0 AND sz = 0",
                [],
                |r| r.get(0),
            )
            .unwrap();

        let second = builder
            .get_section(&DimensionId::Overworld, 1, 0, 0)
            .unwrap()
            .unwrap();
        assert_eq!(first, second);
        let access_after: i64 = open_test_db(&data_dir, "overworld")
            .query_row(
                "SELECT last_access FROM lod_sections_v4 WHERE level = 1 AND sx = 0 AND sz = 0",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(access_after > access_before);

        // Rewrite r.0.0.mca with a tinted material -> mtime changes -> cache invalidates and returns new payload!
        std::thread::sleep(std::time::Duration::from_millis(15));
        let palette_b = vec![TestBlockEntry {
            name: "demo:tinted_marker",
        }];
        let nbt_b = make_chunk_nbt(0, 0, palette_b, &indices_a, &sky, &blk);
        write_test_chunk(&region_dir, &[(0, 0, nbt_b)]);

        let updated = builder
            .get_section(&DimensionId::Overworld, 1, 0, 0)
            .unwrap()
            .unwrap();
        assert_ne!(updated, first);
        let dec_updated = decode_lod(&updated);
        assert!(!dec_updated.materials.is_empty());
        // Constant(0xFF8040) tinted white wool should have R > G > B
        let m = &dec_updated.materials[0];
        assert!(m.top_rgb[0] > m.top_rgb[1] && m.top_rgb[1] > m.top_rgb[2]);

        // Disk LRU eviction check with tiny disk cap
        let lru_builder =
            LodBuilder::with_limits(&world_dir, &data_dir, assets, Vec::new(), 3, 0, 150);
        lru_builder
            .sqlite_put("testdim", 1, 0, 0, 1, &[1u8; 100])
            .unwrap();
        lru_builder
            .sqlite_put("testdim", 1, 1, 0, 1, &[2u8; 100])
            .unwrap();
        let count: i64 = open_test_db(&data_dir, "testdim")
            .query_row("SELECT COUNT(*) FROM lod_sections_v4", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1);
        let meta_total: i64 = open_test_db(&data_dir, "testdim")
            .query_row(
                "SELECT val FROM lod_meta WHERE key = 'total_bytes'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(meta_total, 100);
        assert!(
            lru_builder
                .sqlite_get("testdim", 1, 1, 0, 1)
                .unwrap()
                .is_some()
        );
        assert!(
            lru_builder
                .sqlite_get("testdim", 1, 0, 0, 1)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn single_flight_concurrent_get_section_builds_once() {
        let tmp = TempDir::new("singleflight");
        let world_dir = tmp.0.join("world");
        let data_dir = tmp.0.join("data");
        let region_dir = world_dir.join("dimensions/minecraft/overworld/region");

        let palette = vec![TestBlockEntry {
            name: "minecraft:stone",
        }];
        let indices = vec![0u16; 4096];
        let sky = vec![0xFFu8 as i8; 2048];
        let blk = vec![0i8; 2048];
        let nbt = make_chunk_nbt(0, 0, palette, &indices, &sky, &blk);
        write_test_chunk(&region_dir, &[(0, 0, nbt)]);

        let builder = Arc::new(LodBuilder::new(
            &world_dir,
            &data_dir,
            build_test_assets(),
            Vec::new(),
            3,
            16,
        ));
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let builder = Arc::clone(&builder);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                builder
                    .get_section(&DimensionId::Overworld, 1, 0, 0)
                    .unwrap()
                    .unwrap()
            }));
        }
        let first = handles.remove(0).join().unwrap();
        for handle in handles {
            assert_eq!(handle.join().unwrap(), first);
        }
        assert_eq!(builder.build_count.load(Ordering::Relaxed), 1);

        let db = open_test_db(&data_dir, "overworld");
        let rows: i64 = db
            .query_row("SELECT COUNT(*) FROM lod_sections_v4", [], |r| r.get(0))
            .unwrap();
        assert_eq!(rows, 1);
        let meta_total: i64 = db
            .query_row(
                "SELECT val FROM lod_meta WHERE key = 'total_bytes'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(meta_total, first.len() as i64);
    }

    #[test]
    fn hlod_v2_top_heights_cascade_exact_across_l1_to_l4_and_drops_v1_table() {
        let tmp = TempDir::new("top_heights");
        let world_dir = tmp.0.join("world");
        let data_dir = tmp.0.join("data");
        let region_dir = world_dir.join("dimensions/minecraft/overworld/region");

        // Pre-create legacy v1 lod_sections table in sqlite and verify open_conn drops it.
        std::fs::create_dir_all(&data_dir).unwrap();
        {
            let conn = Connection::open(data_dir.join("lod_overworld.sqlite")).unwrap();
            conn.execute_batch(
                "CREATE TABLE lod_sections (level INTEGER, sx INTEGER, sz INTEGER, mtime INTEGER, payload BLOB, last_access INTEGER);",
            )
            .unwrap();
        }

        // Fill y=0..=14 (world y=48..=62 if section y=3, so let's place section y=3, ly=0..=14 stone + air at ly=15 -> y=62 ground, y=63 air!).
        let palette = vec![
            TestBlockEntry { name: "minecraft:air" },
            TestBlockEntry { name: "minecraft:stone" },
        ];
        let mut indices = vec![0u16; 4096];
        for ly in 0..=14usize {
            for lz in 0..16usize {
                for lx in 0..16usize {
                    indices[(ly << 8) | (lz << 4) | lx] = 1;
                }
            }
        }
        let sky = vec![0xFFu8 as i8; 2048];
        let blk = vec![0i8; 2048];
        let nbt = fastnbt::to_bytes(&TestChunk {
            data_version: 4903,
            x_pos: 0,
            y_pos: -4,
            z_pos: 0,
            status: "minecraft:full",
            sections: vec![TestSection {
                y: 3, // world Y = 48..=63
                block_states: TestBlockStates {
                    palette,
                    data: Some(LongArray::new(pack_non_spanning(&indices, 4))),
                },
                biomes: TestBiomes {
                    palette: vec!["minecraft:plains"],
                    data: None,
                },
                sky_light: ByteArray::new(sky),
                block_light: ByteArray::new(blk),
            }],
        })
        .unwrap();
        write_test_chunk(&region_dir, &[(0, 0, nbt)]);

        let builder = LodBuilder::new(&world_dir, &data_dir, build_test_assets(), Vec::new(), 4, 16);
        let l1 = decode_lod(&builder.get_section(&DimensionId::Overworld, 1, 0, 0).unwrap().unwrap());
        {
            let v1_exists: i64 = open_test_db(&data_dir, "overworld")
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='lod_sections'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(v1_exists, 0);
        }

        // Verify y=62 ground -> exact Y=63.0 across L1 (scale=2), L2 (scale=4), L3 (scale=8), L4 (scale=16).
        let check_level_top = |sec: &LodSection, expected_top_y: i32| {
            let s = 1i32 << sec.level;
            let step_y = (s / 16).max(1);
            let sl = sec.slices.last().unwrap();
            // Highest occupied voxel in column (0, 0)
            let mut found = None;
            for ly in (0..LOD_SLICE_Y).rev() {
                let idx = ly * 1024;
                if sl.voxel_indices[idx] >= 2 {
                    let wy_voxel = i32::from(sl.slice_y) * (LOD_SLICE_Y as i32) * s + (ly as i32) * s;
                    let top_nibble = i32::from(sl.top_heights[idx]);
                    found = Some(wy_voxel + (top_nibble + 1) * step_y);
                    break;
                }
            }
            assert_eq!(found, Some(expected_top_y), "level {} mismatch", sec.level);
        };

        check_level_top(&l1, 63);
        let l2 = decode_lod(&builder.get_section(&DimensionId::Overworld, 2, 0, 0).unwrap().unwrap());
        check_level_top(&l2, 63);
        let l3 = decode_lod(&builder.get_section(&DimensionId::Overworld, 3, 0, 0).unwrap().unwrap());
        check_level_top(&l3, 63);
        let l4 = decode_lod(&builder.get_section(&DimensionId::Overworld, 4, 0, 0).unwrap().unwrap());
        check_level_top(&l4, 63);
    }

    #[test]
    fn quantize_and_pack_enforces_2046_material_cap() {
        let mut grid = vec![GridCell::default(); SLICE_VOXELS];
        for (i, cell) in grid.iter_mut().take(3500).enumerate() {
            *cell = GridCell {
                top_rgb: [
                    ((i * 7) & 0xFF) as u8,
                    ((i * 13) & 0xFF) as u8,
                    ((i * 29) & 0xFF) as u8,
                ],
                side_rgb: [
                    ((i * 11) & 0xFF) as u8,
                    ((i * 17) & 0xFF) as u8,
                    ((i * 31) & 0xFF) as u8,
                ],
                alpha: 255,
                flags: LOD_FLAG_OPAQUE,
                tier: TIER_OPAQUE,
                hidden: false,
                light: 0xF0,
                top_dy: 0,
            };
        }
        let section = quantize_and_pack(1, 0, 0, 0, 1, &grid);
        assert!(section.materials.len() <= MAX_LOD_MATERIALS_CAP);
        assert!(!section.materials.is_empty());
        let encoded = section.encode().unwrap();
        let decoded = LodSection::decode(&encoded).unwrap();
        assert_eq!(decoded.materials.len(), section.materials.len());
    }

    #[test]
    fn anti_xray_preserves_partial_height_slopes_and_overworld_lod_strips_deep_caves() {
        // 1. Partial-height opaque slope voxel (top_dy = 0 < full_top_dy = 1 at level=1) must NEVER be hidden!
        let mut grid = vec![GridCell::default(); 3 * SLICE_VOXELS];
        let full_cell = GridCell {
            top_rgb: [100, 150, 80],
            side_rgb: [90, 90, 90],
            alpha: 255,
            flags: LOD_FLAG_OPAQUE,
            tier: TIER_OPAQUE,
            hidden: false,
            light: 0xF0,
            top_dy: 1,
        };
        let half_cell = GridCell { top_dy: 0, ..full_cell };
        for y in 0..3usize {
            for z in 0..4usize {
                for x in 0..4usize {
                    grid[y * 1024 + z * 32 + x] = full_cell;
                }
            }
        }
        // Center of 3x3x3 at (1, 1, 1) has top_dy = 0 -> partial height slope!
        grid[1024 + 32 + 1] = half_cell;
        // Full opaque surrounded at (2, 1, 2) -> gets hidden while keeping top_dy = 1!
        apply_anti_xray(&mut grid, 3 * LOD_SLICE_Y, 2);
        assert!(!grid[1024 + 32 + 1].hidden);
        assert!(grid[1024 + 64 + 2].hidden);

        let sec = quantize_and_pack(1, 0, 0, 0, 3, &grid);
        let idx_half = 1024 + 32 + 1;
        let idx_hid = 1024 + 64 + 2;
        assert!(sec.slices[0].voxel_indices[idx_half] >= 2);
        assert_eq!(sec.slices[0].top_heights[idx_half], 0);
        assert_eq!(sec.slices[0].voxel_indices[idx_hid], LOD_HIDDEN_IDX);
        assert_eq!(sec.slices[0].top_heights[idx_hid], 1);

        // 2. Overworld LOD strips deep dark cave (y=10 under y=70 surface) while preserving Nether cave.
        let tmp = TempDir::new("lod_ow_depth");
        let world_dir = tmp.0.join("world");
        let data_dir = tmp.0.join("data");
        let ow_dir = world_dir.join("dimensions/minecraft/overworld/region");
        let nether_dir = world_dir.join("dimensions/minecraft/the_nether/region");

        let palette = vec![
            TestBlockEntry { name: "minecraft:air" },
            TestBlockEntry { name: "minecraft:stone" },
        ];
        let mut s0 = vec![1u16; 4096]; // y=0..15
        for ly in 10..=11usize {
            for lz in 4..=5usize {
                for lx in 4..=5usize {
                    s0[(ly << 8) | (lz << 4) | lx] = 0; // 2x2x2 cave at y=10..11 -> LOD (2, 5, 2)
                }
            }
        }
        let mut s4 = vec![0u16; 4096]; // y=64..79
        for ly in 0..=6usize {
            for lz in 0..16usize {
                for lx in 0..16usize {
                    s4[(ly << 8) | (lz << 4) | lx] = 1; // surface y=70
                }
            }
        }
        let sky0 = vec![0i8; 2048];
        let mut sky4 = vec![0i8; 2048];
        for ly in 7..16usize {
            for lz in 0..16usize {
                for lx in 0..16usize {
                    let idx = (ly << 8) | (lz << 4) | lx;
                    sky4[idx >> 1] = -1; // 0xFF
                }
            }
        }
        let blk = vec![0i8; 2048];

        let make_nbt = |s0_arr: &[u16], s4_arr: &[u16]| {
            fastnbt::to_bytes(&TestChunk {
                data_version: 4903,
                x_pos: 0,
                y_pos: -4,
                z_pos: 0,
                status: "minecraft:full",
                sections: vec![
                    TestSection {
                        y: 0,
                        block_states: TestBlockStates {
                            palette: palette.clone(),
                            data: Some(LongArray::new(pack_non_spanning(s0_arr, 4))),
                        },
                        biomes: TestBiomes {
                            palette: vec!["minecraft:plains"],
                            data: None,
                        },
                        sky_light: ByteArray::new(sky0.clone()),
                        block_light: ByteArray::new(blk.clone()),
                    },
                    TestSection {
                        y: 4,
                        block_states: TestBlockStates {
                            palette: palette.clone(),
                            data: Some(LongArray::new(pack_non_spanning(s4_arr, 4))),
                        },
                        biomes: TestBiomes {
                            palette: vec!["minecraft:plains"],
                            data: None,
                        },
                        sky_light: ByteArray::new(sky4.clone()),
                        block_light: ByteArray::new(blk.clone()),
                    },
                ],
            })
            .unwrap()
        };

        write_test_chunk(&ow_dir, &[(0, 0, make_nbt(&s0, &s4))]);
        write_test_chunk(&nether_dir, &[(0, 0, make_nbt(&s0, &s4))]);

        let builder = LodBuilder::new(&world_dir, &data_dir, build_test_assets(), Vec::new(), 3, 16);
        let ow_lod = decode_lod(&builder.get_section(&DimensionId::Overworld, 1, 0, 0).unwrap().unwrap());
        // Deep section y=0 (slice_y=0, top_y=15 < 70 - 16 - 32 = 22) is completely skipped in Overworld LOD!
        assert!(!ow_lod.slices.iter().any(|sl| sl.slice_y == 0));

        // Nether keeps deep cavern slice_y=0 with cave air at (2, 5, 2)
        let nether_lod = decode_lod(&builder.get_section(&DimensionId::TheNether, 1, 0, 0).unwrap().unwrap());
        assert_eq!(voxel_at(&nether_lod, 0, 2, 5, 2).0, LOD_AIR_IDX);
    }
}
