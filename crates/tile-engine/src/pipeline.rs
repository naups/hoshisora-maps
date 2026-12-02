use crate::render::{
    LAYER_DAY, LAYER_NETHER_ROOF, LAYER_NIGHT, downsample_2x2, encode_webp_lossless,
    is_image_empty, render_region_tiles,
};
use crate::store::{TileRecord, TileStore, db_path_for_dimension};
use crate::TileError;
use hoshisora_protocol::{DimensionId, HiddenZone};
use image::{ImageFormat, RgbaImage};
use mc_anvil::{AnvilError, RegionFile, list_regions};
use polymer_assets::AssetRegistry;
use rayon::prelude::*;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const REGION_BATCH_SIZE: usize = 32;
const MIPMAP_BATCH_SIZE: usize = 64;

#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub worker_threads: usize,
    pub full: bool,
    pub region_filter: Option<(i32, i32)>,
    pub region_range: Option<(i32, i32, i32, i32)>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            worker_threads: 2,
            full: false,
            region_filter: None,
            region_range: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RenderStats {
    pub regions_scanned: usize,
    pub regions_rendered: usize,
    pub tiles_written: usize,
}

type EncodedRegion = (i32, i32, [u8; 4096], Vec<TileRecord>);

enum MipOp {
    Upsert(TileRecord),
    Delete((i32, i32, i32, i32)),
}

pub fn render_dimension(
    world_dir: &Path,
    data_dir: &Path,
    dim: &DimensionId,
    assets: &AssetRegistry,
    hidden_zones: &[HiddenZone],
    opts: &RenderOptions,
) -> Result<RenderStats, TileError> {
    let db_path = db_path_for_dimension(data_dir, dim);
    let mut store = TileStore::open(&db_path)?;

    let mut regions = list_regions(world_dir, dim)?;
    if let Some((fx, fz)) = opts.region_filter {
        regions.retain(|(rx, rz, _)| *rx == fx && *rz == fz);
    }
    if let Some((rx_min, rx_max, rz_min, rz_max)) = opts.region_range {
        regions.retain(|(rx, rz, _)| {
            (rx_min..=rx_max).contains(rx) && (rz_min..=rz_max).contains(rz)
        });
    }

    let mut stats = RenderStats::default();
    let mut dirty: Vec<(i32, i32, PathBuf)> = Vec::new();

    for (rx, rz, path) in regions {
        stats.regions_scanned += 1;
        let region = match RegionFile::open(&path) {
            Ok(r) => r,
            Err(AnvilError::InvalidHeader) => {
                tracing::debug!("skipping region with invalid/empty header: {}", path.display());
                continue;
            }
            Err(e) => return Err(TileError::Anvil(e)),
        };

        if !opts.full {
            let stored = store.get_region_timestamps(rx, rz)?;
            if stored.as_deref() == Some(region.timestamp_bytes().as_slice()) {
                continue;
            }
        }
        dirty.push((rx, rz, path));
    }

    if dirty.is_empty() {
        return Ok(stats);
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(opts.worker_threads.max(1))
        .build()?;

    let mut dirty_parents: BTreeSet<(i32, i32, i32)> = BTreeSet::new();
    let is_nether = dim == &DimensionId::TheNether;

    for batch in dirty.chunks(REGION_BATCH_SIZE) {
        let rendered: Vec<Result<Option<EncodedRegion>, TileError>> = pool.install(|| {
            batch
                .par_iter()
                .map(|(rx, rz, path)| {
                    render_dirty_region(*rx, *rz, path, dim, assets, hidden_zones)
                })
                .collect()
        });

        for item in rendered {
            let Some((rx, rz, timestamps, records)) = item? else {
                continue;
            };
            store.upsert_region_tiles(rx, rz, &timestamps, &records)?;
            stats.regions_rendered += 1;
            stats.tiles_written += records.len();

            let ptx = rx.div_euclid(2);
            let ptz = rz.div_euclid(2);
            dirty_parents.insert((LAYER_DAY, ptx, ptz));
            dirty_parents.insert((LAYER_NIGHT, ptx, ptz));
            if is_nether {
                dirty_parents.insert((LAYER_NETHER_ROOF, ptx, ptz));
            }
        }
    }

    for z in (-6..=-1).rev() {
        if dirty_parents.is_empty() {
            break;
        }
        let coords: Vec<(i32, i32, i32)> = dirty_parents.iter().copied().collect();
        let mut next_parents: BTreeSet<(i32, i32, i32)> = BTreeSet::new();

        type MipmapJob = (i32, i32, i32, [Option<Vec<u8>>; 4]);
        for batch in coords.chunks(MIPMAP_BATCH_SIZE) {
            let mut jobs: Vec<MipmapJob> = Vec::with_capacity(batch.len());
            for &(layer, ptx, ptz) in batch {
                let c0 = store
                    .get_tile(layer, z + 1, ptx * 2, ptz * 2)?
                    .map(|(b, _)| b);
                let c1 = store
                    .get_tile(layer, z + 1, ptx * 2 + 1, ptz * 2)?
                    .map(|(b, _)| b);
                let c2 = store
                    .get_tile(layer, z + 1, ptx * 2, ptz * 2 + 1)?
                    .map(|(b, _)| b);
                let c3 = store
                    .get_tile(layer, z + 1, ptx * 2 + 1, ptz * 2 + 1)?
                    .map(|(b, _)| b);
                jobs.push((layer, ptx, ptz, [c0, c1, c2, c3]));
                next_parents.insert((layer, ptx.div_euclid(2), ptz.div_euclid(2)));
            }

            let ops: Vec<Result<MipOp, TileError>> = pool.install(|| {
                jobs.par_iter()
                    .map(|(layer, ptx, ptz, children)| build_mipmap_tile(*layer, z, *ptx, *ptz, children))
                    .collect()
            });

            let mut upserts = Vec::new();
            let mut deletes = Vec::new();
            for op in ops {
                match op? {
                    MipOp::Upsert(rec) => upserts.push(rec),
                    MipOp::Delete(coord) => deletes.push(coord),
                }
            }
            stats.tiles_written += upserts.len();
            store.apply_tile_changes(&upserts, &deletes)?;
        }

        dirty_parents = next_parents;
    }

    Ok(stats)
}

fn render_dirty_region(
    rx: i32,
    rz: i32,
    path: &Path,
    dim: &DimensionId,
    assets: &AssetRegistry,
    hidden_zones: &[HiddenZone],
) -> Result<Option<EncodedRegion>, TileError> {
    let region = match RegionFile::open(path) {
        Ok(r) => r,
        Err(AnvilError::InvalidHeader) => return Ok(None),
        Err(e) => return Err(TileError::Anvil(e)),
    };
    let timestamps = *region.timestamp_bytes();
    let rendered = render_region_tiles(&region, dim, rx, rz, assets, hidden_zones)?;

    let mut records = Vec::with_capacity(3);
    push_encoded_layer(LAYER_DAY, rx, rz, &rendered.day, &mut records)?;
    push_encoded_layer(LAYER_NIGHT, rx, rz, &rendered.night, &mut records)?;
    if let Some(roof) = rendered.nether_roof.as_ref() {
        push_encoded_layer(LAYER_NETHER_ROOF, rx, rz, roof, &mut records)?;
    }

    Ok(Some((rx, rz, timestamps, records)))
}

fn push_encoded_layer(
    layer: i32,
    rx: i32,
    rz: i32,
    img: &RgbaImage,
    out: &mut Vec<TileRecord>,
) -> Result<(), TileError> {
    if is_image_empty(img) {
        return Ok(());
    }
    let (webp, hash) = encode_webp_lossless(img)?;
    out.push(TileRecord {
        layer,
        z: 0,
        tx: rx,
        tz: rz,
        webp,
        hash,
    });
    Ok(())
}

fn decode_webp(bytes: &[u8]) -> Result<RgbaImage, TileError> {
    Ok(image::load_from_memory_with_format(bytes, ImageFormat::WebP)?.to_rgba8())
}

fn build_mipmap_tile(
    layer: i32,
    z: i32,
    tx: i32,
    tz: i32,
    children: &[Option<Vec<u8>>; 4],
) -> Result<MipOp, TileError> {
    let decoded: [Option<RgbaImage>; 4] = [
        children[0].as_deref().map(decode_webp).transpose()?,
        children[1].as_deref().map(decode_webp).transpose()?,
        children[2].as_deref().map(decode_webp).transpose()?,
        children[3].as_deref().map(decode_webp).transpose()?,
    ];
    if decoded.iter().all(Option::is_none) {
        return Ok(MipOp::Delete((layer, z, tx, tz)));
    }
    let parent_img = downsample_2x2([
        decoded[0].as_ref(),
        decoded[1].as_ref(),
        decoded[2].as_ref(),
        decoded[3].as_ref(),
    ]);
    if is_image_empty(&parent_img) {
        return Ok(MipOp::Delete((layer, z, tx, tz)));
    }
    let (webp, hash) = encode_webp_lossless(&parent_img)?;
    Ok(MipOp::Upsert(TileRecord {
        layer,
        z,
        tx,
        tz,
        webp,
        hash,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ReadOnlyTilePool;
    use crate::render::test_helpers::{SynthSection, write_synthetic_mca};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "hoshisora_pipeline_{name}_{}_{seq}",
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

    #[test]
    fn incremental_timestamp_skip_mipmap_pyramid_and_invalid_header_skip() {
        let tmp = TempDir::new("inc");
        let world_dir = tmp.0.join("world");
        let data_dir = tmp.0.join("data");
        let reg_dir = world_dir.join("dimensions/minecraft/overworld/region");
        std::fs::create_dir_all(&reg_dir).unwrap();

        let grass_sec = SynthSection::filled(4, "minecraft:grass_block", "minecraft:plains");
        let sand_sec = SynthSection::filled(4, "minecraft:sand", "minecraft:desert");

        // Regions (0,0), (1,0), (-1,-1) plus a 0-byte empty region (2,2) that must be skipped gracefully
        write_synthetic_mca(
            &reg_dir.join("r.0.0.mca"),
            0,
            0,
            &[(0, 0, 100, vec![grass_sec.clone()])],
        );
        write_synthetic_mca(
            &reg_dir.join("r.1.0.mca"),
            1,
            0,
            &[(0, 0, 100, vec![sand_sec.clone()])],
        );
        write_synthetic_mca(
            &reg_dir.join("r.-1.-1.mca"),
            -1,
            -1,
            &[(31, 31, 100, vec![grass_sec])],
        );
        std::fs::write(reg_dir.join("r.2.2.mca"), []).unwrap();

        let assets = AssetRegistry::build(None, None, None).unwrap();
        let opts = RenderOptions {
            worker_threads: 2,
            full: false,
            region_filter: None,
            region_range: None,
        };

        // Pass 1: renders 3 valid regions, skips 0-byte r.2.2.mca gracefully
        let stats1 = render_dimension(
            &world_dir,
            &data_dir,
            &DimensionId::Overworld,
            &assets,
            &[],
            &opts,
        )
        .unwrap();
        assert_eq!(stats1.regions_scanned, 4);
        assert_eq!(stats1.regions_rendered, 3);
        // Z=0: 3*2=6; Z=-1: (0,0) and (-1,-1) *2 = 4; Z=-2..-6: (0,0) and (-1,-1) *2 each
        assert!(stats1.tiles_written >= 12);

        let db_path = db_path_for_dimension(&data_dir, &DimensionId::Overworld);
        let pool = ReadOnlyTilePool::open(&db_path, 4).unwrap();
        assert!(pool.get_tile(LAYER_DAY, 0, 0, 0).unwrap().is_some());
        assert!(pool.get_tile(LAYER_DAY, 0, 1, 0).unwrap().is_some());
        assert!(pool.get_tile(LAYER_DAY, 0, -1, -1).unwrap().is_some());
        // Check mipmap pyramid Z=-1 and Z=-2 for both positive (0,0) and negative (-1,-1)
        let (z1_bytes, z1_hash) = pool.get_tile(LAYER_DAY, -1, 0, 0).unwrap().unwrap();
        let z1_img = decode_webp(&z1_bytes).unwrap();
        // Q0 (0,0) has grass at top-left (0,0); Q1 (1,0) has sand at (256, 0)
        assert!(z1_img.get_pixel(1, 1).0[1] > z1_img.get_pixel(1, 1).0[0]);
        assert!(z1_img.get_pixel(257, 1).0[0] > z1_img.get_pixel(257, 1).0[2]);
        assert!(pool.get_tile(LAYER_DAY, -2, 0, 0).unwrap().is_some());
        assert!(pool.get_tile(LAYER_DAY, -2, -1, -1).unwrap().is_some());
        drop(pool);

        // Pass 2: unchanged timestamps -> 0 rendered, 0 tiles written
        let stats2 = render_dimension(
            &world_dir,
            &data_dir,
            &DimensionId::Overworld,
            &assets,
            &[],
            &opts,
        )
        .unwrap();
        assert_eq!(stats2.regions_scanned, 4);
        assert_eq!(stats2.regions_rendered, 0);
        assert_eq!(stats2.tiles_written, 0);

        // Pass 3: mutate r.0.0.mca timestamp & block -> only 1 region re-rendered & Z=-1 updated
        let snow_sec = SynthSection::filled(4, "minecraft:snow_block", "minecraft:snowy_plains");
        write_synthetic_mca(
            &reg_dir.join("r.0.0.mca"),
            0,
            0,
            &[(0, 0, 101, vec![snow_sec])],
        );
        let stats3 = render_dimension(
            &world_dir,
            &data_dir,
            &DimensionId::Overworld,
            &assets,
            &[],
            &opts,
        )
        .unwrap();
        assert_eq!(stats3.regions_rendered, 1);

        let pool2 = ReadOnlyTilePool::open(&db_path, 2).unwrap();
        let (z1_new_bytes, z1_new_hash) = pool2.get_tile(LAYER_DAY, -1, 0, 0).unwrap().unwrap();
        assert_ne!(z1_new_hash, z1_hash);
        let z1_new_img = decode_webp(&z1_new_bytes).unwrap();
        let snow_px = z1_new_img.get_pixel(1, 1).0;
        assert!(snow_px[0] > 200 && snow_px[1] > 200 && snow_px[2] > 200);
    }

    #[test]
    fn region_range_filters_inclusive_bounds_including_negative_coords() {
        let tmp = TempDir::new("range");
        let world_dir = tmp.0.join("world");
        let data_dir = tmp.0.join("data");
        let reg_dir = world_dir.join("dimensions/minecraft/overworld/region");
        std::fs::create_dir_all(&reg_dir).unwrap();

        let grass_sec = SynthSection::filled(4, "minecraft:grass_block", "minecraft:plains");
        let inside = [(-1, -2), (1, 0), (0, -1)];
        let outside = [(-2, -1), (2, -1), (0, -3), (0, 1)];
        for &(rx, rz) in inside.iter().chain(outside.iter()) {
            write_synthetic_mca(
                &reg_dir.join(format!("r.{rx}.{rz}.mca")),
                rx,
                rz,
                &[(0, 0, 100, vec![grass_sec.clone()])],
            );
        }

        let assets = AssetRegistry::build(None, None, None).unwrap();
        let opts = RenderOptions {
            worker_threads: 2,
            full: false,
            region_filter: None,
            region_range: Some((-1, 1, -2, 0)),
        };

        let stats = render_dimension(
            &world_dir,
            &data_dir,
            &DimensionId::Overworld,
            &assets,
            &[],
            &opts,
        )
        .unwrap();
        assert_eq!(stats.regions_scanned, 3);
        assert_eq!(stats.regions_rendered, 3);

        let db_path = db_path_for_dimension(&data_dir, &DimensionId::Overworld);
        let pool = ReadOnlyTilePool::open(&db_path, 2).unwrap();
        for (rx, rz) in inside {
            assert!(
                pool.get_tile(LAYER_DAY, 0, rx, rz).unwrap().is_some(),
                "expected tile ({rx}, {rz}) inside range"
            );
        }
        for (rx, rz) in outside {
            assert!(
                pool.get_tile(LAYER_DAY, 0, rx, rz).unwrap().is_none(),
                "expected tile ({rx}, {rz}) outside range"
            );
        }
    }

    #[test]
    fn benchmark_real_hoshisora_overworld_r_0_0() {
        let world_dir = Path::new("/home/nnaup/Server/Game/Hoshisora_26.2/world");
        let r00 = world_dir.join("dimensions/minecraft/overworld/region/r.0.0.mca");
        if !r00.exists() {
            return;
        }
        let pack_path = Path::new("/srv/https/cdn/files/game/minecraft/polymer/resources+pack.zip");
        let pack_opt = pack_path.exists().then_some(pack_path);
        let assets = AssetRegistry::build(None, pack_opt, None).unwrap();

        let tmp = TempDir::new("hoshisora_r00");
        let opts = RenderOptions {
            worker_threads: 2,
            full: true,
            region_filter: Some((0, 0)),
            region_range: None,
        };

        let start = Instant::now();
        let stats = render_dimension(
            world_dir,
            &tmp.0,
            &DimensionId::Overworld,
            &assets,
            &[],
            &opts,
        )
        .unwrap();
        let elapsed = start.elapsed();

        assert_eq!(stats.regions_scanned, 1);
        assert_eq!(stats.regions_rendered, 1);
        assert_eq!(stats.tiles_written, 14); // 2 layers * (Z=0 plus Z=-1..-6)

        let db_path = db_path_for_dimension(&tmp.0, &DimensionId::Overworld);
        let db_bytes = std::fs::metadata(&db_path).unwrap().len();
        let pool = ReadOnlyTilePool::open(&db_path, 4).unwrap();
        let (day_webp, _) = pool.get_tile(LAYER_DAY, 0, 0, 0).unwrap().unwrap();
        let (night_webp, _) = pool.get_tile(LAYER_NIGHT, 0, 0, 0).unwrap().unwrap();
        assert!(day_webp.starts_with(b"RIFF"));
        assert!(night_webp.starts_with(b"RIFF"));
        eprintln!(
            "Hoshisora r.0.0 rendered in {:?}: db={} bytes, day_webp={} bytes, night_webp={} bytes",
            elapsed,
            db_bytes,
            day_webp.len(),
            night_webp.len()
        );
    }
}
