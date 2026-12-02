use crate::TileError;
use hoshisora_protocol::{DimensionId, HiddenZone, TintKind};
use image::{ExtendedColorType, Rgba, RgbaImage};
use mc_anvil::{BlockStateRef, ChunkData, ChunkSection, RegionFile};
use polymer_assets::lut2d::{linear_to_srgb, srgb_to_linear};
use polymer_assets::{AssetRegistry, BlockColorInfo};
use std::collections::HashMap;
use std::sync::LazyLock;

pub const LAYER_DAY: i32 = 0;
pub const LAYER_NIGHT: i32 = 1;
pub const LAYER_NETHER_ROOF: i32 = 2;
pub const TILE_SIZE: u32 = 512;

const PIXELS_PER_TILE: usize = (TILE_SIZE as usize) * (TILE_SIZE as usize);
const NETHER_CUT_START_Y: i32 = 122;
const NETHER_ROOF_MIN_Y: i32 = 127;

static SRGB_TO_LIN_LUT: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| srgb_to_linear(i as u8)));

#[inline]
fn to_lin_rgb(rgb: [u8; 3]) -> [f32; 3] {
    let lut = &*SRGB_TO_LIN_LUT;
    [
        lut[usize::from(rgb[0])],
        lut[usize::from(rgb[1])],
        lut[usize::from(rgb[2])],
    ]
}

#[inline]
fn to_srgb_rgb(lin: [f32; 3]) -> [u8; 3] {
    [
        linear_to_srgb(lin[0]),
        linear_to_srgb(lin[1]),
        linear_to_srgb(lin[2]),
    ]
}

pub struct RenderedRegion {
    pub day: RgbaImage,
    pub night: RgbaImage,
    pub nether_roof: Option<RgbaImage>,
}

#[must_use]
pub(crate) fn is_image_empty(img: &RgbaImage) -> bool {
    img.as_raw().chunks_exact(4).all(|px| px[3] == 0)
}

pub fn encode_webp_lossless(rgba: &RgbaImage) -> Result<(Vec<u8>, i64), TileError> {
    let mut out = Vec::new();
    image::codecs::webp::WebPEncoder::new_lossless(&mut out).encode(
        rgba.as_raw(),
        rgba.width(),
        rgba.height(),
        ExtendedColorType::Rgba8,
    )?;
    let hash = xxhash_rust::xxh64::xxh64(&out, 0) as i64;
    Ok((out, hash))
}

#[must_use]
pub fn downsample_2x2(quads: [Option<&RgbaImage>; 4]) -> RgbaImage {
    let mut out = RgbaImage::new(TILE_SIZE, TILE_SIZE);
    let lut = &*SRGB_TO_LIN_LUT;

    for (q_idx, quad_opt) in quads.into_iter().enumerate() {
        let Some(src) = quad_opt else {
            continue;
        };
        let qx = (q_idx & 1) as u32 * 256;
        let qz = ((q_idx >> 1) & 1) as u32 * 256;

        match src.dimensions() {
            (512, 512) => {
                let raw = src.as_raw();
                for sy in 0..256u32 {
                    let y0 = (sy as usize) * 2;
                    let row0 = y0 * 512 * 4;
                    let row1 = (y0 + 1) * 512 * 4;
                    for sx in 0..256u32 {
                        let x0 = (sx as usize) * 2 * 4;
                        let offsets = [row0 + x0, row0 + x0 + 4, row1 + x0, row1 + x0 + 4];
                        let mut sum_a = 0.0f32;
                        let mut sum_r = 0.0f32;
                        let mut sum_g = 0.0f32;
                        let mut sum_b = 0.0f32;
                        for off in offsets {
                            let a = f32::from(raw[off + 3]) / 255.0;
                            if a > 0.0 {
                                sum_r += lut[usize::from(raw[off])] * a;
                                sum_g += lut[usize::from(raw[off + 1])] * a;
                                sum_b += lut[usize::from(raw[off + 2])] * a;
                                sum_a += a;
                            }
                        }
                        if sum_a <= 0.0 {
                            continue;
                        }
                        let avg_a = (sum_a * 0.25).clamp(0.0, 1.0);
                        let px = [
                            linear_to_srgb(sum_r / sum_a),
                            linear_to_srgb(sum_g / sum_a),
                            linear_to_srgb(sum_b / sum_a),
                            (avg_a * 255.0).round().clamp(0.0, 255.0) as u8,
                        ];
                        out.put_pixel(qx + sx, qz + sy, Rgba(px));
                    }
                }
            }
            (256, 256) => {
                image::imageops::replace(&mut out, src, i64::from(qx), i64::from(qz));
            }
            _ => {
                let resized =
                    image::imageops::resize(src, 256, 256, image::imageops::FilterType::Triangle);
                image::imageops::replace(&mut out, &resized, i64::from(qx), i64::from(qz));
            }
        }
    }
    out
}

pub fn render_region_tiles(
    region: &RegionFile,
    dim: &DimensionId,
    rx: i32,
    rz: i32,
    assets: &AssetRegistry,
    hidden_zones: &[HiddenZone],
) -> Result<RenderedRegion, TileError> {
    let reg_min_x = rx.saturating_mul(512);
    let reg_max_x = reg_min_x.saturating_add(511);
    let reg_min_z = rz.saturating_mul(512);
    let reg_max_z = reg_min_z.saturating_add(511);
    let active_zones: Vec<&HiddenZone> = hidden_zones
        .iter()
        .filter(|z| {
            &z.dimension == dim
                && z.min_x.max(z.max_x) >= reg_min_x
                && z.min_x.min(z.max_x) <= reg_max_x
                && z.min_z.max(z.max_z) >= reg_min_z
                && z.min_z.min(z.max_z) <= reg_max_z
        })
        .collect();

    let is_nether = dim == &DimensionId::TheNether;
    let mut biomes = BiomeTable::new(assets);
    let mut main_cols = vec![ColumnSample::default(); PIXELS_PER_TILE];
    let mut roof_cols = is_nether.then(|| vec![ColumnSample::default(); PIXELS_PER_TILE]);

    for lcz in 0..32u8 {
        for lcx in 0..32u8 {
            if !region.chunk_present(lcx, lcz) {
                continue;
            }
            let Some(chunk) = region.read_chunk(lcx, lcz)? else {
                continue;
            };
            if !chunk.is_full() {
                continue;
            }

            let cx = rx * 32 + i32::from(lcx);
            let cz = rz * 32 + i32::from(lcz);
            let chunk_zones: Vec<&HiddenZone> = active_zones
                .iter()
                .copied()
                .filter(|z| z.intersects_chunk(dim, cx, cz))
                .collect();

            let sections_desc = prepare_sections(&chunk, assets);
            let px_base = usize::from(lcx) * 16;
            let pz_base = usize::from(lcz) * 16;

            for lz in 0..16usize {
                let bz = cz * 16 + lz as i32;
                let pz = pz_base + lz;
                let row_off = pz * (TILE_SIZE as usize) + px_base;
                for lx in 0..16usize {
                    let bx = cx * 16 + lx as i32;
                    if !chunk_zones.is_empty()
                        && chunk_zones.iter().any(|z| z.contains(dim, bx, bz))
                    {
                        continue;
                    }
                    let col_idx = row_off + lx;
                    let mut ctx = ColCtx {
                        chunk: &chunk,
                        biomes: &mut biomes,
                        lx,
                        lz,
                    };
                    if is_nether {
                        main_cols[col_idx] = sample_nether_roof_cut(&mut ctx, &sections_desc);
                        if let Some(roof) = roof_cols.as_mut() {
                            roof[col_idx] = sample_top_down(
                                &mut ctx,
                                &sections_desc,
                                NETHER_ROOF_MIN_Y,
                                i32::MAX,
                            );
                        }
                    } else {
                        main_cols[col_idx] =
                            sample_top_down(&mut ctx, &sections_desc, i32::MIN, i32::MAX);
                    }
                }
            }
        }
    }

    let (day, night) = shade_day_night(&main_cols, &biomes);
    let nether_roof = roof_cols.map(|cols| shade_day_only(&cols, &biomes));

    Ok(RenderedRegion {
        day,
        night,
        nether_roof,
    })
}

#[derive(Clone, Copy)]
struct PaletteEntry {
    info: BlockColorInfo,
    is_glass_or_ice: bool,
    is_solid_ice: bool,
    is_waterlogged: bool,
    is_plant_in_water: bool,
}

struct PreparedSection<'a> {
    y: i8,
    palette: Vec<PaletteEntry>,
    indices: &'a [u16],
    all_air: bool,
}

fn prepare_sections<'a>(chunk: &'a ChunkData, assets: &AssetRegistry) -> Vec<PreparedSection<'a>> {
    let mut out: Vec<PreparedSection<'a>> = chunk
        .sections
        .iter()
        .map(|sec| prepare_single_section(sec, assets))
        .collect();
    out.sort_unstable_by_key(|b| std::cmp::Reverse(b.y));
    out
}

fn prepare_single_section<'a>(
    sec: &'a ChunkSection,
    assets: &AssetRegistry,
) -> PreparedSection<'a> {
    if sec.block_palette.is_empty() || sec.block_indices.len() < 4096 {
        return PreparedSection {
            y: sec.y,
            palette: Vec::new(),
            indices: &[],
            all_air: true,
        };
    }

    let palette: Vec<PaletteEntry> = sec
        .block_palette
        .iter()
        .map(|bs| classify_palette_entry(bs, assets))
        .collect();
    let all_air = palette
        .iter()
        .all(|p| p.info.is_air || p.info.rgba[3] == 0);

    PreparedSection {
        y: sec.y,
        palette,
        indices: &sec.block_indices,
        all_air,
    }
}

fn classify_palette_entry(bs: &BlockStateRef, assets: &AssetRegistry) -> PaletteEntry {
    let id = if bs.properties.is_empty() {
        assets.lookup_id(&bs.name)
    } else {
        assets.lookup_id(&bs.canonical_key())
    };
    let info = *assets.lut_by_id(id);
    let base_path = bs.name.split_once(':').map_or(bs.name.as_str(), |(_, p)| p);
    let is_solid_ice = matches!(base_path, "packed_ice" | "blue_ice");
    let is_glass_or_ice = !info.is_air
        && !info.is_water
        && !is_solid_ice
        && (info.is_translucent
            || base_path.contains("glass")
            || matches!(
                base_path,
                "ice" | "frosted_ice" | "slime_block" | "honey_block"
            ));
    let is_waterlogged = info.is_water
        || bs
            .properties
            .get("waterlogged")
            .is_some_and(|v| v == "true");
    let is_plant_in_water = matches!(
        base_path,
        "seagrass" | "tall_seagrass" | "kelp" | "kelp_plant" | "bubble_column"
    );

    PaletteEntry {
        info,
        is_glass_or_ice,
        is_solid_ice,
        is_waterlogged,
        is_plant_in_water,
    }
}

struct BiomeTable<'a> {
    colormaps: &'a polymer_assets::BiomeColormaps,
    index_by_name: HashMap<String, u16>,
    /// `[Grass, Foliage, DryFoliage, Water]` linear RGB tints per interned biome.
    tints: Vec<[[f32; 3]; 4]>,
}

impl<'a> BiomeTable<'a> {
    fn new(assets: &'a AssetRegistry) -> Self {
        let mut table = Self {
            colormaps: assets.colormaps(),
            index_by_name: HashMap::new(),
            tints: Vec::new(),
        };
        let _ = table.intern("minecraft:plains");
        table
    }

    fn intern(&mut self, biome: &str) -> u16 {
        if let Some(&idx) = self.index_by_name.get(biome) {
            return idx;
        }
        let idx = u16::try_from(self.tints.len()).unwrap_or(0);
        if self.tints.len() < usize::from(u16::MAX) {
            let entry = [
                to_lin_rgb(self.colormaps.sample_tint(biome, TintKind::Grass)),
                to_lin_rgb(self.colormaps.sample_tint(biome, TintKind::Foliage)),
                to_lin_rgb(self.colormaps.sample_tint(biome, TintKind::DryFoliage)),
                to_lin_rgb(self.colormaps.sample_tint(biome, TintKind::Water)),
            ];
            self.tints.push(entry);
            self.index_by_name.insert(biome.to_string(), idx);
        }
        idx
    }

    #[inline]
    fn tint(&self, biome_idx: u16, slot: usize) -> [f32; 3] {
        self.tints
            .get(usize::from(biome_idx))
            .map_or(self.tints[0][slot], |t| t[slot])
    }
}

const TINT_SLOT_NONE: u8 = 0;
const TINT_SLOT_GRASS: u8 = 1;
const TINT_SLOT_FOLIAGE: u8 = 2;
const TINT_SLOT_DRY_FOLIAGE: u8 = 3;

#[derive(Clone, Copy)]
struct ColumnSample {
    present: bool,
    has_floor: bool,
    nether_wall_cut: bool,
    surface_y: i16,
    floor_y: i16,
    biome_idx: u16,
    water_depth: u16,
    base_lin: [f32; 3],
    floor_tint_slot: u8,
    overlay_lin: [f32; 3],
    overlay_trans: f32,
    block_light: u8,
    self_emission: u8,
    sky_light: u8,
}

impl Default for ColumnSample {
    fn default() -> Self {
        Self {
            present: false,
            has_floor: false,
            nether_wall_cut: false,
            surface_y: 0,
            floor_y: 0,
            biome_idx: 0,
            water_depth: 0,
            base_lin: [0.0; 3],
            floor_tint_slot: TINT_SLOT_NONE,
            overlay_lin: [0.0; 3],
            overlay_trans: 1.0,
            block_light: 0,
            self_emission: 0,
            sky_light: 15,
        }
    }
}

struct ColCtx<'a, 'c, 'b> {
    chunk: &'c ChunkData,
    biomes: &'b mut BiomeTable<'a>,
    lx: usize,
    lz: usize,
}

struct RayAcc {
    top_y: Option<i32>,
    water_top_y: Option<i32>,
    water_depth: u16,
    floor: Option<(i32, PaletteEntry)>,
    overlay_lin: [f32; 3],
    overlay_trans: f32,
    max_emission: u8,
}

impl RayAcc {
    fn new() -> Self {
        Self {
            top_y: None,
            water_top_y: None,
            water_depth: 0,
            floor: None,
            overlay_lin: [0.0; 3],
            overlay_trans: 1.0,
            max_emission: 0,
        }
    }

    /// Processes a single block step; returns `true` when the ray terminates at an opaque/solid floor.
    fn step(&mut self, ctx: &mut ColCtx<'_, '_, '_>, y: i32, entry: PaletteEntry) -> bool {
        if entry.info.is_air || entry.info.rgba[3] == 0 {
            return false;
        }
        self.top_y.get_or_insert(y);
        self.max_emission = self.max_emission.max(entry.info.light_emission);

        if entry.is_waterlogged {
            self.water_top_y.get_or_insert(y);
            self.water_depth = self.water_depth.saturating_add(1);
            if !entry.info.is_water && !entry.is_plant_in_water {
                self.floor = Some((y, entry));
                return true;
            }
            return false;
        }

        if entry.is_glass_or_ice {
            let alpha = (f32::from(entry.info.rgba[3]) / 255.0).clamp(0.18, 0.92);
            self.composite_overlay(ctx, y, entry.info, alpha);
            return self.overlay_trans < 0.02;
        }

        if !entry.info.is_opaque
            && !entry.info.is_foliage
            && !entry.is_solid_ice
            && entry.info.rgba[3] < 128
        {
            let alpha = (f32::from(entry.info.rgba[3]) / 255.0).clamp(0.15, 0.95);
            self.composite_overlay(ctx, y, entry.info, alpha);
            return self.overlay_trans < 0.02;
        }

        self.floor = Some((y, entry));
        true
    }

    fn composite_overlay(
        &mut self,
        ctx: &mut ColCtx<'_, '_, '_>,
        y: i32,
        info: BlockColorInfo,
        alpha: f32,
    ) {
        let mut rgb = to_lin_rgb([info.rgba[0], info.rgba[1], info.rgba[2]]);
        let tint = match info.tint {
            TintKind::None => [1.0, 1.0, 1.0],
            TintKind::Constant(c) => to_lin_rgb([
                ((c >> 16) & 0xFF) as u8,
                ((c >> 8) & 0xFF) as u8,
                (c & 0xFF) as u8,
            ]),
            TintKind::Grass | TintKind::Foliage | TintKind::DryFoliage | TintKind::Water => {
                let b_name = ctx
                    .chunk
                    .biome_at(ctx.lx, y, ctx.lz)
                    .unwrap_or("minecraft:plains");
                let b_idx = ctx.biomes.intern(b_name);
                let slot = match info.tint {
                    TintKind::Grass => 0,
                    TintKind::Foliage => 1,
                    TintKind::DryFoliage => 2,
                    TintKind::Water => 3,
                    _ => 0,
                };
                ctx.biomes.tint(b_idx, slot)
            }
        };
        for c in 0..3 {
            rgb[c] *= tint[c];
            self.overlay_lin[c] += self.overlay_trans * rgb[c] * alpha;
        }
        self.overlay_trans *= 1.0 - alpha;
    }

    fn finish(
        self,
        ctx: &mut ColCtx<'_, '_, '_>,
        wall_cut: Option<(i32, PaletteEntry)>,
    ) -> ColumnSample {
        let (has_floor, nether_wall_cut, floor_y, floor_entry) = match (self.floor, wall_cut) {
            (Some((y, e)), _) => (true, false, y, Some(e)),
            (None, Some((y, e))) if self.water_depth == 0 && self.overlay_trans > 0.999 => {
                (true, true, y, Some(e))
            }
            _ => (false, false, 0, None),
        };

        let present = has_floor || self.water_depth > 0 || self.overlay_trans < 0.999;
        if !present {
            return ColumnSample::default();
        }

        let surface_y_i32 = self.top_y.or(self.water_top_y).unwrap_or(floor_y);
        let biome_y = if has_floor { floor_y } else { surface_y_i32 };
        let biome_name = ctx
            .chunk
            .biome_at(ctx.lx, biome_y, ctx.lz)
            .or_else(|| ctx.chunk.biome_at(ctx.lx, surface_y_i32, ctx.lz))
            .unwrap_or("minecraft:plains");
        let biome_idx = ctx.biomes.intern(biome_name);

        let (base_lin, floor_tint_slot, floor_emit) = if let Some(entry) = floor_entry {
            let mut rgb = to_lin_rgb([entry.info.rgba[0], entry.info.rgba[1], entry.info.rgba[2]]);
            let slot = match entry.info.tint {
                TintKind::None | TintKind::Water => TINT_SLOT_NONE,
                TintKind::Constant(c) => {
                    let t = to_lin_rgb([
                        ((c >> 16) & 0xFF) as u8,
                        ((c >> 8) & 0xFF) as u8,
                        (c & 0xFF) as u8,
                    ]);
                    for c_idx in 0..3 {
                        rgb[c_idx] *= t[c_idx];
                    }
                    TINT_SLOT_NONE
                }
                TintKind::Grass => TINT_SLOT_GRASS,
                TintKind::Foliage => TINT_SLOT_FOLIAGE,
                TintKind::DryFoliage => TINT_SLOT_DRY_FOLIAGE,
            };
            (rgb, slot, entry.info.light_emission)
        } else {
            ([0.0; 3], TINT_SLOT_NONE, 0)
        };

        let light_sample_y = if self.water_depth > 0 {
            self.water_top_y.unwrap_or(surface_y_i32)
        } else if has_floor {
            floor_y
        } else {
            surface_y_i32
        };

        let block_light = if nether_wall_cut {
            0
        } else {
            ctx.chunk
                .block_light_at(ctx.lx, light_sample_y, ctx.lz)
                .max(
                    ctx.chunk
                        .block_light_at(ctx.lx, light_sample_y.saturating_add(1), ctx.lz),
                )
                .max(self.top_y.map_or(0, |ty| {
                    ctx.chunk
                        .block_light_at(ctx.lx, ty.saturating_add(1), ctx.lz)
                }))
        };
        let sky_light = if nether_wall_cut {
            0
        } else {
            ctx.chunk
                .sky_light_at(ctx.lx, surface_y_i32.saturating_add(1), ctx.lz)
                .max(ctx.chunk.sky_light_at(ctx.lx, surface_y_i32, ctx.lz))
        };

        ColumnSample {
            present: true,
            has_floor,
            nether_wall_cut,
            surface_y: surface_y_i32.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
            floor_y: floor_y.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
            biome_idx,
            water_depth: self.water_depth,
            base_lin,
            floor_tint_slot,
            overlay_lin: self.overlay_lin,
            overlay_trans: self.overlay_trans,
            block_light,
            self_emission: self.max_emission.max(floor_emit),
            sky_light,
        }
    }
}

fn sample_top_down(
    ctx: &mut ColCtx<'_, '_, '_>,
    sections_desc: &[PreparedSection<'_>],
    min_y: i32,
    max_y: i32,
) -> ColumnSample {
    let mut acc = RayAcc::new();
    for sec in sections_desc {
        let sec_bot = i32::from(sec.y) * 16;
        let sec_top = sec_bot + 15;
        if sec_top < min_y || sec_bot > max_y || sec.all_air {
            continue;
        }
        let ly_hi = (max_y.min(sec_top) - sec_bot) as usize;
        let ly_lo = (min_y.max(sec_bot) - sec_bot) as usize;
        for ly in (ly_lo..=ly_hi).rev() {
            let pal_idx = sec.indices[(ly << 8) | (ctx.lz << 4) | ctx.lx] as usize;
            let Some(&entry) = sec.palette.get(pal_idx) else {
                continue;
            };
            if acc.step(ctx, sec_bot + ly as i32, entry) {
                return acc.finish(ctx, None);
            }
        }
    }
    acc.finish(ctx, None)
}

fn sample_nether_roof_cut(
    ctx: &mut ColCtx<'_, '_, '_>,
    sections_desc: &[PreparedSection<'_>],
) -> ColumnSample {
    let mut acc = RayAcc::new();
    let mut seen_cavity = false;
    let mut prev_sec_bot = NETHER_CUT_START_Y + 1;
    let mut wall_cut: Option<(i32, PaletteEntry)> = None;

    for sec in sections_desc {
        let sec_bot = i32::from(sec.y) * 16;
        let sec_top = sec_bot + 15;
        if sec_bot > NETHER_CUT_START_Y {
            continue;
        }
        let clamped_top = sec_top.min(NETHER_CUT_START_Y);
        if clamped_top < prev_sec_bot - 1 {
            seen_cavity = true;
        }
        prev_sec_bot = sec_bot;

        if sec.all_air {
            seen_cavity = true;
            continue;
        }

        let ly_hi = (clamped_top - sec_bot) as usize;
        for ly in (0..=ly_hi).rev() {
            let pal_idx = sec.indices[(ly << 8) | (ctx.lz << 4) | ctx.lx] as usize;
            let Some(&entry) = sec.palette.get(pal_idx) else {
                continue;
            };
            let y = sec_bot + ly as i32;

            if !seen_cavity {
                let is_open = entry.info.is_air
                    || entry.info.rgba[3] == 0
                    || entry.is_glass_or_ice
                    || (!entry.info.is_opaque
                        && !entry.info.is_foliage
                        && entry.info.rgba[3] < 128);
                if is_open {
                    seen_cavity = true;
                    if acc.step(ctx, y, entry) {
                        return acc.finish(ctx, None);
                    }
                } else {
                    wall_cut.get_or_insert((y, entry));
                }
            } else if acc.step(ctx, y, entry) {
                return acc.finish(ctx, None);
            }
        }
    }

    let fallback = if seen_cavity { None } else { wall_cut };
    acc.finish(ctx, fallback)
}

#[inline]
fn blend_biome_tint_3x3(
    cols: &[ColumnSample],
    biomes: &BiomeTable<'_>,
    px: usize,
    pz: usize,
    slot: usize,
) -> [f32; 3] {
    let x0 = px.saturating_sub(1);
    let x1 = (px + 1).min((TILE_SIZE as usize) - 1);
    let z0 = pz.saturating_sub(1);
    let z1 = (pz + 1).min((TILE_SIZE as usize) - 1);

    let mut sum = [0.0f32; 3];
    let mut count = 0.0f32;
    for nz in z0..=z1 {
        let row = nz * (TILE_SIZE as usize);
        for nx in x0..=x1 {
            let neighbor = &cols[row + nx];
            if !neighbor.present {
                continue;
            }
            let t = biomes.tint(neighbor.biome_idx, slot);
            sum[0] += t[0];
            sum[1] += t[1];
            sum[2] += t[2];
            count += 1.0;
        }
    }
    if count <= 0.0 {
        biomes.tint(cols[pz * (TILE_SIZE as usize) + px].biome_idx, slot)
    } else {
        [sum[0] / count, sum[1] / count, sum[2] / count]
    }
}

#[inline]
fn neighbor_height(cols: &[ColumnSample], x: usize, z: usize, fallback: i16) -> i16 {
    let c = &cols[z * (TILE_SIZE as usize) + x];
    if c.present { c.surface_y } else { fallback }
}

#[inline]
fn neighbor_floor_height(cols: &[ColumnSample], x: usize, z: usize, fallback: i16) -> i16 {
    let c = &cols[z * (TILE_SIZE as usize) + x];
    if c.present && c.has_floor {
        c.floor_y
    } else {
        fallback
    }
}

fn compute_day_pixel(
    cols: &[ColumnSample],
    biomes: &BiomeTable<'_>,
    px: usize,
    pz: usize,
) -> ([f32; 3], u8) {
    let w = TILE_SIZE as usize;
    let col = &cols[pz * w + px];
    if !col.present {
        return ([0.0; 3], 0);
    }

    let hc = col.surface_y;
    let lx = px.saturating_sub(1);
    let rx = (px + 1).min(w - 1);
    let uz = pz.saturating_sub(1);
    let dz = (pz + 1).min(w - 1);

    let hw = neighbor_height(cols, lx, pz, hc);
    let hn = neighbor_height(cols, px, uz, hc);
    let hnw = neighbor_height(cols, lx, uz, hc);
    let he = neighbor_height(cols, rx, pz, hc);
    let hs = neighbor_height(cols, px, dz, hc);

    let dx = f32::from(hc) - f32::from(hw);
    let dz_diff = f32::from(hc) - f32::from(hn);
    let dnw = f32::from(hc) - f32::from(hnw);
    let slope = 0.45 * dx + 0.45 * dz_diff + 0.25 * dnw;
    let shade_delta = (slope / (1.5 + slope.abs())) * 0.34;

    let taller = (i32::from(hw) - i32::from(hc)).max(0)
        + (i32::from(hn) - i32::from(hc)).max(0)
        + (i32::from(he) - i32::from(hc)).max(0)
        + (i32::from(hs) - i32::from(hc)).max(0);
    let ao = 1.0 - (taller as f32 / (4.0 + taller as f32)) * 0.22;
    let raw_shade = ((1.0 + shade_delta) * ao).clamp(0.55, 1.28);
    let emit_mix = f32::from(col.self_emission.min(15)) / 15.0;
    let shade = raw_shade * (1.0 - emit_mix) + emit_mix;

    let mut floor_lin = col.base_lin;
    if col.floor_tint_slot != TINT_SLOT_NONE {
        let tint_slot = usize::from(col.floor_tint_slot - 1);
        let t = blend_biome_tint_3x3(cols, biomes, px, pz, tint_slot);
        for c in 0..3 {
            floor_lin[c] *= t[c];
        }
    }
    if col.nether_wall_cut {
        for ch in &mut floor_lin {
            *ch *= 0.28;
        }
    }

    if col.water_depth > 0 {
        let fhc = col.floor_y;
        let fhw = neighbor_floor_height(cols, lx, pz, fhc);
        let fhn = neighbor_floor_height(cols, px, uz, fhc);
        let fslope = 0.5 * (f32::from(fhc) - f32::from(fhw))
            + 0.5 * (f32::from(fhc) - f32::from(fhn));
        let floor_relief = (1.0 + (fslope / (2.0 + fslope.abs())) * 0.20).clamp(0.82, 1.18);

        let d = f32::from(col.water_depth);
        let tr = [(-0.36 * d).exp(), (-0.13 * d).exp(), (-0.05 * d).exp()];
        let wt = blend_biome_tint_3x3(cols, biomes, px, pz, 3);
        let shallow_col = [
            wt[0] * 0.45,
            (wt[1] * 0.75 + 0.11 * wt[2]).min(0.85),
            wt[2] * 0.62,
        ];
        let deep_col = [wt[0] * 0.14, wt[1] * 0.16, wt[2] * 0.18];
        let deep_t = 1.0 - (-0.085 * d).exp();
        let surf_shade = 1.0 + (shade - 1.0) * 0.55;

        let mut water_lin = [0.0f32; 3];
        for c in 0..3 {
            let scatter = shallow_col[c] * (1.0 - deep_t) + deep_col[c] * deep_t;
            let val = if col.has_floor {
                let tr_eff = tr[c] * 0.82;
                floor_lin[c] * floor_relief * tr_eff + scatter * (1.0 - tr_eff)
            } else {
                scatter
            };
            water_lin[c] = (val * surf_shade).clamp(0.0, 1.0);
        }

        let mut final_lin = [0.0f32; 3];
        for c in 0..3 {
            final_lin[c] = (water_lin[c] * col.overlay_trans + col.overlay_lin[c]).clamp(0.0, 1.0);
        }
        return (final_lin, 255);
    }

    if col.has_floor {
        let mut final_lin = [0.0f32; 3];
        for c in 0..3 {
            let lit_floor = (floor_lin[c] * shade).clamp(0.0, 1.0);
            final_lin[c] = (lit_floor * col.overlay_trans + col.overlay_lin[c]).clamp(0.0, 1.0);
        }
        return (final_lin, 255);
    }

    // Pure translucent glass/cutout over void
    let cov = (1.0 - col.overlay_trans).clamp(0.0, 1.0);
    let alpha = (cov * 255.0).round().clamp(0.0, 255.0) as u8;
    if alpha == 0 || cov <= 1e-4 {
        return ([0.0; 3], 0);
    }
    let mut final_lin = [0.0f32; 3];
    for (c, out_c) in final_lin.iter_mut().enumerate() {
        *out_c = ((col.overlay_lin[c] / cov) * shade).clamp(0.0, 1.0);
    }
    (final_lin, alpha)
}

fn shade_day_night(cols: &[ColumnSample], biomes: &BiomeTable<'_>) -> (RgbaImage, RgbaImage) {
    let mut day_img = RgbaImage::new(TILE_SIZE, TILE_SIZE);
    let mut night_img = RgbaImage::new(TILE_SIZE, TILE_SIZE);
    let day_raw = day_img.as_mut();
    let night_raw = night_img.as_mut();
    let w = TILE_SIZE as usize;

    for pz in 0..w {
        for px in 0..w {
            let idx = pz * w + px;
            let (day_lin, alpha) = compute_day_pixel(cols, biomes, px, pz);
            if alpha == 0 {
                continue;
            }
            let col = &cols[idx];
            let day_srgb = to_srgb_rgb(day_lin);

            let light_level = col.block_light.max(col.self_emission).min(15);
            let l = f32::from(light_level) / 15.0;
            let glow = l.powf(1.35);
            let sky_f = 0.72 + 0.28 * (f32::from(col.sky_light.min(15)) / 15.0);
            let moon = [0.11 * sky_f, 0.16 * sky_f, 0.30 * sky_f];
            let torch = [1.18, 0.86, 0.52];
            let self_f = (f32::from(col.self_emission.min(15)) / 15.0).powf(1.2);
            let water_att = if col.water_depth > 0 {
                (-0.08 * f32::from(col.water_depth)).exp()
            } else {
                1.0
            };
            let bloom = [0.32 * water_att, 0.18 * water_att, 0.06 * water_att];

            let mut night_lin = [0.0f32; 3];
            for c in 0..3 {
                let lc = moon[c] * (1.0 - glow) + torch[c] * glow;
                night_lin[c] = (day_lin[c] * lc + self_f * bloom[c]).clamp(0.0, 1.0);
            }
            let night_srgb = to_srgb_rgb(night_lin);

            let off = idx * 4;
            day_raw[off..off + 3].copy_from_slice(&day_srgb);
            day_raw[off + 3] = alpha;
            night_raw[off..off + 3].copy_from_slice(&night_srgb);
            night_raw[off + 3] = alpha;
        }
    }

    (day_img, night_img)
}

fn shade_day_only(cols: &[ColumnSample], biomes: &BiomeTable<'_>) -> RgbaImage {
    let mut img = RgbaImage::new(TILE_SIZE, TILE_SIZE);
    let raw = img.as_mut();
    let w = TILE_SIZE as usize;

    for pz in 0..w {
        for px in 0..w {
            let (day_lin, alpha) = compute_day_pixel(cols, biomes, px, pz);
            if alpha == 0 {
                continue;
            }
            let srgb = to_srgb_rgb(day_lin);
            let off = (pz * w + px) * 4;
            raw[off..off + 3].copy_from_slice(&srgb);
            raw[off + 3] = alpha;
        }
    }

    img
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use fastnbt::{ByteArray, LongArray};
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use mc_anvil::RegionFile;
    use serde::Serialize;
    use std::collections::BTreeMap;
    use std::io::Write;
    use std::path::Path;

    #[derive(Serialize)]
    struct RawTestChunk {
        #[serde(rename = "DataVersion")]
        data_version: i32,
        #[serde(rename = "xPos")]
        x_pos: i32,
        #[serde(rename = "yPos")]
        y_pos: i32,
        #[serde(rename = "zPos")]
        z_pos: i32,
        #[serde(rename = "Status")]
        status: String,
        sections: Vec<RawTestSection>,
    }

    #[derive(Serialize)]
    struct RawTestSection {
        #[serde(rename = "Y")]
        y: i8,
        block_states: RawTestBlockStates,
        biomes: RawTestBiomes,
        #[serde(rename = "SkyLight", skip_serializing_if = "Option::is_none")]
        sky_light: Option<ByteArray>,
        #[serde(rename = "BlockLight", skip_serializing_if = "Option::is_none")]
        block_light: Option<ByteArray>,
    }

    #[derive(Serialize)]
    struct RawTestBlockStates {
        palette: Vec<RawTestBlockEntry>,
        #[serde(skip_serializing_if = "Option::is_none")]
        data: Option<LongArray>,
    }

    #[derive(Serialize)]
    struct RawTestBlockEntry {
        #[serde(rename = "Name")]
        name: String,
        #[serde(rename = "Properties", skip_serializing_if = "BTreeMap::is_empty")]
        properties: BTreeMap<String, String>,
    }

    #[derive(Serialize)]
    struct RawTestBiomes {
        palette: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        data: Option<LongArray>,
    }

    #[derive(Clone)]
    pub struct SynthSection {
        pub y: i8,
        pub blocks: Vec<&'static str>,
        pub biomes: Vec<&'static str>,
        pub block_light: Option<Vec<u8>>,
        pub sky_light: Option<Vec<u8>>,
    }

    impl SynthSection {
        pub fn filled(y: i8, block: &'static str, biome: &'static str) -> Self {
            Self {
                y,
                blocks: vec![block; 4096],
                biomes: vec![biome; 64],
                block_light: None,
                sky_light: None,
            }
        }

        pub fn set_block(&mut self, lx: usize, ly: usize, lz: usize, block: &'static str) {
            self.blocks[(ly << 8) | (lz << 4) | lx] = block;
        }

        pub fn set_block_light(&mut self, lx: usize, ly: usize, lz: usize, level: u8) {
            let arr = self.block_light.get_or_insert_with(|| vec![0u8; 2048]);
            let idx = (ly << 8) | (lz << 4) | lx;
            let shift = (idx & 1) * 4;
            arr[idx / 2] = (arr[idx / 2] & !(0x0F << shift)) | ((level & 0x0F) << shift);
        }
    }

    fn pack_non_spanning(vals: &[u16], bits: usize) -> Vec<i64> {
        let per_long = 64 / bits;
        let mut longs = vec![0u64; vals.len().div_ceil(per_long)];
        let mask = (1u64 << bits) - 1;
        for (i, &v) in vals.iter().enumerate() {
            let shift = (i % per_long) * bits;
            longs[i / per_long] |= (u64::from(v) & mask) << shift;
        }
        longs.into_iter().map(|w| w as i64).collect()
    }

    fn encode_chunk_nbt(cx: i32, cz: i32, sections: &[SynthSection]) -> Vec<u8> {
        let mut raw_sections = Vec::with_capacity(sections.len());
        for s in sections {
            let mut b_pal = Vec::<String>::new();
            let mut b_idx = Vec::with_capacity(4096);
            for &name in &s.blocks {
                let idx = if let Some(pos) = b_pal.iter().position(|p| p == name) {
                    pos as u16
                } else {
                    b_pal.push(name.to_string());
                    (b_pal.len() - 1) as u16
                };
                b_idx.push(idx);
            }
            let b_data = if b_pal.len() <= 1 {
                None
            } else {
                let bits = ((usize::BITS - (b_pal.len() - 1).leading_zeros()) as usize).max(4);
                Some(LongArray::new(pack_non_spanning(&b_idx, bits)))
            };

            let mut bio_pal = Vec::<String>::new();
            let mut bio_idx = Vec::with_capacity(64);
            for &name in &s.biomes {
                let idx = if let Some(pos) = bio_pal.iter().position(|p| p == name) {
                    pos as u16
                } else {
                    bio_pal.push(name.to_string());
                    (bio_pal.len() - 1) as u16
                };
                bio_idx.push(idx);
            }
            let bio_data = if bio_pal.len() <= 1 {
                None
            } else {
                let bits = ((usize::BITS - (bio_pal.len() - 1).leading_zeros()) as usize).max(1);
                Some(LongArray::new(pack_non_spanning(&bio_idx, bits)))
            };

            raw_sections.push(RawTestSection {
                y: s.y,
                block_states: RawTestBlockStates {
                    palette: b_pal
                        .into_iter()
                        .map(|name| RawTestBlockEntry {
                            name,
                            properties: BTreeMap::new(),
                        })
                        .collect(),
                    data: b_data,
                },
                biomes: RawTestBiomes {
                    palette: bio_pal,
                    data: bio_data,
                },
                sky_light: s
                    .sky_light
                    .as_ref()
                    .map(|v| ByteArray::new(v.iter().map(|&b| b as i8).collect())),
                block_light: s
                    .block_light
                    .as_ref()
                    .map(|v| ByteArray::new(v.iter().map(|&b| b as i8).collect())),
            });
        }

        fastnbt::to_bytes(&RawTestChunk {
            data_version: 4903,
            x_pos: cx,
            y_pos: -4,
            z_pos: cz,
            status: "minecraft:full".into(),
            sections: raw_sections,
        })
        .unwrap()
    }

    pub fn write_synthetic_mca(
        path: &Path,
        rx: i32,
        rz: i32,
        chunks: &[(u8, u8, u32, Vec<SynthSection>)],
    ) {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).unwrap();
        }
        let mut buf = vec![0u8; 8192];
        for (lx, lz, ts, secs) in chunks {
            let cx = rx * 32 + i32::from(*lx);
            let cz = rz * 32 + i32::from(*lz);
            let nbt = encode_chunk_nbt(cx, cz, secs);
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
            enc.write_all(&nbt).unwrap();
            let payload = enc.finish().unwrap();

            let idx = usize::from(*lx) + usize::from(*lz) * 32;
            let sector_offset = (buf.len() / 4096) as u32;
            let length = (1 + payload.len()) as u32;
            let sector_count = (4 + 1 + payload.len()).div_ceil(4096) as u8;

            buf.extend_from_slice(&length.to_be_bytes());
            buf.push(2);
            buf.extend_from_slice(&payload);
            let rem = buf.len() % 4096;
            if rem != 0 {
                buf.resize(buf.len() + (4096 - rem), 0);
            }

            let loc = (sector_offset << 8) | u32::from(sector_count);
            buf[idx * 4..idx * 4 + 4].copy_from_slice(&loc.to_be_bytes());
            let ts_off = 4096 + idx * 4;
            buf[ts_off..ts_off + 4].copy_from_slice(&ts.to_be_bytes());
        }
        std::fs::write(path, buf).unwrap();
    }

    pub fn open_synthetic_mca(
        path: &Path,
        rx: i32,
        rz: i32,
        chunks: &[(u8, u8, u32, Vec<SynthSection>)],
    ) -> RegionFile {
        write_synthetic_mca(path, rx, rz, chunks);
        RegionFile::open(path).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::{SynthSection, open_synthetic_mca};
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_mca(name: &str) -> std::path::PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "hoshisora_render_test_{name}_{}_{id}/r.0.0.mca",
            std::process::id()
        ))
    }

    #[test]
    fn overworld_water_hillshade_glass_night_and_hidden_zone() {
        let mca_path = temp_mca("ow");
        let mut sec0 = SynthSection::filled(4, "minecraft:air", "minecraft:plains");
        // Fill base seabed/ground at Y=64 (ly=0..=15 -> y=64..79)
        for z in 0..16 {
            for x in 0..16 {
                sec0.set_block(x, 0, z, "minecraft:sand");
            }
        }
        // Shallow water at x=1..=3, z=1..=3 (2 blocks deep: y=65..66)
        for z in 1..=3 {
            for x in 1..=3 {
                sec0.set_block(x, 1, z, "minecraft:water");
                sec0.set_block(x, 2, z, "minecraft:water");
            }
        }
        // Deep water at x=5..=7, z=1..=3 (14 blocks deep: y=65..78 over y=64 sand,
        // wait let's put floor at y=64 and water up to y=78 -> 14 blocks!)
        for z in 1..=3 {
            for x in 5..=7 {
                for ly in 1..=14 {
                    sec0.set_block(x, ly, z, "minecraft:water");
                }
            }
        }
        // Hill ridge for NW hillshade test: tall stone wall at x=10, z=5..=8 (ly=0..=8)
        for z in 5..=8 {
            for ly in 0..=8 {
                sec0.set_block(10, ly, z, "minecraft:stone");
            }
        }
        // Flat stone on SE side at x=11, z=6 (ly=0) -> shadowed by NW stone wall at x=10
        sec0.set_block(11, 0, 6, "minecraft:stone");
        // Flat grass at x=1, z=10 with translucent glass above at ly=4
        sec0.set_block(1, 0, 10, "minecraft:grass_block");
        sec0.set_block(1, 4, 10, "minecraft:glass");
        // Night emissive test: glowstone at (2, 10) vs unlit stone at (2, 12)
        sec0.set_block(2, 0, 10, "minecraft:glowstone");
        sec0.set_block(2, 0, 12, "minecraft:stone");
        // Also nearby stone lit by BlockLight at (3, 12)
        sec0.set_block(3, 0, 12, "minecraft:stone");
        sec0.set_block_light(3, 1, 12, 14);
        // Hidden zone target pixel at (14, 14)
        sec0.set_block(14, 0, 14, "minecraft:stone");

        let region = open_synthetic_mca(&mca_path, 0, 0, &[(0, 0, 100, vec![sec0])]);
        let assets = AssetRegistry::build(None, None, None).unwrap();
        let hidden = vec![HiddenZone {
            dimension: DimensionId::Overworld,
            min_x: 13,
            max_x: 15,
            min_z: 13,
            max_z: 15,
        }];

        let rendered = render_region_tiles(
            &region,
            &DimensionId::Overworld,
            0,
            0,
            &assets,
            &hidden,
        )
        .unwrap();
        assert!(rendered.nether_roof.is_none());

        // Shallow water is brighter & greener (turquoise) than deep water (deep navy)
        let shallow = rendered.day.get_pixel(2, 2).0;
        let deep = rendered.day.get_pixel(6, 2).0;
        assert_eq!(shallow[3], 255);
        assert_eq!(deep[3], 255);
        assert!(
            shallow[1] > deep[1] && deep[2] > deep[0],
            "shallow={shallow:?} should be brighter turquoise than deep={deep:?}"
        );

        // NW hillshade: ridge top (10, 6) brighter than shadowed SE base (11, 6)
        let ridge = rendered.day.get_pixel(10, 6).0;
        let shadow = rendered.day.get_pixel(11, 6).0;
        assert!(
            ridge[0] > shadow[0],
            "ridge={ridge:?} should be brighter than SE cliff shadow={shadow:?}"
        );

        // Translucent glass over grass blends glass cyan-white onto green grass (remains opaque)
        let glass_grass = rendered.day.get_pixel(1, 10).0;
        assert_eq!(glass_grass[3], 255);
        assert!(glass_grass[1] > 100 && glass_grass[2] > 60);

        // Night: unlit stone is cool & dim (B > R), glowstone & BlockLight=14 stone are brighter/warmer
        let unlit_day = rendered.day.get_pixel(2, 12).0;
        let unlit_night = rendered.night.get_pixel(2, 12).0;
        let glow_night = rendered.night.get_pixel(2, 10).0;
        let lit_stone_night = rendered.night.get_pixel(3, 12).0;
        assert!(unlit_night[2] > unlit_night[0], "moonlight should be blue-tinted: {unlit_night:?}");
        assert!(unlit_night[0] < unlit_day[0]);
        assert!(glow_night[0] > unlit_night[0] + 60, "glow={glow_night:?} unlit={unlit_night:?}");
        assert!(
            lit_stone_night[0] > unlit_night[0] + 30 && lit_stone_night[0] > lit_stone_night[2],
            "lit_stone={lit_stone_night:?} unlit={unlit_night:?}"
        );

        // Hidden zone pixels must be transparent [0, 0, 0, 0]
        assert_eq!(rendered.day.get_pixel(14, 14).0, [0, 0, 0, 0]);
        assert_eq!(rendered.night.get_pixel(14, 14).0, [0, 0, 0, 0]);
        // Unrendered chunks remain transparent
        assert_eq!(rendered.day.get_pixel(32, 32).0, [0, 0, 0, 0]);

        let (webp, hash) = encode_webp_lossless(&rendered.day).unwrap();
        assert!(webp.starts_with(b"RIFF"));
        assert_ne!(hash, 0);

        let _ = std::fs::remove_dir_all(mca_path.parent().unwrap());
    }

    #[test]
    fn nether_auto_roof_cut_vs_nether_roof_layer() {
        let mca_path = temp_mca("nether");
        // Section 7 covers Y=112..127; Section 8 covers Y=128..143; Section 4 covers Y=64..79.
        // Sections 5 & 6 are omitted (open air cavity!) to prove omitted sections also trigger cavity!
        let mut sec8 = SynthSection::filled(8, "minecraft:air", "minecraft:nether_wastes");
        // Roof build at Y=128 (ly=0 in sec8) at (3, 3) -> obsidian, (4, 3) -> gold_ore
        sec8.set_block(3, 0, 3, "minecraft:obsidian");
        sec8.set_block(4, 0, 3, "minecraft:oak_planks");

        let mut sec7 = SynthSection::filled(7, "minecraft:air", "minecraft:nether_wastes");
        // Bedrock roof at Y=127 (ly=15) and netherrack ceiling at Y=120..126 (ly=8..14)
        for z in 0..16 {
            for x in 0..16 {
                sec7.set_block(x, 15, z, "minecraft:bedrock");
                for ly in 8..=14 {
                    sec7.set_block(x, ly, z, "minecraft:netherrack");
                }
            }
        }
        // In column (2, 2), Y=119..=112 in sec7 is air (seen_cavity = true in sec7)
        // In column (4, 3), fill Y=112..=122 solidly in sec7 so omitted sec6/5 triggers cavity!
        for ly in 0..=14 {
            sec7.set_block(4, ly, 3, "minecraft:netherrack");
        }

        let mut sec4 = SynthSection::filled(4, "minecraft:air", "minecraft:crimson_forest");
        for z in 0..16 {
            for x in 0..16 {
                sec4.set_block(x, 0, z, "minecraft:bricks");
            }
        }
        // Lava pool at (2, 2) on floor Y=64
        sec4.set_block(2, 0, 2, "minecraft:lava");

        let region = open_synthetic_mca(&mca_path, 0, 0, &[(0, 0, 55, vec![sec8, sec7, sec4])]);
        let assets = AssetRegistry::build(None, None, None).unwrap();

        let rendered = render_region_tiles(
            &region,
            &DimensionId::TheNether,
            0,
            0,
            &assets,
            &[],
        )
        .unwrap();

        let roof = rendered.nether_roof.expect("Nether must render NetherRoof layer");
        // Roof at (3, 3) shows dark obsidian, (4, 3) shows warm oak_planks, (2, 2) shows bedrock
        let roof_obsidian = roof.get_pixel(3, 3).0;
        let roof_planks = roof.get_pixel(4, 3).0;
        let roof_bedrock = roof.get_pixel(2, 2).0;
        assert!(roof_obsidian[0] < 45 && roof_obsidian[3] == 255, "got {roof_obsidian:?}");
        assert!(roof_planks[0] > 120 && roof_planks[1] > 90, "got {roof_planks:?}");
        assert_eq!(roof_bedrock[0], roof_bedrock[1]); // gray bedrock

        // Auto Roof-Cut Day layer slices below Y=127 bedrock & ceiling:
        // (2, 2) shows bright orange lava (NOT gray bedrock!), (4, 3) shows bricks (via omitted cavity!)
        let cut_lava = rendered.day.get_pixel(2, 2).0;
        let cut_floor = rendered.day.get_pixel(4, 3).0;
        assert!(cut_lava[0] > 170 && cut_lava[2] < 60, "expected lava, got {cut_lava:?}");
        assert_ne!(cut_floor, roof_bedrock, "must not show bedrock ceiling");
        assert!(cut_floor[0] > cut_floor[2], "expected warm bricks floor, got {cut_floor:?}");

        // Night layer shows glowing lava brightly
        let cut_lava_night = rendered.night.get_pixel(2, 2).0;
        assert!(cut_lava_night[0] > 180, "lava should glow at night: {cut_lava_night:?}");

        let _ = std::fs::remove_dir_all(mca_path.parent().unwrap());
    }

    #[test]
    fn downsample_2x2_places_quadrants_without_dark_halos() {
        let green = RgbaImage::from_pixel(512, 512, Rgba([80, 200, 60, 255]));
        // Partial alpha edge in bottom-right tile (half transparent, half bright red)
        let mut edge = RgbaImage::new(512, 512);
        for y in 0..512 {
            for x in 0..512 {
                if x < 256 {
                    edge.put_pixel(x, y, Rgba([220, 40, 40, 255]));
                } else {
                    edge.put_pixel(x, y, Rgba([0, 0, 0, 0]));
                }
            }
        }
        let parent = downsample_2x2([Some(&green), None, None, Some(&edge)]);
        assert_eq!(parent.dimensions(), (512, 512));
        // Q0 (top-left) is solid green
        assert_eq!(parent.get_pixel(10, 10).0, [80, 200, 60, 255]);
        // Q1 (top-right) is empty transparent
        assert_eq!(parent.get_pixel(300, 10).0, [0, 0, 0, 0]);
        // Q3 (bottom-right) left half is solid red
        assert_eq!(parent.get_pixel(260, 300).0, [220, 40, 40, 255]);
        // Q3 right half is transparent
        assert_eq!(parent.get_pixel(450, 300).0, [0, 0, 0, 0]);
    }
}
