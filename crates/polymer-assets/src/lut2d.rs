use crate::pack::{LayeredAssetSource, normalize_namespaced_id};
use hoshisora_protocol::TintKind;
use image::RgbaImage;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BlockColorInfo {
    pub rgba: [u8; 4],
    pub side_rgba: [u8; 4],
    pub tint: TintKind,
    pub is_air: bool,
    pub is_water: bool,
    pub is_opaque: bool,
    pub is_translucent: bool,
    pub is_foliage: bool,
    pub light_emission: u8,
}

impl BlockColorInfo {
    pub const AIR: Self = Self {
        rgba: [0, 0, 0, 0],
        side_rgba: [0, 0, 0, 0],
        tint: TintKind::None,
        is_air: true,
        is_water: false,
        is_opaque: false,
        is_translucent: false,
        is_foliage: false,
        light_emission: 0,
    };

    pub const DEFAULT_SOLID: Self = Self {
        rgba: [128, 128, 128, 255],
        side_rgba: [128, 128, 128, 255],
        tint: TintKind::None,
        is_air: false,
        is_water: false,
        is_opaque: true,
        is_translucent: false,
        is_foliage: false,
        light_emission: 0,
    };
}

/// Crops tall animated vertical texture strips (`height = frames * width`) to their top `width × width` frame.
#[must_use]
pub fn crop_animated_strip(img: RgbaImage, animated: bool) -> RgbaImage {
    let (w, h) = img.dimensions();
    if animated && w > 0 && h > w && h.is_multiple_of(w) {
        image::imageops::crop_imm(&img, 0, 0, w, w).to_image()
    } else {
        img
    }
}

#[must_use]
pub fn srgb_to_linear(c: u8) -> f32 {
    let s = f32::from(c) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[must_use]
pub fn linear_to_srgb(v: f32) -> u8 {
    let clamped = v.clamp(0.0, 1.0);
    let s = if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Computes the alpha-weighted linear-sRGB average RGBA of an image.
#[must_use]
pub fn linear_srgb_average(img: &RgbaImage) -> [u8; 4] {
    let mut sum_r = 0.0f32;
    let mut sum_g = 0.0f32;
    let mut sum_b = 0.0f32;
    let mut sum_w = 0.0f32;
    let mut sum_a = 0.0f32;
    let mut count = 0u64;

    for px in img.pixels() {
        let [r, g, b, a] = px.0;
        let af = f32::from(a) / 255.0;
        if a > 0 {
            sum_r += srgb_to_linear(r) * af;
            sum_g += srgb_to_linear(g) * af;
            sum_b += srgb_to_linear(b) * af;
            sum_w += af;
        }
        sum_a += f32::from(a);
        count += 1;
    }

    if count == 0 || sum_w <= 0.0 {
        return [0, 0, 0, 0];
    }

    [
        linear_to_srgb(sum_r / sum_w),
        linear_to_srgb(sum_g / sum_w),
        linear_to_srgb(sum_b / sum_w),
        (sum_a / count as f32).round().clamp(0.0, 255.0) as u8,
    ]
}

#[derive(Debug, Clone, Copy)]
struct BiomeClimate {
    temp: f32,
    downfall: f32,
    grass_rgb: [u8; 3],
    foliage_rgb: [u8; 3],
    water_rgb: [u8; 3],
}

const DEFAULT_CLIMATE: BiomeClimate = BiomeClimate {
    temp: 0.8,
    downfall: 0.4,
    grass_rgb: [0x91, 0xBD, 0x59],
    foliage_rgb: [0x77, 0xAB, 0x2F],
    water_rgb: [0x3F, 0x76, 0xE4],
};

#[derive(Debug, Clone, Default)]
pub struct BiomeColormaps {
    grass_map: Option<RgbaImage>,
    foliage_map: Option<RgbaImage>,
    dry_foliage_map: Option<RgbaImage>,
}

impl BiomeColormaps {
    #[must_use]
    pub fn load(source: &LayeredAssetSource) -> Self {
        Self {
            grass_map: load_colormap(source, "assets/minecraft/textures/colormap/grass.png"),
            foliage_map: load_colormap(source, "assets/minecraft/textures/colormap/foliage.png"),
            dry_foliage_map: load_colormap(
                source,
                "assets/minecraft/textures/colormap/dry_foliage.png",
            ),
        }
    }

    #[must_use]
    pub fn sample_tint(&self, biome: &str, tint: TintKind) -> [u8; 3] {
        let name = normalize_biome_name(biome);
        let climate = biome_climate(name);
        match tint {
            TintKind::None => [255, 255, 255],
            TintKind::Constant(rgb) => [
                ((rgb >> 16) & 0xFF) as u8,
                ((rgb >> 8) & 0xFF) as u8,
                (rgb & 0xFF) as u8,
            ],
            TintKind::Water => climate.water_rgb,
            TintKind::DryFoliage => match name {
                "pale_garden" => [0xA0, 0xA6, 0x9C],
                "badlands" | "eroded_badlands" | "wooded_badlands" => [0x9E, 0x81, 0x4D],
                _ => self
                    .dry_foliage_map
                    .as_ref()
                    .map_or([0xA3, 0x93, 0x6B], |img| {
                        sample_colormap_png(img, climate.temp, climate.downfall)
                    }),
            },
            TintKind::Grass => match name {
                "swamp" | "mangrove_swamp" => [0x6A, 0x70, 0x39],
                "badlands" | "eroded_badlands" | "wooded_badlands" => [0x90, 0x81, 0x4D],
                "cherry_grove" => [0xB6, 0xDB, 0x61],
                "pale_garden" => [0x77, 0x82, 0x72],
                "dark_forest" => {
                    let base = self.grass_map.as_ref().map_or(climate.grass_rgb, |img| {
                        sample_colormap_png(img, climate.temp, climate.downfall)
                    });
                    [
                        ((u16::from(base[0]) + 0x28) / 2) as u8,
                        ((u16::from(base[1]) + 0x34) / 2) as u8,
                        ((u16::from(base[2]) + 0x0A) / 2) as u8,
                    ]
                }
                _ => self.grass_map.as_ref().map_or(climate.grass_rgb, |img| {
                    sample_colormap_png(img, climate.temp, climate.downfall)
                }),
            },
            TintKind::Foliage => match name {
                "swamp" => [0x6A, 0x70, 0x39],
                "mangrove_swamp" => [0x8D, 0xB1, 0x27],
                "badlands" | "eroded_badlands" | "wooded_badlands" => [0x9E, 0x81, 0x4D],
                "cherry_grove" => [0xB6, 0xDB, 0x61],
                "pale_garden" => [0x87, 0x8D, 0x76],
                _ => self
                    .foliage_map
                    .as_ref()
                    .map_or(climate.foliage_rgb, |img| {
                        sample_colormap_png(img, climate.temp, climate.downfall)
                    }),
            },
        }
    }
}

fn load_colormap(source: &LayeredAssetSource, path: &str) -> Option<RgbaImage> {
    let bytes = source.read_bytes(path)?;
    let img = image::load_from_memory(bytes.as_ref()).ok()?.to_rgba8();
    if img.width() >= 256 && img.height() >= 256 {
        Some(img)
    } else {
        None
    }
}

fn sample_colormap_png(img: &RgbaImage, temp: f32, downfall: f32) -> [u8; 3] {
    let t = temp.clamp(0.0, 1.0);
    let adj_d = downfall.clamp(0.0, 1.0) * t;
    let x = ((1.0 - t) * 255.0).round().clamp(0.0, 255.0) as u32;
    let y = ((1.0 - adj_d) * 255.0).round().clamp(0.0, 255.0) as u32;
    let px = img.get_pixel(x.min(img.width() - 1), y.min(img.height() - 1));
    [px.0[0], px.0[1], px.0[2]]
}

fn normalize_biome_name(biome: &str) -> &str {
    let trimmed = biome.trim();
    trimmed.strip_prefix("minecraft:").unwrap_or(trimmed)
}

fn biome_climate(name: &str) -> BiomeClimate {
    match name {
        "plains" | "sunflower_plains" | "dripstone_caves" | "deep_dark" => DEFAULT_CLIMATE,
        "meadow" => BiomeClimate {
            temp: 0.5,
            downfall: 0.8,
            grass_rgb: [0x83, 0xBB, 0x6D],
            foliage_rgb: [0x63, 0xA9, 0x48],
            water_rgb: [0x0E, 0x4E, 0xCF],
        },
        "forest" | "flower_forest" => BiomeClimate {
            temp: 0.7,
            downfall: 0.8,
            grass_rgb: [0x79, 0xC0, 0x5A],
            foliage_rgb: [0x59, 0xAE, 0x30],
            water_rgb: [0x3F, 0x76, 0xE4],
        },
        "birch_forest" | "old_growth_birch_forest" => BiomeClimate {
            temp: 0.6,
            downfall: 0.6,
            grass_rgb: [0x88, 0xBB, 0x67],
            foliage_rgb: [0x6B, 0xA9, 0x41],
            water_rgb: [0x3F, 0x76, 0xE4],
        },
        "dark_forest" => BiomeClimate {
            temp: 0.7,
            downfall: 0.8,
            grass_rgb: [0x50, 0x7A, 0x32],
            foliage_rgb: [0x59, 0xAE, 0x30],
            water_rgb: [0x3F, 0x76, 0xE4],
        },
        "pale_garden" => BiomeClimate {
            temp: 0.7,
            downfall: 0.8,
            grass_rgb: [0x77, 0x82, 0x72],
            foliage_rgb: [0x87, 0x8D, 0x76],
            water_rgb: [0x76, 0x88, 0x9D],
        },
        "cherry_grove" => BiomeClimate {
            temp: 0.5,
            downfall: 0.8,
            grass_rgb: [0xB6, 0xDB, 0x61],
            foliage_rgb: [0xB6, 0xDB, 0x61],
            water_rgb: [0x5D, 0xB7, 0xEF],
        },
        "jungle" | "bamboo_jungle" => BiomeClimate {
            temp: 0.95,
            downfall: 0.9,
            grass_rgb: [0x59, 0xC9, 0x3C],
            foliage_rgb: [0x30, 0xBB, 0x0B],
            water_rgb: [0x3F, 0x76, 0xE4],
        },
        "sparse_jungle" => BiomeClimate {
            temp: 0.95,
            downfall: 0.8,
            grass_rgb: [0x64, 0xC7, 0x3F],
            foliage_rgb: [0x3E, 0xB8, 0x0F],
            water_rgb: [0x3F, 0x76, 0xE4],
        },
        "swamp" => BiomeClimate {
            temp: 0.8,
            downfall: 0.9,
            grass_rgb: [0x6A, 0x70, 0x39],
            foliage_rgb: [0x6A, 0x70, 0x39],
            water_rgb: [0x61, 0x7B, 0x64],
        },
        "mangrove_swamp" => BiomeClimate {
            temp: 0.8,
            downfall: 0.9,
            grass_rgb: [0x6A, 0x70, 0x39],
            foliage_rgb: [0x8D, 0xB1, 0x27],
            water_rgb: [0x3A, 0x7A, 0x6A],
        },
        "desert" | "savanna" | "savanna_plateau" | "windswept_savanna" | "nether_wastes"
        | "the_nether" | "crimson_forest" | "warped_forest" | "soul_sand_valley"
        | "basalt_deltas" => BiomeClimate {
            temp: 2.0,
            downfall: 0.0,
            grass_rgb: [0xBF, 0xB7, 0x55],
            foliage_rgb: [0xAE, 0xA4, 0x2A],
            water_rgb: [0x3F, 0x76, 0xE4],
        },
        "badlands" | "eroded_badlands" | "wooded_badlands" => BiomeClimate {
            temp: 2.0,
            downfall: 0.0,
            grass_rgb: [0x90, 0x81, 0x4D],
            foliage_rgb: [0x9E, 0x81, 0x4D],
            water_rgb: [0x3F, 0x76, 0xE4],
        },
        "taiga" | "old_growth_pine_taiga" | "old_growth_spruce_taiga" => BiomeClimate {
            temp: 0.25,
            downfall: 0.8,
            grass_rgb: [0x86, 0xB7, 0x83],
            foliage_rgb: [0x68, 0xA4, 0x64],
            water_rgb: [0x3F, 0x76, 0xE4],
        },
        "snowy_taiga" | "grove" | "snowy_plains" | "ice_spikes" | "snowy_slopes"
        | "frozen_peaks" | "jagged_peaks" | "snowy_beach" => BiomeClimate {
            temp: 0.0,
            downfall: 0.5,
            grass_rgb: [0x80, 0xB4, 0x97],
            foliage_rgb: [0x60, 0xA1, 0x7B],
            water_rgb: [0x39, 0x38, 0xC9],
        },
        "windswept_hills"
        | "windswept_gravelly_hills"
        | "windswept_forest"
        | "stony_shore"
        | "stony_peaks" => BiomeClimate {
            temp: 0.2,
            downfall: 0.3,
            grass_rgb: [0x8A, 0xB6, 0x89],
            foliage_rgb: [0x6D, 0xA3, 0x6B],
            water_rgb: [0x3F, 0x76, 0xE4],
        },
        "ocean" | "deep_ocean" | "river" | "lush_caves" | "beach" | "the_end" | "end_highlands"
        | "end_midlands" | "end_barrens" | "small_end_islands" => BiomeClimate {
            temp: 0.5,
            downfall: 0.5,
            grass_rgb: [0x8E, 0xB9, 0x71],
            foliage_rgb: [0x71, 0xA7, 0x4D],
            water_rgb: [0x3F, 0x76, 0xE4],
        },
        "cold_ocean" | "deep_cold_ocean" => BiomeClimate {
            temp: 0.5,
            downfall: 0.5,
            grass_rgb: [0x8E, 0xB9, 0x71],
            foliage_rgb: [0x71, 0xA7, 0x4D],
            water_rgb: [0x3D, 0x57, 0xD6],
        },
        "frozen_ocean" | "deep_frozen_ocean" | "frozen_river" => BiomeClimate {
            temp: 0.0,
            downfall: 0.5,
            grass_rgb: [0x80, 0xB4, 0x97],
            foliage_rgb: [0x60, 0xA1, 0x7B],
            water_rgb: [0x39, 0x38, 0xC9],
        },
        "lukewarm_ocean" | "deep_lukewarm_ocean" => BiomeClimate {
            temp: 0.5,
            downfall: 0.5,
            grass_rgb: [0x8E, 0xB9, 0x71],
            foliage_rgb: [0x71, 0xA7, 0x4D],
            water_rgb: [0x45, 0xAD, 0xF2],
        },
        "warm_ocean" => BiomeClimate {
            temp: 0.5,
            downfall: 0.5,
            grass_rgb: [0x8E, 0xB9, 0x71],
            foliage_rgb: [0x71, 0xA7, 0x4D],
            water_rgb: [0x43, 0xD5, 0xEE],
        },
        "mushroom_fields" => BiomeClimate {
            temp: 0.9,
            downfall: 1.0,
            grass_rgb: [0x55, 0xC9, 0x3F],
            foliage_rgb: [0x2B, 0xBB, 0x0F],
            water_rgb: [0x3F, 0x76, 0xE4],
        },
        _ => DEFAULT_CLIMATE,
    }
}

/// Deterministic fallback 16x16 RGBA color for textures missing from disk (e.g. offline mode without vanilla cache).
#[must_use]
pub fn fallback_texture_rgba(tex_id: &str) -> [u8; 4] {
    let norm = normalize_namespaced_id(tex_id);
    let path = norm.split_once(':').map_or(norm.as_str(), |(_, p)| p);
    let key = path.rsplit('/').next().unwrap_or(path);
    match key {
        "stone" | "cobblestone" | "andesite" => [125, 125, 125, 255],
        "deepslate" | "cobbled_deepslate" => [77, 77, 82, 255],
        "granite" => [150, 107, 89, 255],
        "diorite" => [189, 189, 190, 255],
        "dirt" | "coarse_dirt" => [134, 96, 67, 255],
        "grass_block_top" | "short_grass" | "tall_grass" | "fern" => [165, 165, 165, 255],
        "grass_block_side" => [128, 122, 82, 255],
        "sand" | "sandstone" => [219, 207, 163, 255],
        "red_sand" | "red_sandstone" => [190, 102, 33, 255],
        "gravel" => [131, 127, 126, 255],
        "clay" => [160, 166, 179, 255],
        "water_still" | "water_flow" => [63, 118, 228, 178],
        "lava_still" | "lava_flow" => [212, 90, 18, 255],
        "bedrock" => [85, 85, 85, 255],
        "obsidian" => [20, 18, 30, 255],
        "netherrack" | "nether_bricks" => [97, 38, 38, 255],
        "soul_sand" | "soul_soil" => [81, 62, 50, 255],
        "basalt" | "blackstone" => [62, 60, 68, 255],
        "glowstone" => [171, 131, 84, 255],
        "end_stone" | "end_stone_bricks" => [219, 222, 158, 255],
        "snow" | "snow_block" => [249, 254, 254, 255],
        "ice" | "packed_ice" | "blue_ice" => [145, 183, 253, 200],
        "glass" => [200, 230, 240, 120],
        "oak_planks" => [162, 130, 78, 255],
        "spruce_planks" => [114, 84, 48, 255],
        "birch_planks" => [192, 175, 121, 255],
        "jungle_planks" => [160, 115, 80, 255],
        "acacia_planks" => [168, 90, 50, 255],
        "dark_oak_planks" => [66, 43, 20, 255],
        "mangrove_planks" => [117, 54, 48, 255],
        "cherry_planks" => [226, 178, 172, 255],
        "pale_oak_planks" => [227, 217, 216, 255],
        "oak_log" | "spruce_log" | "birch_log" | "acacia_log" | "dark_oak_log" => {
            [109, 85, 50, 255]
        }
        "oak_leaves" | "spruce_leaves" | "birch_leaves" | "jungle_leaves" | "acacia_leaves"
        | "dark_oak_leaves" | "mangrove_leaves" => [160, 160, 160, 255],
        "cherry_leaves" => [231, 178, 200, 255],
        "terracotta" | "bricks" => [152, 94, 67, 255],
        "moss_block" => [89, 109, 45, 255],
        "sculk" => [12, 29, 36, 255],
        _ => {
            if key.contains("leaves") {
                [160, 160, 160, 255]
            } else if key.contains("water") {
                [63, 118, 228, 178]
            } else {
                [126, 128, 132, 255]
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;
    use std::collections::HashMap;

    #[test]
    fn crop_animated_strip_takes_top_frame_only() {
        let mut img = RgbaImage::new(16, 32);
        for y in 0..16 {
            for x in 0..16 {
                img.put_pixel(x, y, Rgba([200, 100, 50, 255]));
                img.put_pixel(x, y + 16, Rgba([10, 10, 10, 255]));
            }
        }
        let cropped = crop_animated_strip(img, true);
        assert_eq!(cropped.dimensions(), (16, 16));
        assert_eq!(linear_srgb_average(&cropped), [200, 100, 50, 255]);
    }

    #[test]
    fn crop_animated_strip_keeps_non_animated_sheet() {
        let img = RgbaImage::new(16, 32);
        assert_eq!(crop_animated_strip(img, false).dimensions(), (16, 32));
    }

    #[test]
    fn linear_srgb_average_is_gamma_correct_and_ignores_transparent_rgb() {
        let mut img = RgbaImage::new(2, 2);
        img.put_pixel(0, 0, Rgba([255, 255, 255, 255]));
        img.put_pixel(1, 0, Rgba([0, 0, 0, 255]));
        // Transparent black pixels should not darken opaque white/black average RGB
        img.put_pixel(0, 1, Rgba([0, 0, 0, 0]));
        img.put_pixel(1, 1, Rgba([0, 0, 0, 0]));
        let avg = linear_srgb_average(&img);
        // Linear 0.5 converted back to sRGB is ~188 (not naive 128)
        assert!((185..=190).contains(&avg[0]), "got {:?}", avg);
        assert_eq!(avg[0], avg[1]);
        assert_eq!(avg[1], avg[2]);
        assert_eq!(avg[3], 128);
    }

    #[test]
    fn biome_colormaps_sample_table_and_loaded_png() {
        let mut cmap = RgbaImage::new(256, 256);
        for px in cmap.pixels_mut() {
            *px = Rgba([0x44, 0xAA, 0x33, 255]);
        }
        let mut png_bytes = Vec::new();
        cmap.write_to(
            &mut std::io::Cursor::new(&mut png_bytes),
            image::ImageFormat::Png,
        )
        .unwrap();
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/minecraft/textures/colormap/grass.png".into(),
            png_bytes,
        );
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let maps = BiomeColormaps::load(&src);

        assert_eq!(
            maps.sample_tint("minecraft:plains", TintKind::Grass),
            [0x44, 0xAA, 0x33]
        );
        assert_eq!(
            maps.sample_tint("minecraft:swamp", TintKind::Grass),
            [0x6A, 0x70, 0x39]
        );
        assert_eq!(
            maps.sample_tint("minecraft:cherry_grove", TintKind::Foliage),
            [0xB6, 0xDB, 0x61]
        );
        assert_eq!(
            maps.sample_tint("minecraft:warm_ocean", TintKind::Water),
            [0x43, 0xD5, 0xEE]
        );
        assert_eq!(
            maps.sample_tint("plains", TintKind::Constant(0x112233)),
            [0x11, 0x22, 0x33]
        );
    }

    #[test]
    fn fallback_texture_rgba_returns_muted_neutral_gray_for_unknown() {
        assert_eq!(
            fallback_texture_rgba("demo:block/missing_custom_texture"),
            [126, 128, 132, 255]
        );
        assert_eq!(
            fallback_texture_rgba("minecraft:block/some_unmapped_block"),
            [126, 128, 132, 255]
        );
        assert!(fallback_texture_rgba("minecraft:block/water_still")[3] <= 178);
    }
}
