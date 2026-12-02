use crate::AssetError;
use crate::lut2d::{
    BiomeColormaps, BlockColorInfo, crop_animated_strip, fallback_texture_rgba,
    linear_srgb_average,
};
use crate::model::{
    FACE_UP, ResolvedModel, canonicalize_key, is_air_id, is_non_opaque_vanilla,
    is_submerged_plant_id, is_water_fluid_block, is_water_texture, parse_canonical_key,
    resolve_block_model,
};
use crate::pack::{LayeredAssetSource, normalize_namespaced_id, resolve_asset_path};
use hoshisora_protocol::{
    AIR_MODEL_ID, AtlasModelsBin, BlockAppearanceEntry, BlockAppearanceManifest, BlockModelDef,
    FaceUv, HIDDEN_SOLID_MODEL_ID, ModelCuboid, RenderPass, TintKind,
};
use image::{ExtendedColorType, GenericImage, Rgba, RgbaImage};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use xxhash_rust::xxh3::xxh3_64;

const TILE_SIZE: u32 = 16;

const COMMON_VANILLA_BLOCKS: &[&str] = &[
    "minecraft:stone",
    "minecraft:granite",
    "minecraft:diorite",
    "minecraft:andesite",
    "minecraft:deepslate",
    "minecraft:cobblestone",
    "minecraft:dirt",
    "minecraft:coarse_dirt",
    "minecraft:rooted_dirt",
    "minecraft:grass_block",
    "minecraft:podzol",
    "minecraft:mycelium",
    "minecraft:mud",
    "minecraft:clay",
    "minecraft:sand",
    "minecraft:red_sand",
    "minecraft:gravel",
    "minecraft:water",
    "minecraft:lava",
    "minecraft:bedrock",
    "minecraft:obsidian",
    "minecraft:crying_obsidian",
    "minecraft:netherrack",
    "minecraft:soul_sand",
    "minecraft:soul_soil",
    "minecraft:basalt",
    "minecraft:blackstone",
    "minecraft:crimson_nylium",
    "minecraft:warped_nylium",
    "minecraft:nether_bricks",
    "minecraft:glowstone",
    "minecraft:end_stone",
    "minecraft:purpur_block",
    "minecraft:snow",
    "minecraft:snow_block",
    "minecraft:ice",
    "minecraft:packed_ice",
    "minecraft:blue_ice",
    "minecraft:glass",
    "minecraft:terracotta",
    "minecraft:bricks",
    "minecraft:stone_bricks",
    "minecraft:oak_log",
    "minecraft:spruce_log",
    "minecraft:birch_log",
    "minecraft:jungle_log",
    "minecraft:acacia_log",
    "minecraft:dark_oak_log",
    "minecraft:mangrove_log",
    "minecraft:cherry_log",
    "minecraft:pale_oak_log",
    "minecraft:oak_planks",
    "minecraft:spruce_planks",
    "minecraft:birch_planks",
    "minecraft:jungle_planks",
    "minecraft:acacia_planks",
    "minecraft:dark_oak_planks",
    "minecraft:mangrove_planks",
    "minecraft:cherry_planks",
    "minecraft:pale_oak_planks",
    "minecraft:oak_leaves",
    "minecraft:spruce_leaves",
    "minecraft:birch_leaves",
    "minecraft:jungle_leaves",
    "minecraft:acacia_leaves",
    "minecraft:dark_oak_leaves",
    "minecraft:mangrove_leaves",
    "minecraft:cherry_leaves",
    "minecraft:short_grass",
    "minecraft:tall_grass",
    "minecraft:fern",
    "minecraft:dandelion",
    "minecraft:poppy",
    "minecraft:sugar_cane",
    "minecraft:seagrass",
    "minecraft:kelp",
    "minecraft:moss_block",
    "minecraft:sculk",
    "minecraft:tuff",
    "minecraft:calcite",
    "minecraft:coal_ore",
    "minecraft:iron_ore",
    "minecraft:copper_ore",
    "minecraft:gold_ore",
    "minecraft:diamond_ore",
    "minecraft:emerald_ore",
    "minecraft:lapis_ore",
    "minecraft:redstone_ore",
    "minecraft:ancient_debris",
    "minecraft:oak_slab",
    "minecraft:oak_stairs",
    "minecraft:sandstone",
    "minecraft:farmland",
    "minecraft:note_block",
    "minecraft:white_wool",
    "minecraft:sea_lantern",
];

#[derive(Debug, Clone, Copy)]
struct TextureSlot {
    slot_idx: usize,
    avg_rgba: [u8; 4],
    pass: RenderPass,
}

#[derive(Debug, Clone, Copy)]
struct AtlasGrid {
    cols: u32,
    width: u32,
    height: u32,
}

pub struct AssetRegistry {
    source: LayeredAssetSource,
    manifest_blocks: BTreeMap<String, BlockAppearanceEntry>,
    colormaps: BiomeColormaps,
    key_to_id: HashMap<String, u16>,
    lut: Vec<BlockColorInfo>,
    models_bin_data: AtlasModelsBin,
    models_bin_bytes: Vec<u8>,
    atlas_rgba: RgbaImage,
    atlas_webp_bytes: Vec<u8>,
    revision_hash: String,
    tex_to_slot: HashMap<String, TextureSlot>,
    tiles: Vec<RgbaImage>,
    grid_cols: u32,
    grid_rows: u32,
    fallback_model_id: u16,
    hidden_solid_lut: BlockColorInfo,
}

impl AssetRegistry {
    pub fn build(
        vanilla_dir: Option<&Path>,
        polymer_pack: Option<&Path>,
        manifest: Option<&BlockAppearanceManifest>,
    ) -> Result<Self, AssetError> {
        let source = LayeredAssetSource::open(vanilla_dir, polymer_pack)?;
        let colormaps = BiomeColormaps::load(&source);

        let mut manifest_blocks = BTreeMap::new();
        if let Some(m) = manifest {
            for (k, v) in &m.blocks {
                manifest_blocks.insert(canonicalize_key(k), v.clone());
            }
        }

        let candidate_keys = collect_candidate_keys(&source, &manifest_blocks);

        // Pre-resolve models and collect unique 16x16 texture tiles before packing atlas
        let mut tex_to_slot: HashMap<String, TextureSlot> = HashMap::new();
        let mut tiles: Vec<RgbaImage> = Vec::new();
        let mut resolved_entries: Vec<(String, ResolvedModel, Option<BlockAppearanceEntry>)> =
            Vec::new();

        for key in candidate_keys {
            let (base_id, _) = parse_canonical_key(&key);
            if is_air_id(base_id) {
                continue;
            }
            let manifest_entry = manifest_blocks
                .get(&key)
                .or_else(|| manifest_blocks.get(base_id))
                .cloned();
            if let Some(resolved) = resolve_block_model(&source, &key, manifest_entry.as_ref()) {
                register_model_textures(&source, &resolved, &mut tex_to_slot, &mut tiles);
                resolved_entries.push((key, resolved, manifest_entry));
            }
        }

        // Always ensure at least 1 fallback stone/neutral tile exists so atlas is valid
        let fallback_tex = "minecraft:block/stone";
        let fallback_slot = ensure_texture_slot(&source, fallback_tex, &mut tex_to_slot, &mut tiles);

        let (grid_cols, grid_rows) = choose_power_of_two_grid(tiles.len());
        let atlas_width = grid_cols * TILE_SIZE;
        let atlas_height = grid_rows * TILE_SIZE;
        let grid = AtlasGrid {
            cols: grid_cols,
            width: atlas_width,
            height: atlas_height,
        };
        let mut atlas_rgba = RgbaImage::new(atlas_width, atlas_height);
        for (idx, tile) in tiles.iter().enumerate() {
            let tx = (idx as u32) % grid_cols;
            let ty = (idx as u32) / grid_cols;
            let _ = atlas_rgba.copy_from(tile, tx * TILE_SIZE, ty * TILE_SIZE);
        }

        let mut key_to_id: HashMap<String, u16> = HashMap::new();
        let mut lut: Vec<BlockColorInfo> = Vec::new();
        let mut models: Vec<BlockModelDef> = Vec::new();

        // ID 0 = AIR_MODEL_ID
        for air_id in [
            "minecraft:air",
            "minecraft:cave_air",
            "minecraft:void_air",
            "minecraft:barrier",
            "minecraft:light",
            "minecraft:structure_void",
            "minecraft:moving_piston",
        ] {
            key_to_id.insert(air_id.to_string(), AIR_MODEL_ID);
        }
        lut.push(BlockColorInfo::AIR);
        models.push(BlockModelDef {
            id: AIR_MODEL_ID,
            pass: RenderPass::Cutout,
            is_full_cube: false,
            opaque: false,
            light_emission: 0,
            tint: TintKind::None,
            cuboids: Vec::new(),
        });

        // ID 1 = unknown block fallback
        let fallback_model_id = 1u16;
        let mut fallback_lut = BlockColorInfo::DEFAULT_SOLID;
        fallback_lut.rgba = fallback_slot.avg_rgba;
        lut.push(fallback_lut);
        models.push(make_fallback_cube_def(fallback_model_id, fallback_slot, grid));

        for (key, resolved, manifest_entry) in resolved_entries {
            if models.len() >= usize::from(HIDDEN_SOLID_MODEL_ID) {
                tracing::warn!("model limit reached (65534); skipping remaining states");
                break;
            }
            let id = models.len() as u16;
            let (def, color_info) = build_model_and_lut(
                id,
                &key,
                &resolved,
                manifest_entry.as_ref(),
                &tex_to_slot,
                grid,
            );
            let (base_id, _) = parse_canonical_key(&key);
            key_to_id.entry(base_id.to_string()).or_insert(id);
            key_to_id.insert(key, id);
            lut.push(color_info);
            models.push(def);
        }

        let models_bin_data = AtlasModelsBin {
            atlas_width: atlas_width as u16,
            atlas_height: atlas_height as u16,
            models,
        };
        let mut registry = Self {
            source,
            manifest_blocks,
            colormaps,
            key_to_id,
            lut,
            models_bin_data,
            models_bin_bytes: Vec::new(),
            atlas_rgba,
            atlas_webp_bytes: Vec::new(),
            revision_hash: String::new(),
            tex_to_slot,
            tiles,
            grid_cols,
            grid_rows,
            fallback_model_id,
            hidden_solid_lut: BlockColorInfo::DEFAULT_SOLID,
        };
        registry.reencode_outputs(true)?;
        Ok(registry)
    }

    /// Resolves `canonical_key` dynamically if missing from the initial registry,
    /// returning its assigned `u16` model ID (or stripping properties / using fallback).
    pub fn resolve_or_fallback(&mut self, canonical_key: &str) -> u16 {
        let canon = canonicalize_key(canonical_key);
        if let Some(&id) = self.key_to_id.get(&canon) {
            return id;
        }
        let (base_id, _) = parse_canonical_key(&canon);
        if is_air_id(base_id) {
            return AIR_MODEL_ID;
        }

        let manifest_entry = self
            .manifest_blocks
            .get(&canon)
            .or_else(|| self.manifest_blocks.get(base_id))
            .cloned();

        if self.models_bin_data.models.len() < usize::from(HIDDEN_SOLID_MODEL_ID)
            && let Some(resolved) =
                resolve_block_model(&self.source, &canon, manifest_entry.as_ref())
        {
            let prev_tile_count = self.tiles.len();
            register_model_textures(&self.source, &resolved, &mut self.tex_to_slot, &mut self.tiles);

            let new_tiles_added = self.tiles.len() > prev_tile_count;
            if new_tiles_added {
                self.sync_atlas_with_new_tiles(prev_tile_count);
            }

            let id = self.models_bin_data.models.len() as u16;
            let grid = AtlasGrid {
                cols: self.grid_cols,
                width: self.atlas_rgba.width(),
                height: self.atlas_rgba.height(),
            };
            let (def, color_info) = build_model_and_lut(
                id,
                &canon,
                &resolved,
                manifest_entry.as_ref(),
                &self.tex_to_slot,
                grid,
            );
            self.key_to_id.entry(base_id.to_string()).or_insert(id);
            self.key_to_id.insert(canon, id);
            self.lut.push(color_info);
            self.models_bin_data.models.push(def);

            if let Err(err) = self.reencode_outputs(new_tiles_added) {
                tracing::warn!("failed to re-encode asset outputs on dynamic resolve: {err}");
            }
            return id;
        }

        if let Some(&base_model_id) = self.key_to_id.get(base_id) {
            self.key_to_id.insert(canon, base_model_id);
            return base_model_id;
        }

        self.fallback_model_id
    }

    /// Looks up a blockstate's `model_id`, falling back to stripping `[...]` properties and then to fallback ID.
    #[must_use]
    pub fn lookup_id(&self, canonical_key: &str) -> u16 {
        if let Some(&id) = self.key_to_id.get(canonical_key) {
            return id;
        }
        let canon = canonicalize_key(canonical_key);
        if let Some(&id) = self.key_to_id.get(&canon) {
            return id;
        }
        let (base_id, _) = parse_canonical_key(&canon);
        if is_air_id(base_id) {
            return AIR_MODEL_ID;
        }
        if let Some(&id) = self.key_to_id.get(base_id) {
            return id;
        }
        self.fallback_model_id
    }

    #[must_use]
    pub fn lookup_lut(&self, canonical_key: &str) -> &BlockColorInfo {
        self.lut_by_id(self.lookup_id(canonical_key))
    }

    #[must_use]
    pub fn lut_by_id(&self, id: u16) -> &BlockColorInfo {
        if id == HIDDEN_SOLID_MODEL_ID {
            return &self.hidden_solid_lut;
        }
        self.lut
            .get(usize::from(id))
            .unwrap_or(&self.lut[usize::from(self.fallback_model_id)])
    }

    #[must_use]
    pub fn atlas_rgba(&self) -> &RgbaImage {
        &self.atlas_rgba
    }

    #[must_use]
    pub fn atlas_webp(&self) -> &[u8] {
        &self.atlas_webp_bytes
    }

    pub fn encode_atlas_webp(&self) -> Result<Vec<u8>, AssetError> {
        encode_webp_lossless(&self.atlas_rgba)
    }

    #[must_use]
    pub fn models_bin(&self) -> &[u8] {
        &self.models_bin_bytes
    }

    #[must_use]
    pub fn models(&self) -> &AtlasModelsBin {
        &self.models_bin_data
    }

    #[must_use]
    pub fn colormaps(&self) -> &BiomeColormaps {
        &self.colormaps
    }

    #[must_use]
    pub fn revision_hash(&self) -> &str {
        &self.revision_hash
    }

    fn sync_atlas_with_new_tiles(&mut self, prev_tile_count: usize) {
        let capacity = (self.grid_cols * self.grid_rows) as usize;
        if self.tiles.len() > capacity {
            while self.tiles.len() > (self.grid_cols * self.grid_rows) as usize {
                self.grid_rows *= 2;
            }
            let new_h = self.grid_rows * TILE_SIZE;
            let mut grown = RgbaImage::new(self.atlas_rgba.width(), new_h);
            let _ = grown.copy_from(&self.atlas_rgba, 0, 0);
            let old_h = self.atlas_rgba.height() as f32;
            let scale_v = old_h / new_h as f32;
            for model in &mut self.models_bin_data.models {
                for c in &mut model.cuboids {
                    for face in c.faces.iter_mut().flatten() {
                        face.v0 *= scale_v;
                        face.v1 *= scale_v;
                    }
                }
            }
            self.atlas_rgba = grown;
            self.models_bin_data.atlas_height = new_h as u16;
        }

        for idx in prev_tile_count..self.tiles.len() {
            let tx = (idx as u32) % self.grid_cols;
            let ty = (idx as u32) / self.grid_cols;
            let _ = self
                .atlas_rgba
                .copy_from(&self.tiles[idx], tx * TILE_SIZE, ty * TILE_SIZE);
        }
    }

    fn reencode_outputs(&mut self, encode_atlas: bool) -> Result<(), AssetError> {
        if encode_atlas {
            self.atlas_webp_bytes = encode_webp_lossless(&self.atlas_rgba)?;
        }
        self.models_bin_bytes = self.models_bin_data.encode()?;
        let mut hash_input =
            Vec::with_capacity(self.atlas_webp_bytes.len() + self.models_bin_bytes.len() + 8);
        hash_input.extend_from_slice(&self.atlas_webp_bytes);
        hash_input.extend_from_slice(&self.models_bin_bytes);
        hash_input.extend_from_slice(&(self.lut.len() as u64).to_le_bytes());
        let h = xxh3_64(&hash_input);
        self.revision_hash = format!("{h:016x}");
        Ok(())
    }
}

fn encode_webp_lossless(img: &RgbaImage) -> Result<Vec<u8>, AssetError> {
    let mut out = Vec::new();
    image::codecs::webp::WebPEncoder::new_lossless(&mut out).encode(
        img.as_raw(),
        img.width(),
        img.height(),
        ExtendedColorType::Rgba8,
    )?;
    Ok(out)
}

fn collect_candidate_keys(
    source: &LayeredAssetSource,
    manifest_blocks: &BTreeMap<String, BlockAppearanceEntry>,
) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    let mut blockstate_bases = BTreeSet::new();

    for key in manifest_blocks.keys() {
        let (base, _) = parse_canonical_key(key);
        blockstate_bases.insert(base.to_string());
        keys.insert(key.clone());
    }

    // Scan overlay pack paths (blockstates first, then Polymer item-block wrappers)
    let mut overlay_paths: Vec<String> = source.overlay_paths().map(str::to_string).collect();
    overlay_paths.sort();

    for path in &overlay_paths {
        if let Some((ns, name)) = parse_asset_entry(path, "blockstates", ".json") {
            let block_id = format!("{ns}:{name}");
            blockstate_bases.insert(block_id.clone());
            keys.insert(block_id.clone());
            if let Some(json) = source.read_json(path) {
                collect_blockstate_variant_keys(&block_id, &json, usize::MAX, &mut keys);
            }
        }
    }

    // Scan vanilla cache blockstates directory if present
    if let Some(vanilla_dir) = source.vanilla_dir() {
        let bs_dir = vanilla_dir.join("assets/minecraft/blockstates");
        if let Ok(entries) = std::fs::read_dir(bs_dir) {
            let mut names: Vec<String> = entries
                .filter_map(Result::ok)
                .filter_map(|e| {
                    let fname = e.file_name().to_string_lossy().into_owned();
                    fname.strip_suffix(".json").map(str::to_string)
                })
                .collect();
            names.sort();
            let has_manifest = !manifest_blocks.is_empty();
            for name in names {
                let block_id = format!("minecraft:{name}");
                blockstate_bases.insert(block_id.clone());
                keys.insert(block_id.clone());
                if has_manifest {
                    continue;
                }
                let rel = format!("assets/minecraft/blockstates/{name}.json");
                if let Some(json) = source.read_json(&rel) {
                    let cap = if json
                        .get("variants")
                        .and_then(Value::as_object)
                        .is_some_and(|v| v.len() <= 64)
                    {
                        64
                    } else {
                        16
                    };
                    collect_blockstate_variant_keys(&block_id, &json, cap, &mut keys);
                }
            }
        }
    }

    for &common in COMMON_VANILLA_BLOCKS {
        blockstate_bases.insert(common.to_string());
        keys.insert(common.to_string());
    }

    // Register Polymer item-wrapped blocks (e.g. polydecorations:*, tsa:*) not covered by blockstates
    for path in &overlay_paths {
        if let Some((ns, name)) = parse_asset_entry(path, "items/-/block", ".json") {
            let block_id = format!("{ns}:{name}");
            if blockstate_bases.insert(block_id.clone()) {
                keys.insert(block_id);
            }
        }
    }
    for path in &overlay_paths {
        if let Some((ns, name)) = parse_asset_entry(path, "items", ".json")
            && !name.starts_with("-/")
            && ns != "minecraft"
        {
            let block_id = format!("{ns}:{name}");
            if blockstate_bases.insert(block_id.clone()) {
                keys.insert(block_id);
            }
        }
    }

    keys
}

fn parse_asset_entry<'a>(path: &'a str, kind_prefix: &str, ext: &str) -> Option<(&'a str, &'a str)> {
    let rest = path.strip_prefix("assets/")?;
    let (ns, after_ns) = rest.split_once('/')?;
    let needle = format!("{kind_prefix}/");
    let after_kind = after_ns.strip_prefix(&needle)?;
    let name = after_kind.strip_suffix(ext)?;
    if name.is_empty() {
        return None;
    }
    Some((ns, name))
}

fn collect_blockstate_variant_keys(
    block_id: &str,
    bs_json: &Value,
    limit: usize,
    out: &mut BTreeSet<String>,
) {
    let Some(variants) = bs_json.get("variants").and_then(Value::as_object) else {
        return;
    };
    for selector in variants.keys().take(limit) {
        if selector.is_empty() {
            out.insert(block_id.to_string());
        } else {
            out.insert(canonicalize_key(&format!("{block_id}[{selector}]")));
        }
    }
}

fn register_model_textures(
    source: &LayeredAssetSource,
    resolved: &ResolvedModel,
    tex_to_slot: &mut HashMap<String, TextureSlot>,
    tiles: &mut Vec<RgbaImage>,
) {
    for c in &resolved.cuboids {
        for face in c.faces.iter().flatten() {
            ensure_texture_slot(source, &face.tex_id, tex_to_slot, tiles);
        }
    }
    if let Some(top) = &resolved.top_texture {
        ensure_texture_slot(source, top, tex_to_slot, tiles);
    }
    if let Some(prim) = &resolved.primary_texture {
        ensure_texture_slot(source, prim, tex_to_slot, tiles);
    }
}

fn ensure_texture_slot(
    source: &LayeredAssetSource,
    tex_id: &str,
    tex_to_slot: &mut HashMap<String, TextureSlot>,
    tiles: &mut Vec<RgbaImage>,
) -> TextureSlot {
    let norm = normalize_namespaced_id(tex_id);
    if let Some(&slot) = tex_to_slot.get(&norm) {
        return slot;
    }

    let img = load_or_synthesize_tile(source, &norm);
    let avg_rgba = linear_srgb_average(&img);
    let pass = classify_image_pass(&img);
    let tile16 = if img.dimensions() == (TILE_SIZE, TILE_SIZE) {
        img
    } else {
        image::imageops::resize(&img, TILE_SIZE, TILE_SIZE, image::imageops::FilterType::Triangle)
    };

    let slot_idx = tiles.len();
    tiles.push(tile16);
    let slot = TextureSlot {
        slot_idx,
        avg_rgba,
        pass,
    };
    tex_to_slot.insert(norm, slot);
    slot
}

fn load_or_synthesize_tile(source: &LayeredAssetSource, norm_tex_id: &str) -> RgbaImage {
    let tex_path = resolve_asset_path("textures", norm_tex_id, "png");
    let mut img = source
        .read_bytes(&tex_path)
        .and_then(|bytes| match image::load_from_memory(bytes.as_ref()) {
            Ok(dyn_img) => Some(crop_animated_strip(dyn_img.to_rgba8())),
            Err(err) => {
                tracing::warn!("invalid PNG at {tex_path}: {err}; using fallback color");
                None
            }
        })
        .unwrap_or_else(|| {
            let rgba = fallback_texture_rgba(norm_tex_id);
            RgbaImage::from_pixel(TILE_SIZE, TILE_SIZE, Rgba(rgba))
        });

    if is_water_texture(norm_tex_id) {
        for px in img.pixels_mut() {
            px.0[3] = px.0[3].min(178);
        }
    }
    img
}

fn classify_image_pass(img: &RgbaImage) -> RenderPass {
    let mut has_zero = false;
    for px in img.pixels() {
        let a = px.0[3];
        if a > 0 && a < 255 {
            return RenderPass::Translucent;
        }
        if a == 0 {
            has_zero = true;
        }
    }
    if has_zero {
        RenderPass::Cutout
    } else {
        RenderPass::Opaque
    }
}

fn choose_power_of_two_grid(tile_count: usize) -> (u32, u32) {
    let n = tile_count.max(1) as u32;
    let sqrt_ceil = (f64::from(n)).sqrt().ceil() as u32;
    let cols = sqrt_ceil.max(1).next_power_of_two();
    let rows = n.div_ceil(cols).max(1).next_power_of_two();
    (cols, rows)
}

fn make_fallback_cube_def(id: u16, slot: TextureSlot, grid: AtlasGrid) -> BlockModelDef {
    let (u0, v0, u1, v1) = slot_uv_bounds(slot.slot_idx, grid);
    let face = |idx: usize| {
        Some(FaceUv {
            u0,
            v0,
            u1,
            v1,
            tint: false,
            cull_face: idx as u8,
        })
    };
    BlockModelDef {
        id,
        pass: RenderPass::Opaque,
        is_full_cube: true,
        opaque: true,
        light_emission: 0,
        tint: TintKind::None,
        cuboids: vec![ModelCuboid {
            from: [0.0, 0.0, 0.0],
            to: [1.0, 1.0, 1.0],
            faces: std::array::from_fn(face),
            rot_axis: 0,
            rot_angle: 0.0,
            rot_origin: [0.5, 0.5, 0.5],
        }],
    }
}

fn build_model_and_lut(
    id: u16,
    canonical_key: &str,
    resolved: &ResolvedModel,
    manifest_entry: Option<&BlockAppearanceEntry>,
    tex_to_slot: &HashMap<String, TextureSlot>,
    grid: AtlasGrid,
) -> (BlockModelDef, BlockColorInfo) {
    let (base_id, props) = parse_canonical_key(canonical_key);
    let base_path = base_id.split_once(':').map_or(base_id, |(_, p)| p);

    let uses_water_tex = resolved
        .cuboids
        .iter()
        .flat_map(|c| c.faces.iter().flatten())
        .any(|f| is_water_texture(&f.tex_id));
    let tint = if resolved.tint_hint == TintKind::None && uses_water_tex {
        TintKind::Water
    } else {
        resolved.tint_hint
    };
    let is_water_fluid = is_water_fluid_block(base_id, tint, uses_water_tex);

    let mut pass = RenderPass::Opaque;
    let mut cuboids = Vec::with_capacity(resolved.cuboids.len());
    let mut is_full_cube = false;
    let mut base_cube_opaque = false;

    for rc in &resolved.cuboids {
        let mut faces: [Option<FaceUv>; 6] = [None; 6];
        let mut cuboid_pass = RenderPass::Opaque;
        for (i, rface_opt) in rc.faces.iter().enumerate() {
            let Some(rf) = rface_opt else {
                continue;
            };
            let norm_tex = normalize_namespaced_id(&rf.tex_id);
            let Some(slot) = tex_to_slot.get(&norm_tex) else {
                continue;
            };
            let face_pass = if rf.force_translucent {
                RenderPass::Translucent
            } else {
                slot.pass
            };
            pass = merge_render_pass(pass, face_pass);
            cuboid_pass = merge_render_pass(cuboid_pass, face_pass);

            let (tu0, tv0, tu1, tv1) = slot_uv_bounds(slot.slot_idx, grid);
            let tw = tu1 - tu0;
            let th = tv1 - tv0;
            faces[i] = Some(FaceUv {
                u0: tu0 + (rf.uv[0] / 16.0) * tw,
                v0: tv0 + (rf.uv[1] / 16.0) * th,
                u1: tu0 + (rf.uv[2] / 16.0) * tw,
                v1: tv0 + (rf.uv[3] / 16.0) * th,
                tint: rf.tint || is_water_fluid,
                cull_face: rf.cull_face,
            });
        }

        if rc.rot_axis == 0
            && approx_eq3(rc.from, [0.0, 0.0, 0.0])
            && approx_eq3(rc.to, [1.0, 1.0, 1.0])
            && faces.iter().all(Option::is_some)
        {
            is_full_cube = true;
            if cuboid_pass == RenderPass::Opaque {
                base_cube_opaque = true;
            }
        }

        cuboids.push(ModelCuboid {
            from: rc.from,
            to: rc.to,
            faces,
            rot_axis: rc.rot_axis,
            rot_angle: rc.rot_angle,
            rot_origin: rc.rot_origin,
        });
    }

    let non_opaque_name = base_id.starts_with("minecraft:") && is_non_opaque_vanilla(base_path);
    let is_ice_translucent =
        base_id.starts_with("minecraft:") && matches!(base_path, "ice" | "frosted_ice");

    if is_water_fluid || is_ice_translucent {
        pass = RenderPass::Translucent;
    } else if base_cube_opaque
        && pass == RenderPass::Cutout
        && !non_opaque_name
        && manifest_entry.is_none_or(|m| m.opaque)
    {
        pass = RenderPass::Opaque;
    }

    let is_opaque = if is_water_fluid || is_ice_translucent {
        false
    } else {
        manifest_entry.map_or_else(
            || is_full_cube && pass == RenderPass::Opaque && !non_opaque_name,
            |m| m.opaque && is_full_cube && pass == RenderPass::Opaque,
        )
    };
    let light_emission = manifest_entry
        .map(|m| m.light_emission)
        .unwrap_or_else(|| infer_light_emission(base_id, &props));

    let primary_tex = resolved
        .top_texture
        .as_ref()
        .or(resolved.primary_texture.as_ref())
        .or_else(|| {
            resolved
                .cuboids
                .first()
                .and_then(|c| c.faces[FACE_UP].as_ref().map(|f| &f.tex_id))
        })
        .map(|t| normalize_namespaced_id(t));

    let mut rgba = primary_tex
        .as_deref()
        .and_then(|t| tex_to_slot.get(t))
        .map_or([128, 128, 128, 255], |s| s.avg_rgba);
    if is_water_fluid {
        rgba[3] = rgba[3].min(178);
    }

    let is_water = is_water_fluid || is_submerged_plant_id(base_id) || tint == TintKind::Water;

    let is_translucent = pass == RenderPass::Translucent || is_water;
    let is_foliage = matches!(
        tint,
        TintKind::Grass | TintKind::Foliage | TintKind::DryFoliage
    ) || base_path.ends_with("_leaves")
        || matches!(
            base_path,
            "vine"
                | "short_grass"
                | "tall_grass"
                | "fern"
                | "large_fern"
                | "moss_block"
                | "lily_pad"
                | "sugar_cane"
        );

    let model_def = BlockModelDef {
        id,
        pass,
        is_full_cube,
        opaque: is_opaque,
        light_emission,
        tint,
        cuboids,
    };

    let color_info = BlockColorInfo {
        rgba,
        tint,
        is_air: false,
        is_water,
        is_opaque,
        is_translucent,
        is_foliage,
        light_emission,
    };

    (model_def, color_info)
}

fn slot_uv_bounds(slot_idx: usize, grid: AtlasGrid) -> (f32, f32, f32, f32) {
    let tx = (slot_idx as u32) % grid.cols;
    let ty = (slot_idx as u32) / grid.cols;
    let u0 = (tx * TILE_SIZE) as f32 / grid.width as f32;
    let v0 = (ty * TILE_SIZE) as f32 / grid.height as f32;
    let u1 = ((tx + 1) * TILE_SIZE) as f32 / grid.width as f32;
    let v1 = ((ty + 1) * TILE_SIZE) as f32 / grid.height as f32;
    (u0, v0, u1, v1)
}

fn merge_render_pass(a: RenderPass, b: RenderPass) -> RenderPass {
    match (a, b) {
        (RenderPass::Translucent, _) | (_, RenderPass::Translucent) => RenderPass::Translucent,
        (RenderPass::Cutout, _) | (_, RenderPass::Cutout) => RenderPass::Cutout,
        _ => RenderPass::Opaque,
    }
}

fn approx_eq3(a: [f32; 3], b: [f32; 3]) -> bool {
    (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4 && (a[2] - b[2]).abs() < 1e-4
}

fn infer_light_emission(block_id: &str, props: &BTreeMap<String, String>) -> u8 {
    let path = block_id.split_once(':').map_or(block_id, |(_, p)| p);
    match path {
        "lava" | "glowstone" | "sea_lantern" | "shroomlight" | "lantern" | "jack_o_lantern"
        | "beacon" | "conduit" | "ochre_froglight" | "verdant_froglight"
        | "pearlescent_froglight" | "fire" => 15,
        "torch" | "wall_torch" | "end_rod" => 14,
        "stove" | "furnace" | "blast_furnace" | "smoker"
            if props.get("lit").map(String::as_str) == Some("true") =>
        {
            13
        }
        "campfire" if props.get("lit").map(String::as_str) != Some("false") => 15,
        "soul_campfire" | "soul_lantern" | "soul_torch" | "soul_fire" | "crying_obsidian"
        | "magma_block" => 10,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hoshisora_protocol::VisualKind;
    use std::io::{Cursor, Write};
    use zip::write::SimpleFileOptions;

    fn encode_rgba_png(img: &RgbaImage) -> Vec<u8> {
        let mut buf = Vec::new();
        img.write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        buf
    }

    #[test]
    fn synthetic_pack_and_manifest_roundtrip() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "hoshisora_atlas_synth_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let pack_zip = tmp_dir.join("pack.zip");
        {
            let file = std::fs::File::create(&pack_zip).unwrap();
            let mut zw = zip::ZipWriter::new(file);
            let opts = SimpleFileOptions::default();

            // 16x32 animated strip: top frame bright orange (255,120,0), bottom frame dark (0,0,0)
            let mut strip = RgbaImage::new(16, 32);
            for y in 0..16 {
                for x in 0..16 {
                    strip.put_pixel(x, y, Rgba([255, 120, 0, 255]));
                    strip.put_pixel(x, y + 16, Rgba([0, 0, 0, 255]));
                }
            }
            zw.start_file("assets/demo/textures/block/stove_top.png", opts)
                .unwrap();
            zw.write_all(&encode_rgba_png(&strip)).unwrap();

            let side_img = RgbaImage::from_pixel(16, 16, Rgba([90, 90, 90, 255]));
            zw.start_file("assets/demo/textures/block/stove_side.png", opts)
                .unwrap();
            zw.write_all(&encode_rgba_png(&side_img)).unwrap();

            zw.start_file("assets/demo/blockstates/stove.json", opts)
                .unwrap();
            zw.write_all(
                br#"{"variants":{"facing=north,lit=true":{"model":"demo:block/stove_on"}}}"#,
            )
            .unwrap();

            zw.start_file("assets/demo/models/block/parent_stove.json", opts)
                .unwrap();
            zw.write_all(
                br##"{
                    "textures":{"top":"#t","side":"#s"},
                    "elements":[{
                        "from":[0,0,0],"to":[16,16,16],
                        "faces":{
                            "up":{"texture":"#top","cullface":"up"},
                            "down":{"texture":"#side","cullface":"down"},
                            "north":{"texture":"#side","cullface":"north"},
                            "south":{"texture":"#side","cullface":"south"},
                            "west":{"texture":"#side","cullface":"west"},
                            "east":{"texture":"#side","cullface":"east"}
                        }
                    }]
                }"##,
            )
            .unwrap();

            zw.start_file("assets/demo/models/block/stove_on.json", opts)
                .unwrap();
            zw.write_all(
                br##"{
                    "parent":"demo:block/parent_stove",
                    "textures":{"t":"#top_real","top_real":"demo:block/stove_top","s":"demo:block/stove_side"}
                }"##,
            )
            .unwrap();

            // Multipart fence
            zw.start_file("assets/demo/blockstates/rope.json", opts)
                .unwrap();
            zw.write_all(
                br#"{"multipart":[{"apply":{"model":"demo:block/stove_on"}}]}"#,
            )
            .unwrap();

            zw.finish().unwrap();
        }

        let mut blocks = BTreeMap::new();
        blocks.insert(
            "demo:stove[facing=north,lit=true]".into(),
            BlockAppearanceEntry {
                visual_kind: VisualKind::PolymerBlock,
                client_blockstate: Some("minecraft:bricks".into()),
                model_id: Some("demo:block/stove_on".into()),
                textures: BTreeMap::new(),
                tint: TintKind::None,
                light_emission: 13,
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

        let mut registry = AssetRegistry::build(None, Some(&pack_zip), Some(&manifest)).unwrap();

        assert_eq!(registry.lookup_id("minecraft:air"), AIR_MODEL_ID);
        assert_eq!(registry.lookup_id("minecraft:cave_air"), AIR_MODEL_ID);

        let stove_id = registry.lookup_id("demo:stove[lit=true,facing=north]");
        assert_ne!(stove_id, AIR_MODEL_ID);
        // Stripping unknown properties falls back to base block
        assert_eq!(
            registry.lookup_id("demo:stove[facing=south,lit=false]"),
            registry.lookup_id("demo:stove")
        );

        let lut = registry.lut_by_id(stove_id);
        assert_eq!(lut.rgba, [255, 120, 0, 255]);
        assert_eq!(lut.light_emission, 13);
        assert!(lut.is_opaque);

        let rope_id = registry.lookup_id("demo:rope");
        assert_ne!(rope_id, AIR_MODEL_ID);

        let w = registry.atlas_rgba().width();
        let h = registry.atlas_rgba().height();
        assert!(w.is_power_of_two() && h.is_power_of_two());

        let webp = registry.atlas_webp();
        assert!(webp.starts_with(b"RIFF"));
        let decoded_img = image::load_from_memory(webp).unwrap().to_rgba8();
        assert_eq!(decoded_img.dimensions(), (w, h));

        let decoded_models = AtlasModelsBin::decode(registry.models_bin()).unwrap();
        assert_eq!(decoded_models.atlas_width, w as u16);
        assert_eq!(decoded_models.atlas_height, h as u16);
        let stove_model = decoded_models
            .models
            .iter()
            .find(|m| m.id == stove_id)
            .unwrap();
        assert_eq!(stove_model.cuboids.len(), 1);
        assert!(stove_model.is_full_cube);

        // Dynamic on-demand resolution
        let prev_hash = registry.revision_hash().to_string();
        let dyn_id = registry.resolve_or_fallback("minecraft:oak_stairs[facing=north,half=top]");
        assert_ne!(dyn_id, AIR_MODEL_ID);
        assert_ne!(registry.revision_hash(), prev_hash);
        assert_eq!(
            registry.lookup_id("minecraft:oak_stairs[facing=north,half=top]"),
            dyn_id
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn real_polymer_pack_resolves_target_blocks() {
        let pack_path = Path::new("/srv/https/cdn/files/game/minecraft/polymer/resources+pack.zip");
        if !pack_path.exists() {
            return;
        }

        let registry = AssetRegistry::build(None, Some(pack_path), None).unwrap();
        assert!(!registry.atlas_webp().is_empty());
        assert!(registry.atlas_webp().starts_with(b"RIFF"));

        let decoded = AtlasModelsBin::decode(registry.models_bin()).unwrap();
        assert!(decoded.models.len() > 100);

        for key in [
            "farmersdelight:stove[facing=north,lit=true]",
            "polydecorations:acacia_bench",
            "tsa:acacia_bench",
            "minecraft:note_block[instrument=harp,note=1,powered=false]",
        ] {
            let id = registry.lookup_id(key);
            assert_ne!(id, AIR_MODEL_ID, "{key} resolved to air");
            assert_ne!(id, registry.fallback_model_id, "{key} fell back to unknown");
            let model = decoded.models.iter().find(|m| m.id == id).unwrap();
            assert!(!model.cuboids.is_empty(), "{key} has empty cuboids");
        }
    }

    #[test]
    fn water_air_and_overlay_fallback_in_registry() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "hoshisora_atlas_water_air_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let vanilla_dir = tmp_dir.join("vanilla");
        std::fs::create_dir_all(vanilla_dir.join("assets/minecraft/blockstates")).unwrap();
        std::fs::create_dir_all(vanilla_dir.join("assets/minecraft/models/block")).unwrap();
        std::fs::create_dir_all(vanilla_dir.join("assets/minecraft/textures/block")).unwrap();

        std::fs::write(
            vanilla_dir.join("assets/minecraft/blockstates/water.json"),
            br#"{"variants":{"":{"model":"minecraft:block/water"}}}"#,
        )
        .unwrap();
        std::fs::write(
            vanilla_dir.join("assets/minecraft/models/block/water.json"),
            br#"{"textures":{"particle":"block/water_still"}}"#,
        )
        .unwrap();
        let water_png = RgbaImage::from_pixel(16, 16, Rgba([200, 200, 200, 255]));
        std::fs::write(
            vanilla_dir.join("assets/minecraft/textures/block/water_still.png"),
            encode_rgba_png(&water_png),
        )
        .unwrap();

        std::fs::write(
            vanilla_dir.join("assets/minecraft/blockstates/kelp.json"),
            br#"{"variants":{"":{"model":"minecraft:block/kelp"}}}"#,
        )
        .unwrap();
        std::fs::write(
            vanilla_dir.join("assets/minecraft/models/block/kelp.json"),
            br#"{"parent":"minecraft:block/cross","textures":{"cross":"minecraft:block/kelp"}}"#,
        )
        .unwrap();
        let kelp_png = RgbaImage::from_pixel(16, 16, Rgba([50, 160, 40, 255]));
        std::fs::write(
            vanilla_dir.join("assets/minecraft/textures/block/kelp.png"),
            encode_rgba_png(&kelp_png),
        )
        .unwrap();

        let pack_zip = tmp_dir.join("pack.zip");
        {
            let file = std::fs::File::create(&pack_zip).unwrap();
            let mut zw = zip::ZipWriter::new(file);
            let opts = SimpleFileOptions::default();

            zw.start_file("assets/minecraft/blockstates/kelp.json", opts)
                .unwrap();
            zw.write_all(br#"{"variants":{"age=25":[{"model":"polymer:block/empty"}]}}"#)
                .unwrap();

            zw.start_file("assets/polymer/models/block/empty.json", opts)
                .unwrap();
            zw.write_all(br#"{"textures":{"particle":"polymer:block/empty"},"elements":[]}"#)
                .unwrap();

            zw.start_file("assets/demo/models/block/custom_water.json", opts)
                .unwrap();
            zw.write_all(br#"{"textures":{"all":"demo:block/custom_water"}}"#)
                .unwrap();

            let custom_water_png = RgbaImage::from_pixel(16, 16, Rgba([210, 210, 210, 255]));
            zw.start_file("assets/demo/textures/block/custom_water.png", opts)
                .unwrap();
            zw.write_all(&encode_rgba_png(&custom_water_png)).unwrap();

            zw.finish().unwrap();
        }

        let mut blocks = BTreeMap::new();
        blocks.insert(
            "demo:custom_water".into(),
            BlockAppearanceEntry {
                visual_kind: VisualKind::PolymerBlock,
                client_blockstate: None,
                model_id: Some("demo:block/custom_water".into()),
                textures: BTreeMap::new(),
                tint: TintKind::Water,
                light_emission: 0,
                opaque: true,
                waterlogged: true,
            },
        );
        let manifest = BlockAppearanceManifest {
            schema_version: 1,
            mc_version: "26.2".into(),
            generated_at: 1_796_130_000,
            blocks,
        };

        let mut registry =
            AssetRegistry::build(Some(&vanilla_dir), Some(&pack_zip), Some(&manifest)).unwrap();

        for air_key in [
            "minecraft:barrier",
            "minecraft:light[level=15]",
            "minecraft:structure_void",
            "minecraft:moving_piston",
        ] {
            assert_eq!(registry.lookup_id(air_key), AIR_MODEL_ID, "{air_key}");
            assert!(registry.lookup_lut(air_key).is_air, "{air_key}");
        }

        let water_id = registry.lookup_id("minecraft:water");
        assert_ne!(water_id, AIR_MODEL_ID);
        let water_model = registry
            .models()
            .models
            .iter()
            .find(|m| m.id == water_id)
            .unwrap();
        assert_eq!(water_model.tint, TintKind::Water);
        assert_eq!(water_model.pass, RenderPass::Translucent);
        assert!(!water_model.opaque);
        for c in &water_model.cuboids {
            for f in c.faces.iter().flatten() {
                assert!(f.tint);
            }
        }
        let water_lut = registry.lut_by_id(water_id);
        assert!(water_lut.is_water);
        assert!(water_lut.is_translucent);
        assert!(!water_lut.is_opaque);
        assert!(water_lut.rgba[3] <= 178, "got alpha {}", water_lut.rgba[3]);

        // Verify water_still atlas tile pixels are clamped to <= 178
        let face_uv = water_model.cuboids[0].faces[FACE_UP].unwrap();
        let aw = registry.atlas_rgba().width() as f32;
        let ah = registry.atlas_rgba().height() as f32;
        let x0 = (face_uv.u0 * aw).round() as u32;
        let y0 = (face_uv.v0 * ah).round() as u32;
        let x1 = (face_uv.u1 * aw).round() as u32;
        let y1 = (face_uv.v1 * ah).round() as u32;
        for py in y0..y1 {
            for px in x0..x1 {
                assert!(
                    registry.atlas_rgba().get_pixel(px, py).0[3] <= 178,
                    "water atlas pixel alpha exceeded 178"
                );
            }
        }

        // Custom manifest block with TintKind::Water also forces translucent, non-opaque, tinted, alpha<=178
        let custom_water_id = registry.lookup_id("demo:custom_water");
        let custom_model = registry
            .models()
            .models
            .iter()
            .find(|m| m.id == custom_water_id)
            .unwrap();
        assert_eq!(custom_model.pass, RenderPass::Translucent);
        assert!(!custom_model.opaque);
        for c in &custom_model.cuboids {
            for f in c.faces.iter().flatten() {
                assert!(f.tint);
            }
        }
        assert!(registry.lut_by_id(custom_water_id).rgba[3] <= 178);

        // Partial overlay kelp[age=25 -> empty] still resolves kelp[age=3] via vanilla fallback
        let kelp_id = registry.resolve_or_fallback("minecraft:kelp[age=3]");
        assert_ne!(kelp_id, AIR_MODEL_ID);
        assert_ne!(kelp_id, registry.fallback_model_id);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn grass_block_stays_opaque_and_ice_and_force_translucent_are_translucent() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "hoshisora_atlas_grass_ice_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let vanilla_dir = tmp_dir.join("vanilla");
        std::fs::create_dir_all(vanilla_dir.join("assets/minecraft/blockstates")).unwrap();
        std::fs::create_dir_all(vanilla_dir.join("assets/minecraft/models/block")).unwrap();
        std::fs::create_dir_all(vanilla_dir.join("assets/minecraft/textures/block")).unwrap();

        let opaque_png = encode_rgba_png(&RgbaImage::from_pixel(16, 16, Rgba([100, 150, 80, 255])));
        let mut cutout_img = RgbaImage::from_pixel(16, 16, Rgba([0, 0, 0, 0]));
        cutout_img.put_pixel(0, 0, Rgba([90, 180, 60, 255]));
        let cutout_png = encode_rgba_png(&cutout_img);

        for tex in ["dirt", "grass_block_top", "grass_block_side", "ice", "frosted_ice_0"] {
            std::fs::write(
                vanilla_dir.join(format!("assets/minecraft/textures/block/{tex}.png")),
                &opaque_png,
            )
            .unwrap();
        }
        std::fs::write(
            vanilla_dir.join("assets/minecraft/textures/block/grass_block_side_overlay.png"),
            &cutout_png,
        )
        .unwrap();
        std::fs::write(
            vanilla_dir.join("assets/minecraft/textures/block/glass.png"),
            &cutout_png,
        )
        .unwrap();

        std::fs::write(
            vanilla_dir.join("assets/minecraft/blockstates/grass_block.json"),
            br#"{"variants":{"":{"model":"minecraft:block/grass_block"}}}"#,
        )
        .unwrap();
        std::fs::write(
            vanilla_dir.join("assets/minecraft/models/block/grass_block.json"),
            br##"{
                "textures":{
                    "bottom":"block/dirt","top":"block/grass_block_top",
                    "side":"block/grass_block_side","overlay":"block/grass_block_side_overlay"
                },
                "elements":[
                    {"from":[0,0,0],"to":[16,16,16],"faces":{
                        "down":{"texture":"#bottom","cullface":"down"},
                        "up":{"texture":"#top","cullface":"up","tintindex":0},
                        "north":{"texture":"#side","cullface":"north"},
                        "south":{"texture":"#side","cullface":"south"},
                        "west":{"texture":"#side","cullface":"west"},
                        "east":{"texture":"#side","cullface":"east"}
                    }},
                    {"from":[0,0,0],"to":[16,16,16],"faces":{
                        "north":{"texture":"#overlay","cullface":"north","tintindex":0},
                        "south":{"texture":"#overlay","cullface":"south","tintindex":0},
                        "west":{"texture":"#overlay","cullface":"west","tintindex":0},
                        "east":{"texture":"#overlay","cullface":"east","tintindex":0}
                    }}
                ]
            }"##,
        )
        .unwrap();

        for (bs, model) in [
            ("ice", br#"{"parent":"minecraft:block/cube_all","textures":{"all":"minecraft:block/ice"}}"#.as_slice()),
            ("frosted_ice", br#"{"parent":"minecraft:block/cube_all","textures":{"all":"minecraft:block/frosted_ice_0"}}"#.as_slice()),
            ("glass", br#"{"parent":"minecraft:block/cube_all","textures":{"all":{"force_translucent":true,"sprite":"minecraft:block/glass"}}}"#.as_slice()),
        ] {
            std::fs::write(
                vanilla_dir.join(format!("assets/minecraft/blockstates/{bs}.json")),
                format!(r#"{{"variants":{{"":{{"model":"minecraft:block/{bs}"}}}}}}"#),
            )
            .unwrap();
            std::fs::write(
                vanilla_dir.join(format!("assets/minecraft/models/block/{bs}.json")),
                model,
            )
            .unwrap();
        }

        let registry = AssetRegistry::build(Some(&vanilla_dir), None, None).unwrap();

        let grass_id = registry.lookup_id("minecraft:grass_block");
        let grass_model = registry.models().models.iter().find(|m| m.id == grass_id).unwrap();
        assert_eq!(grass_model.pass, RenderPass::Opaque);
        assert!(grass_model.is_full_cube);
        assert!(grass_model.opaque);
        assert!(registry.lut_by_id(grass_id).is_opaque);

        for translucent_key in ["minecraft:ice", "minecraft:frosted_ice", "minecraft:glass"] {
            let id = registry.lookup_id(translucent_key);
            let m = registry.models().models.iter().find(|m| m.id == id).unwrap();
            assert_eq!(m.pass, RenderPass::Translucent, "{translucent_key}");
            assert!(!m.opaque, "{translucent_key}");
            let lut = registry.lut_by_id(id);
            assert!(!lut.is_opaque, "{translucent_key}");
            assert!(lut.is_translucent, "{translucent_key}");
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
