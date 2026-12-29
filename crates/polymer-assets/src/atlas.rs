use crate::AssetError;
use crate::lut2d::{
    BiomeColormaps, BlockColorInfo, crop_animated_strip, fallback_texture_rgba, linear_srgb_average,
};
use crate::model::{
    FACE_EAST, FACE_NORTH, FACE_SOUTH, FACE_UP, FACE_WEST, ResolvedModel, canonicalize_key,
    is_air_id, is_non_opaque_vanilla, is_submerged_plant_id, is_water_fluid_block,
    is_water_texture, parse_canonical_key, resolve_block_model,
};
use crate::pack::{LayeredAssetSource, normalize_namespaced_id, resolve_asset_path};
use hoshisora_protocol::{
    AIR_MODEL_ID, AtlasMeta, AtlasModelsBin, BlockAppearanceEntry, BlockAppearanceManifest,
    BlockModelDef, FaceUv, HIDDEN_SOLID_MODEL_ID, ModelCuboid, ModelTriangle, RenderPass, TintKind,
};
use image::{ExtendedColorType, GenericImage, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use xxhash_rust::xxh3::xxh3_64;

const TILE_SIZE: u32 = 16;
const GUTTER: u32 = 8;
const CELL_SIZE: u32 = TILE_SIZE + GUTTER * 2;

const GEOMETRIC_PROPS: &[&str] = &[
    "axis",
    "facing",
    "part",
    "half",
    "pointing",
    "shape",
    "type",
    "axis_along_first",
];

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
    "minecraft:tall_seagrass",
    "minecraft:kelp",
    "minecraft:kelp_plant",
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

/// Where the build silently substituted geometry or colour, for `asset-audit-report.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtlasBuildReport {
    pub missing_textures: Vec<String>,
    pub missing_vanilla_textures: usize,
    pub synthesized_particle_cubes: Vec<String>,
    pub fallback_stone_blocks: Vec<String>,
    pub placeholder_blocks: Vec<String>,
    pub placeholder_by_namespace: Vec<(String, usize)>,
    pub placeholder_reasons: BTreeMap<String, usize>,
    pub obj_triangle_blocks: usize,
}

#[derive(Debug, Clone, Copy)]
struct TextureSlot {
    slot_idx: usize,
    rotated_idx: Option<usize>,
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
    tile_count: usize,
    grid_cols: u32,
    grid_rows: u32,
    resolved_state_count: usize,
    resolved_manifest_keys: std::collections::HashSet<String>,
    model_dedup: HashMap<Vec<u8>, u16>,
    placeholder_model_id: Option<u16>,
    fallback_model_id: u16,
    hidden_solid_lut: BlockColorInfo,
    report: AtlasBuildReport,
}

impl AssetRegistry {
    pub fn build(
        vanilla_dir: Option<&Path>,
        polymer_pack: Option<&Path>,
        manifest: Option<&BlockAppearanceManifest>,
    ) -> Result<Self, AssetError> {
        Self::build_with_mods(vanilla_dir, polymer_pack, None, manifest)
    }

    pub fn build_with_mods(
        vanilla_dir: Option<&Path>,
        polymer_pack: Option<&Path>,
        mods_dir: Option<&Path>,
        manifest: Option<&BlockAppearanceManifest>,
    ) -> Result<Self, AssetError> {
        Self::build_with_sources(vanilla_dir, polymer_pack, mods_dir, &[], manifest)
    }

    pub fn build_with_sources(
        vanilla_dir: Option<&Path>,
        polymer_pack: Option<&Path>,
        mods_dir: Option<&Path>,
        extra_asset_dirs: &[PathBuf],
        manifest: Option<&BlockAppearanceManifest>,
    ) -> Result<Self, AssetError> {
        let source = LayeredAssetSource::open_with_sources(
            vanilla_dir,
            polymer_pack,
            mods_dir,
            extra_asset_dirs,
        )?;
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
        let mut unresolved_manifest_keys: Vec<String> = Vec::new();
        let mut hidden_keys: Vec<String> = Vec::new();
        let mut report = AtlasBuildReport::default();

        for key in candidate_keys {
            let (base_id, props) = parse_canonical_key(&key);
            // The manifest is the authoritative state list once it covers a block; blockstate
            // variants beyond it only add model slots (and can overflow the u16 model table).
            if manifest_blocks.len() > 10_000 && !manifest_blocks.contains_key(&key) {
                continue;
            }
            if is_air_id(base_id) {
                continue;
            }
            let manifest_entry = manifest_blocks
                .get(&key)
                .or_else(|| manifest_blocks.get(base_id))
                .cloned();
            if let Some(resolved) = resolve_block_model(&source, &key, manifest_entry.as_ref()) {
                if resolved.hidden {
                    hidden_keys.push(key);
                    continue;
                }
                if resolved.synthesized_from_particle {
                    report.synthesized_particle_cubes.push(key.clone());
                }
                if !resolved.triangles.is_empty() {
                    report.obj_triangle_blocks += 1;
                }
                register_model_textures(
                    &source,
                    &resolved,
                    &mut tex_to_slot,
                    &mut tiles,
                    &mut report,
                );
                resolved_entries.push((key, resolved, manifest_entry));
            } else if manifest_entry.is_some() {
                report.placeholder_blocks.push(key.clone());
                unresolved_manifest_keys.push(key);
            } else if !crate::model::is_invisible_technical_block(base_id, &props) {
                report.fallback_stone_blocks.push(key);
            }
        }

        // Always ensure at least 1 fallback stone/neutral tile exists so atlas is valid
        let fallback_tex = "minecraft:block/stone";
        let fallback_slot = ensure_texture_slot(
            &source,
            fallback_tex,
            &mut tex_to_slot,
            &mut tiles,
            &mut report,
        );

        for values in [
            &mut report.missing_textures,
            &mut report.synthesized_particle_cubes,
            &mut report.fallback_stone_blocks,
            &mut report.placeholder_blocks,
        ] {
            values.sort();
            values.dedup();
        }

        let (grid_cols, grid_rows) = choose_power_of_two_grid(tiles.len());
        let atlas_width = grid_cols * CELL_SIZE;
        let atlas_height = grid_rows * CELL_SIZE;
        let grid = AtlasGrid {
            cols: grid_cols,
            width: atlas_width,
            height: atlas_height,
        };
        let mut atlas_rgba = RgbaImage::new(atlas_width, atlas_height);
        for (idx, tile) in tiles.iter().enumerate() {
            let tx = (idx as u32) % grid_cols;
            let ty = (idx as u32) / grid_cols;
            pack_tile_into_atlas(&mut atlas_rgba, tile, tx, ty);
        }
        let tile_count = tiles.len();

        let mut key_to_id: HashMap<String, u16> = HashMap::new();
        let mut key_scores: HashMap<String, u32> = HashMap::new();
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
            key_scores.insert(air_id.to_string(), u32::MAX);
        }
        for key in hidden_keys {
            let entry = manifest_blocks.get(&key);
            register_key_id_scored(&mut key_to_id, &mut key_scores, key, AIR_MODEL_ID, entry);
        }
        lut.push(BlockColorInfo::AIR);
        models.push(BlockModelDef {
            id: AIR_MODEL_ID,
            pass: RenderPass::Cutout,
            is_full_cube: false,
            opaque: false,
            submerged: false,
            light_emission: 0,
            tint: TintKind::None,
            cuboids: Vec::new(),
            textures: Vec::new(),
            triangles: Vec::new(),
        });

        // ID 1 = unknown block fallback
        let fallback_model_id = 1u16;
        let mut fallback_lut = BlockColorInfo::DEFAULT_SOLID;
        fallback_lut.rgba = fallback_slot.avg_rgba;
        fallback_lut.side_rgba = fallback_slot.avg_rgba;
        lut.push(fallback_lut);
        models.push(make_fallback_cube_def(
            fallback_model_id,
            fallback_slot,
            grid,
        ));

        let mut model_dedup: HashMap<Vec<u8>, u16> = HashMap::new();
        let compact_waterlogged = manifest_blocks.len() > 10_000;
        for (key, resolved, manifest_entry) in resolved_entries {
            let tentative_id = models.len() as u16;
            let (def, color_info) = build_model_and_lut(
                tentative_id,
                &key,
                &resolved,
                manifest_entry.as_ref(),
                &tex_to_slot,
                grid,
            );
            // On large manifests waterlogged true/false pairs would each need a separate
            // u16 model slot for the `submerged` flag alone (~40k models). Share the dry model
            // to stay under the 65534 model table limit.
            let ignore_submerged = compact_waterlogged;
            let dedup_key = model_dedup_key_with(&def, &color_info, !ignore_submerged, Some(grid));
            if let Some(&existing_id) = model_dedup.get(&dedup_key) {
                register_key_id_scored(
                    &mut key_to_id,
                    &mut key_scores,
                    key,
                    existing_id,
                    manifest_entry.as_ref(),
                );
                continue;
            }
            if models.len() >= usize::from(HIDDEN_SOLID_MODEL_ID) {
                tracing::error!("model limit reached (65534)");
                return Err(AssetError::ModelLimit(
                    "65534 models exceeded; refusing to skip remaining blockstates".to_string(),
                ));
            }
            let id = models.len() as u16;
            register_key_id_scored(
                &mut key_to_id,
                &mut key_scores,
                key,
                id,
                manifest_entry.as_ref(),
            );
            lut.push(color_info);
            models.push(def);
            model_dedup.insert(dedup_key, id);
        }
        for values in [
            &mut report.missing_textures,
            &mut report.synthesized_particle_cubes,
            &mut report.fallback_stone_blocks,
            &mut report.placeholder_blocks,
        ] {
            values.sort();
            values.dedup();
        }

        report.missing_vanilla_textures = report
            .missing_textures
            .iter()
            .filter(|texture| texture.starts_with("minecraft:"))
            .count();

        let mut placeholder_model_id = None;
        if !unresolved_manifest_keys.is_empty() {
            let placeholder_id = models.len() as u16;
            placeholder_model_id = Some(placeholder_id);
            lut.push(make_placeholder_lut(fallback_slot));
            models.push(make_placeholder_model_def(
                placeholder_id,
                fallback_slot,
                grid,
            ));
            for key in unresolved_manifest_keys {
                register_key_id_with_score(&mut key_to_id, &mut key_scores, key, placeholder_id, 0);
            }
        }

        let models_bin_data = AtlasModelsBin {
            atlas_width: atlas_width as u16,
            atlas_height: atlas_height as u16,
            models,
        };
        let mut resolved_manifest_keys = std::collections::HashSet::new();
        if !manifest_blocks.is_empty() {
            for key in manifest_blocks.keys() {
                let (base, _) = parse_canonical_key(key);
                let id = key_to_id.get(key).or_else(|| key_to_id.get(base)).copied();
                if id.is_some_and(|id| Some(id) != placeholder_model_id) {
                    resolved_manifest_keys.insert(key.clone());
                }
            }
        }
        report.placeholder_by_namespace =
            placeholder_namespace_breakdown(&report.placeholder_blocks);
        report.placeholder_reasons =
            placeholder_reason_breakdown(&source, &report.placeholder_blocks);
        let resolved_state_count = if manifest_blocks.is_empty() {
            key_to_id.len()
        } else {
            resolved_manifest_keys.len()
        };
        let state_total = if manifest_blocks.is_empty() {
            key_to_id.len()
        } else {
            manifest_blocks.len()
        };
        let top_unresolved: Vec<&(String, usize)> =
            report.placeholder_by_namespace.iter().take(10).collect();
        tracing::info!(
            "atlas built: tiles={tile_count} models={} states={resolved_state_count}/{state_total} ({:.2}%) placeholders={} top_unresolved={top_unresolved:?}",
            models_bin_data.models.len(),
            if state_total == 0 {
                0.0
            } else {
                resolved_state_count as f32 / state_total as f32 * 100.0
            },
            report.placeholder_blocks.len()
        );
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
            tile_count,
            grid_cols,
            grid_rows,
            resolved_state_count,
            resolved_manifest_keys,
            model_dedup,
            placeholder_model_id,
            fallback_model_id,
            hidden_solid_lut: BlockColorInfo::DEFAULT_SOLID,
            report,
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
        let (base_id, props) = parse_canonical_key(&canon);
        if is_air_id(base_id) {
            return AIR_MODEL_ID;
        }
        let is_waterlogged = props.get("waterlogged").is_some_and(|v| v == "true");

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
            register_model_textures(
                &self.source,
                &resolved,
                &mut self.tex_to_slot,
                &mut self.tiles,
                &mut self.report,
            );

            let new_tiles_added = self.tiles.len() > prev_tile_count;
            if new_tiles_added {
                self.sync_atlas_with_new_tiles(prev_tile_count);
            }

            let tentative_id = self.models_bin_data.models.len() as u16;
            let grid = AtlasGrid {
                cols: self.grid_cols,
                width: self.grid_cols * CELL_SIZE,
                height: self.grid_rows * CELL_SIZE,
            };
            let (def, color_info) = build_model_and_lut(
                tentative_id,
                &canon,
                &resolved,
                manifest_entry.as_ref(),
                &self.tex_to_slot,
                grid,
            );
            let dedup_key = model_dedup_key(&def, &color_info, Some(grid));
            if let Some(&existing_id) = self.model_dedup.get(&dedup_key) {
                register_key_id(&mut self.key_to_id, canon.clone(), existing_id);
                self.record_dynamic_resolution(&canon, existing_id);
                if new_tiles_added && let Err(err) = self.reencode_outputs(true) {
                    tracing::warn!("failed to re-encode asset outputs on dynamic resolve: {err}");
                }
                return existing_id;
            }

            let id = self.models_bin_data.models.len() as u16;
            register_key_id(&mut self.key_to_id, canon.clone(), id);
            self.record_dynamic_resolution(&canon, id);
            self.lut.push(color_info);
            self.models_bin_data.models.push(def);
            self.model_dedup.insert(dedup_key, id);

            if let Err(err) = self.reencode_outputs(new_tiles_added) {
                tracing::warn!("failed to re-encode asset outputs on dynamic resolve: {err}");
            }
            return id;
        }

        if is_waterlogged {
            let wl_base_key = format!("{base_id}[waterlogged=true]");
            if let Some(&wl_id) = self.key_to_id.get(&wl_base_key) {
                self.key_to_id.insert(canon.clone(), wl_id);
                self.record_dynamic_resolution(&canon, wl_id);
                return wl_id;
            }
            if let Some(&base_model_id) = self.key_to_id.get(base_id) {
                if self.is_model_submerged(base_model_id) {
                    self.key_to_id.insert(canon.clone(), base_model_id);
                    self.record_dynamic_resolution(&canon, base_model_id);
                    return base_model_id;
                }
                if self.models_bin_data.models.len() < usize::from(HIDDEN_SOLID_MODEL_ID) {
                    let id = self.models_bin_data.models.len() as u16;
                    let mut cloned_def =
                        self.models_bin_data.models[usize::from(base_model_id)].clone();
                    cloned_def.id = id;
                    cloned_def.submerged = true;
                    let cloned_lut = *self.lut_by_id(base_model_id);
                    self.key_to_id.insert(wl_base_key, id);
                    self.key_to_id.insert(canon.clone(), id);
                    self.record_dynamic_resolution(&canon, id);
                    self.lut.push(cloned_lut);
                    self.models_bin_data.models.push(cloned_def);
                    if let Err(err) = self.reencode_outputs(false) {
                        tracing::warn!(
                            "failed to re-encode asset outputs on waterlogged clone: {err}"
                        );
                    }
                    return id;
                }
            }
            return self.fallback_model_id;
        }

        if props.contains_key("waterlogged") {
            let dry_key = format_key_without_prop(base_id, &props, "waterlogged");
            if let Some(&dry_id) = self.key_to_id.get(&dry_key) {
                self.key_to_id.insert(canon.clone(), dry_id);
                self.record_dynamic_resolution(&canon, dry_id);
                return dry_id;
            }
        }

        if let Some(&base_model_id) = self.key_to_id.get(base_id) {
            self.key_to_id.insert(canon.clone(), base_model_id);
            self.record_dynamic_resolution(&canon, base_model_id);
            return base_model_id;
        }

        self.fallback_model_id
    }

    fn record_dynamic_resolution(&mut self, canon: &str, id: u16) {
        if self.manifest_blocks.is_empty() {
            self.resolved_state_count = self.key_to_id.len();
            return;
        }
        if Some(id) == self.placeholder_model_id {
            return;
        }
        let (base, _) = parse_canonical_key(canon);
        for key in [canon, base] {
            if self.manifest_blocks.contains_key(key) {
                self.resolved_manifest_keys.insert(key.to_string());
            }
        }
        self.resolved_state_count = self.resolved_manifest_keys.len();
    }

    #[must_use]
    pub fn is_fallback_model(&self, id: u16) -> bool {
        id == self.fallback_model_id || Some(id) == self.placeholder_model_id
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
        let (base_id, props) = parse_canonical_key(&canon);
        if is_air_id(base_id) {
            return AIR_MODEL_ID;
        }
        let stripped = format_key_from_parts(
            base_id,
            props
                .iter()
                .filter(|(k, _)| GEOMETRIC_PROPS.contains(&k.as_str()))
                .map(|(k, v)| (k.as_str(), v.as_str())),
        );
        if props.get("waterlogged").is_some_and(|v| v == "true") {
            // Preserve geometric properties (axis, facing, shape) before collapsing to base[waterlogged=true].
            if stripped != base_id {
                let stripped_wl = format_key_with_prop(&stripped, "waterlogged", "true");
                if stripped_wl != canon
                    && let Some(&id) = self.key_to_id.get(&stripped_wl)
                {
                    return id;
                }
                if let Some(&id) = self.key_to_id.get(&stripped)
                    && self.is_model_submerged(id)
                {
                    return id;
                }
            }
            let wl_key = format!("{base_id}[waterlogged=true]");
            if let Some(&id) = self.key_to_id.get(&wl_key) {
                return id;
            }
            if let Some(&id) = self.key_to_id.get(base_id)
                && self.is_model_submerged(id)
            {
                return id;
            }
            return self.fallback_model_id;
        }
        if props.contains_key("waterlogged") {
            let dry_key = format_key_without_prop(base_id, &props, "waterlogged");
            if let Some(&id) = self.key_to_id.get(&dry_key) {
                return id;
            }
        }
        if stripped != canon
            && let Some(&id) = self.key_to_id.get(&stripped)
        {
            return id;
        }
        if let Some(&id) = self.key_to_id.get(base_id) {
            return id;
        }
        self.fallback_model_id
    }

    fn is_model_submerged(&self, id: u16) -> bool {
        self.models_bin_data
            .models
            .get(usize::from(id))
            .is_some_and(|m| m.submerged)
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
    pub fn build_report(&self) -> &AtlasBuildReport {
        &self.report
    }

    #[must_use]
    pub fn revision_hash(&self) -> &str {
        &self.revision_hash
    }

    #[must_use]
    pub fn atlas_meta(&self) -> AtlasMeta {
        let state_count = if self.manifest_blocks.is_empty() {
            self.key_to_id.len()
        } else {
            self.manifest_blocks.len()
        };
        let resolved_states = self.resolved_state_count.min(state_count);
        let resolved_percent = if state_count == 0 {
            0.0
        } else {
            (resolved_states as f32 / state_count as f32) * 100.0
        };
        AtlasMeta {
            atlas_width: self.grid_cols * CELL_SIZE,
            atlas_height: self.grid_rows * CELL_SIZE,
            tile_size: TILE_SIZE,
            cell_size: CELL_SIZE,
            gutter: GUTTER,
            grid_cols: self.grid_cols,
            grid_rows: self.grid_rows,
            tile_count: self.tile_count as u32,
            model_count: self.models_bin_data.models.len() as u32,
            state_count: state_count as u32,
            resolved_states: resolved_states as u32,
            resolved_percent,
        }
    }

    /// Releases build-only caches (zip asset maps, raw tile copies, uncompressed atlas RGBA)
    /// once `atlas_webp()` and `models_bin()` are encoded for serving/rendering.
    pub fn release_build_buffers(&mut self) {
        self.source.clear_caches();
        self.tiles.clear();
        self.tiles.shrink_to_fit();
        self.atlas_rgba = RgbaImage::new(0, 0);
    }

    fn sync_atlas_with_new_tiles(&mut self, prev_tile_count: usize) {
        let capacity = (self.grid_cols * self.grid_rows) as usize;
        if self.tiles.len() > capacity {
            while self.tiles.len() > (self.grid_cols * self.grid_rows) as usize {
                self.grid_rows *= 2;
            }
            let new_h = self.grid_rows * CELL_SIZE;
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
                for triangle in &mut model.triangles {
                    for uv in &mut triangle.uv {
                        uv[1] *= scale_v;
                    }
                }
            }
            self.atlas_rgba = grown;
            self.models_bin_data.atlas_height = new_h as u16;
        }

        for idx in prev_tile_count..self.tiles.len() {
            let tx = (idx as u32) % self.grid_cols;
            let ty = (idx as u32) / self.grid_cols;
            pack_tile_into_atlas(&mut self.atlas_rgba, &self.tiles[idx], tx, ty);
        }
        self.tile_count = self.tiles.len();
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
) -> Vec<String> {
    let mut core_keys = BTreeSet::new();
    let mut blockstate_bases = BTreeSet::new();
    let mut manifest_bases = BTreeSet::new();

    for key in manifest_blocks.keys() {
        let (base, _) = parse_canonical_key(key);
        blockstate_bases.insert(base.to_string());
        manifest_bases.insert(base.to_string());
        core_keys.insert(key.clone());
    }

    // Scan overlay pack paths (blockstates first, then Polymer item-block wrappers)
    let mut overlay_paths: Vec<String> = source.overlay_paths().map(str::to_string).collect();
    overlay_paths.sort();

    for path in &overlay_paths {
        if let Some((ns, name)) = parse_asset_entry(path, "blockstates", ".json") {
            let block_id = format!("{ns}:{name}");
            blockstate_bases.insert(block_id.clone());
            core_keys.insert(block_id.clone());
            if let Some(json) = source.read_json(path) {
                collect_blockstate_variant_keys(&block_id, &json, usize::MAX, &mut core_keys);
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
                core_keys.insert(block_id.clone());
                if !manifest_bases.contains(&block_id) {
                    seed_waterlogged_variants(&block_id, &mut core_keys);
                }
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
                    collect_blockstate_variant_keys(&block_id, &json, cap, &mut core_keys);
                }
            }
        }
    }

    for &common in COMMON_VANILLA_BLOCKS {
        blockstate_bases.insert(common.to_string());
        core_keys.insert(common.to_string());
        if !manifest_bases.contains(common) {
            seed_waterlogged_variants(common, &mut core_keys);
        }
    }

    // Vanilla chest variants live in the entity renderer, not in blockstates/chest.json.
    if blockstate_bases.contains("minecraft:chest") {
        for facing in ["north", "east", "south", "west"] {
            for kind in ["single", "left", "right"] {
                let state = format!("minecraft:chest[facing={facing},type={kind}");
                core_keys.insert(format!("{state}]"));
                core_keys.insert(format!("{state},waterlogged=true]"));
            }
        }
    }

    // Register Polymer item-wrapped blocks (e.g. polydecorations:*, tsa:*) not covered by blockstates
    for path in &overlay_paths {
        if let Some((ns, name)) = parse_asset_entry(path, "items/-/block", ".json") {
            let block_id = format!("{ns}:{name}");
            if blockstate_bases.insert(block_id.clone()) {
                core_keys.insert(block_id);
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
                core_keys.insert(block_id);
            }
        }
    }

    // Register shared client/server mod JAR blockstates after vanilla/overlay so every
    // vanilla block and every modded base ID gets a model slot before variant expansion.
    let mut mod_paths: Vec<String> = source.mod_asset_paths().map(str::to_string).collect();
    mod_paths.sort();

    let mut mod_base_keys = BTreeSet::new();
    let mut mod_variant_keys = BTreeSet::new();
    for path in &mod_paths {
        if let Some((ns, name)) = parse_asset_entry(path, "blockstates", ".json") {
            let block_id = format!("{ns}:{name}");
            blockstate_bases.insert(block_id.clone());
            if !core_keys.contains(&block_id) {
                mod_base_keys.insert(block_id.clone());
            }
            if let Some(json) = source.read_json(path)
                && json
                    .get("variants")
                    .and_then(Value::as_object)
                    .is_some_and(|v| v.len() <= 8)
            {
                collect_blockstate_variant_keys(&block_id, &json, 4, &mut mod_variant_keys);
            }
        }
    }

    let mut ordered =
        Vec::with_capacity(core_keys.len() + mod_base_keys.len() + mod_variant_keys.len());
    ordered.extend(core_keys.iter().cloned());
    for key in &mod_base_keys {
        if !core_keys.contains(key) {
            ordered.push(key.clone());
        }
    }
    for key in mod_variant_keys {
        if !core_keys.contains(&key) && !mod_base_keys.contains(&key) {
            ordered.push(key);
        }
    }
    ordered
}

fn parse_asset_entry<'a>(
    path: &'a str,
    kind_prefix: &str,
    ext: &str,
) -> Option<(&'a str, &'a str)> {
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

fn default_state_score(
    base_id: &str,
    props: &BTreeMap<String, String>,
    manifest_entry: Option<&BlockAppearanceEntry>,
) -> u32 {
    if manifest_entry.is_some_and(|e| e.is_default) {
        return u32::MAX;
    }
    let path = base_id.split_once(':').map_or(base_id, |(_, p)| p);
    let mut score = 1u32;
    for (k, v) in props {
        let hit = match (k.as_str(), v.as_str()) {
            ("waterlogged", "false")
            | ("axis", "y")
            | ("type", "single" | "bottom")
            | ("half", "bottom" | "lower")
            | ("pointing", "up")
            | ("open" | "powered" | "lit" | "extended" | "hanging" | "persistent" | "snowy"
            | "locked" | "occupied" | "inverted" | "in_wall" | "extension" | "large" | "casing",
                "false")
            | ("north" | "south" | "east" | "west", "false" | "none")
            | ("level" | "age" | "stage", "0")
            | ("distance", "7")
            | ("flower_amount" | "segment_amount", "1")
            | ("pos", "center") => true,
            ("facing", f) => match path {
                "chute" | "hopper" => f == "down",
                "end_rod" | "lightning_rod" => f == "up",
                _ => f == "north",
            },
            ("shape", s) => match path {
                "chute" => s == "normal",
                p if p.ends_with("rail") => s == "north_south",
                _ => s == "straight",
            },
            ("up", u) => {
                if path.ends_with("_wall") {
                    u == "true"
                } else {
                    u == "false"
                }
            }
            _ => false,
        };
        if hit {
            score = score.saturating_add(1);
        }
    }
    score
}

fn insert_scored(
    key_to_id: &mut HashMap<String, u16>,
    key_scores: &mut HashMap<String, u32>,
    key: String,
    id: u16,
    score: u32,
) {
    let prev = key_scores.get(&key).copied();
    if prev.is_none_or(|p| score > p) {
        key_scores.insert(key.clone(), score);
        key_to_id.insert(key, id);
    }
}

fn register_key_id_scored(
    key_to_id: &mut HashMap<String, u16>,
    key_scores: &mut HashMap<String, u32>,
    key: String,
    id: u16,
    manifest_entry: Option<&BlockAppearanceEntry>,
) {
    let (base_id, props) = parse_canonical_key(&key);
    let score = default_state_score(base_id, &props, manifest_entry);
    register_key_id_with_score(key_to_id, key_scores, key, id, score);
}

fn register_key_id_with_score(
    key_to_id: &mut HashMap<String, u16>,
    key_scores: &mut HashMap<String, u32>,
    key: String,
    id: u16,
    score: u32,
) {
    let (base_id, props) = parse_canonical_key(&key);
    let is_waterlogged = props.get("waterlogged").is_some_and(|v| v == "true");
    let stripped = format_key_from_parts(
        base_id,
        props
            .iter()
            .filter(|(k, _)| GEOMETRIC_PROPS.contains(&k.as_str()))
            .map(|(k, v)| (k.as_str(), v.as_str())),
    );
    if is_waterlogged {
        insert_scored(
            key_to_id,
            key_scores,
            format!("{base_id}[waterlogged=true]"),
            id,
            score,
        );
        if stripped != base_id {
            insert_scored(
                key_to_id,
                key_scores,
                format_key_with_prop(&stripped, "waterlogged", "true"),
                id,
                score,
            );
        }
    } else {
        insert_scored(key_to_id, key_scores, base_id.to_string(), id, score);
        if stripped != base_id {
            insert_scored(key_to_id, key_scores, stripped, id, score);
        }
    }
    if key != base_id {
        key_to_id.insert(key, id);
    }
}

fn register_key_id(key_to_id: &mut HashMap<String, u16>, key: String, id: u16) {
    let (base_id, props) = parse_canonical_key(&key);
    let is_waterlogged = props.get("waterlogged").is_some_and(|v| v == "true");
    let stripped = format_key_from_parts(
        base_id,
        props
            .iter()
            .filter(|(k, _)| GEOMETRIC_PROPS.contains(&k.as_str()))
            .map(|(k, v)| (k.as_str(), v.as_str())),
    );
    if is_waterlogged {
        key_to_id
            .entry(format!("{base_id}[waterlogged=true]"))
            .or_insert(id);
        if stripped != base_id {
            key_to_id
                .entry(format_key_with_prop(&stripped, "waterlogged", "true"))
                .or_insert(id);
        }
    } else {
        key_to_id.entry(base_id.to_string()).or_insert(id);
        if stripped != base_id {
            key_to_id.entry(stripped).or_insert(id);
        }
    }
    key_to_id.insert(key, id);
}

fn format_key_with_prop(stripped_key: &str, key: &str, value: &str) -> String {
    let (base_id, mut props) = parse_canonical_key(stripped_key);
    props.insert(key.to_string(), value.to_string());
    format_key_from_parts(base_id, props.iter().map(|(k, v)| (k.as_str(), v.as_str())))
}

fn format_key_without_prop(base_id: &str, props: &BTreeMap<String, String>, omit: &str) -> String {
    format_key_from_parts(
        base_id,
        props
            .iter()
            .filter(|(k, _)| k.as_str() != omit)
            .map(|(k, v)| (k.as_str(), v.as_str())),
    )
}

fn format_key_from_parts<'a>(
    base_id: &str,
    remaining: impl Iterator<Item = (&'a str, &'a str)>,
) -> String {
    let remaining: Vec<_> = remaining.collect();
    if remaining.is_empty() {
        return base_id.to_string();
    }
    let mut out = String::with_capacity(base_id.len() + remaining.len() * 16 + 2);
    out.push_str(base_id);
    out.push('[');
    for (i, (k, v)) in remaining.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(k);
        out.push('=');
        out.push_str(v);
    }
    out.push(']');
    out
}

fn is_waterloggable_vanilla_path(path: &str) -> bool {
    path.ends_with("_slab")
        || path.ends_with("_stairs")
        || path.ends_with("_fence")
        || path.ends_with("_wall")
        || path.ends_with("_trapdoor")
        || path.ends_with("_sign")
        || path.ends_with("_hanging_sign")
        || path.ends_with("_rail")
        || path == "rail"
        || path.ends_with("_candle")
        || path == "candle"
        || path.ends_with("_coral")
        || path.ends_with("_coral_fan")
        || path.ends_with("_coral_wall_fan")
        || path.ends_with("_amethyst_bud")
        || path == "amethyst_cluster"
        || path.ends_with("_pane")
        || path.ends_with("_grate")
        || path.ends_with("_chest")
        || matches!(
            path,
            "chest"
                | "lantern"
                | "soul_lantern"
                | "iron_bars"
                | "ladder"
                | "scaffolding"
                | "conduit"
                | "campfire"
                | "soul_campfire"
                | "mangrove_roots"
                | "pointed_dripstone"
                | "big_dripleaf"
                | "big_dripleaf_stem"
                | "small_dripleaf"
                | "glow_lichen"
                | "sculk_vein"
                | "sculk_sensor"
                | "calibrated_sculk_sensor"
                | "sculk_shrieker"
                | "bell"
                | "decorated_pot"
                | "heavy_core"
                | "chain"
                | "iron_chain"
                | "lightning_rod"
                | "sea_pickle"
        )
}

fn seed_waterlogged_variants(block_id: &str, keys: &mut BTreeSet<String>) {
    let path = block_id.split_once(':').map_or(block_id, |(_, p)| p);
    if !is_waterloggable_vanilla_path(path) {
        return;
    }
    if path.ends_with("_slab") {
        keys.insert(format!("{block_id}[type=bottom]"));
        keys.insert(format!("{block_id}[type=top]"));
        keys.insert(format!("{block_id}[type=double]"));
        keys.insert(format!("{block_id}[type=bottom,waterlogged=true]"));
        keys.insert(format!("{block_id}[type=top,waterlogged=true]"));
    } else {
        keys.insert(format!("{block_id}[waterlogged=true]"));
    }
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
    for (idx, selector) in variants.keys().enumerate() {
        if idx >= limit && !selector.contains("waterlogged=true") {
            continue;
        }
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
    report: &mut AtlasBuildReport,
) {
    for c in &resolved.cuboids {
        for face in c.faces.iter().flatten() {
            let slot = ensure_texture_slot(source, &face.tex_id, tex_to_slot, tiles, report);
            if face.quarter_turn && slot.rotated_idx.is_none() {
                let rotated = image::imageops::rotate90(&tiles[slot.slot_idx]);
                let key = normalize_namespaced_id(&face.tex_id);
                tex_to_slot.get_mut(&key).unwrap().rotated_idx = Some(tiles.len());
                tiles.push(rotated);
            }
        }
    }
    for triangle in &resolved.triangles {
        ensure_texture_slot(source, &triangle.material, tex_to_slot, tiles, report);
    }
    if let Some(top) = &resolved.top_texture {
        ensure_texture_slot(source, top, tex_to_slot, tiles, report);
    }
    if let Some(prim) = &resolved.primary_texture {
        ensure_texture_slot(source, prim, tex_to_slot, tiles, report);
    }
}

fn ensure_texture_slot(
    source: &LayeredAssetSource,
    tex_id: &str,
    tex_to_slot: &mut HashMap<String, TextureSlot>,
    tiles: &mut Vec<RgbaImage>,
    report: &mut AtlasBuildReport,
) -> TextureSlot {
    let norm = normalize_namespaced_id(tex_id);
    if let Some(&slot) = tex_to_slot.get(&norm) {
        return slot;
    }

    let img = load_or_synthesize_tile(source, &norm, &mut report.missing_textures);
    let avg_rgba = linear_srgb_average(&img);
    let pass = classify_image_pass(&img);
    let tile16 = if img.dimensions() == (TILE_SIZE, TILE_SIZE) {
        img
    } else {
        image::imageops::resize(
            &img,
            TILE_SIZE,
            TILE_SIZE,
            image::imageops::FilterType::Triangle,
        )
    };

    let slot_idx = tiles.len();
    tiles.push(tile16);
    let slot = TextureSlot {
        slot_idx,
        rotated_idx: None,
        avg_rgba,
        pass,
    };
    tex_to_slot.insert(norm, slot);
    slot
}

fn load_or_synthesize_tile(
    source: &LayeredAssetSource,
    norm_tex_id: &str,
    missing: &mut Vec<String>,
) -> RgbaImage {
    if let Some(tile) = crate::model::chest::tile(source, norm_tex_id) {
        return tile;
    }
    let tex_path = resolve_asset_path("textures", norm_tex_id, "png");
    let meta = source.read_json(&format!("{tex_path}.mcmeta"));
    let animated = meta.as_ref().is_some_and(|m| m.get("animation").is_some());
    let mut img = source
        .read_bytes(&tex_path)
        .and_then(|bytes| match image::load_from_memory(bytes.as_ref()) {
            Ok(dyn_img) => Some(crop_animated_strip(dyn_img.to_rgba8(), animated)),
            Err(err) => {
                tracing::warn!("invalid PNG at {tex_path}: {err}; using fallback color");
                None
            }
        })
        .unwrap_or_else(|| {
            missing.push(norm_tex_id.to_string());
            tracing::warn!("missing texture {norm_tex_id}; using fallback color");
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
        submerged: false,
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
        textures: Vec::new(),
        triangles: Vec::new(),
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

            let index = if rf.quarter_turn {
                slot.rotated_idx.expect("quarter-turn texture registered")
            } else {
                slot.slot_idx
            };
            let (tu0, tv0, tu1, tv1) = slot_uv_bounds(index, grid);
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

    let mut side_rgba = resolved
        .cuboids
        .iter()
        .flat_map(|c| {
            [FACE_NORTH, FACE_SOUTH, FACE_EAST, FACE_WEST]
                .into_iter()
                .filter_map(|idx| c.faces[idx].as_ref())
        })
        .find_map(|f| {
            let norm_tex = normalize_namespaced_id(&f.tex_id);
            tex_to_slot.get(&norm_tex).map(|s| s.avg_rgba)
        })
        .unwrap_or(rgba);
    if is_water_fluid {
        side_rgba[3] = side_rgba[3].min(178);
    }

    let is_water = is_water_fluid || is_submerged_plant_id(base_id) || tint == TintKind::Water;
    let submerged = is_water_fluid
        || is_submerged_plant_id(base_id)
        || match props.get("waterlogged").map(String::as_str) {
            Some("true") => true,
            Some("false") => false,
            _ => manifest_entry.is_some_and(|m| m.waterlogged),
        };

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

    let mut textures: Vec<String> = Vec::new();
    let mut tex_index: HashMap<String, u16> = HashMap::new();
    let mut triangles = Vec::with_capacity(resolved.triangles.len());
    for t in &resolved.triangles {
        let norm_tex = normalize_namespaced_id(&t.material);
        let Some(slot) = tex_to_slot.get(&norm_tex) else {
            continue;
        };
        let face_pass = slot.pass;
        pass = merge_render_pass(pass, face_pass);
        let tex_id = match tex_index.entry(norm_tex.clone()) {
            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let id = u16::try_from(textures.len()).expect("model texture limit");
                textures.push(norm_tex.clone());
                e.insert(id);
                id
            }
        };
        let (tu0, tv0, tu1, tv1) = slot_uv_bounds(slot.slot_idx, grid);
        let tw = tu1 - tu0;
        let th = tv1 - tv0;
        let [a, b, c] = t.pos;
        let n = [
            (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
            (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
            (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]),
        ];
        let (normal_axis, normal_positive) = [(1u8, n[0]), (2, n[1]), (3, n[2])]
            .into_iter()
            .max_by(|x, y| x.1.abs().total_cmp(&y.1.abs()))
            .map_or((0, true), |(axis, v)| (axis, v >= 0.0));
        triangles.push(ModelTriangle {
            pos: [a, b, c],
            uv: t
                .uv
                .map(|[u, v]| [tu0 + (u / 16.0) * tw, tv0 + (v / 16.0) * th]),
            tex_id,
            tint: is_water_fluid,
            cull_face: triangle_cull_face(normal_axis, normal_positive, &[a, b, c]),
            normal_axis,
            normal_positive,
        });
    }
    let model_def = BlockModelDef {
        id,
        pass,
        is_full_cube,
        opaque: is_opaque,
        submerged,
        light_emission,
        tint,
        cuboids,
        textures,
        triangles,
    };

    let color_info = BlockColorInfo {
        rgba,
        side_rgba,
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

fn pack_tile_into_atlas(atlas: &mut RgbaImage, tile: &RgbaImage, tx: u32, ty: u32) {
    let cell_x = tx * CELL_SIZE;
    let cell_y = ty * CELL_SIZE;
    let edge_max = GUTTER + TILE_SIZE - 1;
    for y in 0..CELL_SIZE {
        let sy = y.clamp(GUTTER, edge_max) - GUTTER;
        for x in 0..CELL_SIZE {
            let sx = x.clamp(GUTTER, edge_max) - GUTTER;
            atlas.put_pixel(cell_x + x, cell_y + y, *tile.get_pixel(sx, sy));
        }
    }
}

fn slot_uv_bounds(slot_idx: usize, grid: AtlasGrid) -> (f32, f32, f32, f32) {
    let tx = (slot_idx as u32) % grid.cols;
    let ty = (slot_idx as u32) / grid.cols;
    let x0 = tx * CELL_SIZE + GUTTER;
    let y0 = ty * CELL_SIZE + GUTTER;
    let u0 = x0 as f32 / grid.width as f32;
    let v0 = y0 as f32 / grid.height as f32;
    let u1 = (x0 + TILE_SIZE) as f32 / grid.width as f32;
    let v1 = (y0 + TILE_SIZE) as f32 / grid.height as f32;
    (u0, v0, u1, v1)
}

fn triangle_cull_face(axis: u8, positive: bool, pos: &[[f32; 3]; 3]) -> u8 {
    let face = match (axis, positive) {
        (1, true) => 5,
        (1, false) => 4,
        (2, true) => 1,
        (2, false) => 0,
        (3, true) => 3,
        (3, false) => 2,
        _ => return 255,
    };
    let (axis_idx, boundary) = match face {
        0 | 1 => (1, if positive { 1.0 } else { 0.0 }),
        2 | 3 => (2, if positive { 1.0 } else { 0.0 }),
        _ => (0, if positive { 1.0 } else { 0.0 }),
    };
    pos.iter()
        .all(|p| (p[axis_idx] - boundary).abs() < 1e-4)
        .then_some(face)
        .map_or(255, |face| face as u8)
}

fn tint_tag_rgb(tint: TintKind) -> (u8, u32) {
    match tint {
        TintKind::None => (0, 0),
        TintKind::Grass => (1, 0),
        TintKind::Foliage => (2, 0),
        TintKind::DryFoliage => (3, 0),
        TintKind::Water => (4, 0),
        TintKind::Constant(c) => (5, c),
    }
}

fn placeholder_namespace_breakdown(keys: &[String]) -> Vec<(String, usize)> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for key in keys {
        let (base, _) = parse_canonical_key(key);
        let ns = base.split_once(':').map_or("minecraft", |(ns, _)| ns);
        *counts.entry(ns).or_default() += 1;
    }
    let mut out: Vec<(String, usize)> = counts
        .into_iter()
        .map(|(ns, count)| (ns.to_string(), count))
        .collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

fn placeholder_reason_breakdown(
    source: &LayeredAssetSource,
    keys: &[String],
) -> BTreeMap<String, usize> {
    let mut reasons = BTreeMap::new();
    for key in keys {
        let (base, _) = parse_canonical_key(key);
        let reason = if source
            .read_json(&resolve_asset_path("blockstates", base, "json"))
            .is_none()
        {
            "missing_blockstate_json"
        } else {
            "unresolved_variant_or_geometry"
        };
        *reasons.entry(reason.to_string()).or_insert(0) += 1;
    }
    reasons
}

fn quantize_dedup(v: f32) -> i32 {
    (v * 4096.0).round() as i32
}

/// Mirrors `AtlasModelsBin::encode`'s per-model layout with a disposable id.
fn encode_model_def_for_dedup(m: &BlockModelDef) -> Vec<u8> {
    encode_model_def_for_dedup_with_submerged(m, m.submerged, None)
}

fn face_atlas_tile(face: &FaceUv, grid: AtlasGrid) -> (u32, u32) {
    // Crop UVs stay within the center 16px of a 32px cell; rounding the tile center recovers the slot.
    let center = (GUTTER + TILE_SIZE / 2) as f32;
    let tx = ((face.u0 * grid.width as f32 - center) / CELL_SIZE as f32).round();
    let ty = ((face.v0 * grid.height as f32 - center) / CELL_SIZE as f32).round();
    (tx.max(0.0) as u32, ty.max(0.0) as u32)
}

fn face_crop_size(face: &FaceUv, grid: AtlasGrid) -> (i32, i32) {
    let slot_w = TILE_SIZE as f32 / grid.width as f32;
    let slot_h = TILE_SIZE as f32 / grid.height as f32;
    let w = ((face.u1 - face.u0) / slot_w * 16.0).round() as i32;
    let h = ((face.v1 - face.v0) / slot_h * 16.0).round() as i32;
    (w.abs(), h.abs())
}

fn single_texture_tile(m: &BlockModelDef, grid: AtlasGrid) -> Option<(u32, u32)> {
    let mut tile = None;
    for face in m.cuboids.iter().flat_map(|c| c.faces.iter().flatten()) {
        let current = face_atlas_tile(face, grid);
        match tile {
            None => tile = Some(current),
            Some(prev) if prev != current => return None,
            _ => {}
        }
    }
    tile
}

fn encode_model_def_for_dedup_with_submerged(
    m: &BlockModelDef,
    submerged: bool,
    grid: Option<AtlasGrid>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + m.cuboids.len() * 64);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.push(m.pass as u8);
    let flags = (m.is_full_cube as u8) | ((m.opaque as u8) << 1) | ((submerged as u8) << 2);
    out.push(flags);
    out.push(m.light_emission);
    let (tint_tag, tint_rgb) = tint_tag_rgb(m.tint);
    out.push(tint_tag);
    out.extend_from_slice(&tint_rgb.to_le_bytes()[..3]);
    // Canonicalize cuboid order and dormant rotation fields so equivalent geometry dedups.
    // Single-texture cuboid models also ignore per-face UV crop orientation; rotations of
    // the same texture otherwise produce model-table duplicates for every facing.
    let single_tile = grid.and_then(|g| single_texture_tile(m, g));
    let mut cuboids: Vec<Vec<u8>> = Vec::with_capacity(m.cuboids.len());
    for c in &m.cuboids {
        let mut encoded = Vec::with_capacity(64);
        for f in c.from {
            encoded.extend_from_slice(&quantize_dedup(f).to_le_bytes());
        }
        for f in c.to {
            encoded.extend_from_slice(&quantize_dedup(f).to_le_bytes());
        }
        if c.rot_axis == 0 || c.rot_angle.abs() < 1e-5 {
            encoded.push(0);
            encoded.extend_from_slice(&0i32.to_le_bytes());
            for _ in 0..3 {
                encoded.extend_from_slice(&quantize_dedup(0.5).to_le_bytes());
            }
        } else {
            encoded.push(c.rot_axis);
            encoded.extend_from_slice(&quantize_dedup(c.rot_angle).to_le_bytes());
            for f in c.rot_origin {
                encoded.extend_from_slice(&quantize_dedup(f).to_le_bytes());
            }
        }
        let mut mask = 0u8;
        for (i, face) in c.faces.iter().enumerate() {
            if face.is_some() {
                mask |= 1 << i;
            }
        }
        encoded.push(mask);
        for (face_idx, face) in c
            .faces
            .iter()
            .enumerate()
            .filter_map(|(i, f)| f.as_ref().map(|f| (i, f)))
        {
            if let Some((tx, ty)) = single_tile {
                let (crop_w, crop_h) = face_crop_size(face, grid.unwrap());
                encoded.extend_from_slice(&tx.to_le_bytes());
                encoded.extend_from_slice(&ty.to_le_bytes());
                encoded.extend_from_slice(&crop_w.to_le_bytes());
                encoded.extend_from_slice(&crop_h.to_le_bytes());
            } else {
                encoded.extend_from_slice(&quantize_dedup(face.u0).to_le_bytes());
                encoded.extend_from_slice(&quantize_dedup(face.v0).to_le_bytes());
                encoded.extend_from_slice(&quantize_dedup(face.u1).to_le_bytes());
                encoded.extend_from_slice(&quantize_dedup(face.v1).to_le_bytes());
            }
            // With no model tint, per-face tint flags all resolve to white.
            encoded.push((face.tint && m.tint != TintKind::None) as u8);
            // Cull face only affects faces on the block's outer boundary.
            let flush = match face_idx {
                0 => c.from[1] <= 1e-4,
                1 => c.to[1] >= 1.0 - 1e-4,
                2 => c.from[2] <= 1e-4,
                3 => c.to[2] >= 1.0 - 1e-4,
                4 => c.from[0] <= 1e-4,
                _ => c.to[0] >= 1.0 - 1e-4,
            };
            encoded.push(if flush { face.cull_face } else { 255 });
        }
        cuboids.push(encoded);
    }
    cuboids.sort();
    let cub_len = u16::try_from(cuboids.len()).unwrap_or(u16::MAX);
    out.extend_from_slice(&cub_len.to_le_bytes());
    for cuboid in &cuboids {
        out.extend_from_slice(cuboid);
    }
    // Textures are indexed by `triangle.tex_id`; sort them into a canonical order and remap.
    let mut tex_order: Vec<usize> = (0..m.textures.len()).collect();
    tex_order.sort_by(|&a, &b| m.textures[a].cmp(&m.textures[b]));
    let mut tex_remap = vec![0u16; m.textures.len()];
    for (new_idx, &old_idx) in tex_order.iter().enumerate() {
        if let Some(slot) = tex_remap.get_mut(old_idx) {
            *slot = new_idx as u16;
        }
    }
    let tex_len = u16::try_from(m.textures.len()).unwrap_or(u16::MAX);
    out.extend_from_slice(&tex_len.to_le_bytes());
    for &idx in &tex_order {
        let texture = &m.textures[idx];
        let bytes = texture.as_bytes();
        let len = u16::try_from(bytes.len()).unwrap_or(u16::MAX);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(bytes);
    }
    let mut triangles: Vec<Vec<u8>> = Vec::with_capacity(m.triangles.len());
    for triangle in &m.triangles {
        let mut encoded = Vec::with_capacity(64);
        for p in triangle.pos {
            for value in p {
                encoded.extend_from_slice(&quantize_dedup(value).to_le_bytes());
            }
        }
        for uv in triangle.uv {
            for value in uv {
                encoded.extend_from_slice(&quantize_dedup(value).to_le_bytes());
            }
        }
        let tex_id = tex_remap
            .get(usize::from(triangle.tex_id))
            .copied()
            .unwrap_or(triangle.tex_id);
        encoded.extend_from_slice(&tex_id.to_le_bytes());
        encoded.push(triangle.tint as u8);
        encoded.push(triangle.cull_face);
        encoded.push(triangle.normal_axis);
        encoded.push(triangle.normal_positive as u8);
        triangles.push(encoded);
    }
    triangles.sort();
    let tri_len = u32::try_from(triangles.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&tri_len.to_le_bytes());
    for triangle in &triangles {
        out.extend_from_slice(triangle);
    }
    out
}

fn model_dedup_key(
    def: &BlockModelDef,
    color: &BlockColorInfo,
    grid: Option<AtlasGrid>,
) -> Vec<u8> {
    model_dedup_key_with(def, color, true, grid)
}

fn model_dedup_key_with(
    def: &BlockModelDef,
    color: &BlockColorInfo,
    include_submerged: bool,
    grid: Option<AtlasGrid>,
) -> Vec<u8> {
    let submerged = if include_submerged {
        def.submerged
    } else {
        false
    };
    let mut key = encode_model_def_for_dedup_with_submerged(def, submerged, grid);
    key.extend_from_slice(&color.rgba);
    key.extend_from_slice(&color.side_rgba);
    let (tint_tag, tint_rgb) = tint_tag_rgb(color.tint);
    key.push(tint_tag);
    key.extend_from_slice(&tint_rgb.to_le_bytes()[..3]);
    let flags = (color.is_air as u8)
        | ((color.is_water as u8) << 1)
        | ((color.is_opaque as u8) << 2)
        | ((color.is_translucent as u8) << 3)
        | ((color.is_foliage as u8) << 4);
    key.push(flags);
    key.push(color.light_emission);
    key
}

fn make_placeholder_lut(slot: TextureSlot) -> BlockColorInfo {
    BlockColorInfo {
        rgba: slot.avg_rgba,
        side_rgba: slot.avg_rgba,
        tint: TintKind::None,
        is_air: false,
        is_water: false,
        is_opaque: true,
        is_translucent: false,
        is_foliage: false,
        light_emission: 0,
    }
}

fn make_placeholder_model_def(id: u16, slot: TextureSlot, grid: AtlasGrid) -> BlockModelDef {
    let (u0, v0, u1, v1) = slot_uv_bounds(slot.slot_idx, grid);
    let face = |_idx: usize| {
        Some(FaceUv {
            u0,
            v0,
            u1,
            v1,
            tint: false,
            cull_face: 255,
        })
    };
    BlockModelDef {
        id,
        pass: RenderPass::Opaque,
        is_full_cube: false,
        opaque: true,
        submerged: false,
        light_emission: 0,
        tint: TintKind::None,
        cuboids: vec![ModelCuboid {
            from: [2.0 / 16.0, 0.0, 2.0 / 16.0],
            to: [14.0 / 16.0, 1.0, 14.0 / 16.0],
            faces: std::array::from_fn(face),
            rot_axis: 0,
            rot_angle: 0.0,
            rot_origin: [0.5, 0.5, 0.5],
        }],
        textures: Vec::new(),
        triangles: Vec::new(),
    }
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
        "lava"
        | "glowstone"
        | "sea_lantern"
        | "shroomlight"
        | "lantern"
        | "jack_o_lantern"
        | "beacon"
        | "conduit"
        | "ochre_froglight"
        | "verdant_froglight"
        | "pearlescent_froglight"
        | "fire" => 15,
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
    fn face_rotation_samples_asymmetric_crops_without_changing_the_lut() {
        let tile = RgbaImage::from_fn(16, 16, |x, y| Rgba([x as u8, y as u8, 0, 255]));
        let source = LayeredAssetSource::from_overlay_map(
            HashMap::from([
                (
                    "assets/demo/textures/block/grid.png".into(),
                    encode_rgba_png(&tile),
                ),
                (
                    "assets/demo/models/block/grid.json".into(),
                    br##"{
                        "textures":{"all":"demo:block/grid"},
                        "elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{
                            "down":{"texture":"#all","uv":[2,3,14,11]},
                            "up":{"texture":"#all","uv":[2,3,14,11],"rotation":90},
                            "north":{"texture":"#all","uv":[2,3,14,11],"rotation":180},
                            "south":{"texture":"#all","uv":[2,3,14,11],"rotation":270},
                            "west":{"texture":"#all","uv":[14,3,2,11],"rotation":90},
                            "east":{"texture":"#all","uv":[9,9,15,15],"rotation":90}
                        }}]
                    }"##
                    .to_vec(),
                ),
            ]),
            None,
        );
        let resolved = resolve_block_model(&source, "demo:grid", None).unwrap();
        let mut slots = HashMap::new();
        let mut tiles = Vec::new();
        register_model_textures(
            &source,
            &resolved,
            &mut slots,
            &mut tiles,
            &mut AtlasBuildReport::default(),
        );
        assert_eq!(tiles.len(), 2); // All odd quarter turns share one rotated texture.
        let grid = AtlasGrid {
            cols: 2,
            width: 2 * CELL_SIZE,
            height: CELL_SIZE,
        };
        let (model, lut) = build_model_and_lut(2, "demo:grid", &resolved, None, &slots, grid);
        assert_eq!(lut.rgba, linear_srgb_average(&tile));
        assert_eq!(model.pass, RenderPass::Opaque);
        let mut atlas = RgbaImage::new(grid.width, grid.height);
        for (index, tile) in tiles.iter().enumerate() {
            pack_tile_into_atlas(&mut atlas, tile, index as u32, 0);
        }
        let sample = |index: usize, u: f32, v: f32| {
            let f = model.cuboids[0].faces[index].unwrap();
            let x = (f.u0 + u * (f.u1 - f.u0)) * grid.width as f32;
            let y = (f.v0 + v * (f.v1 - f.v0)) * grid.height as f32;
            let [r, g, _, _] = atlas.get_pixel(x as u32, y as u32).0;
            [r, g]
        };
        for (face, first, last) in [
            (0, [2, 3], [13, 10]),
            (FACE_UP, [2, 10], [13, 3]),
            (FACE_NORTH, [13, 10], [2, 3]),
            (FACE_SOUTH, [13, 3], [2, 10]),
            (FACE_WEST, [13, 10], [2, 3]),
            (FACE_EAST, [9, 14], [14, 9]),
        ] {
            assert_eq!(sample(face, 0.01, 0.01), first);
            assert_eq!(sample(face, 0.99, 0.99), last);
        }
        assert_eq!(sample(FACE_UP, 0.01, 0.99), [13, 10]);
        assert_eq!(sample(FACE_WEST, 0.01, 0.99), [2, 10]);
    }

    #[test]
    fn chest_skin_faces_are_cropped_before_atlas_resizing() {
        let skin = RgbaImage::from_fn(64, 64, |x, y| Rgba([x as u8, y as u8, 0, 255]));
        let source = LayeredAssetSource::from_overlay_map(
            HashMap::from([(
                "assets/minecraft/textures/entity/chest/normal.png".into(),
                encode_rgba_png(&skin),
            )]),
            None,
        );
        let front = load_or_synthesize_tile(
            &source,
            "hoshisora:chest/normal/base_front",
            &mut Vec::new(),
        );
        assert_eq!(front.dimensions(), (16, 16));
        assert_eq!(front.get_pixel(0, 0).0, [55, 41, 0, 255]);
        assert_eq!(front.get_pixel(15, 15).0, [42, 33, 0, 255]);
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
            zw.start_file("assets/demo/textures/block/stove_top.png.mcmeta", opts)
                .unwrap();
            zw.write_all(br#"{"animation":{"frametime":2}}"#).unwrap();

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
            zw.write_all(br#"{"multipart":[{"apply":{"model":"demo:block/stove_on"}}]}"#)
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
                light_emission: 13,
                ..Default::default()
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
                model_id: Some("demo:block/custom_water".into()),
                tint: TintKind::Water,
                waterlogged: true,
                ..Default::default()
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

        for tex in [
            "dirt",
            "grass_block_top",
            "grass_block_side",
            "ice",
            "frosted_ice_0",
        ] {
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
        let grass_model = registry
            .models()
            .models
            .iter()
            .find(|m| m.id == grass_id)
            .unwrap();
        assert_eq!(grass_model.pass, RenderPass::Opaque);
        assert!(grass_model.is_full_cube);
        assert!(grass_model.opaque);
        assert!(registry.lut_by_id(grass_id).is_opaque);

        for translucent_key in ["minecraft:ice", "minecraft:frosted_ice", "minecraft:glass"] {
            let id = registry.lookup_id(translucent_key);
            let m = registry
                .models()
                .models
                .iter()
                .find(|m| m.id == id)
                .unwrap();
            assert_eq!(m.pass, RenderPass::Translucent, "{translucent_key}");
            assert!(!m.opaque, "{translucent_key}");
            let lut = registry.lut_by_id(id);
            assert!(!lut.is_opaque, "{translucent_key}");
            assert!(lut.is_translucent, "{translucent_key}");
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn kelp_and_seagrass_are_submerged_water_and_untinted() {
        let builtin_reg = AssetRegistry::build(None, None, None).unwrap();
        let decoded_builtin = AtlasModelsBin::decode(builtin_reg.models_bin()).unwrap();
        for key in [
            "minecraft:kelp",
            "minecraft:kelp_plant",
            "minecraft:seagrass",
            "minecraft:tall_seagrass",
        ] {
            let id = builtin_reg.lookup_id(key);
            assert_ne!(id, AIR_MODEL_ID, "{key}");
            assert_ne!(id, builtin_reg.fallback_model_id, "{key}");
            let lut = builtin_reg.lut_by_id(id);
            assert!(lut.is_water, "{key} should set is_water=true");
            let model = decoded_builtin.models.iter().find(|m| m.id == id).unwrap();
            assert!(model.submerged, "{key} should set submerged=true");
            assert!(!model.cuboids.is_empty(), "{key}");
            for c in &model.cuboids {
                for f in c.faces.iter().flatten() {
                    assert!(!f.tint, "{key} face should stay untinted");
                }
            }
        }

        let tmp_dir = std::env::temp_dir().join(format!(
            "hoshisora_atlas_kelp_seagrass_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(tmp_dir.join("assets/minecraft/blockstates")).unwrap();
        std::fs::create_dir_all(tmp_dir.join("assets/minecraft/models/block")).unwrap();
        std::fs::create_dir_all(tmp_dir.join("assets/minecraft/textures/block")).unwrap();

        let mut plant_img = RgbaImage::from_pixel(16, 16, Rgba([0, 0, 0, 0]));
        plant_img.put_pixel(4, 4, Rgba([40, 140, 45, 255]));
        let plant_png = encode_rgba_png(&plant_img);
        for tex in ["kelp", "kelp_plant", "seagrass", "tall_seagrass_top"] {
            std::fs::write(
                tmp_dir.join(format!("assets/minecraft/textures/block/{tex}.png")),
                &plant_png,
            )
            .unwrap();
        }
        for (bs, model_body) in [
            (
                "kelp",
                r#"{"parent":"minecraft:block/cross","textures":{"cross":"minecraft:block/kelp"}}"#,
            ),
            (
                "kelp_plant",
                r#"{"parent":"minecraft:block/cross","textures":{"cross":"minecraft:block/kelp_plant"}}"#,
            ),
            (
                "seagrass",
                r##"{"textures":{"t":"minecraft:block/seagrass"},"elements":[{"from":[0,0,4],"to":[16,16,4],"faces":{"north":{"texture":"#t"},"south":{"texture":"#t"}}}]}"##,
            ),
            (
                "tall_seagrass",
                r##"{"textures":{"t":"minecraft:block/tall_seagrass_top"},"elements":[{"from":[0,0,4],"to":[16,16,4],"faces":{"north":{"texture":"#t"},"south":{"texture":"#t"}}}]}"##,
            ),
        ] {
            std::fs::write(
                tmp_dir.join(format!("assets/minecraft/blockstates/{bs}.json")),
                format!(r#"{{"variants":{{"":{{"model":"minecraft:block/{bs}"}}}}}}"#),
            )
            .unwrap();
            std::fs::write(
                tmp_dir.join(format!("assets/minecraft/models/block/{bs}.json")),
                model_body,
            )
            .unwrap();
        }

        let reg = AssetRegistry::build(Some(&tmp_dir), None, None).unwrap();
        let decoded = AtlasModelsBin::decode(reg.models_bin()).unwrap();
        for key in [
            "minecraft:kelp",
            "minecraft:kelp_plant",
            "minecraft:seagrass",
            "minecraft:tall_seagrass",
        ] {
            let id = reg.lookup_id(key);
            let lut = reg.lut_by_id(id);
            assert!(lut.is_water, "{key}");
            let model = decoded.models.iter().find(|m| m.id == id).unwrap();
            assert!(model.submerged, "{key}");
            assert_eq!(model.pass, RenderPass::Cutout, "{key}");
            for c in &model.cuboids {
                for f in c.faces.iter().flatten() {
                    assert!(!f.tint, "{key} face should stay untinted");
                }
            }
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn lookup_id_preserves_axis_on_extra_prop() {
        let tmp = std::env::temp_dir().join(format!(
            "hoshisora_lookup_axis_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let pack = tmp.join("pack.zip");
        let file = std::fs::File::create(&pack).unwrap();
        let mut zw = zip::ZipWriter::new(file);
        let opts = SimpleFileOptions::default();
        for (axis, rgb) in [("x", [200, 40, 10, 255]), ("y", [20, 180, 60, 255])] {
            let png = encode_rgba_png(&RgbaImage::from_pixel(16, 16, Rgba(rgb)));
            zw.start_file(format!("assets/demo/textures/block/log_{axis}.png"), opts)
                .unwrap();
            zw.write_all(&png).unwrap();
            zw.start_file(format!("assets/demo/models/block/log_{axis}.json"), opts)
                .unwrap();
            zw.write_all(
                format!(
                    r#"{{"elements":[{{"from":[0,0,0],"to":[16,16,16],"faces":{{"up":{{"texture":"demo:block/log_{axis}"}}}}}}]}}"#
                )
                .as_bytes(),
            )
            .unwrap();
        }
        zw.start_file("assets/demo/blockstates/log.json", opts)
            .unwrap();
        zw.write_all(
            br#"{"variants":{"axis=x":{"model":"demo:block/log_x"},"axis=y":{"model":"demo:block/log_y"}}}"#,
        )
        .unwrap();
        zw.finish().unwrap();
        let registry = AssetRegistry::build(None, Some(&pack), None).unwrap();
        let x_id = registry.lookup_id("demo:log[axis=x]");
        let y_id = registry.lookup_id("demo:log[axis=y]");
        assert_ne!(x_id, y_id);
        assert_ne!(x_id, registry.fallback_model_id);
        assert_ne!(y_id, registry.fallback_model_id);
        assert_eq!(registry.lookup_id("demo:log[axis=y,unused=1]"), y_id);
        assert_eq!(registry.lookup_id("demo:log[axis=x,unused=1]"), x_id);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn lookup_id_resolves_stripped_shaft_axis_variants() {
        let tmp = std::env::temp_dir().join(format!(
            "hoshisora_lookup_shaft_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let pack = tmp.join("pack.zip");
        let file = std::fs::File::create(&pack).unwrap();
        let mut zw = zip::ZipWriter::new(file);
        let opts = SimpleFileOptions::default();
        zw.start_file("assets/create/models/block/shaft.json", opts)
            .unwrap();
        zw.write_all(
            br#"{"elements":[{"from":[6,0,6],"to":[10,16,10],"faces":{"up":{"texture":"create:block/axis_top"},"north":{"texture":"create:block/axis"}}}]}"#,
        )
        .unwrap();
        zw.start_file("assets/create/blockstates/shaft.json", opts)
            .unwrap();
        zw.write_all(
            br#"{"variants":{
                "axis=x,waterlogged=false":{"model":"create:block/shaft","x":90,"y":90},
                "axis=x,waterlogged=true":{"model":"create:block/shaft","x":90,"y":90},
                "axis=y,waterlogged=false":{"model":"create:block/shaft"},
                "axis=y,waterlogged=true":{"model":"create:block/shaft"},
                "axis=z,waterlogged=false":{"model":"create:block/shaft","x":90,"y":180},
                "axis=z,waterlogged=true":{"model":"create:block/shaft","x":90,"y":180}
            }}"#,
        )
        .unwrap();
        zw.finish().unwrap();
        let registry = AssetRegistry::build(None, Some(&pack), None).unwrap();
        let x_id = registry.lookup_id("create:shaft[axis=x,waterlogged=false]");
        let y_id = registry.lookup_id("create:shaft[axis=y,waterlogged=false]");
        let z_id = registry.lookup_id("create:shaft[axis=z,waterlogged=false]");
        assert_ne!(x_id, registry.fallback_model_id);
        assert_ne!(y_id, x_id);
        assert_ne!(z_id, y_id);
        assert_eq!(registry.lookup_id("create:shaft[axis=y]"), y_id);
        assert_ne!(registry.lookup_id("create:shaft[axis=y]"), x_id);
        assert_eq!(registry.lookup_id("create:shaft[axis=z]"), z_id);
        assert_eq!(
            registry.lookup_id("create:shaft[axis=y,waterlogged=false]"),
            y_id
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn lookup_id_resolves_stripped_chute_shape_variants() {
        let tmp = std::env::temp_dir().join(format!(
            "hoshisora_lookup_chute_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let pack = tmp.join("pack.zip");
        let file = std::fs::File::create(&pack).unwrap();
        let mut zw = zip::ZipWriter::new(file);
        let opts = SimpleFileOptions::default();
        zw.start_file("assets/create/models/block/chute/block.json", opts)
            .unwrap();
        zw.write_all(
            br#"{"elements":[{"from":[1,8,1],"to":[15,16,15],"faces":{"up":{"texture":"create:block/chute"}}},{"from":[2,0,2],"to":[14,8,14],"faces":{"up":{"texture":"create:block/chute"}}}]}"#,
        )
        .unwrap();
        zw.start_file(
            "assets/create/models/block/chute/block_intersection.json",
            opts,
        )
        .unwrap();
        zw.write_all(
            br#"{"elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{"up":{"texture":"create:block/industrial_iron_block"}}}]}"#,
        )
        .unwrap();
        zw.start_file("assets/create/blockstates/chute.json", opts)
            .unwrap();
        zw.write_all(
            br#"{"variants":{
                "facing=down,shape=encased,waterlogged=false":{"model":"create:block/chute/block_intersection"},
                "facing=down,shape=encased,waterlogged=true":{"model":"create:block/chute/block_intersection"},
                "facing=down,shape=normal,waterlogged=false":{"model":"create:block/chute/block"},
                "facing=down,shape=normal,waterlogged=true":{"model":"create:block/chute/block"}
            }}"#,
        )
        .unwrap();
        zw.finish().unwrap();
        let registry = AssetRegistry::build(None, Some(&pack), None).unwrap();
        let encased_id =
            registry.lookup_id("create:chute[facing=down,shape=encased,waterlogged=false]");
        let normal_id =
            registry.lookup_id("create:chute[facing=down,shape=normal,waterlogged=false]");
        assert_ne!(encased_id, registry.fallback_model_id);
        assert_ne!(normal_id, encased_id);
        let lookup = registry.lookup_id("create:chute[facing=down,shape=normal]");
        assert_eq!(lookup, normal_id);
        assert_ne!(lookup, encased_id);
        let bounds = |id: u16| {
            let model = registry
                .models()
                .models
                .iter()
                .find(|m| m.id == id)
                .unwrap();
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for c in &model.cuboids {
                for axis in 0..3 {
                    min[axis] = min[axis].min(c.from[axis]);
                    max[axis] = max[axis].max(c.to[axis]);
                }
            }
            [max[0] - min[0], max[1] - min[1], max[2] - min[2]]
        };
        let normal_size = bounds(normal_id);
        assert!((normal_size[0] - 0.875).abs() < 1e-4, "{normal_size:?}");
        assert!((normal_size[1] - 1.0).abs() < 1e-4, "{normal_size:?}");
        assert!((normal_size[2] - 0.875).abs() < 1e-4, "{normal_size:?}");
        let encased_size = bounds(encased_id);
        for axis in 0..3 {
            assert!((encased_size[axis] - 1.0).abs() < 1e-4, "{encased_size:?}");
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn dedup_key_quantizes_near_identical_geometry() {
        let face = FaceUv {
            u0: 1.0 / 4096.0,
            v0: 0.0,
            u1: 2.0,
            v1: 2.0,
            tint: false,
            cull_face: 255,
        };
        let base = BlockModelDef {
            id: 2,
            pass: RenderPass::Opaque,
            is_full_cube: false,
            opaque: true,
            submerged: false,
            light_emission: 0,
            tint: TintKind::None,
            cuboids: vec![ModelCuboid {
                from: [0.0, -0.0, 0.25 + 1.0 / 16384.0],
                to: [1.0, 1.0, 1.0],
                faces: [Some(face); 6],
                rot_axis: 0,
                rot_angle: 0.0,
                rot_origin: [0.5, 0.5, 0.5],
            }],
            textures: Vec::new(),
            triangles: Vec::new(),
        };
        let mut tweaked = base.clone();
        tweaked.cuboids[0].from[2] = 0.25;
        tweaked.id = 9;
        assert_eq!(
            encode_model_def_for_dedup(&base),
            encode_model_def_for_dedup(&tweaked)
        );
    }

    #[test]
    fn collect_candidate_keys_skips_waterlogged_seed_when_manifest_covers_block() {
        let tmp = std::env::temp_dir().join(format!(
            "hoshisora_seed_gate_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("assets/minecraft/blockstates")).unwrap();
        std::fs::write(
            tmp.join("assets/minecraft/blockstates/oak_trapdoor.json"),
            br#"{"variants":{"facing=north,half=bottom,open=false":{"model":"minecraft:block/oak_trapdoor_bottom"}}}"#,
        )
        .unwrap();
        let src = LayeredAssetSource::from_overlay_map(HashMap::new(), Some(&tmp));
        let mut manifest_blocks = BTreeMap::new();
        manifest_blocks.insert(
            "minecraft:oak_trapdoor[facing=north,half=bottom,open=false]".into(),
            BlockAppearanceEntry::default(),
        );
        let keys = collect_candidate_keys(&src, &manifest_blocks);
        assert!(
            keys.contains(&"minecraft:oak_trapdoor[facing=north,half=bottom,open=false]".into())
        );
        assert!(!keys.contains(&"minecraft:oak_trapdoor[waterlogged=true]".into()));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn waterlogged_slab_resolves_distinct_submerged_model() {
        let mut manifest_blocks = BTreeMap::new();
        manifest_blocks.insert(
            "demo:bench".into(),
            BlockAppearanceEntry {
                visual_kind: VisualKind::DisplayEntity,
                textures: BTreeMap::from([("all".into(), "minecraft:block/oak_planks".into())]),
                opaque: false,
                ..Default::default()
            },
        );
        let manifest = BlockAppearanceManifest {
            schema_version: 1,
            mc_version: "26.2".into(),
            generated_at: 1_796_130_000,
            blocks: manifest_blocks,
        };

        let mut registry = AssetRegistry::build(None, None, Some(&manifest)).unwrap();

        let dry_slab_id = registry.lookup_id("minecraft:oak_slab[type=bottom,waterlogged=false]");
        let wl_slab_id = registry.lookup_id("minecraft:oak_slab[type=bottom,waterlogged=true]");
        assert_ne!(dry_slab_id, AIR_MODEL_ID);
        assert_ne!(dry_slab_id, registry.fallback_model_id);
        assert_ne!(wl_slab_id, AIR_MODEL_ID);
        assert_ne!(wl_slab_id, registry.fallback_model_id);
        assert_ne!(wl_slab_id, dry_slab_id);

        let dry_top_id = registry.lookup_id("minecraft:oak_slab[type=top,waterlogged=false]");
        let wl_top_id = registry.lookup_id("minecraft:oak_slab[type=top,waterlogged=true]");
        assert_ne!(dry_top_id, dry_slab_id);
        assert_ne!(wl_top_id, dry_top_id);

        let decoded = AtlasModelsBin::decode(registry.models_bin()).unwrap();
        let dry_slab = decoded.models.iter().find(|m| m.id == dry_slab_id).unwrap();
        let wl_slab = decoded.models.iter().find(|m| m.id == wl_slab_id).unwrap();
        let dry_top = decoded.models.iter().find(|m| m.id == dry_top_id).unwrap();
        let wl_top = decoded.models.iter().find(|m| m.id == wl_top_id).unwrap();
        assert!(!dry_slab.submerged);
        assert!(wl_slab.submerged);
        assert!(!dry_top.submerged);
        assert!(wl_top.submerged);
        assert!((dry_top.cuboids[0].from[1] - 0.5).abs() < 1e-4);
        assert!((wl_top.cuboids[0].from[1] - 0.5).abs() < 1e-4);

        // Unseeded waterlogged key must NOT collapse onto dry base model in lookup_id,
        // and resolve_or_fallback registers a distinct submerged=true model.
        let dry_bench_id = registry.lookup_id("demo:bench");
        assert_ne!(
            registry.lookup_id("demo:bench[waterlogged=true]"),
            dry_bench_id
        );
        assert_eq!(
            registry.lookup_id("demo:bench[waterlogged=false]"),
            dry_bench_id
        );

        let wl_bench_id = registry.resolve_or_fallback("demo:bench[waterlogged=true]");
        assert_ne!(wl_bench_id, dry_bench_id);
        assert_ne!(wl_bench_id, registry.fallback_model_id);

        let spruce_dry_id =
            registry.resolve_or_fallback("minecraft:spruce_slab[type=bottom,waterlogged=false]");
        let spruce_wl_id =
            registry.resolve_or_fallback("minecraft:spruce_slab[type=bottom,waterlogged=true]");
        assert_ne!(spruce_wl_id, spruce_dry_id);

        let decoded_after = AtlasModelsBin::decode(registry.models_bin()).unwrap();
        assert!(
            !decoded_after
                .models
                .iter()
                .find(|m| m.id == dry_bench_id)
                .unwrap()
                .submerged
        );
        assert!(
            decoded_after
                .models
                .iter()
                .find(|m| m.id == wl_bench_id)
                .unwrap()
                .submerged
        );
        assert!(
            !decoded_after
                .models
                .iter()
                .find(|m| m.id == spruce_dry_id)
                .unwrap()
                .submerged
        );
        assert!(
            decoded_after
                .models
                .iter()
                .find(|m| m.id == spruce_wl_id)
                .unwrap()
                .submerged
        );

        // collect_blockstate_variant_keys keeps waterlogged=true variants beyond the cap
        let mut variants = serde_json::Map::new();
        for i in 0..20 {
            variants.insert(format!("prop={i:02},waterlogged=false"), Value::Null);
        }
        variants.insert("prop=99,waterlogged=true".into(), Value::Null);
        let bs = serde_json::json!({ "variants": variants });
        let mut out = BTreeSet::new();
        collect_blockstate_variant_keys("demo:cap_test", &bs, 4, &mut out);
        assert!(out.contains("demo:cap_test[prop=99,waterlogged=true]"));
    }

    #[test]
    fn grass_block_has_distinct_top_rgba_and_side_rgba() {
        let builtin_reg = AssetRegistry::build(None, None, None).unwrap();
        let builtin_grass = builtin_reg.lookup_lut("minecraft:grass_block");
        assert_eq!(builtin_grass.rgba, [165, 165, 165, 255]);
        assert_eq!(builtin_grass.side_rgba, [128, 122, 82, 255]);
        assert_ne!(builtin_grass.rgba, builtin_grass.side_rgba);

        let tmp_dir = std::env::temp_dir().join(format!(
            "hoshisora_atlas_side_rgba_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(tmp_dir.join("assets/minecraft/blockstates")).unwrap();
        std::fs::create_dir_all(tmp_dir.join("assets/minecraft/models/block")).unwrap();
        std::fs::create_dir_all(tmp_dir.join("assets/minecraft/textures/block")).unwrap();

        let top_png = encode_rgba_png(&RgbaImage::from_pixel(16, 16, Rgba([140, 200, 90, 255])));
        let side_png = encode_rgba_png(&RgbaImage::from_pixel(16, 16, Rgba([110, 75, 45, 255])));
        let dirt_png = encode_rgba_png(&RgbaImage::from_pixel(16, 16, Rgba([95, 65, 40, 255])));
        let mut overlay_img = RgbaImage::from_pixel(16, 16, Rgba([0, 0, 0, 0]));
        overlay_img.put_pixel(0, 0, Rgba([90, 180, 60, 255]));
        let overlay_png = encode_rgba_png(&overlay_img);

        std::fs::write(
            tmp_dir.join("assets/minecraft/textures/block/grass_block_top.png"),
            &top_png,
        )
        .unwrap();
        std::fs::write(
            tmp_dir.join("assets/minecraft/textures/block/grass_block_side.png"),
            &side_png,
        )
        .unwrap();
        std::fs::write(
            tmp_dir.join("assets/minecraft/textures/block/dirt.png"),
            &dirt_png,
        )
        .unwrap();
        std::fs::write(
            tmp_dir.join("assets/minecraft/textures/block/grass_block_side_overlay.png"),
            &overlay_png,
        )
        .unwrap();

        std::fs::write(
            tmp_dir.join("assets/minecraft/blockstates/grass_block.json"),
            br#"{"variants":{"":{"model":"minecraft:block/grass_block"}}}"#,
        )
        .unwrap();
        std::fs::write(
            tmp_dir.join("assets/minecraft/models/block/grass_block.json"),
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

        std::fs::write(
            tmp_dir.join("assets/minecraft/blockstates/top_only.json"),
            br#"{"variants":{"":{"model":"minecraft:block/top_only"}}}"#,
        )
        .unwrap();
        std::fs::write(
            tmp_dir.join("assets/minecraft/models/block/top_only.json"),
            br##"{"textures":{"top":"block/grass_block_top"},"elements":[{"from":[0,0,0],"to":[16,1,16],"faces":{"up":{"texture":"#top"}}}]}"##,
        )
        .unwrap();

        let reg = AssetRegistry::build(Some(&tmp_dir), None, None).unwrap();
        let grass_lut = reg.lookup_lut("minecraft:grass_block");
        assert_eq!(grass_lut.rgba, [140, 200, 90, 255]);
        assert_eq!(grass_lut.side_rgba, [110, 75, 45, 255]);

        let top_only_lut = reg.lookup_lut("minecraft:top_only");
        assert_eq!(top_only_lut.rgba, [140, 200, 90, 255]);
        assert_eq!(top_only_lut.side_rgba, top_only_lut.rgba);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn build_with_mods_resolves_mod_jar_block_and_survives_buffer_release() {
        let tmp_dir =
            std::env::temp_dir().join(format!("hoshisora_atlas_mods_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let mods_dir = tmp_dir.join("mods");
        std::fs::create_dir_all(&mods_dir).unwrap();

        let tex = encode_rgba_png(&RgbaImage::from_pixel(16, 16, Rgba([210, 140, 50, 255])));
        let jar_path = mods_dir.join("create-demo.jar");
        {
            let f = std::fs::File::create(&jar_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("assets/create/blockstates/brass_casing.json", opts)
                .unwrap();
            std::io::Write::write_all(
                &mut zw,
                br#"{"variants":{"":{"model":"create:block/brass_casing"}}}"#,
            )
            .unwrap();
            zw.start_file("assets/create/models/block/brass_casing.json", opts)
                .unwrap();
            std::io::Write::write_all(
                &mut zw,
                br#"{"parent":"minecraft:block/cube_all","textures":{"all":"create:block/brass_casing"}}"#,
            )
            .unwrap();
            zw.start_file("assets/create/textures/block/brass_casing.png", opts)
                .unwrap();
            std::io::Write::write_all(&mut zw, &tex).unwrap();
            zw.finish().unwrap();
        }

        let mut reg = AssetRegistry::build_with_mods(None, None, Some(&mods_dir), None).unwrap();
        reg.release_build_buffers();

        let id = reg.lookup_id("create:brass_casing[facing=north]");
        assert_ne!(id, 1, "modded block should not fall back to stone");
        assert_eq!(reg.lut_by_id(id).rgba, [210, 140, 50, 255]);
        assert!(!reg.atlas_webp().is_empty());
        assert!(!reg.models_bin().is_empty());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn atlas_gutter_layout_centers_tiles_clamps_edges_and_meta_matches() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "hoshisora_atlas_gutter_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let mut tile = RgbaImage::new(16, 16);
        for y in 0..16 {
            for x in 0..16 {
                tile.put_pixel(x, y, Rgba([(x * 16) as u8, (y * 16) as u8, 7, 255]));
            }
        }
        let pack_zip = tmp_dir.join("pack.zip");
        {
            let file = std::fs::File::create(&pack_zip).unwrap();
            let mut zw = zip::ZipWriter::new(file);
            let opts = SimpleFileOptions::default();
            zw.start_file("assets/demo/textures/block/gutter_block.png", opts)
                .unwrap();
            zw.write_all(&encode_rgba_png(&tile)).unwrap();
            zw.start_file("assets/demo/blockstates/gutter_block.json", opts)
                .unwrap();
            zw.write_all(br#"{"variants":{"":{"model":"demo:block/gutter_block"}}}"#)
                .unwrap();
            zw.start_file("assets/demo/models/block/gutter_block.json", opts)
                .unwrap();
            zw.write_all(
                br#"{"parent":"minecraft:block/cube_all","textures":{"all":"demo:block/gutter_block"}}"#,
            )
            .unwrap();
            zw.finish().unwrap();
        }

        let registry = AssetRegistry::build(None, Some(&pack_zip), None).unwrap();
        let id = registry.lookup_id("demo:gutter_block");
        assert_ne!(id, AIR_MODEL_ID);
        assert_ne!(id, registry.fallback_model_id);
        let model = registry
            .models()
            .models
            .iter()
            .find(|m| m.id == id)
            .unwrap();
        let face = model.cuboids[0].faces[FACE_UP].unwrap();
        let aw = registry.atlas_rgba().width();
        let ah = registry.atlas_rgba().height();
        let x0 = (face.u0 * aw as f32).round() as u32;
        let y0 = (face.v0 * ah as f32).round() as u32;
        let x1 = (face.u1 * aw as f32).round() as u32;
        let y1 = (face.v1 * ah as f32).round() as u32;
        assert_eq!(x1 - x0, TILE_SIZE);
        assert_eq!(y1 - y0, TILE_SIZE);
        assert_eq!(x0 % CELL_SIZE, GUTTER);
        assert_eq!(y0 % CELL_SIZE, GUTTER);

        let px = |x: u32, y: u32| registry.atlas_rgba().get_pixel(x, y).0;
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(px(x0 + x, y0 + y), tile.get_pixel(x, y).0);
            }
        }
        for y in y0..y1 {
            assert_eq!(px(x0 - 1, y), px(x0, y));
            assert_eq!(px(x1, y), px(x1 - 1, y));
        }
        for x in x0..x1 {
            assert_eq!(px(x, y0 - 1), px(x, y0));
            assert_eq!(px(x, y1), px(x, y1 - 1));
        }
        assert_eq!(px(x0 - 1, y0 - 1), tile.get_pixel(0, 0).0);

        let meta = registry.atlas_meta();
        assert_eq!(meta.tile_size, 16);
        assert_eq!(meta.cell_size, 32);
        assert_eq!(meta.gutter, 8);
        assert_eq!(meta.atlas_width, aw);
        assert_eq!(meta.atlas_height, ah);
        assert_eq!(meta.atlas_width, meta.grid_cols * CELL_SIZE);
        assert_eq!(meta.atlas_height, meta.grid_rows * CELL_SIZE);
        assert_eq!(meta.tile_count, registry.tiles.len() as u32);
        assert_eq!(meta.model_count, registry.models().models.len() as u32);
        assert_eq!(meta.state_count, registry.key_to_id.len() as u32);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn identical_models_are_deduplicated_and_models_bin_shrinks() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "hoshisora_atlas_dedup_{}_{}",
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
            let tex = encode_rgba_png(&RgbaImage::from_pixel(16, 16, Rgba([40, 90, 160, 255])));
            zw.start_file("assets/demo/textures/block/shared.png", opts)
                .unwrap();
            zw.write_all(&tex).unwrap();
            zw.start_file("assets/demo/models/block/shared.json", opts)
                .unwrap();
            zw.write_all(
                br#"{"parent":"minecraft:block/cube_all","textures":{"all":"demo:block/shared"}}"#,
            )
            .unwrap();
            zw.finish().unwrap();
        }

        let mut blocks = BTreeMap::new();
        for i in 0..200 {
            blocks.insert(
                format!("demo:dup_{i}"),
                BlockAppearanceEntry {
                    visual_kind: VisualKind::PolymerBlock,
                    model_id: Some("demo:block/shared".into()),
                    ..Default::default()
                },
            );
        }
        let manifest = BlockAppearanceManifest {
            schema_version: 1,
            mc_version: "26.2".into(),
            generated_at: 1_796_130_000,
            blocks,
        };

        let registry = AssetRegistry::build(None, Some(&pack_zip), Some(&manifest)).unwrap();
        let id_a = registry.lookup_id("demo:dup_0");
        let id_b = registry.lookup_id("demo:dup_199");
        assert_ne!(id_a, AIR_MODEL_ID);
        assert_eq!(id_a, id_b);

        let meta = registry.atlas_meta();
        assert_eq!(meta.state_count, 200);
        assert_eq!(meta.resolved_states, 200);
        assert!(meta.model_count < meta.state_count);
        assert_eq!(registry.models().models.len(), registry.lut.len());
        let decoded = AtlasModelsBin::decode(registry.models_bin()).unwrap();
        assert_eq!(decoded.models.len(), meta.model_count as usize);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn unresolved_manifest_entry_gets_placeholder_and_lowers_resolved_percent() {
        let mut blocks = BTreeMap::new();
        blocks.insert(
            "universal_graves:grave".into(),
            BlockAppearanceEntry {
                visual_kind: VisualKind::DisplayEntity,
                ..Default::default()
            },
        );
        let manifest = BlockAppearanceManifest {
            schema_version: 1,
            mc_version: "26.2".into(),
            generated_at: 1_796_130_000,
            blocks,
        };

        let registry = AssetRegistry::build(None, None, Some(&manifest)).unwrap();
        let id = registry.lookup_id("universal_graves:grave");
        assert_ne!(id, AIR_MODEL_ID);
        assert_ne!(id, registry.fallback_model_id);
        assert_ne!(id, 1);

        let model = registry
            .models()
            .models
            .iter()
            .find(|m| m.id == id)
            .unwrap();
        assert_eq!(model.cuboids.len(), 1);
        assert!(model.opaque);
        assert!(!model.is_full_cube);
        assert_eq!(model.tint, TintKind::None);
        let cuboid = &model.cuboids[0];
        assert!((cuboid.from[0] - 2.0 / 16.0).abs() < 1e-4);
        assert!((cuboid.from[1] - 0.0).abs() < 1e-4);
        assert!((cuboid.to[0] - 14.0 / 16.0).abs() < 1e-4);
        assert!((cuboid.to[1] - 1.0).abs() < 1e-4);

        let meta = registry.atlas_meta();
        assert_eq!(meta.state_count, 1);
        assert_eq!(meta.resolved_states, 0);
        assert!(meta.resolved_percent < 100.0);
        assert_eq!(registry.models().models.len(), registry.lut.len());
    }

    #[test]
    fn obj_model_builds_triangles_with_atlas_uv_and_lut_colour() {
        let tmp = std::env::temp_dir().join(format!("hoshisora_obj_atlas_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let pack = tmp.join("pack.zip");
        let file = std::fs::File::create(&pack).unwrap();
        let mut zip = zip::ZipWriter::new(file);
        let opts = SimpleFileOptions::default();
        let png = encode_rgba_png(&RgbaImage::from_pixel(4, 4, Rgba([200, 40, 10, 255])));
        zip.start_file("assets/demo/textures/block/gear.png", opts)
            .unwrap();
        zip.write_all(&png).unwrap();
        zip.start_file("assets/demo/blockstates/gear.json", opts)
            .unwrap();
        zip.write_all(br#"{"variants":{"":{"model":"demo:block/gear"}}}"#)
            .unwrap();
        zip.start_file("assets/demo/models/block/gear.json", opts)
            .unwrap();
        zip.write_all(br#"{"textures":{"0":"demo:block/gear"},"loader":"neoforge:obj","model":"demo:models/block/gear.obj"}"#).unwrap();
        zip.start_file("assets/demo/models/block/gear.obj", opts)
            .unwrap();
        zip.write_all(b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3 4/4\n").unwrap();
        zip.finish().unwrap();
        let mut registry = AssetRegistry::build(None, Some(&pack), None).unwrap();
        let id = registry.lookup_id("demo:gear");
        assert_ne!(id, AIR_MODEL_ID);
        assert_ne!(id, registry.fallback_model_id);
        let model = registry
            .models()
            .models
            .iter()
            .find(|m| m.id == id)
            .unwrap();
        assert!(model.cuboids.is_empty());
        assert_eq!(model.triangles.len(), 2);
        assert_eq!(model.textures, vec!["demo:block/gear"]);
        assert!(model.triangles.iter().all(|t| t.tex_id == 0));
        let min_u = model
            .triangles
            .iter()
            .flat_map(|t| t.uv)
            .map(|uv| uv[0])
            .fold(f32::INFINITY, f32::min);
        let max_u = model
            .triangles
            .iter()
            .flat_map(|t| t.uv)
            .map(|uv| uv[0])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(max_u - min_u <= 16.0 / registry.atlas_meta().atlas_width as f32);
        assert_eq!(registry.lut_by_id(id).rgba, [200, 40, 10, 255]);
        let _ = std::fs::remove_dir_all(tmp);
    }

    #[test]
    fn obj_axis_aligned_face_gets_cull_face() {
        let build = |y: f32| {
            let tmp = std::env::temp_dir().join(format!(
                "hoshisora_obj_cull_{}_{}",
                std::process::id(),
                (y * 10.0) as u32
            ));
            let _ = std::fs::remove_dir_all(&tmp);
            std::fs::create_dir_all(&tmp).unwrap();
            let pack = tmp.join("pack.zip");
            let file = std::fs::File::create(&pack).unwrap();
            let mut zip = zip::ZipWriter::new(file);
            let opts = SimpleFileOptions::default();
            zip.start_file("assets/demo/textures/block/gear.png", opts)
                .unwrap();
            zip.write_all(&encode_rgba_png(&RgbaImage::from_pixel(
                4,
                4,
                Rgba([200, 40, 10, 255]),
            )))
            .unwrap();
            zip.start_file("assets/demo/blockstates/gear.json", opts)
                .unwrap();
            zip.write_all(br#"{"variants":{"":{"model":"demo:block/gear"}}}"#)
                .unwrap();
            zip.start_file("assets/demo/models/block/gear.json", opts)
                .unwrap();
            zip.write_all(br#"{"textures":{"0":"demo:block/gear"},"loader":"neoforge:obj","model":"demo:models/block/gear.obj"}"#).unwrap();
            zip.start_file("assets/demo/models/block/gear.obj", opts)
                .unwrap();
            let obj = format!(
                "v 0 {y} 0\nv 1 {y} 0\nv 1 {y} 1\nv 0 {y} 1\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 4/4 3/3 2/2\n"
            );
            zip.write_all(obj.as_bytes()).unwrap();
            zip.finish().unwrap();
            let mut registry = AssetRegistry::build(None, Some(&pack), None).unwrap();
            let id = registry.lookup_id("demo:gear");
            let triangle = &registry
                .models()
                .models
                .iter()
                .find(|m| m.id == id)
                .unwrap()
                .triangles[0];
            let out = (
                triangle.cull_face,
                triangle.normal_axis,
                triangle.normal_positive,
            );
            let _ = std::fs::remove_dir_all(tmp);
            out
        };
        assert_eq!(build(1.0), (1, 2, true));
        assert_eq!(build(0.5).0, 255);
    }

    #[test]
    fn animated_strip_requires_mcmeta() {
        let tmp = std::env::temp_dir().join(format!("hoshisora_strip_meta_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let pack = tmp.join("pack.zip");
        let file = std::fs::File::create(&pack).unwrap();
        let mut zip = zip::ZipWriter::new(file);
        let opts = SimpleFileOptions::default();
        let mut strip = RgbaImage::new(16, 32);
        for y in 0..16 {
            for x in 0..16 {
                strip.put_pixel(x, y, Rgba([255, 120, 0, 255]));
                strip.put_pixel(x, y + 16, Rgba([0, 0, 0, 255]));
            }
        }
        for (name, tex, meta) in [("a", "a", true), ("b", "b", false)] {
            zip.start_file(format!("assets/demo/textures/block/{tex}.png"), opts)
                .unwrap();
            zip.write_all(&encode_rgba_png(&strip)).unwrap();
            if meta {
                zip.start_file(format!("assets/demo/textures/block/{tex}.png.mcmeta"), opts)
                    .unwrap();
                zip.write_all(br#"{"animation":{}}"#).unwrap();
            }
            zip.start_file(format!("assets/demo/blockstates/{name}.json"), opts)
                .unwrap();
            zip.write_all(
                format!(r#"{{"variants":{{"":{{"model":"demo:block/{name}"}}}}}}"#).as_bytes(),
            )
            .unwrap();
            zip.start_file(format!("assets/demo/models/block/{name}.json"), opts)
                .unwrap();
            zip.write_all(format!(r#"{{"parent":"minecraft:block/cube_all","textures":{{"all":"demo:block/{tex}"}}}}"#).as_bytes()).unwrap();
        }
        zip.finish().unwrap();
        let mut registry = AssetRegistry::build(None, Some(&pack), None).unwrap();
        let a = registry.lookup_id("demo:a");
        let b = registry.lookup_id("demo:b");
        assert_ne!(a, AIR_MODEL_ID);
        assert_ne!(b, AIR_MODEL_ID);
        assert_eq!(registry.lut_by_id(a).rgba, [255, 120, 0, 255]);
        assert_ne!(registry.lut_by_id(b).rgba, [255, 120, 0, 255]);
        let _ = std::fs::remove_dir_all(tmp);
    }

    #[test]
    fn hidden_technical_blocks_map_to_air() {
        let manifest = BlockAppearanceManifest {
            schema_version: 1,
            mc_version: "26.3".into(),
            generated_at: 0,
            blocks: BTreeMap::from([(
                "create:crushing_wheel_controller".into(),
                BlockAppearanceEntry::default(),
            )]),
        };
        let registry = AssetRegistry::build(None, None, Some(&manifest)).unwrap();
        let id = registry.lookup_id("create:crushing_wheel_controller");
        assert_eq!(id, AIR_MODEL_ID);
        assert!(!registry.is_fallback_model(id));
    }

    #[test]
    fn build_report_lists_silent_fallbacks() {
        let tmp =
            std::env::temp_dir().join(format!("hoshisora_audit_report_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let pack = tmp.join("pack.zip");
        let file = std::fs::File::create(&pack).unwrap();
        let mut zip = zip::ZipWriter::new(file);
        let opts = SimpleFileOptions::default();
        let png = encode_rgba_png(&RgbaImage::from_pixel(4, 4, Rgba([200, 40, 10, 255])));
        zip.start_file("assets/demo/textures/block/known.png", opts)
            .unwrap();
        zip.write_all(&png).unwrap();
        for name in ["known", "nofile"] {
            zip.start_file(format!("assets/demo/blockstates/{name}.json"), opts)
                .unwrap();
            zip.write_all(
                format!(r#"{{"variants":{{"":{{"model":"demo:block/{name}"}}}}}}"#).as_bytes(),
            )
            .unwrap();
            zip.start_file(format!("assets/demo/models/block/{name}.json"), opts)
                .unwrap();
            zip.write_all(format!(r#"{{"parent":"minecraft:block/cube_all","textures":{{"all":"demo:block/{name}"}}}}"#).as_bytes()).unwrap();
        }
        zip.start_file("assets/demo/models/block/vanilla_missing.json", opts)
            .unwrap();
        zip.write_all(br#"{"parent":"minecraft:block/cube_all","textures":{"all":"minecraft:block/does_not_exist"}}"#).unwrap();
        zip.start_file("assets/demo/blockstates/vanilla_missing.json", opts)
            .unwrap();
        zip.write_all(br#"{"variants":{"":{"model":"demo:block/vanilla_missing"}}}"#)
            .unwrap();
        zip.start_file("assets/demo/models/block/gear.json", opts)
            .unwrap();
        zip.write_all(br#"{"textures":{"0":"demo:block/known"},"loader":"neoforge:obj","model":"demo:models/block/gear.obj"}"#).unwrap();
        zip.start_file("assets/demo/blockstates/gear.json", opts)
            .unwrap();
        zip.write_all(br#"{"variants":{"":{"model":"demo:block/gear"}}}"#)
            .unwrap();
        zip.start_file("assets/demo/models/block/gear.obj", opts)
            .unwrap();
        zip.write_all(b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3 4/4\n").unwrap();
        zip.finish().unwrap();

        let mut blocks = BTreeMap::new();
        blocks.insert(
            "demo:ber".into(),
            BlockAppearanceEntry {
                visual_kind: VisualKind::DisplayEntity,
                ..Default::default()
            },
        );
        blocks.insert(
            "demo:flat[facing=north]".into(),
            BlockAppearanceEntry {
                textures: BTreeMap::from([("particle".into(), "demo:block/known".into())]),
                is_full_cube: Some(true),
                ..Default::default()
            },
        );
        let manifest = BlockAppearanceManifest {
            schema_version: 1,
            mc_version: "26.3".into(),
            generated_at: 0,
            blocks,
        };
        let registry = AssetRegistry::build(None, Some(&pack), Some(&manifest)).unwrap();
        let report = registry.build_report();
        assert!(
            report
                .missing_textures
                .contains(&"demo:block/nofile".to_string())
        );
        assert!(
            report
                .missing_textures
                .contains(&"minecraft:block/does_not_exist".to_string())
        );
        assert!(report.missing_vanilla_textures >= 1);
        assert_eq!(report.placeholder_blocks, ["demo:ber"]);
        assert_eq!(report.placeholder_by_namespace, [("demo".to_string(), 1)]);
        assert_eq!(
            report
                .placeholder_reasons
                .get("missing_blockstate_json")
                .copied(),
            Some(1)
        );
        assert_eq!(
            report.synthesized_particle_cubes,
            ["demo:flat[facing=north]"]
        );
        assert!(report.fallback_stone_blocks.is_empty());
        assert_eq!(report.obj_triangle_blocks, 1);
        let _ = std::fs::remove_dir_all(tmp);
    }

    #[test]
    fn bare_default_keys_and_waterlogged_lookup_preserve_minecraft_defaults() {
        let mut key_to_id = HashMap::new();
        let mut scores = HashMap::new();
        let reg = |map: &mut HashMap<String, u16>,
                   sc: &mut HashMap<String, u32>,
                   key: &str,
                   id: u16,
                   is_default: bool| {
            let entry = BlockAppearanceEntry {
                is_default,
                ..Default::default()
            };
            register_key_id_scored(map, sc, key.to_string(), id, Some(&entry));
        };

        // Lexicographically earlier variants arrive first (like BTreeMap manifest iteration).
        reg(&mut key_to_id, &mut scores, "create:shaft[axis=x,waterlogged=false]", 10, false);
        reg(&mut key_to_id, &mut scores, "create:shaft[axis=x,waterlogged=true]", 11, false);
        reg(&mut key_to_id, &mut scores, "create:shaft[axis=y,waterlogged=false]", 12, false);
        reg(&mut key_to_id, &mut scores, "create:shaft[axis=y,waterlogged=true]", 13, false);

        reg(&mut key_to_id, &mut scores, "create:chute[facing=down,shape=encased,waterlogged=false]", 20, false);
        reg(&mut key_to_id, &mut scores, "create:chute[facing=down,shape=normal,waterlogged=false]", 21, false);

        reg(&mut key_to_id, &mut scores, "create:water_wheel[facing=down]", 30, false);
        reg(&mut key_to_id, &mut scores, "create:water_wheel[facing=north]", 31, false);

        reg(&mut key_to_id, &mut scores, "minecraft:chest[facing=east,type=left,waterlogged=false]", 40, false);
        reg(&mut key_to_id, &mut scores, "minecraft:chest[facing=north,type=single,waterlogged=false]", 41, false);

        // Explicit is_default always overrides heuristic scoring.
        reg(&mut key_to_id, &mut scores, "demo:custom[axis=x]", 50, true);
        reg(&mut key_to_id, &mut scores, "demo:custom[axis=y]", 51, false);

        assert_eq!(key_to_id.get("create:shaft").copied(), Some(12));
        assert_eq!(key_to_id.get("create:shaft[waterlogged=true]").copied(), Some(13));
        assert_eq!(key_to_id.get("create:shaft[axis=y,waterlogged=true]").copied(), Some(13));
        assert_eq!(key_to_id.get("create:chute").copied(), Some(21));
        assert_eq!(key_to_id.get("create:water_wheel").copied(), Some(31));
        assert_eq!(key_to_id.get("minecraft:chest").copied(), Some(41));
        assert_eq!(key_to_id.get("demo:custom").copied(), Some(50));

        let mut registry = AssetRegistry::build(None, None, None).unwrap();
        registry.key_to_id.extend(key_to_id);
        assert_eq!(
            registry.lookup_id("create:shaft[axis=y,extra=foo,waterlogged=true]"),
            13
        );
        assert_eq!(registry.lookup_id("create:shaft"), 12);
        assert_eq!(registry.lookup_id("create:chute"), 21);
        assert_eq!(registry.lookup_id("create:water_wheel"), 31);
        assert_eq!(registry.lookup_id("minecraft:chest"), 41);
    }
}
